use crate::cancellation::JoinSetGuard;
use crate::constants::*;
use crate::customer_request_id::CustomerRequestId;
use crate::errors::{convert_reqwest_error_with_customer_id, ClientError};
use crate::split_policy::{RequestBodyFormat, RequestCompression, RequestProcessingConfig};
use crate::utils::try_consume_budget;

use bytes::Bytes;
use once_cell::sync::Lazy;
use rand::Rng;
use reqwest::{
    header::{ACCEPT, ACCEPT_ENCODING, CONTENT_ENCODING, CONTENT_TYPE},
    Client,
};
use std::collections::HashSet;
use std::io::Write;
use std::sync::atomic::Ordering;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::Semaphore;
use tracing;

fn add_timeout_headers(
    request_builder: reqwest::RequestBuilder,
    request_timeout: Duration,
) -> reqwest::RequestBuilder {
    let timeout_ms = ((request_timeout.as_secs_f64() * 1000.0).ceil() as u64).to_string();
    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64;
    let deadline_ms = (now_ms + request_timeout.as_millis() as u64).to_string();
    request_builder
        .header(REQUEST_TIMEOUT_HEADER_NAME, timeout_ms)
        .header(REQUEST_DEADLINE_HEADER_NAME, deadline_ms)
}

// Unified HTTP request helper
pub(crate) async fn send_http_request_with_retry<T, R>(
    client: &Client,
    request_suffix: String,
    payload: T,
    request_timeout: Duration,
    config: &RequestProcessingConfig,
    customer_request_id: CustomerRequestId,
) -> Result<(R, std::collections::HashMap<String, String>), ClientError>
where
    T: serde::Serialize,
    R: serde::de::DeserializeOwned,
{
    let customer_request_id_header = customer_request_id.to_string();
    let compression = config.compression;
    let format = config.request_body_format;
    let body = encode_bytes(serialize_request_body(&payload, format)?, compression).await?;
    let response = send_request_with_retry(&request_suffix, config, |attempt_url, token| {
        let mut request_builder = client
            .post(attempt_url)
            .bearer_auth(token)
            .header(CONTENT_TYPE, format.content_type())
            .body(body.clone())
            .timeout(request_timeout)
            .header(CUSTOMER_HEADER_NAME, &customer_request_id_header);

        if let Some(compression) = compression {
            request_builder = request_builder.header(CONTENT_ENCODING, compression.as_str());
        }

        request_builder = add_timeout_headers(request_builder, request_timeout);
        request_builder =
            add_response_negotiation_headers(request_builder, config, ACCEPT_JSON_OR_MSGPACK);

        if let Some(ref headers) = config.extra_headers {
            for (key, value) in headers {
                request_builder = request_builder.header(key, value);
            }
        }

        request_builder
    })
    .await?;

    let successful_response =
        ensure_successful_response(response, Some(customer_request_id.to_string())).await?;

    // Extract headers
    let mut headers_map = std::collections::HashMap::new();
    for (name, value) in successful_response.headers().iter() {
        headers_map.insert(
            name.as_str().to_string(),
            String::from_utf8_lossy(value.as_bytes()).into_owned(),
        );
    }

    let response_data: R = parse_response_body(successful_response).await?;

    Ok((response_data, headers_map))
}

/// One batch_post request body.
pub enum BatchPayload {
    Json(serde_json::Value),
    /// Already encoded JSON. Reused in JSON mode, or transcoded in MessagePack mode.
    Raw(bytes::Bytes),
}

impl From<serde_json::Value> for BatchPayload {
    fn from(value: serde_json::Value) -> Self {
        BatchPayload::Json(value)
    }
}

/// zstd compression level used for outgoing request bodies.
const ZSTD_REQUEST_COMPRESSION_LEVEL: i32 = 3;
/// Brotli quality and window used for outgoing request bodies.
const BROTLI_REQUEST_COMPRESSION_QUALITY: u32 = 5;
const BROTLI_REQUEST_LGWIN: u32 = 22;
const REQUEST_COMPRESSION_BLOCKING_THRESHOLD: usize = 128 * 1024;
static REQUEST_COMPRESSION_SLOTS: Lazy<Semaphore> = Lazy::new(|| {
    let slots = std::thread::available_parallelism().map_or(1, |cpus| cpus.get().min(2));
    Semaphore::new(slots)
});

fn serialize_request_body<T: serde::Serialize>(
    payload: &T,
    format: RequestBodyFormat,
) -> Result<Bytes, ClientError> {
    let bytes = match format {
        RequestBodyFormat::Json => serde_json::to_vec(payload).map_err(|error| {
            ClientError::Serialization(format!("Failed to serialize request body as JSON: {error}"))
        })?,
        RequestBodyFormat::MessagePack => rmp_serde::to_vec_named(payload).map_err(|error| {
            ClientError::Serialization(format!(
                "Failed to serialize request body as MessagePack: {error}"
            ))
        })?,
    };
    Ok(Bytes::from(bytes))
}

async fn encode_bytes(
    bytes: Bytes,
    compression: Option<RequestCompression>,
) -> Result<Bytes, ClientError> {
    let Some(compression) = compression else {
        return Ok(bytes);
    };
    if bytes.len() <= REQUEST_COMPRESSION_BLOCKING_THRESHOLD {
        return compress_bytes(&bytes, compression);
    }

    let permit = REQUEST_COMPRESSION_SLOTS
        .acquire()
        .await
        .expect("request compression semaphore is never closed");
    tokio::task::spawn_blocking(move || {
        // Keep the permit until compression finishes, even if the request is cancelled.
        let _permit = permit;
        compress_bytes(&bytes, compression)
    })
    .await
    .map_err(|error| {
        ClientError::Serialization(format!("Request compression task failed: {error}"))
    })?
}

fn compress_bytes(bytes: &[u8], compression: RequestCompression) -> Result<Bytes, ClientError> {
    match compression {
        RequestCompression::Zstd => zstd::stream::encode_all(bytes, ZSTD_REQUEST_COMPRESSION_LEVEL)
            .map(Bytes::from)
            .map_err(|error| {
                ClientError::Serialization(format!("Failed to zstd-compress request body: {error}"))
            }),
        RequestCompression::Brotli => {
            let mut output = Vec::new();
            {
                let mut writer = brotli::CompressorWriter::new(
                    &mut output,
                    4096,
                    BROTLI_REQUEST_COMPRESSION_QUALITY,
                    BROTLI_REQUEST_LGWIN,
                );
                writer.write_all(bytes).map_err(|e| {
                    ClientError::Serialization(format!(
                        "Failed to brotli-compress request body: {}",
                        e
                    ))
                })?;
            }
            Ok(Bytes::from(output))
        }
    }
}

// Unified HTTP request helper with headers extraction
#[allow(clippy::too_many_arguments)]
pub(crate) async fn send_http_request_with_headers(
    client: &Client,
    request_suffix: String,
    payload: BatchPayload,
    request_timeout: Duration,
    config: &RequestProcessingConfig,
    customer_request_id: CustomerRequestId,
    method: crate::http::HttpMethod,
    raw_response: bool,
) -> Result<(rmpv::Value, std::collections::HashMap<String, String>), ClientError> {
    // Raw mode returns the body undecoded, so ask for JSON only.
    let accept = if raw_response {
        "application/json"
    } else {
        ACCEPT_JSON_OR_MSGPACK
    };
    let compression = config.compression;
    let format = config.request_body_format;
    let body = if method.has_body() {
        let bytes = match payload {
            BatchPayload::Raw(body) if format == RequestBodyFormat::MessagePack => {
                let value: serde_json::Value = serde_json::from_slice(&body).map_err(|error| {
                    ClientError::Serialization(format!(
                        "Failed to parse JSON request bytes for MessagePack: {error}"
                    ))
                })?;
                serialize_request_body(&value, format)?
            }
            BatchPayload::Raw(body) => body,
            BatchPayload::Json(value) => serialize_request_body(&value, format)?,
        };
        Some(encode_bytes(bytes, compression).await?)
    } else {
        None
    };
    let customer_request_id_header = customer_request_id.to_string();
    let response = send_request_with_retry(&request_suffix, config, |attempt_url, token| {
        let mut request_builder = client
            .request(method.into(), attempt_url)
            .bearer_auth(token)
            .timeout(request_timeout)
            .header(CUSTOMER_HEADER_NAME, &customer_request_id_header);

        request_builder = add_timeout_headers(request_builder, request_timeout);

        request_builder = add_response_negotiation_headers(request_builder, config, accept);

        if let Some(ref body) = body {
            request_builder = request_builder
                .header(CONTENT_TYPE, format.content_type())
                .body(body.clone());
            if let Some(compression) = compression {
                request_builder = request_builder.header(CONTENT_ENCODING, compression.as_str());
            }
        }

        if let Some(ref headers) = config.extra_headers {
            for (key, value) in headers {
                request_builder = request_builder.header(key, value);
            }
        }

        request_builder
    })
    .await?;

    let successful_response =
        ensure_successful_response(response, Some(customer_request_id.to_string())).await?;

    // Extract headers
    let mut headers_map = std::collections::HashMap::new();
    for (name, value) in successful_response.headers().iter() {
        headers_map.insert(
            name.as_str().to_string(),
            String::from_utf8_lossy(value.as_bytes()).into_owned(),
        );
    }

    let response_value: rmpv::Value = if raw_response {
        let body = successful_response.bytes().await.map_err(|e| {
            ClientError::Serialization(format!("Failed to read response body: {}", e))
        })?;
        rmpv::Value::Binary(body.into())
    } else if method.has_body() || matches!(method, crate::http::HttpMethod::GET) {
        parse_response_body(successful_response).await?
    } else {
        rmpv::Value::Map(Vec::new())
    };

    Ok((response_value, headers_map))
}

const ACCEPT_JSON_OR_MSGPACK: &str = "application/json, application/msgpack";

fn add_response_negotiation_headers(
    mut request_builder: reqwest::RequestBuilder,
    config: &RequestProcessingConfig,
    accept: &'static str,
) -> reqwest::RequestBuilder {
    if !extra_headers_contains(config, ACCEPT.as_str()) {
        request_builder = request_builder.header(ACCEPT, accept);
    }

    if !extra_headers_contains(config, ACCEPT_ENCODING.as_str()) {
        request_builder = request_builder.header(ACCEPT_ENCODING, "zstd");
    }

    request_builder
}

fn extra_headers_contains(config: &RequestProcessingConfig, header_name: &str) -> bool {
    config.extra_headers.as_ref().is_some_and(|headers| {
        headers
            .keys()
            .any(|key| key.eq_ignore_ascii_case(header_name))
    })
}

async fn parse_response_body<R>(response: reqwest::Response) -> Result<R, ClientError>
where
    R: serde::de::DeserializeOwned,
{
    if is_msgpack_response(&response) {
        let bytes = response.bytes().await.map_err(|e| {
            ClientError::Serialization(format!("Failed to read MessagePack response body: {}", e))
        })?;
        return rmp_serde::from_slice::<R>(&bytes).map_err(|e| {
            ClientError::Serialization(format!("Failed to parse response MessagePack: {}", e))
        });
    }

    response
        .json::<R>()
        .await
        .map_err(|e| ClientError::Serialization(format!("Failed to parse response JSON: {}", e)))
}

fn is_msgpack_response(response: &reqwest::Response) -> bool {
    response
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(is_msgpack_content_type)
}

fn is_msgpack_content_type(content_type: &str) -> bool {
    matches!(
        content_type
            .split(';')
            .next()
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "application/msgpack"
            | "application/x-msgpack"
            | "application/messagepack"
            | "application/vnd.msgpack"
    )
}

async fn ensure_successful_response(
    response: reqwest::Response,
    customer_request_id: Option<String>,
) -> Result<reqwest::Response, ClientError> {
    if !response.status().is_success() {
        let status = response.status();
        let error_text = response
            .text()
            .await
            .unwrap_or_else(|_| "Unknown error".to_string());
        Err(ClientError::Http {
            status: status.as_u16(),
            message: format!("API request failed with status {}: {}", status, error_text),
            customer_request_id,
        })
    } else {
        Ok(response)
    }
}

async fn send_request_with_retry(
    request_suffix: &str,
    config: &RequestProcessingConfig,
    build_request: impl Fn(&str, &str) -> reqwest::RequestBuilder,
) -> Result<reqwest::Response, ClientError> {
    let mut retries_done = 0;
    let mut current_backoff = config.initial_backoff;
    let max_retries = config.max_retries;
    let mut attempted_endpoint_indices: HashSet<usize> = HashSet::new();

    loop {
        let indices_vec: Vec<usize> = attempted_endpoint_indices.iter().copied().collect();
        let (attempt_url, selected_endpoint) =
            config.select_attempt_url(request_suffix, &indices_vec);
        let selected_endpoint_index = selected_endpoint.endpoint_index;
        let retry_semaphore = selected_endpoint.retry_attempt_semaphore.clone();
        attempted_endpoint_indices.insert(selected_endpoint_index);

        // Acquire a permit for the primary retry attempt before issuing the request.
        // Retries may still hedge when hedge budget is available; that behavior is
        // intentional, and this semaphore only limits the selected retry attempt.
        let maybe_retry_permit = if retries_done > 0 {
            retry_semaphore.acquire_owned().await.ok()
        } else {
            None
        };
        // Asked per attempt, after any wait for a retry permit, so a retry does not
        // send a token that expired during its backoff or while queued.
        let token = config.credential.token().await?;

        // Only hedge on the first request (retries_done <= 1)
        let should_hedge = retries_done <= 1
            && config.hedge_delay.is_some()
            && config.hedge_budget.load(Ordering::SeqCst) > 0;

        if should_hedge {
            tracing::info!(
                "Hedging request - retries_done: {}, hedge_budget_available: {}",
                retries_done,
                config.hedge_budget.load(Ordering::SeqCst)
            );
        }

        let response_result: Result<reqwest::Response, ClientError> = if should_hedge {
            let request_builder = build_request(&attempt_url, &token);
            let (hedge_url, hedge_selection) =
                config.select_hedge_url(request_suffix, selected_endpoint_index);
            let hedge_builder = build_request(&hedge_url, &token);
            let _ = hedge_selection;
            send_request_with_hedging(request_builder, hedge_builder, config).await
        } else {
            build_request(&attempt_url, &token)
                .send()
                .await
                .map_err(|e| {
                    convert_reqwest_error_with_customer_id(e, config.customer_request_id.clone())
                })
        };

        // Decide retry exactly once per iteration.
        let should_retry_iteration = match response_result {
            Ok(resp) => {
                let status = resp.status();

                if status.is_success() {
                    return Ok(resp);
                }
                config
                    .credential
                    .note_refusal(status, resp.headers(), &token);

                let retryable = is_retryable_status(status.as_u16(), config);
                let should_retry = retryable && retries_done < max_retries;

                if !should_retry {
                    return ensure_successful_response(
                        resp,
                        Some(config.customer_request_id.to_string()),
                    )
                    .await;
                }

                // Retryable status: drain the body so the connection can be reused.
                let _ = resp.bytes().await;
                true
            }

            Err(client_error) => {
                let should_retry = match &client_error {
                    ClientError::LocalTimeout(_, _) => {
                        let budget_available = try_consume_budget(&config.retry_budget);
                        tracing::debug!(
                            "Local timeout encountered, retry budget available: {}, remaining: {} {}",
                            budget_available,
                            config.retry_budget.load(Ordering::SeqCst),
                            config.customer_request_id.to_string()
                        );
                        budget_available
                    }
                    ClientError::RemoteTimeout(_, _) => {
                        let budget_available = try_consume_budget(&config.retry_budget);
                        tracing::debug!(
                            "Remote timeout encountered, retry budget available: {}, remaining: {} {}",
                            budget_available,
                            config.retry_budget.load(Ordering::SeqCst),
                            config.customer_request_id.to_string()
                        );
                        budget_available
                    }
                    // connect can happen if e.g. number of tcp streams in linux is exhausted.
                    ClientError::Connect(_) => retries_done <= 1,
                    ClientError::Network(_) => {
                        if retries_done == 0 {
                            true
                        } else {
                            let budget_available = try_consume_budget(&config.retry_budget);
                            tracing::debug!(
                                "Network error encountered, retry budget available: {}, remaining: {} {}",
                                budget_available,
                                config.retry_budget.load(Ordering::SeqCst),
                                config.customer_request_id.to_string()
                            );
                            budget_available
                        }
                    }
                    _ => {
                        tracing::warn!(
                            "unexpected client error, no retry: this should not happen: {}",
                            client_error
                        );
                        false
                    }
                } && retries_done < max_retries;

                if !should_retry {
                    return Err(client_error);
                }

                true
            }
        };

        if !should_retry_iteration {
            unreachable!("retry loop must return before reaching this branch");
        }

        // If we got here, we are retrying this iteration.
        retries_done += 1;

        // Drop permit before backoff sleep
        drop(maybe_retry_permit);

        let jitter = rand::rng().random_range(0..100);
        let backoff_duration = current_backoff.min(Duration::from_millis(MAX_BACKOFF_MS))
            + Duration::from_millis(jitter);
        tokio::time::sleep(backoff_duration).await;
        current_backoff = current_backoff.saturating_mul(4);
    }
}

fn spawn_hedged_request_cleanup(
    mut join_set: JoinSetGuard<Result<reqwest::Response, ClientError>>,
) {
    join_set.abort_all();
    tokio::spawn(async move {
        while let Some(result) = join_set.join_next().await {
            if let Ok(Ok(response)) = result {
                // Always drain losing hedge bodies so the connection can be reused.
                // Dropping a partially read body resets the stream/connection.
                let _ = response.bytes().await;
            }
        }
    });
}

pub(crate) async fn send_request_with_hedging(
    request_builder: reqwest::RequestBuilder,
    request_builder_hedge: reqwest::RequestBuilder,
    config: &RequestProcessingConfig,
) -> Result<reqwest::Response, ClientError> {
    // Validate that we have hedge budget and hedge delay
    let hedge_budget = &config.hedge_budget;
    let hedge_delay = config.hedge_delay.ok_or_else(|| {
        tracing::warn!("Unreachable: Hedge delay not configured for hedging");
        ClientError::InvalidParameter("Hedge delay not configured for hedging".to_string())
    })?;

    // Check if we have hedge budget available
    if hedge_budget.load(Ordering::SeqCst) == 0 {
        tracing::debug!("No hedge budget available, using normal request");
        return request_builder.send().await.map_err(ClientError::from);
    }

    // Use JoinSetGuard to ensure all spawned tasks are aborted on drop
    let mut join_set: JoinSetGuard<Result<reqwest::Response, ClientError>> = JoinSetGuard::new();

    // Start the original request
    join_set.spawn(async move { request_builder.send().await.map_err(ClientError::from) });

    // Wait for hedge delay
    let hedge_timer = tokio::time::sleep(hedge_delay);

    let response_result = tokio::select! {
        biased;

        // Original request completed before hedge delay
        result = join_set.join_next() => {
            match result {
                Some(Ok(response_result)) => response_result,
                Some(Err(join_err)) => Err(ClientError::Network(format!("Original request task failed: {}", join_err))),
                None => Err(ClientError::Network("No task result available".to_string())),
            }
        }
        // Hedge delay expired, start hedged request
        _ = hedge_timer => {
            let budget_available = try_consume_budget(hedge_budget);
            tracing::debug!(
                "Hedge budget available: {}, remaining: {}",
                budget_available,
                hedge_budget.load(Ordering::SeqCst)
            );

            if budget_available {
                join_set.spawn(async move {
                    let result = request_builder_hedge
                        .send()
                        .await
                        .map_err(ClientError::from);
                    tracing::debug!("hedged request faster than original");
                    result
                });

                // Race between original and hedged request - first to complete wins
                match join_set.join_next().await {
                    Some(Ok(response_result)) => response_result,
                    Some(Err(join_err)) => Err(ClientError::Network(format!("Request task failed: {}", join_err))),
                    None => Err(ClientError::Network("No task result available".to_string())),
                }
                // JoinSetGuard will abort the remaining task on drop
            } else {
                // No hedge budget left, wait for original request
                match join_set.join_next().await {
                    Some(Ok(response_result)) => response_result,
                    Some(Err(join_err)) => Err(ClientError::Network(format!("Original request task failed: {}", join_err))),
                    None => Err(ClientError::Network("No task result available".to_string())),
                }
            }
        }
    };

    spawn_hedged_request_cleanup(join_set);
    response_result
}

/// Determine if an HTTP status code is retryable
fn is_retryable_status(status: u16, config: &RequestProcessingConfig) -> bool {
    if config.is_explicitly_non_retryable_status(status) {
        return false;
    }

    match status {
        // Rate limiting
        429 => true,
        // Server errors (5xx)
        500..=599 => true,
        // Request timeout
        408 => true,
        // Some client errors that might be transient
        409 => true,  // Conflict
        422 => false, // Unprocessable Entity - not retryable
        423 => false, // Locked - not retryable
        425 => false, // Too Early - not retryable
        // All other client errors (4xx except above) - not retryable
        400..=499 => false,
        // Unexpected status codes
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::{AccessToken, Credential, ProvidedToken, TokenProvider};
    use crate::cancellation::CancellationToken;
    use crate::http::HttpMethod;
    use crate::{PerformanceClientCore, RequestCompression, RequestProcessingPreference};
    use async_trait::async_trait;
    use axum::http::StatusCode;
    use axum::{body::Body, extract::State, http::HeaderMap, routing::post, Router};
    use bytes::Bytes;
    use futures::{stream, StreamExt};
    use serde_json::json;
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use std::sync::Mutex;
    use std::{convert::Infallible, sync::Arc, task::Poll};
    use tokio::{net::TcpListener, sync::Notify, task::JoinHandle, time::timeout};

    struct StalledHttp2Body {
        url: String,
        stalled: Arc<Notify>,
        dropped: Arc<Notify>,
        server: JoinHandle<()>,
    }

    impl Drop for StalledHttp2Body {
        fn drop(&mut self) {
            self.server.abort();
        }
    }

    async fn start_stalled_http2_body() -> StalledHttp2Body {
        struct BodyGuard(Arc<Notify>);

        impl Drop for BodyGuard {
            fn drop(&mut self) {
                self.0.notify_one();
            }
        }

        let stalled = Arc::new(Notify::new());
        let dropped = Arc::new(Notify::new());
        let app = Router::new().route(
            "/body",
            post({
                let stalled = stalled.clone();
                let dropped = dropped.clone();
                move || async move {
                    let guard = BodyGuard(dropped);
                    // Send more than the HTTP/2 flow-control window before stalling
                    // so the client has to be consuming the response body.
                    let prefix = stream::iter(
                        (0..256)
                            .map(|_| Ok::<_, Infallible>(Bytes::from_static(&[b' '; 16 * 1024]))),
                    );
                    let tail = stream::poll_fn(move |_| {
                        let _guard = &guard;
                        stalled.notify_one();
                        Poll::Pending
                    });
                    Body::from_stream(prefix.chain(tail))
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        StalledHttp2Body {
            url: format!("http://{addr}"),
            stalled,
            dropped,
            server,
        }
    }

    #[tokio::test]
    async fn token_cancels_batch_while_reading_http2_response_body() {
        let body = start_stalled_http2_body().await;
        let client = PerformanceClientCore::new(
            body.url.clone(),
            Some("test-key".to_string()),
            2,
            None,
            None,
            None,
        )
        .unwrap();
        let token = CancellationToken::new(false);
        let preference = RequestProcessingPreference::new().with_cancel_token(token.clone());
        let batch = client.process_batch_post_requests_with(
            "/body".to_string(),
            vec![json!({})],
            &preference,
            HttpMethod::POST,
            true,
        );

        let (result, ()) = timeout(Duration::from_secs(3), async {
            tokio::join!(batch, async {
                body.stalled.notified().await;
                token.cancel();
                body.dropped.notified().await;
            })
        })
        .await
        .expect("cancellation should reset the stalled response body");
        assert!(matches!(result, Err(ClientError::Cancellation(_))));
    }

    async fn captured_request(
        preference: &RequestProcessingPreference,
        payload: serde_json::Value,
    ) -> (HeaderMap, Bytes) {
        type Capture = Option<(HeaderMap, Bytes)>;

        #[derive(Clone)]
        struct Captured(Arc<tokio::sync::Mutex<Capture>>);

        let captured = Captured(Arc::new(tokio::sync::Mutex::new(None)));
        let app = Router::new()
            .route(
                "/v1/embeddings",
                post(
                    |State(state): State<Captured>, headers: HeaderMap, body: Bytes| async move {
                        *state.0.lock().await = Some((headers, body));
                        axum::Json(json!({"ok": true}))
                    },
                ),
            )
            .with_state(captured.clone());
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let client = PerformanceClientCore::new(
            format!("http://{addr}"),
            Some("test-key".to_string()),
            1,
            None,
            None,
            None,
        )
        .unwrap();
        client
            .process_batch_post_requests(
                "/v1/embeddings".to_string(),
                vec![payload],
                preference,
                HttpMethod::POST,
            )
            .await
            .unwrap();

        let captured = captured
            .0
            .lock()
            .await
            .clone()
            .expect("request should be captured");
        server.abort();
        captured
    }

    #[tokio::test]
    async fn compresses_request_body_with_zstd() {
        let payload = json!({"a": 1});
        let preference =
            RequestProcessingPreference::new().with_compression(RequestCompression::Zstd);
        let (headers, body) = captured_request(&preference, payload.clone()).await;
        assert_eq!(headers[CONTENT_ENCODING], "zstd");
        assert_eq!(headers[CONTENT_TYPE], "application/json");
        let decoded = zstd::stream::decode_all(body.as_ref()).unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&decoded).unwrap(),
            payload
        );
    }

    #[tokio::test]
    async fn compresses_large_request_body_with_brotli() {
        let payload = json!({"a": "x".repeat(REQUEST_COMPRESSION_BLOCKING_THRESHOLD)});
        let preference =
            RequestProcessingPreference::new().with_compression(RequestCompression::Brotli);
        let (headers, body) = captured_request(&preference, payload.clone()).await;
        assert_eq!(headers[CONTENT_ENCODING], "br");
        let mut decoded = Vec::new();
        std::io::Read::read_to_end(
            &mut brotli::Decompressor::new(body.as_ref(), 4096),
            &mut decoded,
        )
        .unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&decoded).unwrap(),
            payload
        );
    }

    #[tokio::test]
    async fn compresses_messagepack_request_body_with_zstd() {
        let payload = json!({"input": ["one", "two"]});
        let preference = RequestProcessingPreference::new()
            .with_request_body_format(RequestBodyFormat::MessagePack)
            .with_compression(RequestCompression::Zstd);
        let (headers, body) = captured_request(&preference, payload.clone()).await;
        assert_eq!(headers[CONTENT_TYPE], "application/msgpack");
        assert_eq!(headers[CONTENT_ENCODING], "zstd");
        assert_eq!(headers[ACCEPT], ACCEPT_JSON_OR_MSGPACK);
        let decoded = zstd::stream::decode_all(body.as_ref()).unwrap();
        assert_eq!(
            rmp_serde::from_slice::<serde_json::Value>(&decoded).unwrap(),
            payload,
        );
    }

    #[test]
    fn serializes_typed_messagepack_request_as_named_map() {
        #[derive(serde::Serialize)]
        struct Payload {
            input: Vec<String>,
        }
        let payload = Payload {
            input: vec!["one".into()],
        };
        let body = serialize_request_body(&payload, RequestBodyFormat::MessagePack).unwrap();
        assert_eq!(
            rmp_serde::from_slice::<serde_json::Value>(&body).unwrap(),
            json!({"input": ["one"]}),
        );
    }

    /// Records whether the retry permits had been released when each token was handed out.
    /// Its tokens are already expired, so every attempt asks for a new one.
    struct RecordingTokenProvider {
        released: Arc<AtomicBool>,
        released_at_call: Mutex<Vec<bool>>,
    }

    #[async_trait]
    impl TokenProvider for RecordingTokenProvider {
        async fn token(&self, _refused_token: Option<String>) -> Result<AccessToken, ClientError> {
            let mut calls = self.released_at_call.lock().unwrap();
            calls.push(self.released.load(Ordering::SeqCst));
            Ok(AccessToken {
                token: format!("token-{}", calls.len()),
                expires_at: std::time::SystemTime::now(),
            })
        }
    }

    #[tokio::test]
    async fn test_retry_asks_for_its_token_after_waiting_for_a_retry_permit() {
        // Fails the first request so the client retries once.
        let requests = Arc::new(AtomicUsize::new(0));
        let seen = requests.clone();
        let app = Router::new().route(
            "/auth",
            post(move || {
                let seen = seen.clone();
                async move {
                    if seen.fetch_add(1, Ordering::SeqCst) == 0 {
                        StatusCode::INTERNAL_SERVER_ERROR
                    } else {
                        StatusCode::OK
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let released = Arc::new(AtomicBool::new(false));
        let provider = Arc::new(RecordingTokenProvider {
            released: released.clone(),
            released_at_call: Mutex::new(Vec::new()),
        });
        let config = RequestProcessingPreference::new()
            .with_max_retries(1)
            .with_initial_backoff_ms(MIN_BACKOFF_MS)
            .pair_with_credential_validate_and_convert(
                base_url,
                1,
                Credential::TokenProvider(Arc::new(ProvidedToken::new(provider.clone()))),
            )
            .unwrap();

        // Hold every retry permit so the retry queues, then release them later.
        let (_, selection) = config.select_attempt_url("/auth", &[]);
        let semaphore = selection.retry_attempt_semaphore.clone();
        let permits = semaphore
            .clone()
            .acquire_many_owned(semaphore.available_permits() as u32)
            .await
            .unwrap();
        let release = released.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(500)).await;
            release.store(true, Ordering::SeqCst);
            drop(permits);
        });

        let client = reqwest::Client::new();
        let response = send_request_with_retry("/auth", &config, |url, token| {
            client.post(url).bearer_auth(token)
        })
        .await
        .unwrap();

        assert!(response.status().is_success());
        assert_eq!(requests.load(Ordering::SeqCst), 2);
        // The first attempt needs no permit; the retry's token comes after the wait.
        assert_eq!(
            *provider.released_at_call.lock().unwrap(),
            vec![false, true]
        );
    }
}
