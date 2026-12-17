use crate::auth::{Credential, ProvidedToken, TokenProvider};
use crate::cancellation::JoinSetGuard;
use crate::client_spans::start_call_span;
use crate::constants::*;
use crate::endpoint_routing::{normalize_request_suffix, EndpointPool, EndpointRouter};
use crate::errors::ClientError;
use crate::http::*;
use crate::http_client::*;
use crate::split_policy::*;
use crate::tls::with_client_tls;
use crate::utils::process_joinset_outcome;

use futures::{stream, Stream, StreamExt};
use opentelemetry::trace::{Span as _, Status};
use reqwest::Client;
use std::ops::Deref;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;
use tracing;

/// A single completed batch POST and its position in the original input.
#[derive(Debug)]
pub struct BatchPostItem {
    pub index: usize,
    pub data: rmpv::Value,
    pub response_headers: HeaderMap,
    pub duration: Duration,
}

/// Batch POST responses in completion order. Dropping the stream aborts pending requests.
pub type BatchPostStream = Pin<Box<dyn Stream<Item = Result<BatchPostItem, ClientError>> + Send>>;

// The bindings can send text backed by their own storage. These wire payloads
// leave the public Rust request types and constructors concrete.
#[derive(serde::Serialize)]
struct EmbeddingsPayload<T> {
    input: Vec<T>,
    model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    encoding_format: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dimensions: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    user: Option<String>,
}

#[derive(serde::Serialize)]
struct RerankPayload<T, Q> {
    query: SharedQuery<Q>,
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<String>,
    raw_scores: bool,
    return_text: bool,
    texts: Vec<T>,
    truncate: bool,
    truncation_direction: String,
}

#[derive(serde::Serialize)]
struct ClassifyPayload<T> {
    inputs: Vec<[T; 1]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<String>,
    raw_scores: bool,
    truncate: bool,
    truncation_direction: String,
}

// The same rerank query is serialized with each batch.
struct SharedQuery<T>(Arc<T>);

impl<T: serde::Serialize> serde::Serialize for SharedQuery<T> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.as_ref().serialize(serializer)
    }
}

/// HTTP client wrapper that supports both HTTP/1.1 and HTTP/2
///
/// This enum provides a unified interface for different HTTP client implementations:
/// - `Http1`: Single HTTP/1.1 client for simple use cases
/// - `Http2`: Pool of HTTP/2 clients for high-performance concurrent requests
///
/// Sharing among multiple baseten-performance-client instances is supported and encouraged via `Arc`.
#[derive(Debug, Clone)]
pub enum HttpClientWrapper {
    Http1(Arc<Client>),
    Http2(Arc<Vec<(Arc<AtomicUsize>, Arc<Client>)>>),
}

/// RAII guard for HTTP client with reference counting
/// Ensures the client is kept alive as long as any requests are using it
///
/// This is an internal implementation detail for managing HTTP client lifetime.
/// Users typically don't need to interact with this directly.
pub(crate) struct ClientGuard {
    client: Arc<Client>,
    counter: Option<Arc<AtomicUsize>>,
}

impl ClientGuard {
    fn new(client: Arc<Client>, counter: Option<Arc<AtomicUsize>>) -> Self {
        if let Some(ref counter) = counter {
            counter.fetch_add(1, Ordering::Relaxed);
        }
        Self { client, counter }
    }
}

impl Drop for ClientGuard {
    fn drop(&mut self) {
        if let Some(ref counter) = self.counter {
            counter.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Deref for ClientGuard {
    type Target = Client;

    fn deref(&self) -> &Self::Target {
        &self.client
    }
}

fn parse_use_hickory_dns_env(value: Option<&str>) -> bool {
    let Some(raw) = value.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    match raw.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => true,
        "0" | "false" | "no" | "off" => false,
        _ => {
            tracing::warn!(
                env = USE_HICKORY_DNS_ENV_VAR,
                value = raw,
                "unrecognized boolean value; defaulting to enabled"
            );
            true
        }
    }
}

/// Process-wide default for Hickory DNS caching, read once from
/// `BASETEN_PERFORMANCE_CLIENT_USE_HICKORY_DNS` (defaulting to `true` when the
/// `hickory-dns` Cargo feature is enabled).
pub fn default_use_hickory_dns() -> bool {
    if !cfg!(feature = "hickory-dns") {
        return false;
    }
    static USE_HICKORY_DNS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *USE_HICKORY_DNS.get_or_init(|| {
        let value = std::env::var(USE_HICKORY_DNS_ENV_VAR).ok();
        parse_use_hickory_dns_env(value.as_deref())
    })
}

impl HttpClientWrapper {
    /// Set use_hickory_dns to share a process-wide Hickory DNS cache across pools.
    pub fn new(
        http_version: u8,
        proxy: Option<String>,
        use_hickory_dns: bool,
    ) -> Result<Arc<Self>, ClientError> {
        let wrapper = if http_version == 2 {
            let mut pool = Vec::with_capacity(HTTP2_CLIENT_POOL_SIZE);
            for _ in 0..HTTP2_CLIENT_POOL_SIZE {
                let client =
                    PerformanceClientCore::build_http_client(2, proxy.clone(), use_hickory_dns)?;
                pool.push((Arc::new(AtomicUsize::new(0)), Arc::new(client)));
            }
            HttpClientWrapper::Http2(Arc::new(pool))
        } else {
            let client = PerformanceClientCore::build_http_client(1, proxy, use_hickory_dns)?;
            HttpClientWrapper::Http1(Arc::new(client))
        };
        Ok(Arc::new(wrapper))
    }

    /// Get an HTTP client with proper reference counting
    ///
    /// This returns a guard that automatically manages client lifetime and
    /// reference counting. The client is kept alive until the guard is dropped.
    ///
    /// This is an internal method used by the core request processing logic.
    /// External users typically don't need to call this directly.
    pub(crate) fn get_client(&self) -> ClientGuard {
        match self {
            HttpClientWrapper::Http1(client) => ClientGuard::new(client.clone(), None),
            HttpClientWrapper::Http2(pool) => {
                if let Some((count, client)) = pool
                    .iter()
                    .find(|(count, _)| count.load(Ordering::Relaxed) < HTTP2_CLIENT_OPTIMUM_QUEUED)
                {
                    // return the first client with available high-speed capacity
                    // assures that open connections are all on first n clients, and others are closed if low
                    // load. This helps with connection management in networking stack.
                    return ClientGuard::new(client.clone(), Some(count.clone()));
                }
                // If all clients are busy, pick the least loaded one

                let (count, client) = pool
                    .iter()
                    .min_by_key(|(count, _)| count.load(Ordering::Relaxed))
                    .unwrap();

                ClientGuard::new(client.clone(), Some(count.clone()))
            }
        }
    }
}

#[derive(Clone)]
/// High-performance client for making concurrent API requests with advanced features
///
/// This is the main entry point for using the performance client library. It provides:
/// - Automatic request batching and concurrency management
/// - Built-in retry logic with exponential backoff
/// - Request hedging for improved latency
/// - Support for multiple API endpoints (embeddings, rerank, classification)
/// - HTTP/1.1 and HTTP/2 support
/// - Comprehensive error handling and metrics
///
/// # Example
///
/// ```rust,no_run
/// use baseten_performance_client_core::{PerformanceClientCore, RequestProcessingPreference};
///
/// # #[tokio::main]
/// # async fn main() -> Result<(), Box<dyn std::error::Error>> {
/// // Create client with default settings
/// let client = PerformanceClientCore::new(
///     "https://api.example.com".to_string(),
///     Some("your-api-key".to_string()),
///     2, // HTTP/2
///     None,
///     None, // proxy
///     None, // endpoint pool
/// )?;
///
/// // Configure processing preferences
/// let preference = RequestProcessingPreference::new()
///     .with_max_concurrent_requests(10)
///     .with_batch_size(5);
///
/// // Make requests
/// let (response, durations, headers, total_time) = client
///     .process_embeddings_requests(
///         vec!["text1".to_string(), "text2".to_string()],
///         "text-embedding-ada-002".to_string(),
///         None, None, None,
///         &preference,
///     )
///     .await?;
/// # Ok(())
/// # }
/// ```
pub struct PerformanceClientCore {
    /// API key for authentication
    ///
    /// This can be set during client creation or read from the
    /// `PERFORMANCE_CLIENT_API_KEY` environment variable. Empty when the client
    /// was created with a token provider.
    pub api_key: String,

    /// Supplies the bearer token instead of `api_key` when set
    token_provider: Option<Arc<ProvidedToken>>,

    /// Base URL for the API endpoint
    ///
    /// Should include the protocol (https://) and domain, but not the
    /// specific endpoint path.
    pub base_url: Arc<str>,

    /// Internal HTTP client wrapper
    ///
    /// This manages the underlying HTTP client(s) and connection pooling.
    /// It's exposed as public for advanced use cases but typically shouldn't
    /// be modified directly.
    pub client_wrapper: Arc<HttpClientWrapper>,

    endpoint_router: Arc<EndpointRouter>,
}

impl PerformanceClientCore {
    pub fn new(
        base_url: String,
        api_key: Option<String>,
        http_version: u8,
        client_wrapper: Option<Arc<HttpClientWrapper>>,
        proxy: Option<String>,
        endpoint_pool: Option<Arc<EndpointPool>>,
    ) -> Result<Self, ClientError> {
        let api_key = Self::get_api_key(api_key)?;
        Self::build(
            base_url,
            api_key,
            None,
            http_version,
            client_wrapper,
            proxy,
            endpoint_pool,
        )
    }

    /// Create a client that authenticates every request with a token from `token_provider`,
    /// for short-lived credentials that must be refreshed while the client is in use.
    pub fn new_with_token_provider(
        base_url: String,
        token_provider: Arc<dyn TokenProvider>,
        http_version: u8,
        client_wrapper: Option<Arc<HttpClientWrapper>>,
        proxy: Option<String>,
        endpoint_pool: Option<Arc<EndpointPool>>,
    ) -> Result<Self, ClientError> {
        Self::build(
            base_url,
            String::new(),
            Some(token_provider),
            http_version,
            client_wrapper,
            proxy,
            endpoint_pool,
        )
    }

    fn build(
        base_url: String,
        api_key: String,
        token_provider: Option<Arc<dyn TokenProvider>>,
        http_version: u8,
        client_wrapper: Option<Arc<HttpClientWrapper>>,
        proxy: Option<String>,
        endpoint_pool: Option<Arc<EndpointPool>>,
    ) -> Result<Self, ClientError> {
        let client_wrapper = if let Some(wrapper) = client_wrapper {
            wrapper
        } else {
            HttpClientWrapper::new(http_version, proxy, default_use_hickory_dns())?
        };

        if WARNING_SLOW_PROVIDERS
            .iter()
            .any(|&provider| base_url.contains(provider))
        {
            eprintln!(
                "Warning: Using {} as the base URL might be slow. Consider using baseten.com instead.",
                base_url
            );
        }

        let endpoint_router = endpoint_pool
            .map(EndpointRouter::pooled)
            .unwrap_or_else(|| EndpointRouter::single(base_url.clone()));
        let base_url = endpoint_router.primary_url().to_string();

        let client = PerformanceClientCore {
            api_key,
            token_provider: token_provider.map(|provider| Arc::new(ProvidedToken::new(provider))),
            base_url: base_url.into(),
            client_wrapper,
            endpoint_router,
        };

        Ok(client)
    }

    /// The credential requests use unless a call overrides it.
    pub fn credential(&self) -> Credential {
        match &self.token_provider {
            Some(provider) => Credential::TokenProvider(Arc::clone(provider)),
            None => Credential::ApiKey(self.api_key.clone()),
        }
    }

    pub fn get_api_key(api_key: Option<String>) -> Result<String, ClientError> {
        if let Some(key) = api_key {
            return Ok(key);
        }
        if let Ok(key) = std::env::var("BASETEN_API_KEY") {
            return Ok(key);
        }
        if let Ok(key) = std::env::var("OPENAI_API_KEY") {
            return Ok(key);
        }
        Err(ClientError::InvalidParameter(
            "API key not provided and no environment variable `BASETEN_API_KEY` found".to_string(),
        ))
    }

    pub fn validate_and_get_timeout_duration(timeout_s: f64) -> Result<Duration, ClientError> {
        if !(MIN_REQUEST_TIMEOUT_S..=MAX_REQUEST_TIMEOUT_S).contains(&timeout_s) {
            return Err(ClientError::InvalidParameter(format!(
                "Timeout {:.3}s is outside the allowed range [{:.3}s, {:.3}s].",
                timeout_s, MIN_REQUEST_TIMEOUT_S, MAX_REQUEST_TIMEOUT_S
            )));
        }
        Ok(Duration::from_secs_f64(timeout_s))
    }

    pub fn validate_concurrency_parameters(
        max_concurrent_requests: usize,
        batch_size: usize,
    ) -> Result<usize, ClientError> {
        if max_concurrent_requests == 0 || max_concurrent_requests > MAX_CONCURRENCY_HIGH_BATCH {
            return Err(ClientError::InvalidParameter(format!(
                "max_concurrent_requests must be greater than 0 and less than or equal to {}",
                MAX_CONCURRENCY_HIGH_BATCH
            )));
        } else if batch_size == 0 || batch_size > MAX_BATCH_SIZE {
            return Err(ClientError::InvalidParameter(format!(
                "batch_size must be greater than 0 and less than or equal to {}",
                MAX_BATCH_SIZE
            )));
        } else if max_concurrent_requests > MAX_CONCURRENCY_LOW_BATCH
            && batch_size < CONCURRENCY_HIGH_BATCH_SWITCH
        {
            return Err(ClientError::InvalidParameter(format!(
                "max_concurrent_requests must be less than {} when batch_size is less than {}. Please be nice to the server side.",
                MAX_CONCURRENCY_LOW_BATCH, CONCURRENCY_HIGH_BATCH_SWITCH
            )));
        }
        Ok(max_concurrent_requests)
    }

    /// Validates common request parameters and returns validated values
    /// This consolidates validation logic used across all API methods
    pub fn validate_request_parameters(
        &self,
        max_concurrent_requests: usize,
        batch_size: usize,
        timeout_s: f64,
        total_timeout_s: Option<f64>,
    ) -> Result<(usize, Duration), ClientError> {
        let validated_concurrency =
            Self::validate_concurrency_parameters(max_concurrent_requests, batch_size)?;

        let validated_timeout = Self::validate_and_get_timeout_duration(timeout_s)?;

        if let Some(total_timeout) = total_timeout_s {
            let validated_total_timeout = Self::validate_and_get_timeout_duration(total_timeout)?;
            if validated_total_timeout < validated_timeout {
                return Err(ClientError::InvalidParameter(format!(
                    "total_timeout_s ({:.3}s) must be greater than or equal to timeout_s ({:.3}s).",
                    total_timeout, timeout_s
                )));
            }
        }

        Ok((validated_concurrency, validated_timeout))
    }

    pub fn get_client_wrapper(&self) -> Arc<HttpClientWrapper> {
        Arc::clone(&self.client_wrapper)
    }

    pub fn get_http_client(http_version: u8, proxy: Option<String>) -> Result<Client, ClientError> {
        Self::build_http_client(http_version, proxy, default_use_hickory_dns())
    }

    fn build_http_client(
        http_version: u8,
        proxy: Option<String>,
        use_hickory_dns: bool,
    ) -> Result<Client, ClientError> {
        #[cfg(not(feature = "hickory-dns"))]
        if use_hickory_dns {
            return Err(ClientError::InvalidParameter(
                "enable the hickory-dns Cargo feature".into(),
            ));
        }

        #[cfg(feature = "hickory-dns")]
        let resolver = if use_hickory_dns {
            Some(dns::shared()?)
        } else {
            None
        };

        Self::build_http_client_with_dns(
            http_version,
            proxy,
            #[cfg(feature = "hickory-dns")]
            resolver,
        )
    }

    fn build_http_client_with_dns(
        http_version: u8,
        proxy: Option<String>,
        #[cfg(feature = "hickory-dns")] resolver: Option<Arc<dns::Shared>>,
    ) -> Result<Client, ClientError> {
        let mut client_builder = with_client_tls!(Client::builder());
        #[cfg(feature = "hickory-dns")]
        if let Some(resolver) = resolver {
            client_builder = client_builder.dns_resolver(resolver);
        }

        if let Some(proxy_url) = proxy {
            client_builder = client_builder.proxy(
                reqwest::Proxy::all(&proxy_url)
                    .map_err(|e| ClientError::Network(format!("Invalid proxy URL: {}", e)))?,
            );
        }

        if http_version == 2 {
            client_builder = client_builder
                .http2_initial_connection_window_size(HTTP2_WINDOW_SIZE)
                .http2_initial_stream_window_size(HTTP2_WINDOW_SIZE)
                .http2_max_frame_size(65_536)
                .http2_prior_knowledge()
                .http2_keep_alive_interval(HTTP2_KEEP_ALIVE_INTERVAL)
                .http2_keep_alive_timeout(HTTP2_KEEP_ALIVE_TIMEOUT)
                .http2_keep_alive_while_idle(true)
                .pool_max_idle_per_host(16);
        } else {
            client_builder = client_builder.http1_only().pool_max_idle_per_host(512);
        }

        client_builder
            .connect_timeout(HTTP_CONNECT_TIMEOUT)
            .pool_idle_timeout(Duration::from_secs(30))
            .tcp_nodelay(true)
            .user_agent(concat!(
                "baseten-performance-client/",
                env!("CARGO_PKG_VERSION")
            ))
            .build()
            .map_err(|e| ClientError::Network(format!("Failed to create HTTP client: {}", e)))
    }
}

impl PerformanceClientCore {
    fn maybe_pin_initial_endpoint(
        &self,
        config: RequestProcessingConfig,
    ) -> RequestProcessingConfig {
        if !config.pin_initial_endpoint_once {
            return config;
        }

        let pinned_selection = config.endpoint_router.select_endpoint(&[]);
        config.with_pinned_initial_endpoint(Some(pinned_selection))
    }

    // Generic batch processing method - handles pre-batched requests for ALL API types
    // Uses JoinSetGuard for automatic cancellation on drop (RAII pattern)
    #[allow(clippy::too_many_arguments)]
    async fn process_batched_requests<I, T, R>(
        &self,
        batches: Vec<Vec<I>>,
        config: &RequestProcessingConfig,
        create_payload: impl Fn(Vec<I>) -> T + Send + Sync + 'static,
        endpoint_path: Arc<str>,
        adjust_indices: impl Fn(&mut R, usize) + Send + Sync + 'static,
        total_timeout: Option<Duration>,
    ) -> Result<(R, Vec<Duration>, Vec<HeaderMap>, Duration), ClientError>
    where
        T: serde::Serialize + Send + Sync + 'static,
        R: serde::de::DeserializeOwned + Combinable + Send + 'static,
    {
        let start_time = std::time::Instant::now();
        let request_timeout_duration = config.timeout_duration();

        let semaphore = Arc::new(Semaphore::new(config.max_concurrent_requests));
        let total_requests = batches.len();

        // Update budgets with actual total_requests count
        config.update_budgets(total_requests);

        if config.hedge_delay.is_some() {
            tracing::debug!("Hedging enabled with delay: {:?}", config.hedge_delay);
        }

        let expected_capacity: usize = batches.iter().map(|batch| batch.len()).sum();

        tracing::debug!(
            "initial budgets before requests: retry_budget={} hedge_budget={} customer_id={}",
            config
                .retry_budget
                .load(std::sync::atomic::Ordering::SeqCst),
            config
                .hedge_budget
                .load(std::sync::atomic::Ordering::SeqCst),
            config.customer_request_id.to_string()
        );

        #[allow(clippy::type_complexity)]
        let mut join_set: JoinSetGuard<
            Result<(R, Duration, usize, usize, HeaderMap), ClientError>,
        > = JoinSetGuard::with_cancel_token(config.cancel_token.clone());
        let mut indexed_results: Vec<(usize, R, Duration, usize, HeaderMap)> =
            Vec::with_capacity(total_requests);

        let mut current_absolute_index = 0;
        for (batch_index, batch) in batches.into_iter().enumerate() {
            // Clone config for this iteration
            let config_clone = config.clone();
            let current_batch_absolute_start_index = current_absolute_index;
            current_absolute_index += batch.len();

            // Only clone what's needed inside the async block
            let client_wrapper = self.client_wrapper.clone();
            let semaphore = Arc::clone(&semaphore);

            // Create payload and URL outside async block
            let payload = create_payload(batch);
            let request_suffix = normalize_request_suffix(endpoint_path.as_ref());

            // Generate individual request ID for this batch
            let request_customer_id = config_clone.create_request_customer_id(batch_index);

            join_set.spawn(async move {
                let _permit = semaphore
                    .acquire_owned()
                    .await
                    .map_err(|e| ClientError::Network(format!("Semaphore closed: {}", e)))?;
                let client = client_wrapper.get_client();

                let request_time_start = Instant::now();

                let (response, headers): (R, HeaderMap) = send_http_request_with_retry(
                    &client,
                    request_suffix,
                    payload,
                    request_timeout_duration,
                    &config_clone,
                    request_customer_id,
                )
                .await?;

                let request_time_elapsed = request_time_start.elapsed();
                Ok((
                    response,
                    request_time_elapsed,
                    current_batch_absolute_start_index,
                    batch_index,
                    headers,
                ))
            });
        }

        // Process results as they complete, racing against total timeout if specified
        loop {
            let task_result = if let Some(timeout_duration) = total_timeout {
                let remaining = timeout_duration.saturating_sub(start_time.elapsed());
                if remaining.is_zero() {
                    return Err(ClientError::LocalTimeout(
                        format!(
                            "Total operation timed out after {:.2}s",
                            timeout_duration.as_secs_f64()
                        ),
                        None,
                    ));
                }
                match tokio::time::timeout(remaining, join_set.join_next()).await {
                    Ok(Some(result)) => result,
                    Ok(None) => break, // All tasks completed
                    Err(_) => {
                        return Err(ClientError::LocalTimeout(
                            format!(
                                "Total operation timed out after {:.2}s",
                                timeout_duration.as_secs_f64()
                            ),
                            Some(config.customer_request_id.to_string()),
                        ));
                    }
                }
            } else {
                match join_set.join_next().await {
                    Some(result) => result,
                    None => break, // All tasks completed
                }
            };

            match process_joinset_outcome(task_result) {
                Ok((response, duration, start_index, batch_index, headers)) => {
                    indexed_results.push((batch_index, response, duration, start_index, headers));
                }
                Err(e) => {
                    // JoinSetGuard::drop will abort remaining tasks automatically
                    return Err(e);
                }
            }
        }

        tracing::debug!(
            "Remaining budgets after requests: retry_budget={} hedge_budget={} customer_id={}",
            config
                .retry_budget
                .load(std::sync::atomic::Ordering::SeqCst),
            config
                .hedge_budget
                .load(std::sync::atomic::Ordering::SeqCst),
            config.customer_request_id.to_string()
        );

        // Sort results by original batch order to preserve ordering
        indexed_results.sort_by_key(|&(batch_index, _, _, _, _)| batch_index);
        // Extract responses and durations in correct order
        let mut responses = Vec::with_capacity(total_requests);
        let mut individual_batch_durations = Vec::with_capacity(total_requests);
        let mut collected_headers = Vec::with_capacity(total_requests);

        for (_, mut response, duration, start_index, headers) in indexed_results {
            adjust_indices(&mut response, start_index);
            responses.push(response);
            individual_batch_durations.push(duration);
            collected_headers.push(headers);
        }

        let combined_response = R::combine(responses, expected_capacity);
        let total_time = start_time.elapsed();

        Ok((
            combined_response,
            individual_batch_durations,
            collected_headers,
            total_time,
        ))
    }

    // Core embeddings processing logic with unified interface
    // Cancellation: dropping this future will automatically abort all in-flight requests
    pub async fn process_embeddings_requests(
        &self,
        texts: Vec<String>,
        model: String,
        encoding_format: Option<String>,
        dimensions: Option<u32>,
        user: Option<String>,
        preference: &RequestProcessingPreference,
    ) -> Result<
        (
            CoreOpenAIEmbeddingsResponse,
            Vec<Duration>,
            Vec<HeaderMap>,
            Duration,
        ),
        ClientError,
    > {
        self.process_embeddings_with_text(
            texts,
            model,
            encoding_format,
            dimensions,
            user,
            preference,
        )
        .await
    }

    /// Process embedding requests with text that may retain external storage.
    #[doc(hidden)]
    pub async fn process_embeddings_with_text(
        &self,
        texts: Vec<impl AsRef<str> + serde::Serialize + Send + Sync + 'static>,
        model: String,
        encoding_format: Option<String>,
        dimensions: Option<u32>,
        user: Option<String>,
        preference: &RequestProcessingPreference,
    ) -> Result<
        (
            CoreOpenAIEmbeddingsResponse,
            Vec<Duration>,
            Vec<HeaderMap>,
            Duration,
        ),
        ClientError,
    > {
        // Create and validate config from preference
        let config = preference
            .pair_with_credential_validate_and_convert(
                self.base_url.to_string(),
                texts.len(),
                self.credential(),
            )?
            .with_endpoint_router(Arc::clone(&self.endpoint_router));
        let mut config = self.maybe_pin_initial_endpoint(config);
        let mut span = start_call_span(&mut config, "perfclient.embed")?;
        // Create batches
        let batches = split_texts(
            texts.into_iter(),
            config.batch_size,
            config.max_chars_per_request,
        );

        let endpoint_path: Arc<str> = "/v1/embeddings".into();

        let total_timeout = config.total_timeout_duration();

        let (mut response, durations, headers, total_time) = self
            .process_batched_requests(
                batches,
                &config,
                move |batch| EmbeddingsPayload {
                    input: batch,
                    model: model.clone(),
                    encoding_format: encoding_format.clone(),
                    dimensions,
                    user: user.clone(),
                },
                endpoint_path,
                |response: &mut CoreOpenAIEmbeddingsResponse, start_index| {
                    for item in &mut response.data {
                        item.index += start_index;
                    }
                },
                total_timeout,
            )
            .await?;

        // Set timing information
        response.total_time = total_time.as_secs_f64();
        response.individual_request_times = durations.iter().map(|d| d.as_secs_f64()).collect();
        response.response_headers = headers.clone();

        if let Some(span) = &mut span {
            span.set_status(Status::Ok);
        }
        Ok((response, durations, headers, total_time))
    }

    // Core rerank processing logic with unified interface
    // Cancellation: dropping this future will automatically abort all in-flight requests
    #[allow(clippy::too_many_arguments)]
    pub async fn process_rerank_requests(
        &self,
        query: String,
        texts: Vec<String>,
        raw_scores: bool,
        model: Option<String>,
        return_text: bool,
        truncate: bool,
        truncation_direction: String,
        preference: &RequestProcessingPreference,
    ) -> Result<(CoreRerankResponse, Vec<Duration>, Vec<HeaderMap>, Duration), ClientError> {
        self.process_rerank_with_text(
            query,
            texts,
            raw_scores,
            model,
            return_text,
            truncate,
            truncation_direction,
            preference,
        )
        .await
    }

    /// Process rerank requests with a query and texts that may retain external storage.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub async fn process_rerank_with_text(
        &self,
        query: impl serde::Serialize + Send + Sync + 'static,
        texts: Vec<impl AsRef<str> + serde::Serialize + Send + Sync + 'static>,
        raw_scores: bool,
        model: Option<String>,
        return_text: bool,
        truncate: bool,
        truncation_direction: String,
        preference: &RequestProcessingPreference,
    ) -> Result<(CoreRerankResponse, Vec<Duration>, Vec<HeaderMap>, Duration), ClientError> {
        // Create and validate config from preference
        let config = preference
            .pair_with_credential_validate_and_convert(
                self.base_url.to_string(),
                texts.len(),
                self.credential(),
            )?
            .with_endpoint_router(Arc::clone(&self.endpoint_router));
        let mut config = self.maybe_pin_initial_endpoint(config);
        let mut span = start_call_span(&mut config, "perfclient.rerank")?;

        // Create batches
        let batches = split_texts(
            texts.into_iter(),
            config.batch_size,
            config.max_chars_per_request,
        );
        let query = Arc::new(query);

        let endpoint_path: Arc<str> = "/rerank".into();

        let total_timeout = config.total_timeout_duration();

        let (results, durations, headers, total_time) = self
            .process_batched_requests(
                batches,
                &config,
                move |batch| RerankPayload {
                    query: SharedQuery(Arc::clone(&query)),
                    texts: batch,
                    model: model.clone(),
                    raw_scores,
                    return_text,
                    truncate,
                    truncation_direction: truncation_direction.clone(),
                },
                endpoint_path,
                |results: &mut Vec<CoreRerankResult>, start_index| {
                    for item in results {
                        item.index += start_index;
                    }
                },
                total_timeout,
            )
            .await?;

        // Convert Vec<CoreRerankResult> to CoreRerankResponse
        let mut response = CoreRerankResponse::new(results, None, None);

        // Set timing information
        response.total_time = total_time.as_secs_f64();
        response.individual_request_times = durations.iter().map(|d| d.as_secs_f64()).collect();
        response.response_headers = headers.clone();

        if let Some(span) = &mut span {
            span.set_status(Status::Ok);
        }
        Ok((response, durations, headers, total_time))
    }

    // Core classify processing logic with unified interface
    // Cancellation: dropping this future will automatically abort all in-flight requests
    pub async fn process_classify_requests(
        &self,
        inputs: Vec<String>,
        model: Option<String>,
        raw_scores: bool,
        truncate: bool,
        truncation_direction: String,
        preference: &RequestProcessingPreference,
    ) -> Result<
        (
            CoreClassificationResponse,
            Vec<Duration>,
            Vec<HeaderMap>,
            Duration,
        ),
        ClientError,
    > {
        self.process_classify_with_text(
            inputs,
            model,
            raw_scores,
            truncate,
            truncation_direction,
            preference,
        )
        .await
    }

    /// Process classification requests with text that may retain external storage.
    #[doc(hidden)]
    pub async fn process_classify_with_text(
        &self,
        inputs: Vec<impl AsRef<str> + serde::Serialize + Send + Sync + 'static>,
        model: Option<String>,
        raw_scores: bool,
        truncate: bool,
        truncation_direction: String,
        preference: &RequestProcessingPreference,
    ) -> Result<
        (
            CoreClassificationResponse,
            Vec<Duration>,
            Vec<HeaderMap>,
            Duration,
        ),
        ClientError,
    > {
        // Create and validate config from preference
        let config = preference
            .pair_with_credential_validate_and_convert(
                self.base_url.to_string(),
                inputs.len(),
                self.credential(),
            )?
            .with_endpoint_router(Arc::clone(&self.endpoint_router));
        let mut config = self.maybe_pin_initial_endpoint(config);
        let mut span = start_call_span(&mut config, "perfclient.classify")?;

        // Create batches
        let batches = split_texts(
            inputs.into_iter(),
            config.batch_size,
            config.max_chars_per_request,
        );

        let endpoint_path: Arc<str> = "/predict".into();

        let total_timeout = config.total_timeout_duration();

        let (results, durations, headers, total_time) = self
            .process_batched_requests(
                batches,
                &config,
                move |batch| ClassifyPayload {
                    inputs: batch.into_iter().map(|text| [text]).collect(),
                    model: model.clone(),
                    raw_scores,
                    truncate,
                    truncation_direction: truncation_direction.clone(),
                },
                endpoint_path,
                |_results: &mut Vec<Vec<CoreClassificationResult>>, _start_index| {
                    // Classification responses don't have index fields to adjust
                },
                total_timeout,
            )
            .await?;

        // Convert Vec<Vec<CoreClassificationResult>> to CoreClassificationResponse
        let mut response = CoreClassificationResponse::new(results, None, None);

        // Set timing information
        response.total_time = total_time.as_secs_f64();
        response.individual_request_times = durations.iter().map(|d| d.as_secs_f64()).collect();
        response.response_headers = headers.clone();

        if let Some(span) = &mut span {
            span.set_status(Status::Ok);
        }
        Ok((response, durations, headers, total_time))
    }

    /// Submit independent System One requests, retaining backend fields and input order.
    /// Each payload contains a state and a question map; questions are not split.
    pub async fn process_batch_system_one_requests(
        &self,
        requests: Vec<serde_json::Value>,
        preference: &RequestProcessingPreference,
    ) -> Result<(Vec<(rmpv::Value, HeaderMap, Duration)>, Duration), ClientError> {
        if requests.is_empty() {
            return Err(ClientError::InvalidParameter(
                "Requests list cannot be empty".into(),
            ));
        }
        self.process_batch_post_requests(
            crate::constants::SYSTEM_ONE_PATH.into(),
            requests,
            preference,
            crate::http::HttpMethod::POST,
        )
        .await
    }

    // Core batch post processing - optimized with JoinSetGuard
    // Cancellation: dropping this future will automatically abort all in-flight requests
    pub async fn process_batch_post_requests<T>(
        &self,
        url_path: String,
        payloads_json: Vec<T>,
        preference: &RequestProcessingPreference,
        method: crate::http::HttpMethod,
    ) -> Result<(Vec<(rmpv::Value, HeaderMap, Duration)>, Duration), ClientError>
    where
        T: Into<crate::http_client::BatchPayload> + Send + 'static,
    {
        self.process_batch_post_requests_with(url_path, payloads_json, preference, method, false)
            .await
    }

    /// Like `process_batch_post_requests`. With `raw_response`, each response body is
    /// returned undecoded as `rmpv::Value::Binary` and the server is asked for JSON only.
    pub async fn process_batch_post_requests_with<T>(
        &self,
        url_path: String,
        payloads_json: Vec<T>,
        preference: &RequestProcessingPreference,
        method: crate::http::HttpMethod,
        raw_response: bool,
    ) -> Result<(Vec<(rmpv::Value, HeaderMap, Duration)>, Duration), ClientError>
    where
        T: Into<crate::http_client::BatchPayload> + Send + 'static,
    {
        let start_time = Instant::now();
        let mut results = Vec::with_capacity(payloads_json.len());
        let mut completed = self.start_batch_post(
            url_path,
            payloads_json,
            preference,
            method,
            raw_response,
            start_time,
        )?;
        while let Some(item) = completed.next().await {
            results.push(item?);
        }
        results.sort_by_key(|item| item.index);
        let results = results
            .into_iter()
            .map(|item| (item.data, item.response_headers, item.duration))
            .collect();
        Ok((results, start_time.elapsed()))
    }

    /// Start a batch POST on the current Tokio runtime and yield each response as it completes.
    /// The first error ends the stream and aborts pending requests. Dropping the stream
    /// aborts this batch without cancelling a token shared with other batches.
    pub fn process_batch_post_as_completed<T>(
        &self,
        url_path: String,
        payloads_json: Vec<T>,
        preference: &RequestProcessingPreference,
        method: HttpMethod,
        raw_response: bool,
    ) -> Result<BatchPostStream, ClientError>
    where
        T: Into<BatchPayload> + Send + 'static,
    {
        self.start_batch_post(
            url_path,
            payloads_json,
            preference,
            method,
            raw_response,
            Instant::now(),
        )
    }

    fn start_batch_post<T>(
        &self,
        url_path: String,
        payloads_json: Vec<T>,
        preference: &RequestProcessingPreference,
        method: HttpMethod,
        raw_response: bool,
        start_time: Instant,
    ) -> Result<BatchPostStream, ClientError>
    where
        T: Into<BatchPayload> + Send + 'static,
    {
        let total_payloads = payloads_json.len();

        // Create and validate config from preference
        let config = preference
            .pair_with_credential_validate_and_convert(
                self.base_url.to_string(),
                total_payloads,
                self.credential(),
            )?
            .with_endpoint_router(Arc::clone(&self.endpoint_router));
        let mut config = self.maybe_pin_initial_endpoint(config);
        let span = start_call_span(&mut config, "perfclient.batch_post")?;

        let total_timeout = config.total_timeout_duration();
        let request_timeout_duration = config.timeout_duration();
        let request_suffix = normalize_request_suffix(&url_path);
        let semaphore = Arc::new(Semaphore::new(config.max_concurrent_requests));

        // Dropping the guard aborts this batch's remaining tasks.
        let mut join_set = JoinSetGuard::with_cancel_token(config.cancel_token.clone());

        for (index, payload_item_json) in payloads_json.into_iter().enumerate() {
            // Clone config for this iteration
            let config_clone = config.clone();
            let client_wrapper = self.client_wrapper.clone();
            let request_suffix = request_suffix.clone();
            let semaphore: Arc<Semaphore> = Arc::clone(&semaphore);

            // Generate individual request ID for this batch
            let request_customer_id = config.create_request_customer_id(index);

            join_set.spawn(async move {
                let request = async {
                    let _permit = semaphore
                        .acquire_owned()
                        .await
                        .map_err(|e| ClientError::Network(format!("Semaphore closed: {}", e)))?;
                    let client = client_wrapper.get_client();
                    let request_time_start = std::time::Instant::now();

                    let result_tuple = send_http_request_with_headers(
                        &client,
                        request_suffix,
                        payload_item_json.into(),
                        request_timeout_duration,
                        &config_clone,
                        request_customer_id,
                        method,
                        raw_response,
                    )
                    .await;

                    let request_time_elapsed = request_time_start.elapsed();

                    result_tuple.map(|(data, response_headers)| BatchPostItem {
                        index,
                        data,
                        response_headers,
                        duration: request_time_elapsed,
                    })
                };
                let Some(duration) = total_timeout else {
                    return request.await;
                };
                let timeout_error = || {
                    ClientError::LocalTimeout(
                        format!(
                            "Total operation timed out after {:.2}s",
                            duration.as_secs_f64()
                        ),
                        Some(config_clone.customer_request_id.to_string()),
                    )
                };
                // Enforce the batch deadline even while the stream is between polls.
                let remaining = duration.saturating_sub(start_time.elapsed());
                if remaining.is_zero() {
                    return Err(timeout_error());
                }
                tokio::time::timeout(remaining, request)
                    .await
                    .map_err(|_| timeout_error())?
            });
        }

        Ok(
            stream::unfold(Some((join_set, span, total_payloads)), |state| async move {
                let (mut requests, mut span, remaining) = state?;
                match process_joinset_outcome(requests.join_next().await?) {
                    Err(error) => Some((Err(error), None)),
                    Ok(item) if remaining == 1 => {
                        if let Some(span) = &mut span {
                            span.set_status(Status::Ok);
                        }
                        Some((Ok(item), None))
                    }
                    Ok(item) => Some((Ok(item), Some((requests, span, remaining - 1)))),
                }
            })
            .boxed(),
        )
    }
}

#[cfg(feature = "hickory-dns")]
mod dns {
    use super::ClientError;
    use hickory_resolver::{config::LookupIpStrategy, TokioResolver};
    use once_cell::sync::OnceCell;
    use reqwest::dns::{Addrs, Name, Resolve, Resolving};
    use std::sync::Arc;

    pub(super) struct Shared(TokioResolver);

    fn new_shared() -> Result<Arc<Shared>, ClientError> {
        let mut builder = TokioResolver::builder_tokio()
            .map_err(|e| ClientError::Network(format!("DNS configuration: {e}")))?;
        let options = builder.options_mut();
        options.ip_strategy = LookupIpStrategy::Ipv4AndIpv6;
        // Bound the process-wide cache to the capacity tested under fanout.
        options.cache_size = 1024;
        let resolver = builder
            .build()
            .map_err(|e| ClientError::Network(format!("DNS initialization: {e}")))?;
        Ok(Arc::new(Shared(resolver)))
    }

    pub(super) fn shared() -> Result<Arc<Shared>, ClientError> {
        static DNS: OnceCell<Arc<Shared>> = OnceCell::new();
        DNS.get_or_try_init(new_shared).cloned()
    }

    // Lowercase domains without a trailing dot. Each includes all subdomains.
    const ABSOLUTE_DOMAINS: &[&str] = &["baseten.co"];

    fn lookup_name(host: &str) -> std::borrow::Cow<'_, str> {
        // Skip search domains even when Kubernetes sets ndots:5.
        let lower = host.to_ascii_lowercase();
        if ABSOLUTE_DOMAINS.iter().any(|domain| {
            lower
                .strip_suffix(*domain)
                .is_some_and(|prefix| prefix.is_empty() || prefix.ends_with('.'))
        }) {
            format!("{host}.").into()
        } else {
            host.into()
        }
    }

    #[test]
    fn only_baseten_names_skip_search_domains() {
        assert_eq!(lookup_name("baseten.co"), "baseten.co.");
        assert_eq!(lookup_name("inference.baseten.co"), "inference.baseten.co.");
        assert_eq!(lookup_name("model.api.BASETEN.co"), "model.api.BASETEN.co.");
        for host in [
            "baseten.co.",
            "api.baseten.co.",
            "notbaseten.co",
            "baseten.co.test",
            "service",
        ] {
            assert_eq!(lookup_name(host), host);
        }
    }

    impl Resolve for Shared {
        fn resolve(&self, name: Name) -> Resolving {
            let resolver = self.0.clone();
            Box::pin(async move {
                let ips = resolver
                    .lookup_ip(lookup_name(name.as_str()).as_ref())
                    .await?;
                Ok(Box::new(ips.into_iter().map(|ip| (ip, 0u16).into())) as Addrs)
            })
        }
    }

    #[test]
    fn parses_hickory_dns_env_override() {
        for v in [
            None,
            Some(""),
            Some(" "),
            Some("1"),
            Some("true"),
            Some("TRUE"),
            Some("yes"),
            Some("on"),
            Some("invalid"),
        ] {
            assert!(super::parse_use_hickory_dns_env(v), "{v:?}");
        }
        for v in [
            Some("0"),
            Some("false"),
            Some("FALSE"),
            Some("no"),
            Some("off"),
            Some(" 0 "),
        ] {
            assert!(!super::parse_use_hickory_dns_env(v), "{v:?}");
        }
    }

    #[test]
    fn clients_share_resolver() {
        assert!(super::default_use_hickory_dns());
        assert!(Arc::ptr_eq(&shared().unwrap(), &shared().unwrap()));

        let isolated = new_shared().unwrap();
        for version in [1, 2] {
            let before = Arc::strong_count(&isolated);
            let system =
                super::PerformanceClientCore::build_http_client_with_dns(version, None, None)
                    .unwrap();
            assert_eq!(Arc::strong_count(&isolated), before);

            let cached = super::PerformanceClientCore::build_http_client_with_dns(
                version,
                None,
                Some(Arc::clone(&isolated)),
            )
            .unwrap();
            assert!(Arc::strong_count(&isolated) > before);
            drop(cached);
            assert_eq!(Arc::strong_count(&isolated), before);
            drop(system);
        }
    }
}
