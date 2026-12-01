#![allow(clippy::too_many_arguments)]

use baseten_performance_client_core::{
    BatchPostStream, CancellationToken as CoreCancellationToken, ClientError,
    CoreClassificationResponse, CoreClassificationResult, CoreEmbeddingVariant,
    CoreOpenAIEmbeddingData, CoreOpenAIEmbeddingsResponse, CoreOpenAIUsage, CoreRerankResponse,
    CoreRerankResult, Credential, Endpoint as CoreEndpoint, EndpointConfig as CoreEndpointConfig,
    EndpointPool as CoreEndpointPool, EndpointPoolConfig, HttpClientWrapper as HttpClientWrapperRs,
    PerformanceClientCore, RequestBodyFormat, RequestCompression,
    RequestProcessingPreference as RustRequestProcessingPreference, TokenProvider,
    DEFAULT_BATCH_SIZE, DEFAULT_CONCURRENCY, DEFAULT_MAX_RETRIES, DEFAULT_REQUEST_TIMEOUT_S,
    DEFAULT_TIMEOUT_IS_NO_VOTE, HEDGE_BUDGET_PERCENTAGE, INITIAL_BACKOFF_MS,
    RETRY_BUDGET_PERCENTAGE,
};

use async_trait::async_trait;
use baseten_performance_client_core::http_client::BatchPayload;
use futures::stream::{self, AbortHandle, Abortable, StreamExt, TryStreamExt};
use ndarray::Array2;
use numpy::{IntoPyArray, PyArray2};
use once_cell::sync::Lazy;
use pyo3::exceptions::{PyStopAsyncIteration, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::{PyBytes, PyDict, PyType};
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::runtime::Runtime;
use tokio::sync::Mutex;

impl Default for CancellationToken {
    fn default() -> Self {
        Self::new()
    }
}

// --- Global Tokio Runtime (Python-specific) ---
static CTRL_C_RECEIVED: AtomicBool = AtomicBool::new(false);

static GLOBAL_RUNTIME: Lazy<Arc<Runtime>> = Lazy::new(|| {
    let runtime = Arc::new(
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("Failed to create global multi-threaded Tokio runtime"),
    );
    let runtime_clone_for_signal: Arc<Runtime> = Arc::clone(&runtime);
    // Spawn a task to listen for Ctrl+C
    runtime_clone_for_signal.spawn(async {
        if tokio::signal::ctrl_c().await.is_ok() {
            CTRL_C_RECEIVED.store(true, Ordering::SeqCst);
        }
    });
    runtime
});

/// Run a future with Ctrl+C cancellation support.
/// When Ctrl+C is received, the future is dropped, triggering JoinSetGuard cleanup.
async fn run_with_ctrl_c<F, T>(future: F) -> Result<T, ClientError>
where
    F: std::future::Future<Output = Result<T, ClientError>>,
{
    tokio::select! {
        biased;

        // Poll for Ctrl+C signal periodically
        _ = async {
            loop {
                if CTRL_C_RECEIVED.load(Ordering::SeqCst) {
                    return;
                }
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            }
        } => {
            Err(ClientError::Cancellation("Interrupted by Ctrl+C".to_string()))
        }

        // Run the actual future
        result = future => result,
    }
}

/// Gets the bearer token of each request from Python `credentials`, any object shaped like
/// `baseten.client.Credentials`: `access_token(options)` returning an object with a `token` str.
/// Duck-typed so this package does not depend on the baseten SDK.
const ASYNC_CREDENTIALS_MESSAGE: &str = "credentials.access_token must be synchronous; pass sync \
     credentials, such as WorkloadIdentityCredentials rather than AsyncWorkloadIdentityCredentials";

struct PyCredentials {
    credentials: Arc<Py<PyAny>>,
}

impl PyCredentials {
    fn access_token(
        py: Python<'_>,
        credentials: &Py<PyAny>,
        refused_token: Option<String>,
    ) -> PyResult<String> {
        // Mirrors baseten.client.AccessTokenOptions.
        let fields = PyDict::new(py);
        fields.set_item("refused_token", refused_token)?;
        let options = py
            .import("types")?
            .getattr("SimpleNamespace")?
            .call((), Some(&fields))?;
        let access_token = credentials.call_method1(py, "access_token", (options,))?;
        let access_token = access_token.bind(py);
        if access_token.hasattr("__await__")? {
            if access_token.hasattr("close")? {
                access_token.call_method0("close")?;
            }
            return Err(PyTypeError::new_err(ASYNC_CREDENTIALS_MESSAGE));
        }
        access_token.getattr("token")?.extract::<String>()
    }
}

#[async_trait]
impl TokenProvider for PyCredentials {
    async fn token(&self, refused_token: Option<String>) -> Result<String, ClientError> {
        let credentials = Arc::clone(&self.credentials);
        // A blocking thread waits for the GIL, so a busy interpreter cannot stall a runtime worker.
        tokio::task::spawn_blocking(move || {
            Python::with_gil(|py| Self::access_token(py, &credentials, refused_token)).map_err(
                |err| ClientError::Network(format!("credentials.access_token failed: {err}")),
            )
        })
        .await
        .map_err(|err| {
            ClientError::Network(format!("credentials.access_token task failed: {err}"))
        })?
    }
}

// Import Python exceptions
pyo3::import_exception!(requests, HTTPError);
pyo3::import_exception!(requests, Timeout);

// --- Python API Types (keeping original names) ---
#[derive(Debug, Clone)]
#[pyclass]
struct OpenAIEmbeddingData {
    #[pyo3(get)]
    object: String,
    embedding_internal: CoreEmbeddingVariant,
    #[pyo3(get)]
    index: usize,
}

#[pymethods]
impl OpenAIEmbeddingData {
    #[getter]
    #[allow(deprecated)]
    fn embedding(&self, py: Python) -> PyObject {
        match &self.embedding_internal {
            CoreEmbeddingVariant::Base64(s) => s.to_object(py),
            CoreEmbeddingVariant::FloatVector(v) => v.to_object(py),
        }
    }
}

impl From<CoreOpenAIEmbeddingData> for OpenAIEmbeddingData {
    fn from(core: CoreOpenAIEmbeddingData) -> Self {
        OpenAIEmbeddingData {
            object: core.object,
            embedding_internal: core.embedding_internal,
            index: core.index,
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass]
struct OpenAIUsage {
    #[pyo3(get)]
    prompt_tokens: u32,
    #[pyo3(get)]
    total_tokens: u32,
}

impl From<CoreOpenAIUsage> for OpenAIUsage {
    fn from(core: CoreOpenAIUsage) -> Self {
        OpenAIUsage {
            prompt_tokens: core.prompt_tokens,
            total_tokens: core.total_tokens,
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(get_all)]
struct OpenAIEmbeddingsResponse {
    object: String,
    data: Vec<OpenAIEmbeddingData>,
    model: String,
    usage: OpenAIUsage,
    total_time: f64,
    individual_request_times: Vec<f64>,
    response_headers: Vec<std::collections::HashMap<String, String>>,
}

impl From<CoreOpenAIEmbeddingsResponse> for OpenAIEmbeddingsResponse {
    fn from(core: CoreOpenAIEmbeddingsResponse) -> Self {
        OpenAIEmbeddingsResponse {
            object: core.object,
            data: core
                .data
                .into_iter()
                .map(OpenAIEmbeddingData::from)
                .collect(),
            model: core.model,
            usage: OpenAIUsage::from(core.usage),
            total_time: core.total_time,
            individual_request_times: core.individual_request_times,
            response_headers: core.response_headers,
        }
    }
}

#[pymethods]
impl OpenAIEmbeddingsResponse {
    /// Converts the embeddings data into a 2D NumPy array.
    fn numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        if self.data.is_empty() {
            return Err(PyValueError::new_err(
                "Cannot convert to array: contains no embedding responses",
            ));
        }

        let num_embeddings = self.data.len();
        let mut embedding_dim_opt: Option<usize> = None;
        let mut flat_data: Vec<f32> = Vec::new();

        for (idx, item_data) in self.data.iter().enumerate() {
            match &item_data.embedding_internal {
                CoreEmbeddingVariant::FloatVector(v) => {
                    if idx == 0 {
                        let dim = v.len();
                        embedding_dim_opt = Some(dim);
                        if dim > 0 {
                            flat_data.reserve_exact(num_embeddings * dim);
                        }
                    }

                    let expected_dim = embedding_dim_opt.unwrap();
                    if v.len() != expected_dim {
                        return Err(PyValueError::new_err(format!(
                            "All embeddings must have the same dimension. Expected {} but got {} at index {}.",
                            expected_dim, v.len(), item_data.index
                        )));
                    }
                    flat_data.extend_from_slice(v);
                }
                CoreEmbeddingVariant::Base64(_) => {
                    return Err(PyValueError::new_err(format!(
                        "Cannot convert to array: found Base64 encoded embedding at index {}. Only float vectors are supported.",
                        item_data.index
                    )));
                }
            }
        }

        let final_embedding_dim = embedding_dim_opt.unwrap_or(0);
        let array = Array2::from_shape_vec((num_embeddings, final_embedding_dim), flat_data)
            .map_err(|e| {
                PyValueError::new_err(format!("Failed to create ndarray from embeddings: {}", e))
            })?;
        #[allow(deprecated)]
        Ok(array.into_pyarray(py))
    }
}

// --- Rerank Response Types ---
#[derive(Debug, Clone)]
#[pyclass]
struct RerankResult {
    #[pyo3(get)]
    index: usize,
    #[pyo3(get)]
    score: f64,
    #[pyo3(get)]
    text: Option<String>,
}

impl From<CoreRerankResult> for RerankResult {
    fn from(core: CoreRerankResult) -> Self {
        RerankResult {
            index: core.index,
            score: core.score,
            text: core.text,
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(get_all, frozen)]
struct RerankResponse {
    object: String,
    data: Vec<RerankResult>,
    total_time: f64,
    individual_request_times: Vec<f64>,
    response_headers: Vec<std::collections::HashMap<String, String>>,
}

impl From<CoreRerankResponse> for RerankResponse {
    fn from(core: CoreRerankResponse) -> Self {
        RerankResponse {
            object: core.object,
            data: core.data.into_iter().map(RerankResult::from).collect(),
            total_time: core.total_time,
            individual_request_times: core.individual_request_times,
            response_headers: core.response_headers,
        }
    }
}

#[pymethods]
impl RerankResponse {
    #[new]
    #[pyo3(signature = (data, total_time, individual_request_times, response_headers = None))]
    fn new(
        data: Vec<RerankResult>,
        total_time: f64,
        individual_request_times: Vec<f64>,
        response_headers: Option<Vec<std::collections::HashMap<String, String>>>,
    ) -> Self {
        RerankResponse {
            object: "list".to_string(),
            data,
            total_time,
            individual_request_times,
            response_headers: response_headers.unwrap_or_default(),
        }
    }
}

// --- Classification Response Types ---
#[derive(Debug, Clone)]
#[pyclass]
struct ClassificationResult {
    #[pyo3(get)]
    label: String,
    #[pyo3(get)]
    score: f64,
}

impl From<CoreClassificationResult> for ClassificationResult {
    fn from(core: CoreClassificationResult) -> Self {
        ClassificationResult {
            label: core.label,
            score: core.score,
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(get_all, frozen)]
struct ClassificationResponse {
    object: String,
    data: Vec<Vec<ClassificationResult>>,
    total_time: f64,
    individual_request_times: Vec<f64>,
    response_headers: Vec<std::collections::HashMap<String, String>>,
}

impl From<CoreClassificationResponse> for ClassificationResponse {
    fn from(core: CoreClassificationResponse) -> Self {
        ClassificationResponse {
            object: core.object,
            data: core
                .data
                .into_iter()
                .map(|batch| batch.into_iter().map(ClassificationResult::from).collect())
                .collect(),
            total_time: core.total_time,
            individual_request_times: core.individual_request_times,
            response_headers: core.response_headers,
        }
    }
}

#[pymethods]
impl ClassificationResponse {
    #[new]
    #[pyo3(signature = (data, total_time, individual_request_times, response_headers = None))]
    fn new(
        data: Vec<Vec<ClassificationResult>>,
        total_time: f64,
        individual_request_times: Vec<f64>,
        response_headers: Option<Vec<std::collections::HashMap<String, String>>>,
    ) -> Self {
        ClassificationResponse {
            object: "list".to_string(),
            data,
            total_time,
            individual_request_times,
            response_headers: response_headers.unwrap_or_default(),
        }
    }
}

// --- Batch Post Response Types ---
#[pyclass(get_all)]
struct BatchPostResponse {
    data: Vec<PyObject>,
    total_time: f64,
    individual_request_times: Vec<f64>,
    response_headers: Vec<PyObject>,
}

/// One completed request from an asynchronous batch POST.
#[pyclass(get_all)]
struct BatchPostItem {
    index: usize,
    data: PyObject,
    response_headers: std::collections::HashMap<String, String>,
    duration: f64,
}

#[pyclass]
struct AsyncBatchPostIterator {
    stream: Arc<Mutex<Option<BatchPostStream>>>,
    abort: AbortHandle,
}

impl Drop for AsyncBatchPostIterator {
    fn drop(&mut self) {
        self.abort.abort();
    }
}

#[pymethods]
impl AsyncBatchPostIterator {
    fn __aiter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __anext__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let stream = Arc::clone(&self.stream);
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let mut slot = stream.lock().await;
            let Some(mut batch) = slot.take() else {
                return Err(PyStopAsyncIteration::new_err(()));
            };
            let item = batch
                .next()
                .await
                .ok_or_else(|| PyStopAsyncIteration::new_err(()))?
                .map_err(PerformanceClient::convert_core_error_to_py_err)?;
            let response = Python::with_gil(|py| -> PyResult<_> {
                let data = pythonize::pythonize(py, &item.data)
                    .map_err(|error| {
                        PyValueError::new_err(format!(
                            "Failed to pythonize response data at index {}: {error}",
                            item.index,
                        ))
                    })?
                    .unbind();
                Py::new(
                    py,
                    BatchPostItem {
                        index: item.index,
                        data,
                        response_headers: item.response_headers,
                        duration: item.duration.as_secs_f64(),
                    },
                )
            })?;
            *slot = Some(batch);
            Ok(response)
        })
    }

    /// Abort pending requests for this iterator and release its batch.
    fn aclose<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.abort.abort();
        let stream = Arc::clone(&self.stream);
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            stream.lock().await.take();
            Ok(())
        })
    }
}

#[pyclass(name = "HttpClientWrapper")]
#[derive(Clone)]
struct HttpClientWrapper {
    inner: Arc<HttpClientWrapperRs>,
}

#[pymethods]
impl HttpClientWrapper {
    #[new]
    #[pyo3(signature = (http_version = 1, proxy = None))]
    fn new(http_version: u8, proxy: Option<String>) -> PyResult<Self> {
        let inner = HttpClientWrapperRs::new(http_version, proxy)
            .map_err(PerformanceClient::convert_core_error_to_py_err)?;
        Ok(HttpClientWrapper { inner })
    }

    fn __repr__(&self) -> String {
        "HttpClientWrapper(...)".to_string()
    }
}

#[pyclass(name = "Endpoint")]
#[derive(Clone)]
struct PyEndpoint {
    inner: CoreEndpoint,
}

#[pymethods]
impl PyEndpoint {
    #[new]
    #[pyo3(signature = (
        base_url,
        api_key,
        client_wrapper,
        deep_health_url = None,
        deployment_health_path = None,
        health_check_interval_s = None,
        health_check_timeout_s = None,
        health_check_retries = None,
        health_fail_on_first = false,
        deployment_timeout_is_no_vote = None,
        deep_timeout_is_no_vote = None
    ))]
    fn new(
        base_url: String,
        api_key: String,
        client_wrapper: HttpClientWrapper,
        deep_health_url: Option<String>,
        deployment_health_path: Option<String>,
        health_check_interval_s: Option<f64>,
        health_check_timeout_s: Option<f64>,
        health_check_retries: Option<u32>,
        health_fail_on_first: bool,
        deployment_timeout_is_no_vote: Option<bool>,
        deep_timeout_is_no_vote: Option<bool>,
    ) -> PyResult<Self> {
        let mut config = CoreEndpointConfig::new(base_url, api_key, client_wrapper.inner);
        if let Some(interval_s) = health_check_interval_s {
            config =
                config.with_health_check_interval(std::time::Duration::from_secs_f64(interval_s));
        }
        if let Some(timeout_s) = health_check_timeout_s {
            config =
                config.with_health_check_timeout(std::time::Duration::from_secs_f64(timeout_s));
        }
        if let Some(retries) = health_check_retries {
            config = config.with_health_check_retries(retries);
        }
        config = config.with_standard_health_checks(
            deep_health_url,
            health_fail_on_first,
            deployment_health_path,
            deployment_timeout_is_no_vote.unwrap_or(DEFAULT_TIMEOUT_IS_NO_VOTE),
            deep_timeout_is_no_vote.unwrap_or(DEFAULT_TIMEOUT_IS_NO_VOTE),
        );

        let inner = CoreEndpoint::new(config)
            .map_err(|e| PyValueError::new_err(format!("Invalid endpoint configuration: {}", e)))?;
        Ok(Self { inner })
    }

    fn __repr__(&self) -> String {
        format!("Endpoint(base_url={:?})", self.inner.base_url())
    }
}

#[pyclass(name = "EndpointPool")]
struct PyEndpointPool {
    inner: Arc<CoreEndpointPool>,
}

#[pymethods]
impl PyEndpointPool {
    #[new]
    #[pyo3(signature = (
        endpoints,
        endpoint_weights = None
    ))]
    fn new(endpoints: Vec<PyEndpoint>, endpoint_weights: Option<Vec<f64>>) -> PyResult<Self> {
        if endpoints.is_empty() {
            return Err(PyValueError::new_err("endpoints must not be empty"));
        }

        let mut config = EndpointPoolConfig::new(
            endpoints
                .into_iter()
                .map(|endpoint| endpoint.inner)
                .collect(),
        );
        if let Some(weights) = endpoint_weights {
            config = config.with_weights(weights);
        }

        let inner = CoreEndpointPool::new(config).map_err(|e| {
            PyValueError::new_err(format!("Invalid endpoint pool configuration: {}", e))
        })?;
        Ok(Self { inner })
    }
}

/// User-facing configuration for request processing with budget percentages.
/// CancellationToken for cancelling async operations
#[derive(Debug, Clone)]
#[pyclass]
pub struct CancellationToken {
    inner: CoreCancellationToken,
}

#[pymethods]
impl CancellationToken {
    /// Create a new cancellation token
    #[new]
    pub fn new() -> Self {
        Self {
            inner: CoreCancellationToken::new(false),
        }
    }

    /// Cancel all operations using this token
    pub fn cancel(&self) {
        self.inner.cancel();
    }

    /// Check if cancellation has been requested
    pub fn is_cancelled(&self) -> bool {
        self.inner.is_cancelled()
    }
}

/// Explicit caller-owned W3C parent context.
#[derive(Debug, Clone)]
#[pyclass]
pub struct TraceContext {
    #[pyo3(get)]
    pub traceparent: String,
    #[pyo3(get)]
    pub tracestate: Option<String>,
}

#[pymethods]
impl TraceContext {
    #[new]
    #[pyo3(signature = (traceparent, tracestate=None))]
    fn new(traceparent: String, tracestate: Option<String>) -> Self {
        Self {
            traceparent,
            tracestate,
        }
    }
}

impl From<&TraceContext> for baseten_performance_client_core::TraceContext {
    fn from(context: &TraceContext) -> Self {
        Self {
            traceparent: context.traceparent.clone(),
            tracestate: context.tracestate.clone(),
        }
    }
}

/// Provides sensible defaults and getters for all properties.
#[derive(Debug, Clone)]
#[pyclass]
pub struct RequestProcessingPreference {
    #[pyo3(get, set)]
    pub max_concurrent_requests: usize,
    #[pyo3(get, set)]
    pub batch_size: usize,
    #[pyo3(get, set)]
    pub max_chars_per_request: Option<usize>,
    #[pyo3(get, set)]
    pub pin_initial_endpoint_once: bool,
    #[pyo3(get, set)]
    pub timeout_s: f64,
    #[pyo3(get, set)]
    pub hedge_delay: Option<f64>,
    #[pyo3(get, set)]
    pub total_timeout_s: Option<f64>,
    #[pyo3(get, set)]
    pub hedge_budget_pct: f64,
    #[pyo3(get, set)]
    pub retry_budget_pct: f64,
    #[pyo3(get, set)]
    pub max_retries: u32,
    #[pyo3(get, set)]
    pub initial_backoff_ms: u64,
    #[pyo3(get, set)]
    pub cancel_token: Option<CancellationToken>,
    #[pyo3(get, set)]
    pub primary_api_key_override: Option<String>,
    #[pyo3(get, set)]
    pub extra_headers: Option<std::collections::HashMap<String, String>>,
    #[pyo3(get, set)]
    pub non_retryable_status_codes: HashSet<u16>,
    #[pyo3(get, set)]
    pub trace_context: Option<TraceContext>,
    #[pyo3(get, set)]
    pub send_batch_key: bool,
    pub compression: Option<String>,
    request_body_format: RequestBodyFormat,
}

impl RequestProcessingPreference {
    fn from_rust_preference(preference: RustRequestProcessingPreference) -> Self {
        let complete = preference.with_defaults();
        Self {
            max_concurrent_requests: complete
                .max_concurrent_requests
                .unwrap_or(DEFAULT_CONCURRENCY),
            batch_size: complete.batch_size.unwrap_or(DEFAULT_BATCH_SIZE),
            max_chars_per_request: complete.max_chars_per_request,
            pin_initial_endpoint_once: complete.pin_initial_endpoint_once.unwrap_or(false),
            timeout_s: complete.timeout_s.unwrap_or(DEFAULT_REQUEST_TIMEOUT_S),
            hedge_delay: complete.hedge_delay,
            total_timeout_s: complete.total_timeout_s,
            hedge_budget_pct: complete.hedge_budget_pct.unwrap_or(HEDGE_BUDGET_PERCENTAGE),
            retry_budget_pct: complete.retry_budget_pct.unwrap_or(RETRY_BUDGET_PERCENTAGE),
            max_retries: complete.max_retries.unwrap_or(DEFAULT_MAX_RETRIES),
            initial_backoff_ms: complete.initial_backoff_ms.unwrap_or(INITIAL_BACKOFF_MS),
            cancel_token: complete
                .cancel_token
                .map(|inner| CancellationToken { inner }),
            primary_api_key_override: complete.primary_api_key_override,
            extra_headers: complete.extra_headers,
            non_retryable_status_codes: complete.non_retryable_status_codes.unwrap_or_default(),
            trace_context: complete.trace_context.map(|context| TraceContext {
                traceparent: context.traceparent,
                tracestate: context.tracestate,
            }),
            send_batch_key: complete.send_batch_key.unwrap_or(false),
            compression: complete.compression.map(|codec| codec.as_str().to_string()),
            request_body_format: complete.request_body_format.unwrap_or_default(),
        }
    }

    fn to_rust_preference(&self) -> RustRequestProcessingPreference {
        let non_retryable_status_codes = if self.non_retryable_status_codes.is_empty() {
            None
        } else {
            Some(self.non_retryable_status_codes.clone())
        };

        RustRequestProcessingPreference {
            max_concurrent_requests: Some(self.max_concurrent_requests),
            batch_size: Some(self.batch_size),
            max_chars_per_request: self.max_chars_per_request,
            pin_initial_endpoint_once: Some(self.pin_initial_endpoint_once),
            timeout_s: Some(self.timeout_s),
            hedge_delay: self.hedge_delay,
            total_timeout_s: self.total_timeout_s,
            hedge_budget_pct: Some(self.hedge_budget_pct),
            retry_budget_pct: Some(self.retry_budget_pct),
            max_retries: Some(self.max_retries),
            initial_backoff_ms: Some(self.initial_backoff_ms),
            cancel_token: self.cancel_token.as_ref().map(|token| token.inner.clone()),
            primary_api_key_override: self.primary_api_key_override.clone(),
            extra_headers: self.extra_headers.clone(),
            non_retryable_status_codes,
            trace_context: self.trace_context.as_ref().map(Into::into),
            send_batch_key: Some(self.send_batch_key),
            compression: self
                .compression
                .as_deref()
                .and_then(RequestCompression::parse),
            request_body_format: Some(self.request_body_format),
        }
    }
}

fn rust_preference_from_py(
    preference: Option<&RequestProcessingPreference>,
) -> RustRequestProcessingPreference {
    preference
        .map(RequestProcessingPreference::to_rust_preference)
        .unwrap_or_default()
}

fn parse_compression(value: Option<String>) -> PyResult<Option<RequestCompression>> {
    match value {
        None => Ok(None),
        Some(name) => RequestCompression::parse(&name).map(Some).ok_or_else(|| {
            PyValueError::new_err(format!(
                "unsupported compression '{name}'; supported values: 'zstd', 'br'"
            ))
        }),
    }
}

fn parse_request_body_format(value: Option<&str>) -> PyResult<RequestBodyFormat> {
    let value = value.unwrap_or("json");
    RequestBodyFormat::parse(value).ok_or_else(|| {
        PyValueError::new_err(format!(
            "unsupported request body format '{value}'; supported values: 'json', 'msgpack'"
        ))
    })
}

#[pymethods]
impl RequestProcessingPreference {
    #[new]
    #[pyo3(signature = (
        max_concurrent_requests = None,
        batch_size = None,
        timeout_s = None,
        max_chars_per_request = None,
        pin_initial_endpoint_once = None,
        hedge_delay = None,
        total_timeout_s = None,
        hedge_budget_pct = None,
        retry_budget_pct = None,
        max_retries = None,
        initial_backoff_ms = None,
        cancel_token = None,
        primary_api_key_override = None,
        extra_headers = None,
        non_retryable_status_codes = None,
        trace_context = None,
        send_batch_key = None,
        compression = None,
        request_body_format = None
    ))]
    fn new(
        max_concurrent_requests: Option<usize>,
        batch_size: Option<usize>,
        timeout_s: Option<f64>,
        max_chars_per_request: Option<usize>,
        pin_initial_endpoint_once: Option<bool>,
        hedge_delay: Option<f64>,
        total_timeout_s: Option<f64>,
        hedge_budget_pct: Option<f64>,
        retry_budget_pct: Option<f64>,
        max_retries: Option<u32>,
        initial_backoff_ms: Option<u64>,
        cancel_token: Option<CancellationToken>,
        primary_api_key_override: Option<String>,
        extra_headers: Option<std::collections::HashMap<String, String>>,
        non_retryable_status_codes: Option<HashSet<u16>>,
        trace_context: Option<TraceContext>,
        send_batch_key: Option<bool>,
        compression: Option<String>,
        request_body_format: Option<&str>,
    ) -> PyResult<Self> {
        let compression_enum = parse_compression(compression)?;
        let rust_pref = RustRequestProcessingPreference {
            max_concurrent_requests,
            batch_size,
            max_chars_per_request,
            pin_initial_endpoint_once,
            timeout_s,
            hedge_delay,
            total_timeout_s,
            hedge_budget_pct,
            retry_budget_pct,
            max_retries,
            initial_backoff_ms,
            cancel_token: cancel_token.as_ref().map(|token| token.inner.clone()),
            primary_api_key_override,
            extra_headers,
            non_retryable_status_codes,
            trace_context: trace_context.as_ref().map(Into::into),
            send_batch_key,
            compression: compression_enum,
            request_body_format: Some(parse_request_body_format(request_body_format)?),
        };

        Ok(Self::from_rust_preference(rust_pref))
    }

    /// Create a new preference with default values (class method)
    #[classmethod]
    fn default(_cls: &Bound<'_, PyType>) -> PyResult<Self> {
        Ok(Self::from_rust_preference(
            RustRequestProcessingPreference::default(),
        ))
    }

    /// Compression applied to outgoing request bodies (None, "zstd", or "br"/"brotli").
    #[getter]
    fn compression(&self) -> Option<String> {
        self.compression.clone()
    }

    #[setter]
    fn set_compression(&mut self, value: Option<String>) -> PyResult<()> {
        self.compression = parse_compression(value)?.map(|c| c.as_str().to_string());
        Ok(())
    }

    /// Serialization format for outgoing request bodies ("json" or "msgpack").
    #[getter]
    fn request_body_format(&self) -> &'static str {
        self.request_body_format.as_str()
    }

    #[setter]
    fn set_request_body_format(&mut self, value: Option<&str>) -> PyResult<()> {
        self.request_body_format = parse_request_body_format(value)?;
        Ok(())
    }

    /// Return a string representation
    fn __repr__(&self) -> PyResult<String> {
        Ok(format!(
            "RequestProcessingPreference(max_concurrent_requests={}, batch_size={}, pin_initial_endpoint_once={}, timeout_s={:.3}, hedge_delay={:?}, total_timeout_s={:?}, hedge_budget_pct={:.3}, retry_budget_pct={:.3}, max_retries={}, initial_backoff_ms={}, non_retryable_status_codes={:?}, send_batch_key={}, compression={:?})",
            self.max_concurrent_requests,
            self.batch_size,
            self.pin_initial_endpoint_once,
            self.timeout_s,
            self.hedge_delay,
            self.total_timeout_s,
            self.hedge_budget_pct,
            self.retry_budget_pct,
            self.max_retries,
            self.initial_backoff_ms,
            self.non_retryable_status_codes,
            self.send_batch_key,
            self.compression
        ))
    }

    /// Return a string representation
    fn __str__(&self) -> PyResult<String> {
        self.__repr__()
    }
}

#[pyclass]
struct PerformanceClient {
    core_client: PerformanceClientCore,
    runtime: Arc<Runtime>,
}

impl PerformanceClient {
    fn convert_core_error_to_py_err(err: ClientError) -> PyErr {
        match err {
            ClientError::LocalTimeout(msg, _) => {
                PyErr::new::<Timeout, _>((408, format!("Local timeout: {}", msg), "local"))
            }
            ClientError::RemoteTimeout(msg, _) => {
                PyErr::new::<Timeout, _>((408, format!("Remote timeout: {}", msg), "remote"))
            }
            ClientError::Http {
                status,
                message,
                customer_request_id: _,
            } => PyErr::new::<HTTPError, _>((status, message)),
            ClientError::InvalidParameter(msg) => PyValueError::new_err(msg),
            ClientError::Serialization(msg) => PyValueError::new_err(msg),
            ClientError::Network(msg) => PyValueError::new_err(msg),
            ClientError::Cancellation(msg) => PyValueError::new_err(msg),
            ClientError::Connect(msg) => PyValueError::new_err(msg),
        }
    }
}

/// Runs with the GIL held: `bytes` items are only referenced, everything else is depythonized.
fn collect_batch_payloads(py: Python, payloads: Vec<PyObject>) -> PyResult<Vec<BatchPayload>> {
    let mut out = Vec::with_capacity(payloads.len());
    for (idx, py_obj) in payloads.into_iter().enumerate() {
        let bound_obj = py_obj.bind(py);
        out.push(match bound_obj.downcast::<PyBytes>() {
            // No copy: the request body borrows the Python bytes object and keeps it alive.
            Ok(bytes) => {
                BatchPayload::Raw(bytes::Bytes::from_owner(PyBackedBytes::from(bytes.clone())))
            }
            Err(_) => BatchPayload::Json(pythonize::depythonize(bound_obj).map_err(|e| {
                PyValueError::new_err(format!(
                    "Failed to depythonize payload at index {}: {}",
                    idx, e
                ))
            })?),
        });
    }
    Ok(out)
}

/// Checks that `bytes` payloads are UTF-8 JSON. Needs no GIL, so call it with the GIL released.
fn validate_raw_batch_payloads(payloads: &[BatchPayload]) -> Result<(), String> {
    for (idx, payload) in payloads.iter().enumerate() {
        if let BatchPayload::Raw(bytes) = payload {
            std::str::from_utf8(bytes)
                .map_err(|e| e.to_string())
                .and_then(|s| {
                    serde_json::from_str::<serde::de::IgnoredAny>(s).map_err(|e| e.to_string())
                })
                .map_err(|e| format!("Payload at index {} is not valid UTF-8 JSON: {}", idx, e))?;
        }
    }
    Ok(())
}

#[pymethods]
impl PerformanceClient {
    #[new]
    #[pyo3(signature = (base_url, api_key = None, http_version = 1, client_wrapper = None, proxy = None, endpoint_pool = None, credentials = None))]
    fn new(
        py: Python<'_>,
        base_url: String,
        api_key: Option<String>,
        http_version: u8,
        client_wrapper: Option<HttpClientWrapper>,
        proxy: Option<String>,
        endpoint_pool: Option<&PyEndpointPool>,
        credentials: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let wrapper = client_wrapper.map(|w| w.inner);
        let endpoint_pool = endpoint_pool.map(|pool| Arc::clone(&pool.inner));
        let core_client = match credentials {
            Some(_) if api_key.is_some() => {
                return Err(PyValueError::new_err(
                    "pass either api_key or credentials, not both",
                ));
            }
            Some(credentials) => {
                let access_token = credentials.bind(py).getattr("access_token");
                let access_token = match access_token {
                    Ok(method) if method.is_callable() => method,
                    _ => {
                        return Err(PyTypeError::new_err(
                            "credentials must have an access_token(options) method, \
                             like baseten.client.WorkloadIdentityCredentials",
                        ));
                    }
                };
                if py
                    .import("inspect")?
                    .call_method1("iscoroutinefunction", (access_token,))?
                    .is_truthy()?
                {
                    return Err(PyTypeError::new_err(ASYNC_CREDENTIALS_MESSAGE));
                }
                PerformanceClientCore::new_with_token_provider(
                    base_url,
                    Arc::new(PyCredentials {
                        credentials: Arc::new(credentials),
                    }),
                    http_version,
                    wrapper,
                    proxy,
                    endpoint_pool,
                )
            }
            None => PerformanceClientCore::new(
                base_url,
                api_key,
                http_version,
                wrapper,
                proxy,
                endpoint_pool,
            ),
        }
        .map_err(Self::convert_core_error_to_py_err)?;

        Ok(PerformanceClient {
            core_client,
            runtime: Arc::clone(&GLOBAL_RUNTIME),
        })
    }

    #[getter]
    fn api_key(&self) -> PyResult<String> {
        if let Credential::TokenProvider(_) = self.core_client.credential() {
            return Err(PyValueError::new_err(
                "this client authenticates with credentials and has no static api_key",
            ));
        }
        Ok(self.core_client.api_key.clone())
    }

    fn get_client_wrapper(&self) -> HttpClientWrapper {
        HttpClientWrapper {
            inner: self.core_client.get_client_wrapper(),
        }
    }

    #[pyo3(signature = (input, model, encoding_format = None, dimensions = None, user = None, preference = None))]
    fn embed(
        &self,
        py: Python,
        input: Vec<String>,
        model: String,
        encoding_format: Option<String>,
        dimensions: Option<u32>,
        user: Option<String>,
        preference: Option<&RequestProcessingPreference>,
    ) -> PyResult<OpenAIEmbeddingsResponse> {
        if input.is_empty() {
            return Err(PyValueError::new_err("Input list cannot be empty"));
        }

        // Validate model string
        if model.trim().is_empty() {
            return Err(PyValueError::new_err("Model name cannot be empty"));
        }

        // Validate dimensions
        if let Some(dim) = dimensions {
            if dim == 0 || dim > 1000000 {
                return Err(PyValueError::new_err(
                    "Dimensions must be between 1 and 1000000",
                ));
            }
        }

        // Validate user string length
        if let Some(ref user_str) = user {
            if user_str.len() > 1000 {
                return Err(PyValueError::new_err(
                    "User string cannot exceed 1000 characters",
                ));
            }
        }

        // Validate encoding format
        if let Some(ref format) = encoding_format {
            if !matches!(format.as_str(), "float" | "base64") {
                return Err(PyValueError::new_err(
                    "Encoding format must be 'float' or 'base64'",
                ));
            }
        }

        let core_client = self.core_client.clone();
        let rt: Arc<Runtime> = Arc::clone(&self.runtime);

        // Use provided preference or create default
        let rust_preference = rust_preference_from_py(preference);

        let result_from_async_task = py.allow_threads(move || {
            rt.block_on(run_with_ctrl_c(async move {
                core_client
                    .process_embeddings_requests(
                        input,
                        model,
                        encoding_format,
                        dimensions,
                        user,
                        &rust_preference,
                    )
                    .await
            }))
            .map_err(Self::convert_core_error_to_py_err)
        })?;

        let (core_response, batch_durations, headers, total_time_val) = result_from_async_task;
        let individual_times_val: Vec<f64> = batch_durations
            .into_iter()
            .map(|d| d.as_secs_f64())
            .collect();

        let mut api_response = OpenAIEmbeddingsResponse::from(core_response);
        api_response.total_time = total_time_val.as_secs_f64();
        api_response.individual_request_times = individual_times_val;
        api_response.response_headers = headers;

        Ok(api_response)
    }

    #[pyo3(name = "async_embed", signature = (input, model, encoding_format = None, dimensions = None, user = None, preference = None))]
    fn async_embed<'py>(
        &self,
        py: Python<'py>,
        input: Vec<String>,
        model: String,
        encoding_format: Option<String>,
        dimensions: Option<u32>,
        user: Option<String>,
        preference: Option<&RequestProcessingPreference>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if input.is_empty() {
            return Err(PyValueError::new_err("Input list cannot be empty"));
        }

        // Validate model string
        if model.trim().is_empty() {
            return Err(PyValueError::new_err("Model name cannot be empty"));
        }

        // Validate dimensions
        if let Some(dim) = dimensions {
            if dim == 0 || dim > 1000000 {
                return Err(PyValueError::new_err(
                    "Dimensions must be between 1 and 1000000",
                ));
            }
        }

        // Validate user string length
        if let Some(ref user_str) = user {
            if user_str.len() > 1000 {
                return Err(PyValueError::new_err(
                    "User string cannot exceed 1000 characters",
                ));
            }
        }

        // Validate encoding format
        if let Some(ref format) = encoding_format {
            if !matches!(format.as_str(), "float" | "base64") {
                return Err(PyValueError::new_err(
                    "Encoding format must be 'float' or 'base64'",
                ));
            }
        }

        let core_client = self.core_client.clone();

        // Use provided preference or create default
        let rust_preference = rust_preference_from_py(preference);

        let future = async move {
            let (core_response, batch_durations, headers, core_total_time) = core_client
                .process_embeddings_requests(
                    input,
                    model,
                    encoding_format,
                    dimensions,
                    user,
                    &rust_preference,
                )
                .await
                .map_err(Self::convert_core_error_to_py_err)?;

            let individual_times_val: Vec<f64> = batch_durations
                .into_iter()
                .map(|d| d.as_secs_f64())
                .collect();

            let mut api_response = OpenAIEmbeddingsResponse::from(core_response);
            api_response.total_time = core_total_time.as_secs_f64();
            api_response.individual_request_times = individual_times_val;
            api_response.response_headers = headers;

            Ok(api_response)
        };

        pyo3_async_runtimes::tokio::future_into_py(py, future)
    }

    #[pyo3(signature = (query, texts, raw_scores = false, model = None, return_text = false, truncate = false, truncation_direction = "Right", preference = None))]
    fn rerank(
        &self,
        py: Python,
        query: String,
        texts: Vec<String>,
        raw_scores: bool,
        model: Option<String>,
        return_text: bool,
        truncate: bool,
        truncation_direction: &str,
        preference: Option<&RequestProcessingPreference>,
    ) -> PyResult<RerankResponse> {
        if texts.is_empty() {
            return Err(PyValueError::new_err("Texts list cannot be empty"));
        }

        let core_client = self.core_client.clone();
        let rt = Arc::clone(&self.runtime);
        let truncation_direction_owned = truncation_direction.to_string();

        // Use provided preference or create default
        let rust_preference = rust_preference_from_py(preference);

        let result_from_async_task = py.allow_threads(move || {
            rt.block_on(run_with_ctrl_c(async move {
                core_client
                    .process_rerank_requests(
                        query,
                        texts,
                        raw_scores,
                        model,
                        return_text,
                        truncate,
                        truncation_direction_owned,
                        &rust_preference,
                    )
                    .await
            }))
            .map_err(Self::convert_core_error_to_py_err)
        })?;

        let (core_response, batch_durations, headers, total_time_val) = result_from_async_task;
        let individual_times_val: Vec<f64> = batch_durations
            .into_iter()
            .map(|d| d.as_secs_f64())
            .collect();

        let mut api_response = RerankResponse::from(core_response);
        api_response.total_time = total_time_val.as_secs_f64();
        api_response.individual_request_times = individual_times_val;
        api_response.response_headers = headers;

        Ok(api_response)
    }

    #[pyo3(name = "async_rerank", signature = (query, texts, raw_scores = false, model = None, return_text = false, truncate = false, truncation_direction = "Right", preference = None))]
    fn async_rerank<'py>(
        &self,
        py: Python<'py>,
        query: String,
        texts: Vec<String>,
        raw_scores: bool,
        model: Option<String>,
        return_text: bool,
        truncate: bool,
        truncation_direction: &str,
        preference: Option<&RequestProcessingPreference>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if texts.is_empty() {
            return Err(PyValueError::new_err("Texts list cannot be empty"));
        }

        let core_client = self.core_client.clone();
        let truncation_direction_owned = truncation_direction.to_string();

        // Use provided preference or create default
        let rust_preference = rust_preference_from_py(preference);

        let future = async move {
            let (core_response, batch_durations, headers, core_total_time) = core_client
                .process_rerank_requests(
                    query,
                    texts,
                    raw_scores,
                    model,
                    return_text,
                    truncate,
                    truncation_direction_owned,
                    &rust_preference,
                )
                .await
                .map_err(Self::convert_core_error_to_py_err)?;

            let individual_times_val: Vec<f64> = batch_durations
                .into_iter()
                .map(|d| d.as_secs_f64())
                .collect();

            let mut api_response = RerankResponse::from(core_response);
            api_response.total_time = core_total_time.as_secs_f64();
            api_response.individual_request_times = individual_times_val;
            api_response.response_headers = headers;

            Ok(api_response)
        };

        pyo3_async_runtimes::tokio::future_into_py(py, future)
    }

    #[pyo3(signature = (inputs, model = None, raw_scores = false, truncate = false, truncation_direction = "Right", preference = None))]
    fn classify(
        &self,
        py: Python,
        inputs: Vec<String>,
        model: Option<String>,
        raw_scores: bool,
        truncate: bool,
        truncation_direction: &str,
        preference: Option<&RequestProcessingPreference>,
    ) -> PyResult<ClassificationResponse> {
        if inputs.is_empty() {
            return Err(PyValueError::new_err("Inputs list cannot be empty"));
        }

        let core_client = self.core_client.clone();
        let rt = Arc::clone(&self.runtime);
        let truncation_direction_owned = truncation_direction.to_string();

        // Use provided preference or create default
        let rust_preference = rust_preference_from_py(preference);

        let result_from_async_task = py.allow_threads(move || {
            rt.block_on(run_with_ctrl_c(async move {
                core_client
                    .process_classify_requests(
                        inputs,
                        model,
                        raw_scores,
                        truncate,
                        truncation_direction_owned,
                        &rust_preference,
                    )
                    .await
            }))
            .map_err(Self::convert_core_error_to_py_err)
        })?;

        let (core_response, batch_durations, headers, core_total_time) = result_from_async_task;
        let individual_times_val: Vec<f64> = batch_durations
            .into_iter()
            .map(|d| d.as_secs_f64())
            .collect();

        let mut api_response = ClassificationResponse::from(core_response);
        api_response.total_time = core_total_time.as_secs_f64();
        api_response.individual_request_times = individual_times_val;
        api_response.response_headers = headers;

        Ok(api_response)
    }

    #[pyo3(name = "async_classify", signature = (inputs, model = None, raw_scores = false, truncate = false, truncation_direction = "Right", preference = None))]
    fn async_classify<'py>(
        &self,
        py: Python<'py>,
        inputs: Vec<String>,
        model: Option<String>,
        raw_scores: bool,
        truncate: bool,
        truncation_direction: &str,
        preference: Option<&RequestProcessingPreference>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if inputs.is_empty() {
            return Err(PyValueError::new_err("Inputs list cannot be empty"));
        }

        let core_client = self.core_client.clone();
        let truncation_direction_owned = truncation_direction.to_string();

        // Use provided preference or create default
        let rust_preference = rust_preference_from_py(preference);

        let future = async move {
            let (core_response, batch_durations, headers, core_total_time) = core_client
                .process_classify_requests(
                    inputs,
                    model,
                    raw_scores,
                    truncate,
                    truncation_direction_owned,
                    &rust_preference,
                )
                .await
                .map_err(Self::convert_core_error_to_py_err)?;

            let individual_times_val: Vec<f64> = batch_durations
                .into_iter()
                .map(|d| d.as_secs_f64())
                .collect();

            let mut api_response = ClassificationResponse::from(core_response);
            api_response.total_time = core_total_time.as_secs_f64();
            api_response.individual_request_times = individual_times_val;
            api_response.response_headers = headers;

            Ok(api_response)
        };

        pyo3_async_runtimes::tokio::future_into_py(py, future)
    }

    /// Send one System One POST per request and return responses in input order.
    #[pyo3(signature = (requests, preference = None))]
    fn batch_system_one(
        &self,
        py: Python,
        requests: Vec<PyObject>,
        preference: Option<&RequestProcessingPreference>,
    ) -> PyResult<BatchPostResponse> {
        self.batch_post(
            py,
            baseten_performance_client_core::SYSTEM_ONE_PATH.into(),
            requests,
            preference,
            None,
            false,
        )
    }

    /// Async variant of batch_system_one, with the same cancellation and retry policy.
    #[pyo3(signature = (requests, preference = None))]
    fn async_batch_system_one<'py>(
        &self,
        py: Python<'py>,
        requests: Vec<PyObject>,
        preference: Option<&RequestProcessingPreference>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.async_batch_post(
            py,
            baseten_performance_client_core::SYSTEM_ONE_PATH.into(),
            requests,
            preference,
            None,
            false,
        )
    }

    #[pyo3(signature = (url_path, payloads, preference = None, method = None, raw_bytes = false))]
    fn batch_post(
        &self,
        py: Python,
        url_path: String,
        payloads: Vec<PyObject>,
        preference: Option<&RequestProcessingPreference>,
        method: Option<String>,
        raw_bytes: bool,
    ) -> PyResult<BatchPostResponse> {
        if payloads.is_empty() {
            return Err(PyValueError::new_err("Payloads list cannot be empty"));
        }

        let payloads_json = collect_batch_payloads(py, payloads)?;

        let core_client = self.core_client.clone();
        let rt = Arc::clone(&self.runtime);

        // Use provided preference or create default
        let rust_preference = rust_preference_from_py(preference);

        // Parse method parameter using core function
        let http_method =
            baseten_performance_client_core::http::HttpMethod::from_optional_str(method.as_deref())
                .map_err(PyValueError::new_err)?;

        py.allow_threads(|| validate_raw_batch_payloads(&payloads_json))
            .map_err(PyValueError::new_err)?;

        let result_from_async_task = py.allow_threads(move || {
            rt.block_on(run_with_ctrl_c(async move {
                core_client
                    .process_batch_post_requests_with(
                        url_path,
                        payloads_json,
                        &rust_preference,
                        http_method,
                        raw_bytes,
                    )
                    .await
            }))
            .map_err(Self::convert_core_error_to_py_err)
        })?;

        let (response_data_with_times_and_headers, total_time) = result_from_async_task;

        let mut results_py: Vec<PyObject> =
            Vec::with_capacity(response_data_with_times_and_headers.len());
        let mut individual_request_times_collected: Vec<f64> =
            Vec::with_capacity(response_data_with_times_and_headers.len());
        let mut collected_headers_py: Vec<PyObject> =
            Vec::with_capacity(response_data_with_times_and_headers.len());

        for (idx, (json_val, headers_map, duration)) in
            response_data_with_times_and_headers.into_iter().enumerate()
        {
            let py_obj_bound = pythonize::pythonize(py, &json_val).map_err(|e| {
                PyValueError::new_err(format!(
                    "Failed to pythonize response data at index {}: {}",
                    idx, e
                ))
            })?;
            #[allow(deprecated)]
            results_py.push(py_obj_bound.to_object(py));

            let headers_py_obj = pythonize::pythonize(py, &headers_map).map_err(|e| {
                PyValueError::new_err(format!(
                    "Failed to pythonize headers at index {}: {}",
                    idx, e
                ))
            })?;
            #[allow(deprecated)]
            collected_headers_py.push(headers_py_obj.to_object(py));

            individual_request_times_collected.push(duration.as_secs_f64());
        }
        let total_time = total_time.as_secs_f64();

        Ok(BatchPostResponse {
            data: results_py,
            total_time,
            individual_request_times: individual_request_times_collected,
            response_headers: collected_headers_py,
        })
    }

    #[pyo3(name = "async_batch_post", signature = (url_path, payloads, preference = None, method = None, raw_bytes = false))]
    fn async_batch_post<'py>(
        &self,
        py: Python<'py>,
        url_path: String,
        payloads: Vec<PyObject>,
        preference: Option<&RequestProcessingPreference>,
        method: Option<String>,
        raw_bytes: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        if payloads.is_empty() {
            return Err(PyValueError::new_err("Payloads list cannot be empty"));
        }

        let payloads_json = collect_batch_payloads(py, payloads)?;

        let core_client = self.core_client.clone();

        // Use provided preference or create default
        let rust_preference = rust_preference_from_py(preference);

        // Parse method parameter using core function
        let http_method =
            baseten_performance_client_core::http::HttpMethod::from_optional_str(method.as_deref())
                .map_err(PyValueError::new_err)?;

        let future = async move {
            validate_raw_batch_payloads(&payloads_json).map_err(PyValueError::new_err)?;
            let (response_data_with_times_and_headers, total_time) = core_client
                .process_batch_post_requests_with(
                    url_path,
                    payloads_json,
                    &rust_preference,
                    http_method,
                    raw_bytes,
                )
                .await
                .map_err(Self::convert_core_error_to_py_err)?;

            Python::with_gil(|py_gil| {
                let mut results_py: Vec<PyObject> =
                    Vec::with_capacity(response_data_with_times_and_headers.len());
                let mut individual_request_times_collected: Vec<f64> =
                    Vec::with_capacity(response_data_with_times_and_headers.len());
                let mut collected_headers_py: Vec<PyObject> =
                    Vec::with_capacity(response_data_with_times_and_headers.len());

                for (idx, (json_val, headers_map, duration)) in
                    response_data_with_times_and_headers.into_iter().enumerate()
                {
                    let py_obj_bound = pythonize::pythonize(py_gil, &json_val).map_err(|e| {
                        PyValueError::new_err(format!(
                            "Failed to pythonize response data at index {}: {}",
                            idx, e
                        ))
                    })?;
                    #[allow(deprecated)]
                    results_py.push(py_obj_bound.into_py(py_gil));

                    let headers_py_obj =
                        pythonize::pythonize(py_gil, &headers_map).map_err(|e| {
                            PyValueError::new_err(format!(
                                "Failed to pythonize headers at index {}: {}",
                                idx, e
                            ))
                        })?;
                    #[allow(deprecated)]
                    collected_headers_py.push(headers_py_obj.to_object(py_gil));

                    individual_request_times_collected.push(duration.as_secs_f64());
                }

                Ok(BatchPostResponse {
                    data: results_py,
                    total_time: total_time.as_secs_f64(),
                    individual_request_times: individual_request_times_collected,
                    response_headers: collected_headers_py,
                })
            })
        };

        pyo3_async_runtimes::tokio::future_into_py(py, future)
    }

    /// Yield one response at a time in completion order.
    #[pyo3(signature = (url_path, payloads, preference = None, method = None, raw_bytes = false))]
    fn async_batch_post_as_completed(
        &self,
        py: Python<'_>,
        url_path: String,
        payloads: Vec<PyObject>,
        preference: Option<&RequestProcessingPreference>,
        method: Option<String>,
        raw_bytes: bool,
    ) -> PyResult<AsyncBatchPostIterator> {
        if payloads.is_empty() {
            return Err(PyValueError::new_err("Payloads list cannot be empty"));
        }

        let payloads = collect_batch_payloads(py, payloads)?;
        let client = self.core_client.clone();
        let preference = rust_preference_from_py(preference);
        let method =
            baseten_performance_client_core::HttpMethod::from_optional_str(method.as_deref())
                .map_err(PyValueError::new_err)?;
        let batch = stream::once(async move {
            validate_raw_batch_payloads(&payloads).map_err(ClientError::InvalidParameter)?;
            client.process_batch_post_as_completed(
                url_path,
                payloads,
                &preference,
                method,
                raw_bytes,
            )
        })
        .try_flatten();
        let (abort, registration) = AbortHandle::new_pair();
        Ok(AsyncBatchPostIterator {
            stream: Arc::new(Mutex::new(Some(
                Abortable::new(batch, registration).boxed(),
            ))),
            abort,
        })
    }
}

#[pymodule]
fn baseten_performance_client(_py: Python, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PerformanceClient>()?;
    m.add_class::<HttpClientWrapper>()?;
    m.add_class::<PyEndpoint>()?;
    m.add_class::<PyEndpointPool>()?;
    m.add_class::<RequestProcessingPreference>()?;
    m.add_class::<TraceContext>()?;
    m.add_class::<CancellationToken>()?;
    m.add_class::<OpenAIEmbeddingsResponse>()?;
    m.add_class::<OpenAIEmbeddingData>()?;
    m.add_class::<OpenAIUsage>()?;
    m.add_class::<RerankResult>()?;
    m.add_class::<RerankResponse>()?;

    m.add_class::<ClassificationResult>()?;
    m.add_class::<ClassificationResponse>()?;
    m.add_class::<BatchPostResponse>()?;
    m.add_class::<BatchPostItem>()?;
    m.add_class::<AsyncBatchPostIterator>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn request_processing_preference_to_rust_uses_mutated_public_fields() {
        let mut preference = RequestProcessingPreference::from_rust_preference(
            RustRequestProcessingPreference::default(),
        );

        preference.max_concurrent_requests = 64;
        preference.batch_size = 32;
        preference.timeout_s = 45.0;
        preference.hedge_delay = Some(0.5);
        preference.total_timeout_s = Some(90.0);
        preference.hedge_budget_pct = 0.15;
        preference.retry_budget_pct = 0.08;
        preference.max_retries = 3;
        preference.initial_backoff_ms = 250;
        preference.non_retryable_status_codes = HashSet::from([429, 529]);

        let rust_preference = preference.to_rust_preference();

        assert_eq!(rust_preference.max_concurrent_requests, Some(64));
        assert_eq!(rust_preference.batch_size, Some(32));
        assert_eq!(rust_preference.timeout_s, Some(45.0));
        assert_eq!(rust_preference.hedge_delay, Some(0.5));
        assert_eq!(rust_preference.total_timeout_s, Some(90.0));
        assert_eq!(rust_preference.hedge_budget_pct, Some(0.15));
        assert_eq!(rust_preference.retry_budget_pct, Some(0.08));
        assert_eq!(rust_preference.max_retries, Some(3));
        assert_eq!(rust_preference.initial_backoff_ms, Some(250));
        assert_eq!(
            rust_preference.non_retryable_status_codes,
            Some(HashSet::from([429, 529]))
        );

        preference.non_retryable_status_codes.clear();
        assert!(preference
            .to_rust_preference()
            .non_retryable_status_codes
            .is_none());
    }
}
