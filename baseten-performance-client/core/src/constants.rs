use std::time::Duration;

/// Typed-decision endpoint shared by Jev, Infinity, and vLLM.
pub const SYSTEM_ONE_PATH: &str = "/v1/systemone";

// Request timeout constants
pub const DEFAULT_REQUEST_TIMEOUT_S: f64 = 3600.0;
pub(crate) const MIN_REQUEST_TIMEOUT_S: f64 = 0.1;
pub(crate) const MAX_REQUEST_TIMEOUT_S: f64 = 3600.0;

// Concurrency constants
pub(crate) const MAX_CONCURRENCY_HIGH_BATCH: usize = 1024;
pub(crate) const MAX_CONCURRENCY_LOW_BATCH: usize = 512;
pub(crate) const CONCURRENCY_HIGH_BATCH_SWITCH: usize = 16;
pub const DEFAULT_CONCURRENCY: usize = 256;
pub const DEFAULT_MAX_CHARS_PER_REQUEST: usize = 8000;
pub(crate) const MIN_CHARACTERS_PER_REQUEST: usize = 50;
pub(crate) const MAX_CHARACTERS_PER_REQUEST: usize = 1_048_576;

// hedging settings:
pub(crate) const MIN_HEDGE_DELAY_S: f64 = 0.045;

// Batch size constants
pub(crate) const MAX_BATCH_SIZE: usize = 1024;
pub const DEFAULT_BATCH_SIZE: usize = 8;

// Retry constants
pub const DEFAULT_MAX_RETRIES: u32 = 5;
pub const MAX_HTTP_RETRIES: u32 = 6;
pub const INITIAL_BACKOFF_MS: u64 = 125;
pub(crate) const MIN_BACKOFF_MS: u64 = 50;
pub(crate) const MAX_BACKOFF_MS: u64 = 45000; // 45 seconds
pub const DEFAULT_RETRY_ATTEMPT_CONCURRENCY_LIMIT: usize = 64;
pub(crate) const MIN_RETRY_ATTEMPT_CONCURRENCY_LIMIT: usize = 4;

pub const HEDGE_BUDGET_PERCENTAGE: f64 = 0.10;
pub const RETRY_BUDGET_PERCENTAGE: f64 = 0.05;
pub(crate) const MAX_BUDGET_PERCENTAGE: f64 = 3.0; // 300%

// HTTP/2 constants
pub(crate) const HTTP2_WINDOW_SIZE: u32 = 2_097_152; // 2 MB
pub(crate) const HTTP2_CLIENT_POOL_SIZE: usize = 64;
pub(crate) const HTTP2_CLIENT_OPTIMUM_QUEUED: usize = 8;

// Detect dead connections instead of waiting for the per-request timeout.
// Bounds TCP connect plus TLS handshake.
pub(crate) const HTTP_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
// A connection, idle or not, that receives no frame for the interval is
// pinged, and closed when the ping is not acknowledged within the timeout.
// Keep the interval conservative: some servers reject frequent pings.
pub(crate) const HTTP2_KEEP_ALIVE_INTERVAL: Duration = Duration::from_secs(10);
pub(crate) const HTTP2_KEEP_ALIVE_TIMEOUT: Duration = Duration::from_secs(5);

// Slow providers where customers have reported issues
pub(crate) const WARNING_SLOW_PROVIDERS: [&str; 3] = ["fireworks.ai", "together.ai", "modal.com"];
pub(crate) const CUSTOMER_HEADER_NAME: &str = "x-baseten-customer-request-id";
pub(crate) const REQUEST_TIMEOUT_HEADER_NAME: &str = "Request-Timeout-Ms";
pub(crate) const REQUEST_DEADLINE_HEADER_NAME: &str = "Request-Deadline-Ms";
pub(crate) const BATCH_KEY_HEADER_NAME: &str = "x-baseten-batch-key";

// Logging constants
pub const DEFAULT_LOG_LEVEL: &str = "warn";
pub const LOG_LEVEL_ENV_VAR: &str = "PERFORMANCE_CLIENT_LOG_LEVEL";

// DNS constants
pub const USE_HICKORY_DNS_ENV_VAR: &str = "BASETEN_PERFORMANCE_CLIENT_USE_HICKORY_DNS";
