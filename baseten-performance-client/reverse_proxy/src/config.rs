use baseten_performance_client_core::RequestProcessingPreference;
use std::collections::HashMap;
use std::path::PathBuf;

#[derive(Debug, Clone)]
pub struct ProxyConfig {
    pub port: u16,
    pub default_target_url: Option<String>,
    pub upstream_api_key: Option<String>,
    pub http_version: u8,
    pub default_preferences: RequestProcessingPreference,
    pub tokenizers: HashMap<String, TokenizerConfig>,
}

impl Default for ProxyConfig {
    fn default() -> Self {
        Self {
            port: 8080,
            default_target_url: None,
            upstream_api_key: None,
            http_version: 2,
            default_preferences: RequestProcessingPreference::new(),
            tokenizers: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TokenizerConfig {
    pub model_id: String,
    pub tokenizer_path: PathBuf,
}
