use crate::errors::ClientError;

use async_trait::async_trait;
use reqwest::header::{HeaderMap, WWW_AUTHENTICATE};
use reqwest::StatusCode;
use std::borrow::Cow;
use std::fmt;
use std::sync::{Arc, Mutex};

/// Supplies the bearer token for short-lived credentials, such as Baseten access
/// tokens obtained through workload identity federation.
///
/// The client calls `token` before every HTTP attempt, so implementations should
/// cache the token and only fetch a new one when it is close to expiring.
#[async_trait]
pub trait TokenProvider: Send + Sync {
    /// `refused_token` is a token Baseten refused before its stated expiry;
    /// implementations that cache tokens must not return it again.
    async fn token(&self, refused_token: Option<String>) -> Result<String, ClientError>;
}

/// A token provider together with the last token Baseten refused, which the next
/// call hands to the provider so it replaces that token.
pub struct ProvidedToken {
    provider: Arc<dyn TokenProvider>,
    refused_token: Mutex<Option<String>>,
}

impl ProvidedToken {
    pub fn new(provider: Arc<dyn TokenProvider>) -> Self {
        Self {
            provider,
            refused_token: Mutex::new(None),
        }
    }
}

/// Where the bearer token for a request comes from.
#[derive(Clone)]
pub enum Credential {
    ApiKey(String),
    TokenProvider(Arc<ProvidedToken>),
    /// A token resolved once at call entry, shared by every attempt in that call.
    BatchToken {
        token: Arc<str>,
        refused_token: Arc<Mutex<Option<String>>>,
    },
}

impl Credential {
    pub async fn token(&self) -> Result<Cow<'_, str>, ClientError> {
        match self {
            Credential::ApiKey(key) => Ok(Cow::Borrowed(key)),
            Credential::BatchToken { token, .. } if token.is_empty() => Err(
                ClientError::InvalidParameter("batch access token is missing".to_string()),
            ),
            Credential::BatchToken { token, .. } => Ok(Cow::Borrowed(token)),
            Credential::TokenProvider(provided) => {
                let refused_token = provided.refused_token.lock().unwrap().take();
                let token = provided.provider.token(refused_token).await?;
                if token.is_empty() {
                    return Err(ClientError::Network(
                        "token provider returned an empty token".to_string(),
                    ));
                }
                Ok(Cow::Owned(token))
            }
        }
    }

    /// Remembers `token` as refused when Baseten's auth layer refused it, so the
    /// next request asks the provider for a new one. The request itself is not
    /// sent again, since a 401 is not retried.
    pub(crate) fn note_refusal(&self, status: StatusCode, headers: &HeaderMap, token: &str) {
        let refused_token = match self {
            Credential::ApiKey(_) => return,
            Credential::TokenProvider(provided) => &provided.refused_token,
            Credential::BatchToken { refused_token, .. } => refused_token.as_ref(),
        };
        if refused_by_baseten(status, headers) {
            *refused_token.lock().unwrap() = Some(token.to_string());
        }
    }
}

/// Baseten's auth layer signals a refused token with this challenge. A model's own
/// 401 cannot carry it, since model response headers are not forwarded.
fn refused_by_baseten(status: StatusCode, headers: &HeaderMap) -> bool {
    status == StatusCode::UNAUTHORIZED
        && headers
            .get_all(WWW_AUTHENTICATE)
            .iter()
            .filter_map(|value| value.to_str().ok())
            .any(|challenge| {
                challenge.starts_with("Bearer ")
                    && challenge.contains(r#"realm="baseten""#)
                    && challenge.contains(r#"error="invalid_token""#)
            })
}

impl fmt::Debug for Credential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Credential::ApiKey(_) => f.write_str("Credential::ApiKey(<redacted>)"),
            Credential::BatchToken { .. } => f.write_str("Credential::BatchToken(<redacted>)"),
            Credential::TokenProvider(_) => f.write_str("Credential::TokenProvider"),
        }
    }
}
