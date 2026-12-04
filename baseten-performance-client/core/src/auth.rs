use crate::errors::ClientError;

use async_trait::async_trait;
use reqwest::header::{HeaderMap, WWW_AUTHENTICATE};
use reqwest::StatusCode;
use std::borrow::Cow;
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

/// A bearer token and when it expires.
#[derive(Clone)]
pub struct AccessToken {
    pub token: String,
    pub expires_at: SystemTime,
}

/// Supplies the bearer token for short-lived credentials, such as Baseten access
/// tokens obtained through workload identity federation.
///
/// The client caches the token and asks again only shortly before it expires or
/// after Baseten refuses it, with one call shared by all requests waiting for it.
#[async_trait]
pub trait TokenProvider: Send + Sync {
    /// `refused_token` is a token Baseten refused before its stated expiry;
    /// implementations that cache tokens must not return it again.
    async fn token(&self, refused_token: Option<String>) -> Result<AccessToken, ClientError>;
}

/// How long before expiry a cached token is replaced, capped at half its lifetime
/// so a token shorter-lived than this is not requested again on every call.
const TOKEN_REFRESH_LEEWAY: Duration = Duration::from_secs(60);

struct CachedToken {
    token: String,
    refresh_at: SystemTime,
}

#[derive(Default)]
struct TokenState {
    cached: Option<CachedToken>,
    refused_token: Option<String>,
}

/// A token provider with the token it last handed out, shared by every request
/// of a client.
pub struct ProvidedToken {
    provider: Arc<dyn TokenProvider>,
    state: Mutex<TokenState>,
    refresh: tokio::sync::Mutex<()>,
}

impl ProvidedToken {
    pub fn new(provider: Arc<dyn TokenProvider>) -> Self {
        Self {
            provider,
            state: Mutex::new(TokenState::default()),
            refresh: tokio::sync::Mutex::new(()),
        }
    }

    async fn token(&self) -> Result<String, ClientError> {
        if let Some(token) = self.cached_token() {
            return Ok(token);
        }
        let _refresh = self.refresh.lock().await;
        // Another request may have refreshed the token while this one waited.
        if let Some(token) = self.cached_token() {
            return Ok(token);
        }
        let refused_token = self.state.lock().unwrap().refused_token.take();
        let access_token = self.provider.token(refused_token).await?;
        if access_token.token.is_empty() {
            return Err(ClientError::Network(
                "token provider returned an empty token".to_string(),
            ));
        }
        self.state.lock().unwrap().cached = Some(CachedToken {
            token: access_token.token.clone(),
            refresh_at: refresh_at(access_token.expires_at, SystemTime::now()),
        });
        Ok(access_token.token)
    }

    fn cached_token(&self) -> Option<String> {
        let state = self.state.lock().unwrap();
        state
            .cached
            .as_ref()
            .filter(|cached| SystemTime::now() < cached.refresh_at)
            .map(|cached| cached.token.clone())
    }

    /// Drops `token` from the cache, if it is still the cached one, and hands it to
    /// the provider as refused on the next call.
    fn note_refused(&self, token: &str) {
        let mut state = self.state.lock().unwrap();
        if state
            .cached
            .as_ref()
            .is_some_and(|cached| cached.token == token)
        {
            state.cached = None;
            state.refused_token = Some(token.to_string());
        }
    }
}

fn refresh_at(expires_at: SystemTime, now: SystemTime) -> SystemTime {
    let lifetime = expires_at.duration_since(now).unwrap_or(Duration::ZERO);
    expires_at - TOKEN_REFRESH_LEEWAY.min(lifetime / 2)
}

/// Where the bearer token for a request comes from.
#[derive(Clone)]
pub enum Credential {
    ApiKey(String),
    TokenProvider(Arc<ProvidedToken>),
}

impl Credential {
    pub async fn token(&self) -> Result<Cow<'_, str>, ClientError> {
        match self {
            Credential::ApiKey(key) => Ok(Cow::Borrowed(key)),
            Credential::TokenProvider(provided) => Ok(Cow::Owned(provided.token().await?)),
        }
    }

    /// Drops `token` from the cache when Baseten's auth layer refused it, so the
    /// next request asks the provider for a new one. The request itself is not
    /// sent again, since a 401 is not retried.
    pub(crate) fn note_refusal(&self, status: StatusCode, headers: &HeaderMap, token: &str) {
        if let Credential::TokenProvider(provided) = self {
            if refused_by_baseten(status, headers) {
                provided.note_refused(token);
            }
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
            Credential::TokenProvider(_) => f.write_str("Credential::TokenProvider"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refresh_at_leaves_the_leeway_or_half_the_remaining_lifetime() {
        let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000);
        let hour = Duration::from_secs(3600);
        assert_eq!(
            refresh_at(now + hour, now),
            now + hour - TOKEN_REFRESH_LEEWAY
        );
        let short = Duration::from_secs(10);
        assert_eq!(refresh_at(now + short, now), now + short / 2);
        let expired = now - short;
        assert_eq!(refresh_at(expired, now), expired);
    }
}
