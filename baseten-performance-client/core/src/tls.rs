//! The client's TLS settings, applied to every reqwest client builder it makes.

/// Applies the client's TLS settings to a reqwest client builder (async or blocking).
/// Selects reqwest's rustls backend explicitly, so the client keeps this rustls/aws-lc-rs
/// configuration regardless of TLS backends enabled elsewhere in the build, and trusts the
/// OS trust store, or the bundled Mozilla roots where [`use_bundled_roots`] says so.
macro_rules! with_client_tls {
    ($builder:expr) => {{
        let builder = ($builder).tls_backend_rustls();
        if $crate::tls::use_bundled_roots() {
            builder.tls_certs_only($crate::tls::bundled_roots())
        } else {
            builder
        }
    }};
}
pub(crate) use with_client_tls;

/// Whether to trust the bundled Mozilla roots instead of the OS trust store: on Android,
/// where the OS verifier needs a Java context that a Node process does not have, and on
/// Linux when the system has no CA certificates. Otherwise the OS trust store is the
/// only trust.
pub(crate) fn use_bundled_roots() -> bool {
    cfg!(target_os = "android") || system_has_no_ca_certificates()
}

/// Loads the system CA certificates as the OS verifier does, once per process.
#[cfg(all(unix, not(target_vendor = "apple"), not(target_os = "android")))]
fn system_has_no_ca_certificates() -> bool {
    static NO_CA_CERTIFICATES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *NO_CA_CERTIFICATES.get_or_init(|| {
        let loaded = rustls_native_certs::load_native_certs();
        let mut roots = rustls::RootCertStore::empty();
        roots.add_parsable_certificates(loaded.certs);
        let none = roots.is_empty();
        if none {
            tracing::warn!(
                errors = ?loaded.errors,
                "no CA certificates found in the system trust store; \
                 trusting the bundled Mozilla roots instead"
            );
        }
        none
    })
}

/// macOS and Windows check the live system store, which does not fail this way.
#[cfg(not(all(unix, not(target_vendor = "apple"), not(target_os = "android"))))]
fn system_has_no_ca_certificates() -> bool {
    false
}

/// The bundled Mozilla roots.
pub(crate) fn bundled_roots() -> Vec<reqwest::Certificate> {
    webpki_root_certs::TLS_SERVER_ROOT_CERTS
        .iter()
        .filter_map(|der| reqwest::Certificate::from_der(der).ok())
        .collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_client_trusting_only_the_bundled_roots_builds() {
        let roots = super::bundled_roots();
        assert_eq!(roots.len(), webpki_root_certs::TLS_SERVER_ROOT_CERTS.len());
        reqwest::Client::builder()
            .tls_backend_rustls()
            .tls_certs_only(roots)
            .build()
            .unwrap();
    }
}
