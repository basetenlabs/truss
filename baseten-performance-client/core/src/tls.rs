use rustls::crypto::{ring, CryptoProvider};
use rustls::{ClientConfig, RootCertStore};

pub(crate) fn rustls_config(protocols: &[&[u8]]) -> Result<ClientConfig, rustls::Error> {
    // Preserve reqwest 0.12's provider and bundled roots on the rustls path.
    let provider = CryptoProvider::get_default()
        .cloned()
        .unwrap_or_else(|| ring::default_provider().into());
    let roots = RootCertStore::from_iter(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    let mut config = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()?
        .with_root_certificates(roots)
        .with_no_client_auth();
    config.alpn_protocols = protocols.iter().map(|protocol| protocol.to_vec()).collect();
    Ok(config)
}
