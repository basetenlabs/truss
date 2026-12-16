//! On Linux without CA certificates, the client falls back to the bundled Mozilla roots:
//! clients are created (also for `http://` use), and a server whose certificate is not
//! from one of those roots is rejected at the handshake. A test binary of its own: it
//! empties SSL_CERT_FILE and SSL_CERT_DIR before any client is built.
#![cfg(all(target_os = "linux", rustls_client))]

use baseten_performance_client_core::{HttpClientWrapper, PerformanceClientCore};
use rustls::crypto::aws_lc_rs::default_provider;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use std::io::Read;
use std::net::TcpListener;
use std::sync::Arc;

#[tokio::test]
async fn falls_back_to_the_bundled_roots() {
    let dir = tempfile::tempdir().unwrap();
    let empty = dir.path().join("empty.pem");
    std::fs::write(&empty, "").unwrap();
    std::env::set_var("SSL_CERT_FILE", &empty);
    std::env::set_var("SSL_CERT_DIR", dir.path());

    // A local HTTPS server with a certificate from a test CA (in no root store).
    let ca_key = rcgen::KeyPair::generate().unwrap();
    let mut ca_params = rcgen::CertificateParams::new(Vec::<String>::new()).unwrap();
    ca_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
    let issuer = rcgen::Issuer::new(ca_params, ca_key);
    let key = rcgen::KeyPair::generate().unwrap();
    let cert = rcgen::CertificateParams::new(vec!["localhost".to_string()])
        .unwrap()
        .signed_by(&key, &issuer)
        .unwrap();
    let config = Arc::new(
        rustls::ServerConfig::builder_with_provider(Arc::new(default_provider()))
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(
                vec![CertificateDer::from(cert.der().to_vec())],
                PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(key.serialize_der())),
            )
            .unwrap(),
    );
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for tcp in listener.incoming().flatten() {
            let conn = rustls::ServerConnection::new(config.clone()).unwrap();
            let mut tls = rustls::StreamOwned::new(conn, tcp);
            let _ = tls.read(&mut [0u8; 1024]);
        }
    });

    let client = PerformanceClientCore::get_http_client(1, None)
        .expect("a client is created without CA certificates");
    HttpClientWrapper::new(2, None, false).expect("an HTTP/2 pool is created too");
    let error = client
        .get(format!("https://localhost:{port}/"))
        .send()
        .await
        .expect_err("the test CA is not a bundled root");
    assert!(format!("{error:?}").contains("UnknownIssuer"), "{error:?}");
}
