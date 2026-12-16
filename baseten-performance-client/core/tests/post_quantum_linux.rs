//! End to end on Linux, where `SSL_CERT_FILE` can point the OS trust store at a test CA:
//! the client's ClientHello lists X25519MLKEM768 first, and it connects to servers that
//! accept only the post-quantum or only a classical key exchange. A test binary of its
//! own: it changes the environment, which no other thread may read meanwhile.
#![cfg(all(target_os = "linux", rustls_client))]

use baseten_performance_client_core::PerformanceClientCore;
use rustls::crypto::aws_lc_rs::{default_provider, kx_group};
use rustls::crypto::SupportedKxGroup;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use rustls::NamedGroup;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};

type FirstOffered = Arc<Mutex<Vec<Option<NamedGroup>>>>;

/// Reads one ClientHello, records its first offered group, and answers 204 over TLS.
/// Connections that close or fail before a full ClientHello are skipped.
fn handle(mut tcp: TcpStream, config: Arc<rustls::ServerConfig>, first_offered: &FirstOffered) {
    let mut acceptor = rustls::server::Acceptor::default();
    let accepted = loop {
        match acceptor.read_tls(&mut tcp) {
            Ok(0) | Err(_) => return,
            Ok(_) => {}
        }
        match acceptor.accept() {
            Ok(Some(accepted)) => break accepted,
            Ok(None) => continue,
            Err(_) => return,
        }
    };
    let first = accepted
        .client_hello()
        .named_groups()
        .and_then(|groups| groups.first().copied());
    first_offered.lock().unwrap().push(first);
    let Ok(conn) = accepted.into_connection(config) else {
        return;
    };
    let mut tls = rustls::StreamOwned::new(conn, tcp);
    let mut buf = [0u8; 4096];
    if tls.read(&mut buf).is_ok() {
        let _ = tls.write_all(b"HTTP/1.1 204 No Content\r\nconnection: close\r\n\r\n");
        let _ = tls.flush();
    }
}

#[tokio::test]
async fn connects_to_post_quantum_only_and_classical_only_servers() {
    let ca_key = rcgen::KeyPair::generate().unwrap();
    let mut ca_params = rcgen::CertificateParams::new(Vec::<String>::new()).unwrap();
    ca_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
    let ca = ca_params.self_signed(&ca_key).unwrap();
    let issuer = rcgen::Issuer::new(ca_params, ca_key);
    let key = rcgen::KeyPair::generate().unwrap();
    let cert = rcgen::CertificateParams::new(vec!["localhost".to_string()])
        .unwrap()
        .signed_by(&key, &issuer)
        .unwrap();

    let dir = tempfile::tempdir().unwrap();
    let bundle = dir.path().join("ca.pem");
    std::fs::write(&bundle, ca.pem()).unwrap();
    std::env::set_var("SSL_CERT_FILE", &bundle);
    std::env::set_var("SSL_CERT_DIR", dir.path());

    let first_offered: FirstOffered = Arc::default();
    // A local HTTPS server that accepts only `group`.
    let serve = |group: &'static dyn SupportedKxGroup| {
        let mut provider = default_provider();
        provider.kx_groups = vec![group];
        let config = Arc::new(
            rustls::ServerConfig::builder_with_provider(Arc::new(provider))
                .with_protocol_versions(&[&rustls::version::TLS13])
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
        let first_offered = first_offered.clone();
        std::thread::spawn(move || {
            for tcp in listener.incoming().flatten() {
                handle(tcp, config.clone(), &first_offered);
            }
        });
        format!("https://localhost:{port}/")
    };

    let client = PerformanceClientCore::get_http_client(1, None).unwrap();
    for url in [serve(kx_group::X25519MLKEM768), serve(kx_group::X25519)] {
        let response = client.get(&url).send().await.unwrap();
        assert_eq!(response.status(), 204, "{url}");
    }
    let first_offered = first_offered.lock().unwrap().clone();
    assert!(!first_offered.is_empty());
    assert!(
        first_offered
            .iter()
            .all(|g| *g == Some(NamedGroup::X25519MLKEM768)),
        "{first_offered:?}"
    );
}
