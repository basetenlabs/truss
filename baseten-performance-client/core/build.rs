//! `rustls_client`: the client uses reqwest's rustls backend. True with the `rustls`
//! feature unless `native-tls` is also enabled, in which case reqwest uses native TLS.
fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(rustls_client)");
    if std::env::var_os("CARGO_FEATURE_RUSTLS").is_some()
        && std::env::var_os("CARGO_FEATURE_NATIVE_TLS").is_none()
    {
        println!("cargo::rustc-cfg=rustls_client");
    }
}
