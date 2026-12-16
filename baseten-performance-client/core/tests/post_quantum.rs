//! The client offers the post-quantum key exchange X25519MLKEM768 first.
#![cfg(rustls_client)]

use rustls::crypto::aws_lc_rs::default_provider;
use rustls::NamedGroup;

/// reqwest builds its rustls configuration from this provider; the core's
/// `prefer-post-quantum` feature puts X25519MLKEM768 first.
#[test]
fn the_crypto_provider_offers_post_quantum_key_exchange_first() {
    let groups: Vec<NamedGroup> = default_provider()
        .kx_groups
        .iter()
        .map(|g| g.name())
        .collect();
    assert_eq!(groups.first(), Some(&NamedGroup::X25519MLKEM768));
    assert!(groups.contains(&NamedGroup::X25519));
}
