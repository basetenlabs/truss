//! Separate process: sets the API key environment variables.
use baseten_performance_client_core::PerformanceClientCore;

#[test]
fn builder_without_credentials_reads_the_api_key_environment() {
    std::env::remove_var("OPENAI_API_KEY");
    std::env::set_var("BASETEN_API_KEY", "env-key");

    let client = PerformanceClientCore::builder("http://127.0.0.1:1".to_string())
        .build()
        .unwrap();

    assert_eq!(client.api_key, "env-key");
}
