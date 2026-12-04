import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Event, Thread, get_ident

import pytest
from baseten_performance_client import (
    PerformanceClient,
    RequestProcessingPreference,
    TraceContext,
)


def test_baseten_performance_client_bindings_basic_test():
    from baseten_performance_client import PerformanceClient

    PerformanceClient.embed
    PerformanceClient.async_embed
    PerformanceClient.rerank
    PerformanceClient.async_rerank
    PerformanceClient.classify
    PerformanceClient.async_classify
    PerformanceClient.batch_post
    PerformanceClient.async_batch_post


def test_request_processing_preference_basic():
    """Test RequestProcessingPreference basic functionality."""
    from baseten_performance_client import RequestProcessingPreference

    # Test default creation
    preference = RequestProcessingPreference()
    assert preference is not None
    assert preference.max_concurrent_requests > 0
    assert preference.batch_size > 0
    assert preference.timeout_s > 0

    # Test class method default
    default_preference = RequestProcessingPreference.default()
    assert default_preference is not None
    assert default_preference.max_concurrent_requests > 0

    # Test custom parameters
    custom_preference = RequestProcessingPreference(
        max_concurrent_requests=64,
        batch_size=32,
        timeout_s=30.0,
        hedge_delay=0.5,
        total_timeout_s=60.0,
        non_retryable_status_codes={529},
    )
    assert custom_preference.max_concurrent_requests == 64
    assert custom_preference.batch_size == 32
    assert custom_preference.timeout_s == 30.0
    assert custom_preference.hedge_delay == 0.5
    assert custom_preference.total_timeout_s == 60.0
    assert custom_preference.non_retryable_status_codes == {529}


def test_request_processing_preference_property_setters():
    """Test RequestProcessingPreference property setters."""
    from baseten_performance_client import RequestProcessingPreference

    preference = RequestProcessingPreference()

    # Test property setters
    preference.max_concurrent_requests = 128
    preference.batch_size = 64
    preference.timeout_s = 45.0
    preference.hedge_delay = 1.0
    preference.total_timeout_s = 90.0
    preference.hedge_budget_pct = 0.15
    preference.retry_budget_pct = 0.10
    preference.max_retries = 5
    preference.initial_backoff_ms = 250
    preference.non_retryable_status_codes = {429, 529}

    assert preference.max_concurrent_requests == 128
    assert preference.batch_size == 64
    assert preference.timeout_s == 45.0
    assert preference.hedge_delay == 1.0
    assert preference.total_timeout_s == 90.0
    assert preference.hedge_budget_pct == 0.15
    assert preference.retry_budget_pct == 0.10
    assert preference.max_retries == 5
    assert preference.initial_backoff_ms == 250
    assert preference.non_retryable_status_codes == {429, 529}


def test_cancellation_token_basic():
    """Test CancellationToken basic functionality."""
    from baseten_performance_client import CancellationToken

    # Test creation
    token = CancellationToken()
    assert token is not None
    assert not token.is_cancelled()

    # Test cancellation
    token.cancel()
    assert token.is_cancelled()


def test_performance_client_with_preference():
    """Test PerformanceClient methods with RequestProcessingPreference."""
    from baseten_performance_client import (
        PerformanceClient,
        RequestProcessingPreference,
    )

    client = PerformanceClient(
        base_url="https://api.example.com", api_key="test-api-key"
    )

    _preference = RequestProcessingPreference(
        max_concurrent_requests=32, batch_size=16, timeout_s=60.0
    )

    # Test that methods accept preference parameter (without making actual requests)
    assert hasattr(client, "embed")
    assert hasattr(client, "async_embed")
    assert hasattr(client, "rerank")
    assert hasattr(client, "async_rerank")
    assert hasattr(client, "classify")
    assert hasattr(client, "async_classify")
    assert hasattr(client, "batch_post")
    assert hasattr(client, "async_batch_post")


def test_performance_client_with_cancellation_token():
    """Test PerformanceClient with CancellationToken in preference."""
    from baseten_performance_client import (
        CancellationToken,
        PerformanceClient,
        RequestProcessingPreference,
    )

    _client = PerformanceClient(
        base_url="https://api.example.com", api_key="test-api-key"
    )

    token = CancellationToken()
    assert token.is_cancelled() is False
    preference = RequestProcessingPreference(
        max_concurrent_requests=32, cancel_token=token
    )
    assert token.is_cancelled() is False
    assert preference.cancel_token is not None
    assert not preference.cancel_token.is_cancelled()

    # Test cancellation
    preference.cancel_token.cancel()
    assert preference.cancel_token.is_cancelled()
    assert token.is_cancelled()


def test_request_processing_preference_api_key_override():
    """Test RequestProcessingPreference with API key override."""
    from baseten_performance_client import RequestProcessingPreference

    # Test default creation (no API key override)
    preference = RequestProcessingPreference()
    assert preference.primary_api_key_override is None

    # Test creation with API key override
    override_key = "override-api-key-12345"
    preference_with_override = RequestProcessingPreference(
        primary_api_key_override=override_key
    )
    assert preference_with_override.primary_api_key_override == override_key

    # Test setting API key override after creation
    preference.primary_api_key_override = "new-override-key"
    assert preference.primary_api_key_override == "new-override-key"

    # Test with other parameters and API key override
    complex_preference = RequestProcessingPreference(
        max_concurrent_requests=64,
        batch_size=32,
        timeout_s=30.0,
        primary_api_key_override="complex-override-key",
    )
    assert complex_preference.max_concurrent_requests == 64
    assert complex_preference.batch_size == 32
    assert complex_preference.timeout_s == 30.0
    assert complex_preference.primary_api_key_override == "complex-override-key"


def test_http_client_wrapper_initialization():
    """Test that HttpClientWrapper can be initialized with different http_version values."""
    from baseten_performance_client import HttpClientWrapper

    # Test default initialization
    wrapper = HttpClientWrapper()
    assert wrapper is not None

    # Test with http_version=1 (HTTP/1.1)
    wrapper1 = HttpClientWrapper(http_version=1)
    assert wrapper1 is not None

    # Test with http_version=2 (HTTP/2)
    wrapper2 = HttpClientWrapper(http_version=2)
    assert wrapper2 is not None


def test_performance_client_with_http_client_wrapper():
    """Test that PerformanceClient can be initialized with an HttpClientWrapper."""
    from baseten_performance_client import HttpClientWrapper, PerformanceClient

    wrapper = HttpClientWrapper(http_version=1)
    client = PerformanceClient(
        base_url="https://api.example.com",
        api_key="test-api-key",
        http_version=1,
        client_wrapper=wrapper,
    )
    assert client is not None


def test_get_client_wrapper():
    """Test that get_client_wrapper returns an HttpClientWrapper."""
    from baseten_performance_client import PerformanceClient

    client = PerformanceClient(
        base_url="https://api.example.com", api_key="test-api-key"
    )
    wrapper = client.get_client_wrapper()
    assert wrapper is not None


def test_sharing_http_client_wrapper_between_clients():
    """Test that HttpClientWrapper can be shared between multiple clients."""
    from baseten_performance_client import HttpClientWrapper, PerformanceClient

    wrapper = HttpClientWrapper(http_version=1)

    client1 = PerformanceClient(
        base_url="https://api1.example.com",
        api_key="test-api-key-1",
        client_wrapper=wrapper,
    )
    client2 = PerformanceClient(
        base_url="https://api2.example.com",
        api_key="test-api-key-2",
        client_wrapper=wrapper,
    )

    assert client1 is not None
    assert client2 is not None


def test_get_wrapper_from_client_and_reuse():
    """Test getting wrapper from one client and using it in another."""
    from baseten_performance_client import PerformanceClient

    client1 = PerformanceClient(
        base_url="https://api1.example.com", api_key="test-api-key-1"
    )
    wrapper = client1.get_client_wrapper()

    client2 = PerformanceClient(
        base_url="https://api2.example.com",
        api_key="test-api-key-2",
        client_wrapper=wrapper,
    )
    assert client2 is not None


def _record_request_headers(run, rejected_tokens=(), fail_first=False, **client_kwargs):
    """Runs run(client) against a local server and returns each request's headers.

    Bearer tokens in rejected_tokens get the 401 Baseten answers a refused token with.
    """
    seen = []
    client_kwargs.setdefault(
        "api_key", None if "token_provider" in client_kwargs else "test-key"
    )

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(dict(self.headers))
            self.rfile.read(int(self.headers["Content-Length"]))
            token = self.headers["authorization"][len("Bearer ") :]
            if fail_first and len(seen) == 1:
                self.send_error(503)
                return
            if token in rejected_tokens:
                self.send_response(401)
                self.send_header(
                    "WWW-Authenticate", 'Bearer realm="baseten", error="invalid_token"'
                )
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok": true}')

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            run(
                PerformanceClient(
                    f"http://127.0.0.1:{server.server_port}",
                    http_version=1,
                    **client_kwargs,
                )
            )
        finally:
            server.shutdown()
            thread.join()
    return seen


def test_trace_context_forwarding():
    parent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"

    def run(client):
        preference = RequestProcessingPreference(
            trace_context=TraceContext(parent, "vendor=value")
        )
        client.batch_post("/echo", [{}], preference=preference)
        client.batch_post("/echo", [{}])

    seen = _record_request_headers(run)
    assert seen[0]["traceparent"] == parent
    assert seen[0]["tracestate"] == "vendor=value"
    assert "traceparent" not in seen[1]
    assert "tracestate" not in seen[1]


def test_send_batch_key():
    assert RequestProcessingPreference().send_batch_key is False
    preference = RequestProcessingPreference(send_batch_key=True)
    assert preference.send_batch_key is True

    def run(client):
        client.batch_post("/echo", [{}, {}, {}], preference=preference)
        client.batch_post("/echo", [{}])

    seen = _record_request_headers(run)
    keyed, unkeyed = seen[:3], seen[3]
    (key,) = {headers["x-baseten-batch-key"] for headers in keyed}
    for headers in keyed:
        assert headers["x-baseten-customer-request-id"].startswith(f"{key}-")
    assert "x-baseten-batch-key" not in unkeyed


class _TokenProvider:
    def __init__(self, *tokens):
        self._tokens = iter(tokens)
        self.threads = []

    def __call__(self):
        self.threads.append(get_ident())
        return next(self._tokens)


def test_default_cache_shares_token_across_batches_and_retries():
    provider = _TokenProvider("token-1", "token-2")
    preference = RequestProcessingPreference(max_concurrent_requests=1, max_retries=1)

    def run(client):
        client.batch_post("/echo", [{}, {}, {}], preference=preference)
        client.batch_post("/echo", [{}])

    seen = _record_request_headers(run, fail_first=True, token_provider=provider)
    assert [h["authorization"] for h in seen] == ["Bearer token-1"] * 5
    assert provider.threads == [get_ident()]


def test_cache_expires_and_overrides_leave_the_cached_token_intact():
    provider = _TokenProvider("first", "second")

    def run(client):
        client.batch_post("/echo", [{}])
        pref = RequestProcessingPreference(primary_api_key_override="override")
        client.batch_post("/echo", [{}], preference=pref)
        client.batch_post("/echo", [{}])
        time.sleep(1)
        client.batch_post("/echo", [{}])

    seen = _record_request_headers(run, token_provider=provider, token_cache_ttl_s=1)
    assert [h["authorization"] for h in seen] == [
        "Bearer first",
        "Bearer override",
        "Bearer first",
        "Bearer second",
    ]
    assert provider.threads == [get_ident()] * 2


def test_older_overlapping_lookup_cannot_replace_newer_cached_token():
    started = Event()
    finish = Event()

    def provider():
        if started.is_set():
            return "newer"
        started.set()
        assert finish.wait(timeout=5)
        return "older"

    def run(client):
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(client.batch_post, "/echo", [{}])
            try:
                assert started.wait(timeout=5)
                client.batch_post("/echo", [{}])
            finally:
                finish.set()
            first.result(timeout=5)
        client.batch_post("/echo", [{}])

    seen = _record_request_headers(run, token_provider=provider)
    assert [h["authorization"] for h in seen] == [
        "Bearer newer",
        "Bearer older",
        "Bearer newer",
    ]


def test_override_bypasses_provider():
    def run(client):
        pref = RequestProcessingPreference(primary_api_key_override="override")
        client.batch_post("/echo", [{}], preference=pref)

    provider = _TokenProvider()
    seen = _record_request_headers(run, token_provider=provider)
    assert seen[0]["authorization"] == "Bearer override"
    assert provider.threads == []


def test_unauthorized_response_surfaces_and_next_call_gets_its_own_token():
    import requests

    provider = _TokenProvider("stale", "fresh")

    def run(client):
        with pytest.raises(requests.exceptions.HTTPError):
            client.batch_post(
                "/echo", [{}], preference=RequestProcessingPreference(max_retries=2)
            )
        client.batch_post("/echo", [{}])

    seen = _record_request_headers(
        run, rejected_tokens={"stale"}, token_provider=provider, token_cache_ttl_s=0
    )
    assert [headers["authorization"] for headers in seen] == [
        "Bearer stale",
        "Bearer fresh",
    ]


def test_async_calls_resolve_provider_before_returning_and_keep_separate_tokens():
    provider = _TokenProvider("first", "second")

    def run(client):
        async def call():
            first = client.async_batch_post("/echo", [{}, {}])
            second = client.async_batch_post_as_completed("/echo", [{}, {}, {}])
            assert provider.threads == [get_ident()] * 2
            assert len([item async for item in second]) == 3
            await first

        asyncio.run(call())

    seen = _record_request_headers(run, token_provider=provider, token_cache_ttl_s=0)
    assert sorted(h["authorization"] for h in seen) == (
        ["Bearer first"] * 2 + ["Bearer second"] * 3
    )


def test_provider_exception_fails_the_call():
    def fail():
        raise RuntimeError("identity provider unavailable")

    def run(client):
        with pytest.raises(RuntimeError, match="identity provider unavailable"):
            client.batch_post("/echo", [{}])

    assert _record_request_headers(run, token_provider=fail) == []


@pytest.mark.parametrize("value,error", [(None, TypeError), ("", ValueError)])
def test_invalid_token_fails_before_sending(value, error):
    def run(client):
        with pytest.raises(error):
            client.batch_post("/echo", [{}])

    assert _record_request_headers(run, token_provider=lambda: value) == []


def test_token_provider_validation():
    with pytest.raises(ValueError, match="either api_key or token_provider"):
        PerformanceClient(
            "http://127.0.0.1:1", api_key="key", token_provider=lambda: "token"
        )
    with pytest.raises(TypeError, match="callable"):
        PerformanceClient("http://127.0.0.1:1", token_provider="token")
    client = PerformanceClient("http://127.0.0.1:1", token_provider=lambda: "token")
    with pytest.raises(ValueError, match="token_provider"):
        _ = client.api_key
