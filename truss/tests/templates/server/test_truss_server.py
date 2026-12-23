import asyncio
import importlib
import json
import logging
import os
import signal
import socket
import sys
import tempfile
import time
from contextlib import contextmanager
from multiprocessing import Process
from pathlib import Path
from threading import Event
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import numpy as np
import opentelemetry.sdk.trace as sdk_trace
import pytest
import yaml
from starlette.datastructures import Headers
from starlette.requests import Request
from starlette.responses import Response
from starlette_native_compression import _native

from truss.templates.shared import log_config, serialization


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.parametrize(
    "formatter_class",
    [log_config._DefaultJsonFormatter, log_config._AccessJsonFormatter],
)
def test_json_formatter_marks_only_startup_logs(formatter_class):
    formatter = formatter_class()
    record = logging.LogRecord("test", logging.INFO, "", 0, "starting", (), None)

    try:
        log_config.disable_startup_logging()
        assert "startup" not in json.loads(formatter.format(record))

        log_config.enable_startup_logging()
        assert json.loads(formatter.format(record))["startup"] == "1"
        assert "cold_start" not in json.loads(formatter.format(record))

        log_config.disable_startup_logging()
        assert "startup" not in json.loads(formatter.format(record))
    finally:
        log_config.disable_startup_logging()


@pytest.fixture
def app_path(truss_container_fs, helpers):
    truss_container_app_path = truss_container_fs / "app"
    # Hot reload imports `model` from sys.path. An earlier entry must not win.
    with helpers.sys_paths(truss_container_app_path):
        yield truss_container_app_path


@contextmanager
def _change_directory(new_directory: Path):
    original_directory = os.getcwd()
    os.chdir(str(new_directory))
    try:
        yield
    finally:
        os.chdir(original_directory)


@contextmanager
def _clear_truss_server_modules():
    """Clear truss_server and model modules for clean import."""
    for mod in ["truss_server"] + [
        k for k in sys.modules if k == "model" or k.startswith("model.")
    ]:
        sys.modules.pop(mod, None)
    try:
        yield
    finally:
        for mod in ["truss_server"] + [
            k for k in sys.modules if k == "model" or k.startswith("model.")
        ]:
            sys.modules.pop(mod, None)


def _get_endpoints(app_path):
    """Create BasetenEndpoints from container app path."""
    model_wrapper_module = importlib.import_module("model_wrapper")
    truss_server_module = importlib.import_module("truss_server")
    config = yaml.safe_load((app_path / "config.yaml").read_text())
    model_wrapper = model_wrapper_module.ModelWrapper(config, sdk_trace.NoOpTracer())
    model_wrapper.load()
    time.sleep(1)  # Allow load thread to complete

    tracer = truss_server_module.tracing.get_truss_tracer(
        truss_server_module.SecretsResolver.get_secrets(config), config
    )
    return truss_server_module.BasetenEndpoints(model_wrapper, tracer)


def _make_connected_request(request_id=None):
    """Create a mock Request with headers and is_disconnected for predict flow."""
    mock_request = MagicMock()
    mock_request.headers.get = lambda key, default=None: (
        request_id if key == "x-baseten-request-id" else default
    )
    mock_request.is_disconnected = AsyncMock(return_value=False)
    return mock_request


@pytest.mark.asyncio
@pytest.mark.parametrize("request_encoding", ["br", "zstd", "gzip"])
@pytest.mark.parametrize(
    "response_size, require_encoding",
    [(8 * 1024 - 1, False), (8 * 1024, False), (5, True)],
    ids=["below-threshold", "at-threshold", "identity-disallowed"],
)
@pytest.mark.parametrize(
    "decode, encode, live_reload",
    [
        (None, None, False),
        (False, False, False),
        (None, False, False),
        (False, True, False),
        (True, True, False),
        (None, None, True),
        (True, True, True),
    ],
    ids=[
        "default",
        "off",
        "request-only",
        "response-only",
        "both-explicit",
        "live-reload-default",
        "live-reload-explicit",
    ],
)
async def test_http_compression(
    app_path,
    monkeypatch,
    decode,
    encode,
    live_reload,
    request_encoding,
    response_size,
    require_encoding,
):
    for flag, enabled in (
        ("TRUSS_ENABLE_REQUEST_DECOMPRESSION", decode),
        ("TRUSS_ENABLE_RESPONSE_COMPRESSION", encode),
    ):
        if enabled is None:
            monkeypatch.delenv(flag, raising=False)
        else:
            monkeypatch.setenv(flag, str(enabled))

    expect_decoded = decode is not False and not live_reload
    expect_encoded = (
        encode is True
        and not live_reload
        and (response_size >= 8 * 1024 or require_encoding)
    )
    module = importlib.import_module("truss_server")
    monkeypatch.setattr(module.REGISTRY, "unregister", lambda _: None)
    config = yaml.safe_load((app_path / "config.yaml").read_text())
    config["live_reload"] = live_reload
    app = module.TrussServer(8080, config).create_application()

    @app.post("/echo")
    async def echo(request: Request):
        return Response((await request.body()).ljust(response_size, b" "))

    body = await _native.compress(b"hello", request_encoding, 1)
    accept = "br, gzip, zstd;q=0.5"
    if require_encoding:
        accept += ", identity;q=0"
    headers = {"Content-Encoding": request_encoding, "Accept-Encoding": accept}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test", headers=headers
    ) as client:
        async with client.stream("POST", "/echo", content=body) as response:
            wire_body = b"".join([chunk async for chunk in response.aiter_raw()])
    assert response.status_code == 200
    assert response.headers.get("Content-Encoding") == (
        "zstd" if expect_encoded else None
    )
    expected_body = (b"hello" if expect_decoded else body).ljust(response_size, b" ")
    result = (
        await _native.decompress(wire_body, "zstd", len(expected_body))
        if expect_encoded
        else wire_body
    )
    assert result == expected_body


@pytest.mark.asyncio
@pytest.mark.parametrize("live_reload", [False, True])
async def test_hot_reload_route_only_with_live_reload(
    app_path, monkeypatch, live_reload
):
    module = importlib.import_module("truss_server")
    monkeypatch.setattr(module.REGISTRY, "unregister", lambda _: None)
    config = yaml.safe_load((app_path / "config.yaml").read_text())
    config["live_reload"] = live_reload
    app = module.TrussServer(8080, config).create_application()

    routes = {getattr(r, "path", None): r for r in app.routes}
    assert ("/hot-reload" in routes) == live_reload
    if live_reload:
        # Same response class as the other built-in routes; the app default needs orjson.
        assert (
            routes["/hot-reload"].response_class
            == routes["/invocations"].response_class
        )
    else:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.post("/hot-reload")
        assert response.status_code == 404


@pytest.mark.asyncio
async def test_load_failure_shutdown_marks_inference_server_failed(
    app_path, tmp_path, monkeypatch
):
    with _clear_truss_server_modules(), _change_directory(app_path):
        server_module = importlib.import_module("truss_server")
        crash_file = tmp_path / "inference_server_crashed.txt"
        monkeypatch.setattr(server_module, "INFERENCE_SERVER_FAILED_FILE", crash_file)
        server = server_module.TrussServer(8080, app_path / "config.yaml")
        server._model = MagicMock(ready=False, load_failed=True)
        server._server = MagicMock(should_exit=False)

        await server._shutdown_if_load_fails()

        assert crash_file.exists()
        assert server._server.should_exit


def test_prediction_health_check_preserves_startup_logging(app_path):
    with _clear_truss_server_modules(), _change_directory(app_path):
        truss_server_module = importlib.import_module("truss_server")
        model = MagicMock(load_failed=False, ready=True)
        endpoints = truss_server_module.BasetenEndpoints(model, sdk_trace.NoOpTracer())

        with patch.object(
            truss_server_module.log_config, "disable_startup_logging"
        ) as disable_startup_logging:
            endpoints.check_healthy()

    disable_startup_logging.assert_not_called()


@pytest.mark.parametrize(
    "keepalive_env, expected_timeout_keep_alive", [(None, 120), ("30", 30)]
)
def test_start_passes_keepalive_timeout_from_env(
    app_path, monkeypatch, keepalive_env, expected_timeout_keep_alive
):
    if keepalive_env is None:
        monkeypatch.delenv("TRUSS_UVICORN_KEEPALIVE_TIMEOUT_SECONDS", raising=False)
    else:
        monkeypatch.setenv("TRUSS_UVICORN_KEEPALIVE_TIMEOUT_SECONDS", keepalive_env)

    with _clear_truss_server_modules(), _change_directory(app_path):
        truss_server_module = importlib.import_module("truss_server")
        server = truss_server_module.TrussServer(
            http_port=10124, config_or_path=app_path / "config.yaml"
        )
        with (
            patch.object(server, "create_application"),
            patch.object(truss_server_module.uvicorn, "Config") as uvicorn_config,
            patch.object(truss_server_module.uvicorn, "Server"),
            patch.object(truss_server_module.asyncio, "run"),
        ):
            server.start()

    assert (
        uvicorn_config.call_args.kwargs["timeout_keep_alive"]
        == expected_timeout_keep_alive
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "endpoint, ready, healthy, succeeds",
    [
        ("model_ready", True, None, True),
        ("model_ready", False, None, False),
        ("model_ready", True, True, True),
        ("model_ready", True, False, False),
        ("model_loaded", True, None, True),
        ("model_loaded", False, None, False),
        ("invocations_ready", True, None, True),
        ("invocations_ready", False, None, False),
    ],
)
async def test_only_successful_readiness_ends_startup_logging(
    app_path, endpoint, ready, healthy, succeeds
):
    with _clear_truss_server_modules(), _change_directory(app_path):
        server_module = importlib.import_module("truss_server")
        model = MagicMock(load_failed=False, ready=ready)
        model.is_healthy = AsyncMock(return_value=healthy)
        endpoints = server_module.BasetenEndpoints(model, sdk_trace.NoOpTracer())
        logging_config = server_module.log_config
        formatter = logging_config._DefaultJsonFormatter()
        record = logging.LogRecord("test", logging.INFO, "", 0, "startup", (), None)
        args = () if endpoint == "invocations_ready" else ("model",)

        logging_config.enable_startup_logging()
        try:
            if succeeds:
                assert await getattr(endpoints, endpoint)(*args) == {}
            else:
                with pytest.raises(server_module.errors.ModelNotReady):
                    await getattr(endpoints, endpoint)(*args)
            assert ("startup" in json.loads(formatter.format(record))) is not succeeds
        finally:
            logging_config.disable_startup_logging()


@pytest.mark.anyio
async def test_execute_request_installs_disconnect_watcher(app_path):
    with _clear_truss_server_modules(), _change_directory(app_path):
        truss_server_module = importlib.import_module("truss_server")
        model = MagicMock(skip_input_parsing=True)
        endpoints = truss_server_module.BasetenEndpoints(model, sdk_trace.NoOpTracer())
        endpoints.check_healthy = MagicMock()
        request = Request({"type": "http", "method": "POST", "headers": []})

        async def predict(inputs, model_request):
            assert inputs is None
            assert callable(model_request.state.watch_disconnect)
            return Response()

        response = await endpoints._execute_request(predict, request, b"")

    assert response.status_code == 200


@pytest.mark.anyio
async def test_disconnect_watcher_sets_event_from_worker_thread(app_path):
    with _clear_truss_server_modules(), _change_directory(app_path):
        truss_server_module = importlib.import_module("truss_server")
        receive_called = asyncio.Event()

        async def receive():
            receive_called.set()
            return {"type": "http.disconnect"}

        request = Request(
            {"type": "http", "method": "POST", "headers": []}, receive=receive
        )
        truss_server_module._install_disconnect_watcher(request)

        assert not receive_called.is_set()

        def stream_until_disconnected():
            with request.state.watch_disconnect() as disconnected:
                assert isinstance(disconnected, Event)
                yield b"first"
                assert disconnected.wait(timeout=1)

        stream = stream_until_disconnected()
        assert await asyncio.to_thread(next, stream) == b"first"
        await asyncio.wait_for(receive_called.wait(), timeout=1)

        def finish_stream():
            try:
                next(stream)
            except StopIteration:
                return True
            return False

        assert await asyncio.to_thread(finish_stream)
        assert receive_called.is_set()


@pytest.mark.anyio
async def test_disconnect_watcher_stops_when_context_exits(app_path):
    with _clear_truss_server_modules(), _change_directory(app_path):
        truss_server_module = importlib.import_module("truss_server")
        request = Request({"type": "http", "method": "POST", "headers": []})
        poll_started = asyncio.Event()
        poll_cancelled = asyncio.Event()

        async def wait_for_disconnect():
            poll_started.set()
            try:
                await asyncio.Future()
            finally:
                poll_cancelled.set()

        request.is_disconnected = AsyncMock(side_effect=wait_for_disconnect)
        truss_server_module._install_disconnect_watcher(request)

        with request.state.watch_disconnect() as disconnected:
            await asyncio.wait_for(poll_started.wait(), timeout=1)
            assert not disconnected.is_set()

        await asyncio.wait_for(poll_cancelled.wait(), timeout=1)
        assert not disconnected.is_set()


@pytest.mark.anyio
async def test_execute_request_sets_request_id_in_context(app_path):
    """Verify _execute_request sets request_id from x-baseten-request-id header in context."""
    request_id = "test-request-id-12345"
    mock_request = _make_connected_request(request_id)

    with (
        _clear_truss_server_modules(),
        _change_directory(app_path),
        patch("_truss_shared.log_config.request_id_context") as mock_request_id_context,
    ):
        endpoints = _get_endpoints(app_path)

        await endpoints.predict(
            model_name="model", request=mock_request, body_raw=b"{}"
        )

        mock_request_id_context.set.assert_called_once_with(request_id)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "body, media_type",
    [
        (b'{"detail": "model error"}', "application/json"),
        (b"model error", "text/plain"),
    ],
)
async def test_model_owned_error_response_keeps_its_body_without_marker(
    app_path, body, media_type
):
    user_response = Response(
        body,
        status_code=400,
        media_type=media_type,
        headers={"X-BASETEN-ERROR-FORMAT": "json-envelope-v1"},
    )

    async def predict(inputs, request):
        return user_response

    with _clear_truss_server_modules(), _change_directory(app_path):
        endpoints = _get_endpoints(app_path)
        endpoints._model.predict = predict
        response = await endpoints.predict(
            model_name="model", request=_make_connected_request(), body_raw=b"{}"
        )

    assert response is user_response
    assert response.body == body
    assert response.headers["x-baseten-error-source"] == "04"
    assert "x-baseten-error-format" not in response.headers


@pytest.mark.anyio
@pytest.mark.parametrize(
    "method, path, status, detail",
    [
        ("GET", "/no-such-route", 404, "Not Found"),
        ("DELETE", "/invocations", 405, "Method Not Allowed"),
    ],
)
async def test_router_errors_have_error_key(
    app_path, monkeypatch, method, path, status, detail
):
    module = importlib.import_module("truss_server")
    monkeypatch.setattr(module.REGISTRY, "unregister", lambda _: None)
    config = yaml.safe_load((app_path / "config.yaml").read_text())
    app = module.TrussServer(8080, config).create_application()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.request(method, path)
    assert response.status_code == status
    assert response.json() == {"error": {"detail": detail}}
    assert response.headers["x-baseten-error-source"] == "04"
    assert response.headers["x-baseten-error-format"] == "json-envelope-v1"
    if status == 405:
        assert response.headers["allow"] == "POST"


@pytest.mark.anyio
async def test_execute_request_sets_none_when_no_request_id_header(app_path):
    """Verify _execute_request sets None in context when x-baseten-request-id is missing."""
    mock_request = _make_connected_request()

    with (
        _clear_truss_server_modules(),
        _change_directory(app_path),
        patch("_truss_shared.log_config.request_id_context") as mock_request_id_context,
    ):
        endpoints = _get_endpoints(app_path)

        await endpoints.predict(
            model_name="model", request=mock_request, body_raw=b"{}"
        )

        mock_request_id_context.set.assert_called_once_with(None)


@pytest.mark.anyio
async def test_invalid_untyped_json(app_path):
    with _clear_truss_server_modules(), _change_directory(app_path):
        server = importlib.import_module("truss_server")
        endpoints = _get_endpoints(app_path)
        with pytest.raises(
            server.errors.InputParsingError, match="Invalid JSON payload"
        ):
            await endpoints.predict("model", _make_connected_request(), b'{"ids":]}')


@pytest.mark.anyio
@pytest.mark.parametrize(
    "content_type",
    ["application/octet-stream; charset=binary", "Application/Octet-Stream"],
)
async def test_binary_request_accepts_content_type_variants(app_path, content_type):
    mock_request = _make_connected_request()
    mock_request.headers = Headers({"Content-Type": content_type})
    body = serialization.truss_msgpack_serialize({})

    with _clear_truss_server_modules(), _change_directory(app_path):
        endpoints = _get_endpoints(app_path)
        response = await endpoints.predict(
            model_name="model", request=mock_request, body_raw=body
        )

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/octet-stream"
    assert serialization.truss_msgpack_deserialize(response.body) == {"predictions": []}


@pytest.mark.anyio
async def test_binary_object_array_request_is_rejected(app_path):
    mock_request = _make_connected_request()
    mock_request.headers = Headers({"Content-Type": "application/octet-stream"})
    # An object-dtype array routes into msgpack_numpy's pickle path; the server
    # must reject it as an input-parsing error rather than deserialize it.
    body = serialization.truss_msgpack_serialize(np.array([{"a": 1}], dtype=object))

    with _clear_truss_server_modules(), _change_directory(app_path):
        truss_server_module = importlib.import_module("truss_server")
        endpoints = _get_endpoints(app_path)
        with pytest.raises(truss_server_module.errors.InputParsingError):
            await endpoints.predict(
                model_name="model", request=mock_request, body_raw=body
            )


@pytest.mark.anyio
async def test_websocket_sets_request_id_in_context(app_path):
    """Verify websocket sets request_id from x-baseten-request-id header in context."""
    request_id = "ws-request-id-67890"
    mock_ws = MagicMock()
    mock_ws.headers.get = lambda key, default=None: (
        request_id if key == "x-baseten-request-id" else default
    )
    mock_ws.accept = AsyncMock()
    mock_ws.close = AsyncMock()

    with (
        _clear_truss_server_modules(),
        _change_directory(app_path),
        patch("_truss_shared.log_config.request_id_context") as mock_request_id_context,
    ):
        endpoints = _get_endpoints(app_path)

        await endpoints.websocket(mock_ws)

        mock_request_id_context.set.assert_called_once_with(request_id)


def _start_truss_server(
    stdout_capture_file_path: str, truss_container_fs: Path, port: int
):
    """Module-level function to avoid pickling issues with multiprocessing."""
    sys.stdout = open(stdout_capture_file_path, "w")
    app_path = truss_container_fs / "app"
    sys.path.append(str(app_path))
    os.chdir(app_path)

    from truss_server import TrussServer

    server = TrussServer(http_port=port, config_or_path=app_path / "config.yaml")
    server.start()


@pytest.mark.integration
def test_truss_server_termination(truss_container_fs):
    port = 10123

    stdout_capture_file = tempfile.NamedTemporaryFile()
    subproc = Process(
        target=_start_truss_server,
        args=(stdout_capture_file.name, truss_container_fs, port),
        daemon=True,  # Don't block pytest exit if an assertion below fails.
    )
    subproc.start()
    proc_id = subproc.pid
    # The server should come up; poll instead of a fixed sleep, startup can
    # be slow on CI runners.
    assert _wait_for(lambda: _is_server_listening(port)), "server never started"
    os.kill(proc_id, signal.SIGTERM)
    subproc.join(timeout=30)
    # Print on purpose for help with debugging, otherwise hard to know what's going on
    print(Path(stdout_capture_file.name).read_text())
    assert not subproc.is_alive()
    assert _wait_for(lambda: not _is_server_listening(port)), "port still in use"


@pytest.mark.integration
def test_sync_generator_observes_tcp_disconnect(truss_container_fs, unused_tcp_port):
    model_file = truss_container_fs / "app" / "model" / "model.py"
    model_file.write_text(
        """\
from typing import Any

from fastapi import Request


class Model:
    def __init__(self, **kwargs) -> None:
        pass

    def load(self) -> None:
        pass

    def predict(self, model_input: Any, request: Request):
        with request.state.watch_disconnect() as disconnected:
            yield b"first"
            if disconnected.wait(timeout=5):
                print("SYNC_DISCONNECT_OBSERVED", flush=True)
            else:
                print("SYNC_DISCONNECT_MISSED", flush=True)
"""
    )

    stdout_capture_file = tempfile.NamedTemporaryFile()
    subproc = Process(
        target=_start_truss_server,
        args=(stdout_capture_file.name, truss_container_fs, unused_tcp_port),
        daemon=True,
    )
    subproc.start()

    model_url = f"http://127.0.0.1:{unused_tcp_port}/v1/models/x-4:predict"
    ready_url = f"http://127.0.0.1:{unused_tcp_port}/v1/models/x-4"

    def model_is_ready():
        try:
            return httpx.get(ready_url, timeout=1).status_code == 200
        except httpx.HTTPError:
            return False

    try:
        assert _wait_for(model_is_ready), "model server never became ready"

        with httpx.Client(timeout=5) as client:
            with client.stream("POST", model_url, json={}) as response:
                response.raise_for_status()
                assert next(response.iter_bytes()) == b"first"

        logs_path = Path(stdout_capture_file.name)
        assert _wait_for(
            lambda: "SYNC_DISCONNECT_OBSERVED" in logs_path.read_text(),
            timeout_sec=8,
            poll_sec=0.1,
        ), "synchronous generator did not observe the TCP disconnect"
        assert "SYNC_DISCONNECT_MISSED" not in logs_path.read_text()
    finally:
        if subproc.is_alive():
            os.kill(subproc.pid, signal.SIGTERM)
        subproc.join(timeout=30)
        print(Path(stdout_capture_file.name).read_text())

    assert not subproc.is_alive()
    assert _wait_for(lambda: not _is_server_listening(unused_tcp_port)), (
        "port still in use"
    )
    subproc.close()


@pytest.mark.anyio
async def test_hot_reload_with_namespace_subpackage(app_path):
    # Regression test for https://github.com/basetenlabs/truss/issues/2320:
    # When model/ is a regular package (__init__.py) but a subdirectory is a
    # namespace package (no __init__.py), hot reload evicts the parent from
    # sys.modules but leaves the namespace child. The child's _NamespacePath
    # then raises KeyError looking up the evicted parent.
    model_dir = app_path / "model"
    model_file = model_dir / "model.py"

    # analyzer/ is a namespace package (no __init__.py)
    analyzer_dir = model_dir / "analyzer"
    analyzer_dir.mkdir()
    request_dir = analyzer_dir / "request"
    request_dir.mkdir()
    (request_dir / "__init__.py").write_text("")
    (request_dir / "schema.py").write_text('class RequestModel:\n    name = "v1"\n')

    model_file.write_text("""\
from model.analyzer.request.schema import RequestModel

class Model:
    def predict(self, request):
        return {"version": RequestModel.name}
""")

    with _clear_truss_server_modules(), _change_directory(app_path):
        endpoints = _get_endpoints(app_path)
        mock_request = _make_connected_request()

        async def predict():
            resp = await endpoints.predict(
                model_name="model", request=mock_request, body_raw=b"{}"
            )
            assert resp.status_code == 200, f"predict failed: {resp.body}"
            return json.loads(resp.body)

        result = await predict()
        assert result["version"] == "v1"

        # Update and hot reload
        (request_dir / "schema.py").write_text('class RequestModel:\n    name = "v2"\n')
        resp = endpoints.hot_reload(mock_request)
        assert resp == {"msg": "Hot reload complete"}

        result = await predict()
        assert result["version"] == "v2"


@pytest.mark.anyio
async def test_hot_reload_endpoint(app_path):
    # Tests the HTTP endpoint layer: successful hot reload changes predict
    # output, and a syntax error returns 422 while old predict still works.
    model_file = app_path / "model" / "model.py"

    original_model = """\
class Model:
    def __init__(self, **kwargs):
        self.load_count = 0
        self.predict_count = 0

    def load(self):
        self.load_count += 1

    def predict(self, request):
        self.predict_count += 1
        return {"version": "v1", "load_count": self.load_count, "predict_count": self.predict_count}
"""
    model_file.write_text(original_model)

    with _clear_truss_server_modules(), _change_directory(app_path):
        endpoints = _get_endpoints(app_path)
        mock_request = _make_connected_request()

        async def predict():
            resp = await endpoints.predict(
                model_name="model", request=mock_request, body_raw=b"{}"
            )
            assert resp.status_code == 200, f"predict failed: {resp.body}"
            return json.loads(resp.body)

        result = await predict()
        assert result["version"] == "v1"
        assert result["load_count"] == 1
        assert result["predict_count"] == 1

        # Hot reload with new code
        model_file.write_text("""\
class Model:
    def predict(self, request):
        self.predict_count += 1
        return {"version": "v2", "load_count": self.load_count, "predict_count": self.predict_count}
""")
        resp = endpoints.hot_reload(mock_request)
        assert resp == {"msg": "Hot reload complete"}

        result = await predict()
        assert result["version"] == "v2"
        assert result["load_count"] == 1
        assert result["predict_count"] == 2

        # Hot reload with syntax error (missing colon) returns 422
        model_file.write_text("class Model:\n    def predict(self, request)\n")
        resp = endpoints.hot_reload(mock_request)
        assert resp.status_code == 422
        assert "SyntaxError" in resp.body.decode()

        # Old predict still works with preserved state
        result = await predict()
        assert result["version"] == "v2"
        assert result["predict_count"] == 3


def _is_server_listening(port):
    # Connect-based check: only an active listener counts, so lingering
    # TIME_WAIT sockets from a just-terminated server don't flake the test.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        return s.connect_ex(("localhost", port)) == 0


def _wait_for(predicate, timeout_sec=30.0, poll_sec=0.5):
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(poll_sec)
    return predicate()
