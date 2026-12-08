import os
import random
import signal
import socket
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing import Process
from multiprocessing.pool import ThreadPool
from pathlib import Path
from typing import Callable

import psutil
import pytest
import requests
import websockets
from prometheus_client.parser import text_string_to_metric_families

PATCH_PING_MAX_DELAY_SECS = 3
# Child-process cleanup can take 30 seconds before the inference server stops.
CONTROL_SERVER_TERMINATION_TIMEOUT_SECS = 45


def _start_truss_server(
    stdout_capture_file_path: str,
    truss_control_container_fs: Path,
    with_patch_ping_flow: bool,
    patch_ping_server_port: int,
    ctrl_port: int,
    inf_port: int,
):
    """Module-level function to avoid pickling issues with multiprocessing."""
    if with_patch_ping_flow:
        os.environ["PATCH_PING_URL_TRUSS"] = (
            f"http://localhost:{patch_ping_server_port}"
        )
    sys.stdout = open(stdout_capture_file_path, "w")

    # NB(nikhil): Insert paths at the beginning to ensure we search there first.
    app_path = truss_control_container_fs / "app"
    sys.path.insert(0, str(app_path))
    control_path = truss_control_container_fs / "control" / "control"
    sys.path.insert(0, str(control_path))

    from server import ControlServer

    control_server = ControlServer(
        python_executable_path=sys.executable,
        inf_serv_home=str(app_path),
        control_server_port=ctrl_port,
        inference_server_port=inf_port,
    )
    control_server.run()


def _start_patch_ping_server(patch_ping_server_port: int):
    """Module-level function to avoid pickling issues with multiprocessing."""
    import json
    import random
    import time
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            time.sleep(random.uniform(0, PATCH_PING_MAX_DELAY_SECS))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(bytes(json.dumps({"is_current": True}), encoding="utf-8"))

    httpd = HTTPServer(("localhost", patch_ping_server_port), Handler)
    httpd.serve_forever()


@dataclass
class ControlServerDetails:
    control_server_process: Process
    control_server_port: int = 10123
    inference_server_port: int = 10124


@pytest.fixture
def control_server(truss_control_container_fs):
    with _configured_control_server(truss_control_container_fs) as server:
        yield server


@pytest.mark.integration
def test_truss_control_server_termination(control_server: ControlServerDetails):
    # Port should have been taken up by the servers
    proc_id = control_server.control_server_process.pid
    assert not _is_port_available(control_server.control_server_port)
    assert not _is_port_available(control_server.inference_server_port)

    os.kill(proc_id, signal.SIGTERM)
    control_server.control_server_process.join(
        timeout=CONTROL_SERVER_TERMINATION_TIMEOUT_SECS
    )
    assert not control_server.control_server_process.is_alive()
    assert _process_tree_is_dead(proc_id)


@pytest.mark.integration
def test_truss_control_server_predict_delays(control_server: ControlServerDetails):
    # Patch to identity code
    identity_model_code = """
class Model:
    def predict(self, model_input):
        return model_input
"""

    ctrl_url = f"http://localhost:{control_server.control_server_port}"
    _patch(identity_model_code, control_server)

    # run predictions and verify
    num_requests = 100

    def predict(inp):
        time.sleep(random.uniform(0, 0.5))
        resp = requests.post(f"{ctrl_url}/v1/models/model:predict", json=inp)
        return resp.json()

    with ThreadPool(10) as p:
        inputs = list(range(0, num_requests))
        predictions = p.map(predict, inputs)
        assert predictions == inputs


@pytest.mark.integration
@pytest.mark.parametrize(
    ("decompress", "compress"),
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["off", "request-only", "response-only", "both"],
)
def test_compression_at_inference_and_live_reload(
    truss_control_container_fs, monkeypatch, decompress, compress
):
    monkeypatch.setenv("TRUSS_ENABLE_REQUEST_DECOMPRESSION", str(decompress))
    monkeypatch.setenv("TRUSS_ENABLE_RESPONSE_COMPRESSION", str(compress))
    body = b"\x8b\x00\x80{}\x03" if decompress else b"{}"  # Brotli or plain JSON.
    with _configured_control_server(truss_control_container_fs) as server:
        for port in (server.control_server_port, server.inference_server_port):
            response = requests.post(
                f"http://localhost:{port}/v1/models/model:predict",
                headers={
                    "Content-Encoding": "br",
                    "Content-Type": "application/json",
                    "Accept-Encoding": "gzip, identity;q=0",
                },
                data=body,
                timeout=30,
            )
            assert response.status_code == 200
            assert response.json() == {"predictions": []}
            assert response.headers.get("content-encoding") == (
                "gzip" if compress else None
            )


@pytest.mark.integration
def test_truss_control_server_stream(control_server: ControlServerDetails):
    # Patch to identity code
    stream_model_code = """
class Model:
    def predict(self, model_input):
        def inner():
            for i in range(5):
                yield str(i)
        return inner()
"""

    ctrl_url = f"http://localhost:{control_server.control_server_port}"
    _patch(stream_model_code, control_server)

    resp = requests.post(f"{ctrl_url}/v1/models/model:predict", json={}, stream=True)
    assert resp.headers.get("transfer-encoding") == "chunked"
    assert resp.content == "01234".encode("utf-8")


@pytest.mark.integration
def test_sse_first_event_with_compression(
    truss_control_container_fs, monkeypatch, tmp_path
):
    monkeypatch.setenv("TRUSS_ENABLE_RESPONSE_COMPRESSION", "1")
    gate = tmp_path / "resume_stream"
    closed = tmp_path / "stream_closed"
    model = f"""
import asyncio
from pathlib import Path
from fastapi.responses import StreamingResponse

class Model:
    def predict(self, model_input):
        async def events():
            try:
                yield b"data: first\\n\\n"
                while not Path({str(gate)!r}).exists():
                    await asyncio.sleep(0.01)
                yield b"data: last\\n\\n"
            finally:
                if model_input.get("watch_close"):
                    Path({str(closed)!r}).touch()
        return StreamingResponse(events(), status_code=201, media_type="text/event-stream",
                                 headers={{"Content-Length": "25"}})
"""
    with _configured_control_server(truss_control_container_fs) as server:
        _patch(model, server)
        for port in (server.control_server_port, server.inference_server_port):
            gate.unlink(missing_ok=True)
            try:
                with requests.post(
                    f"http://localhost:{port}/v1/models/model:predict",
                    json={},
                    headers={"Accept-Encoding": "br"},
                    stream=True,
                    timeout=8,
                ) as response:
                    assert response.status_code == 201
                    assert response.headers["content-type"].startswith(
                        "text/event-stream"
                    )
                    assert "content-encoding" not in response.headers
                    lines = response.iter_lines(chunk_size=1)
                    assert next(lines) == b"data: first"
                    gate.touch()
                    assert list(lines) == [b"", b"data: last", b""]
            finally:
                gate.touch()

        gate.unlink()
        try:
            with requests.post(
                f"http://localhost:{server.control_server_port}/v1/models/model:predict",
                json={"watch_close": True},
                headers={"Accept-Encoding": "br"},
                stream=True,
                timeout=8,
            ) as response:
                assert next(response.iter_lines(chunk_size=1)) == b"data: first"
            deadline = time.monotonic() + 5
            while not closed.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert closed.exists(), (
                "client disconnect did not close the model generator"
            )
        finally:
            gate.touch()


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.skipif(
    sys.version_info < (3, 11), reason="Control-server WebSockets require Python 3.11+"
)
async def test_truss_control_server_text_websocket(
    control_server: ControlServerDetails,
):
    ws_model_code = """
import fastapi

class Model:
    async def websocket(self, websocket: fastapi.WebSocket):
        try:
            while True:
                text = await websocket.receive_text()
                await websocket.send_text(text + " pong")
        except fastapi.WebSocketDisconnect:
            pass
"""

    ctrl_url = f"ws://localhost:{control_server.control_server_port}"
    _patch(ws_model_code, control_server)

    async with websockets.connect(f"{ctrl_url}/v1/websocket") as websocket:
        await websocket.send("hello")
        response = await websocket.recv()
        assert response == "hello pong"

        await websocket.send("world")
        response = await websocket.recv()
        assert response == "world pong"


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.skipif(
    sys.version_info < (3, 11), reason="Control-server WebSockets require Python 3.11+"
)
async def test_truss_control_server_binary_websocket(
    control_server: ControlServerDetails,
):
    ws_model_code = """
import fastapi

class Model:
    async def websocket(self, websocket: fastapi.WebSocket):
        try:
            while True:
                text = await websocket.receive_bytes()
                await websocket.send_bytes(text + b" pong")
        except fastapi.WebSocketDisconnect:
            pass
"""

    ctrl_url = f"ws://localhost:{control_server.control_server_port}"
    _patch(ws_model_code, control_server)

    async with websockets.connect(f"{ctrl_url}/v1/websocket") as websocket:
        await websocket.send(b"hello")
        response = await websocket.recv()
        assert response == b"hello pong"

        await websocket.send(b"world")
        response = await websocket.recv()
        assert response == b"world pong"


@pytest.mark.integration
def test_truss_control_server_health_check(control_server: ControlServerDetails):
    ctrl_url = f"http://localhost:{control_server.control_server_port}"
    resp = requests.get(f"{ctrl_url}/v1/models/model")
    assert resp.status_code == 200
    assert resp.json() == {}


@pytest.mark.integration
def test_instrument_metrics(control_server: ControlServerDetails):
    metrics_model_code = """
from prometheus_client import Counter
class Model:
    def __init__(self):
        self.counter = Counter('my_really_cool_metric', 'my really cool metric description')
    def predict(self, model_input):
        self.counter.inc(10)
        return model_input
"""

    ctrl_url = f"http://localhost:{control_server.control_server_port}"
    _patch(metrics_model_code, control_server)
    requests.post(f"{ctrl_url}/v1/models/model:predict", json={})
    requests.post(f"{ctrl_url}/v1/models/model:predict", json={})
    resp = requests.get(f"{ctrl_url}/metrics")
    assert resp.status_code == 200
    metric_names = [family.name for family in text_string_to_metric_families(resp.text)]
    assert metric_names == ["my_really_cool_metric"]
    assert "my_really_cool_metric_total 20.0" in resp.text


@pytest.mark.integration
def test_truss_control_server_patch_ping_delays(truss_control_container_fs: Path):
    for _ in range(10):
        with _configured_control_server(
            truss_control_container_fs, with_patch_ping_flow=True
        ) as control_server:
            # Account for patch ping delays
            time.sleep(PATCH_PING_MAX_DELAY_SECS)
            # Port should have been taken up by the servers
            proc_id = control_server.control_server_process.pid
            _assert_with_retry(
                lambda: not _is_port_available(control_server.control_server_port),
                "control server port is still available",
            )
            _assert_with_retry(
                lambda: not _is_port_available(control_server.inference_server_port),
                "inference server port is still available",
            )

            os.kill(proc_id, signal.SIGTERM)
            control_server.control_server_process.join(
                timeout=CONTROL_SERVER_TERMINATION_TIMEOUT_SECS
            )
            # Control server process tree should be dead
            assert not control_server.control_server_process.is_alive()
            assert _process_tree_is_dead(proc_id)


def _assert_with_retry(
    pred: Callable[[], bool],
    msg: str,
    retry_interval_secs: float = 0.5,
    retry_count: int = 60,
):
    for _ in range(0, retry_count):
        if pred():
            return
        time.sleep(retry_interval_secs)
    assert False, msg


def _is_port_available(port):
    try:
        # Try to bind to the given port
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("localhost", port))
            return True
    except socket.error:
        # Port is already in use
        return False


def _kill_process_tree(pid: int):
    try:
        proc = psutil.Process(pid)
        for child_proc in proc.children(recursive=True):
            child_proc.kill()
        proc.kill()
    except psutil.NoSuchProcess:
        pass


def _process_tree_is_dead(pid: int):
    try:
        proc = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return True

    if proc.is_running():
        return False
    for child_proc in proc.children(recursive=True):
        if child_proc.is_running():
            return False
    return True


@contextmanager
def _configured_control_server(
    truss_control_container_fs: Path, with_patch_ping_flow: bool = False
):
    # Pick random ports to reduce reuse, port release may take time
    # which can interfere with tests
    ctrl_port = random.randint(10000, 11000)
    inf_port = ctrl_port + 1
    patch_ping_server_port = ctrl_port + 2

    stdout_capture_file = tempfile.NamedTemporaryFile()
    subproc = Process(
        target=_start_truss_server,
        args=(
            stdout_capture_file.name,
            truss_control_container_fs,
            with_patch_ping_flow,
            patch_ping_server_port,
            ctrl_port,
            inf_port,
        ),
    )
    subproc.start()
    proc_id = subproc.pid
    if with_patch_ping_flow:
        patch_ping_server_proc = Process(
            target=_start_patch_ping_server, args=(patch_ping_server_port,)
        )
        patch_ping_server_proc.start()
    try:
        time.sleep(2.0)
        # Port should have been taken up by truss server
        yield ControlServerDetails(
            control_server_process=subproc,
            control_server_port=ctrl_port,
            inference_server_port=inf_port,
        )
    finally:
        if with_patch_ping_flow:
            patch_ping_server_proc.kill()
        # Print on purpose for help with debugging, otherwise hard to know what's going on
        print(Path(stdout_capture_file.name).read_text())
        _kill_process_tree(proc_id)


def _patch(model_code: str, control_server: ControlServerDetails):
    ctrl_url = f"http://localhost:{control_server.control_server_port}"
    resp = requests.get(f"{ctrl_url}/control/truss_hash")
    truss_hash = resp.json()["result"]

    resp = requests.post(
        f"{ctrl_url}/control/patch",
        json={
            "hash": "dummy",
            "prev_hash": truss_hash,
            "patches": [
                {
                    "type": "model_code",
                    "body": {
                        "action": "UPDATE",
                        "path": "model.py",
                        "content": model_code,
                    },
                }
            ],
        },
    )
    resp.raise_for_status()
