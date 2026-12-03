"""Exercise the async batch iterator against a local HTTP server."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import anyio
import pytest
from baseten_performance_client import PerformanceClient


@pytest.fixture
def batch_server():
    slow_started = threading.Event()
    release_slow = threading.Event()
    slow_disconnected = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            index = json.loads(self.rfile.read(int(self.headers["Content-Length"])))[
                "id"
            ]
            body = json.dumps({"id": index}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Result", str(index))
            self.end_headers()
            if index == 0:
                slow_started.set()
                release_slow.wait(5)
            elif index == 2:
                slow_started.set()
                self.connection.settimeout(5)
                try:
                    if self.connection.recv(1) == b"":
                        slow_disconnected.set()
                except ConnectionResetError:
                    slow_disconnected.set()
                except TimeoutError:
                    pass
                return
            else:
                slow_started.wait(5)
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        client = PerformanceClient(f"http://127.0.0.1:{server.server_port}", "test-key")
        try:
            yield client, release_slow, slow_disconnected
        finally:
            release_slow.set()
            server.shutdown()
            worker.join()


@pytest.mark.anyio
async def test_batch_post_yields_before_earlier_response(batch_server):
    client, release_slow, _ = batch_server
    batch = client.async_batch_post_as_completed(
        "/echo", [b'{"id": 0}', {"id": 1}], raw_bytes=True
    )
    with anyio.fail_after(3):
        try:
            first = await batch.__anext__()
            assert first.index == 1
            assert isinstance(first.data, bytes)
            assert json.loads(first.data) == {"id": 1}
            assert first.response_headers["x-result"] == "1"
            assert first.duration >= 0
            release_slow.set()
            assert [item.index async for item in batch] == [0]
        finally:
            await batch.aclose()


@pytest.mark.anyio
async def test_closing_batch_iterator_aborts_pending_request(batch_server):
    client, _, slow_disconnected = batch_server
    batch = client.async_batch_post_as_completed("/echo", [{"id": 2}, {"id": 1}])
    with anyio.fail_after(3):
        try:
            assert (await batch.__anext__()).index == 1
        finally:
            await batch.aclose()
        assert await anyio.to_thread.run_sync(slow_disconnected.wait, 2)
        assert [item async for item in batch] == []
