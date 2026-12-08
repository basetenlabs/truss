import asyncio
import gzip
import sys
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
from fastapi import FastAPI, WebSocket
from httpx import AsyncByteStream, AsyncClient, Response
from httpx_ws import AsyncWebSocketSession
from httpx_ws import _exceptions as httpx_ws_exceptions
from wsproto.events import BytesMessage, TextMessage

from truss.tests.templates.control.control.conftest import setup_control_imports

setup_control_imports()

from truss.templates.control.control import endpoints
from truss.templates.control.control.endpoints import WS_MAX_MSG_SZ_BYTES, proxy_ws


@pytest.fixture
def app():
    app = FastAPI()
    app.state.proxy_client = AsyncClient(base_url="http://localhost:8080")
    app.state.logger = MagicMock()
    return app


@pytest.fixture
def client_ws(app):
    ws = WebSocket({"type": "websocket", "app": app}, None, None)  # type: ignore
    ws.receive = AsyncMock()
    ws.send_text = AsyncMock()
    ws.send_bytes = AsyncMock()
    ws.accept = AsyncMock()
    ws.close = AsyncMock()
    return ws


@pytest.mark.skipif(
    sys.version_info < (3, 11),
    reason="websocket proxy uses asyncio.TaskGroup/ExceptionGroup, only available on Python 3.11+",
)
@pytest.mark.asyncio
async def test_proxy_ws_bidirectional_messaging(client_ws):
    client_queue = asyncio.Queue()
    client_ws.receive = client_queue.get

    server_queue = asyncio.Queue()
    mock_server_ws = AsyncMock(spec=AsyncWebSocketSession)
    mock_server_ws.receive = server_queue.get
    mock_server_ws.__aenter__.return_value = mock_server_ws
    mock_server_ws.__aexit__.return_value = None

    client_queue.put_nowait({"type": "websocket.receive", "text": "msg1"})
    client_queue.put_nowait({"type": "websocket.receive", "text": "msg2"})
    server_queue.put_nowait(TextMessage(data="response1"))
    server_queue.put_nowait(TextMessage(data="response2"))

    with patch(
        "truss.templates.control.control.endpoints.aconnect_ws",
        return_value=mock_server_ws,
    ) as mock_connect:
        proxy_task = asyncio.create_task(proxy_ws(client_ws))
        client_queue.put_nowait(
            {"type": "websocket.disconnect", "code": 1002, "reason": "test-closure"}
        )

        await proxy_task

    mock_connect.assert_called_once_with(
        "/v1/websocket",
        client_ws.app.state.proxy_client,
        max_message_size_bytes=WS_MAX_MSG_SZ_BYTES,
    )
    assert mock_server_ws.send_text.call_count == 2
    assert mock_server_ws.send_text.call_args_list == [(("msg1",),), (("msg2",),)]
    assert client_ws.send_text.call_count == 2
    assert client_ws.send_text.call_args_list == [(("response1",),), (("response2",),)]

    assert mock_server_ws.close.call_args_list[0] == call(1002, "test-closure")
    client_ws.close.assert_called()


@pytest.mark.skipif(
    sys.version_info < (3, 11),
    reason="websocket proxy uses asyncio.TaskGroup/ExceptionGroup, only available on Python 3.11+",
)
@pytest.mark.asyncio
async def test_proxy_ws_binary_message(client_ws):
    test_bytes = b"binary data"
    client_ws.receive.side_effect = [
        {"type": "websocket.receive", "bytes": test_bytes},
        {"type": "websocket.disconnect"},
    ]

    mock_server_ws = AsyncMock(spec=AsyncWebSocketSession)
    mock_server_ws.receive.side_effect = [
        BytesMessage(data=b"binary response"),
        None,  # server closing connection
    ]
    mock_server_ws.__aenter__.return_value = mock_server_ws
    mock_server_ws.__aexit__.return_value = None

    with patch(
        "truss.templates.control.control.endpoints.aconnect_ws",
        return_value=mock_server_ws,
    ):
        await proxy_ws(client_ws)

    # Verify interactions
    client_ws.accept.assert_called_once()
    mock_server_ws.send_bytes.assert_called_once_with(test_bytes)
    client_ws.send_bytes.assert_called_once_with(b"binary response")
    client_ws.close.assert_called_once()


@pytest.mark.asyncio
async def test_proxy_ws_closes_client_upon_server_connection_error(client_ws):
    with patch(
        "truss.templates.control.control.endpoints.aconnect_ws",
        side_effect=httpx_ws_exceptions.WebSocketUpgradeError(
            Response(status_code=503)
        ),
    ):
        await proxy_ws(client_ws)

    client_ws.close.assert_called_once()
    assert client_ws.app.state.logger.warning.called


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_proxy_stream_preserves_encoded_bytes_and_closes(cancel):
    block = asyncio.Event()
    first = asyncio.Event()
    closed = asyncio.Event()
    frame = gzip.compress(b"hello")

    class Upstream(AsyncByteStream):
        async def __aiter__(self):
            yield frame[:4]
            await block.wait()
            yield frame[4:]

        async def aclose(self):
            closed.set()

    upstream = Response(
        202,
        stream=Upstream(),
        headers=[
            ("Content-Encoding", "gzip"),
            ("Set-Cookie", "a=1"),
            ("Set-Cookie", "b=2"),
            ("Connection", "X-Local"),
            ("X-Local", "private"),
        ],
    )
    proxy = endpoints._ProxyResponse(upstream)
    slot = endpoints.BoundedSemaphore(1)
    assert slot.acquire(blocking=False)
    proxy.request_slot = slot
    messages = []

    async def send(message):
        messages.append(message)
        if message.get("body"):
            first.set()

    async def receive():
        await asyncio.Event().wait()

    task = asyncio.create_task(
        proxy({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)
    )
    await asyncio.wait_for(first.wait(), 2)
    assert not slot.acquire(blocking=False)
    assert messages[0]["status"] == 202
    assert messages[0]["headers"] == [
        (b"content-encoding", b"gzip"),
        (b"set-cookie", b"a=1"),
        (b"set-cookie", b"b=2"),
    ]
    assert messages[1]["body"] == frame[:4]
    if cancel:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        block.set()
        await asyncio.wait_for(task, 2)
        assert b"".join(m.get("body", b"") for m in messages) == frame
    assert closed.is_set()
    assert slot.acquire(blocking=False)


@pytest.mark.asyncio
async def test_proxy_request_limit_precedes_forwarding(app, monkeypatch):
    monkeypatch.setenv("TRUSS_ENABLE_REQUEST_DECOMPRESSION", "1")
    monkeypatch.setattr(endpoints, "_MAX_COMPRESSED_REQUEST_BYTES", 7)
    chunks = iter((b"test", b"data"))

    async def receive():
        return {"type": "http.request", "body": next(chunks), "more_body": True}

    req = endpoints.Request(
        {
            "type": "http",
            "app": app,
            "method": "POST",
            "scheme": "http",
            "server": ("local", 80),
            "path": "/predict",
            "query_string": b"",
            "headers": [(b"content-encoding", b"gzip")],
        },
        receive,
    )
    app.state.inference_server_process_controller = MagicMock()
    response = await endpoints.proxy_http(req)
    assert response.status_code == 413
