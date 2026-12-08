import asyncio
import logging
import os
from threading import BoundedSemaphore
from typing import Any, Callable, Optional, Protocol

import httpx
from anyio import CancelScope
from fastapi import APIRouter, WebSocket
from fastapi.responses import JSONResponse, StreamingResponse
from helpers.errors import ModelLoadFailed, ModelNotReady, PatchFailedRecoverable
from httpx_ws import AsyncWebSocketSession, WebSocketDisconnect, aconnect_ws
from httpx_ws import _exceptions as httpx_ws_exceptions
from starlette.requests import ClientDisconnect, Request
from starlette.responses import Response
from starlette.websockets import WebSocketDisconnect as StartletteWebSocketDisconnect
from tenacity import RetryCallState, Retrying, retry_if_exception_type, wait_fixed
from wsproto.events import BytesMessage, TextMessage

INFERENCE_SERVER_START_WAIT_SECS = 60
BASE_RETRY_EXCEPTIONS = (
    retry_if_exception_type(httpx.ConnectError)
    | retry_if_exception_type(httpx.RemoteProtocolError)
    | retry_if_exception_type(httpx.ReadError)
    | retry_if_exception_type(httpx.ReadTimeout)
    | retry_if_exception_type(httpx.ConnectTimeout)
    | retry_if_exception_type(ModelNotReady)
)

control_app = APIRouter()

WEBSOCKET_NORMAL_CLOSURE_CODE = 1000
WEBSOCKET_SERVER_ERROR_CODE = 1011
# uvicorn default is 16MiB; httpx-ws receive default is 64KiB.
WS_MAX_MSG_SZ_BYTES = 100 * (1 << 20)


class CloseableWebsocket(Protocol):
    async def close(
        self, code: int = WEBSOCKET_NORMAL_CLOSURE_CODE, reason: Optional[str] = None
    ) -> None: ...


@control_app.get("/")
def index():
    return {}


_COMPRESSED_REQUEST_SLOTS = BoundedSemaphore(16)
_MAX_COMPRESSED_REQUEST_BYTES = 100 * 1024 * 1024
_HOP_BY_HOP = {
    b"connection",
    b"keep-alive",
    b"proxy-authenticate",
    b"proxy-authorization",
    b"proxy-connection",
    b"te",
    b"trailer",
    b"transfer-encoding",
    b"upgrade",
}


def _forward_headers(headers):
    excluded = _HOP_BY_HOP.union(
        token.strip().lower()
        for name, value in headers
        if name.lower() == b"connection"
        for token in value.split(b",")
    )
    return [
        (name.lower(), value) for name, value in headers if name.lower() not in excluded
    ]


class _ProxyResponse(StreamingResponse):
    request_slot: Optional[BoundedSemaphore] = None

    def __init__(self, upstream: httpx.Response):
        self.upstream = upstream
        # The readiness check can already have read a small identity response.
        content = (
            upstream.aiter_bytes()
            if upstream.is_stream_consumed
            else upstream.aiter_raw()
        )
        super().__init__(content, status_code=upstream.status_code)
        self.raw_headers = _forward_headers(upstream.headers.raw)

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                await _close_proxy_response(self.upstream)
            finally:
                if self.request_slot is not None:
                    self.request_slot.release()


async def _close_proxy_response(response: httpx.Response) -> None:
    with CancelScope(shield=True):
        await response.aclose()


async def proxy_http(request: Request):
    codings = request.headers.getlist("content-encoding")
    bounded = (
        bool(codings)
        and not (len(codings) == 1 and codings[0].strip().lower() == "identity")
        and os.getenv("TRUSS_ENABLE_REQUEST_DECOMPRESSION", "").strip().lower()
        in {"1", "true"}
    )
    if bounded and not _COMPRESSED_REQUEST_SLOTS.acquire(blocking=False):
        return Response(status_code=503)
    try:
        response = await _proxy_http(request, bounded)
        if bounded and isinstance(response, _ProxyResponse):
            response.request_slot = _COMPRESSED_REQUEST_SLOTS
            bounded = False
        return response
    finally:
        if bounded:
            _COMPRESSED_REQUEST_SLOTS.release()


async def _proxy_http(request: Request, bounded: bool):
    inference_server_process_controller = (
        request.app.state.inference_server_process_controller
    )
    client: httpx.AsyncClient = request.app.state.proxy_client

    path = _reroute_if_health_check(request.url.path)
    url = httpx.URL(path=path, query=request.url.query.encode("utf-8"))

    # 2 min connect timeouts, no timeout for requests.
    # We don't want requests to fail due to timeout on the proxy
    timeout = httpx.Timeout(None, connect=2 * 60.0)
    try:
        if bounded:
            buffered = bytearray()
            async for chunk in request.stream():
                if len(chunk) > _MAX_COMPRESSED_REQUEST_BYTES - len(buffered):
                    return Response(status_code=413)
                buffered.extend(chunk)
            request_body = bytes(buffered)
            del buffered
        else:
            request_body = await request.body()
    except ClientDisconnect:
        # If the client disconnects, we don't need to proxy the request
        return Response(status_code=499)

    headers = _forward_headers(request.headers.raw)
    inf_serv_req = client.build_request(
        request.method, url, headers=headers, content=request_body, timeout=timeout
    )
    if not any(name == b"accept-encoding" for name, _ in headers):
        inf_serv_req.headers.pop("accept-encoding", None)

    # Wait a bit for inference server to start
    for attempt in inference_retries():
        with attempt:
            try:
                if inference_server_process_controller.is_inference_server_intentionally_stopped():
                    raise ModelLoadFailed("Model load failed")
                resp = await client.send(inf_serv_req, stream=True)

                try:
                    model_not_ready = await _is_model_not_ready(resp)
                except BaseException:
                    await _close_proxy_response(resp)
                    raise
                if model_not_ready:
                    # If this is a health check request, don't raise an error so that a stack
                    # trace isn't logged upon deploying a model with a long load time.
                    if _is_health_check(path):
                        return JSONResponse(
                            "The server is live, but the model has not completed loading.",
                            status_code=503,
                        )
                    raise ModelNotReady(
                        "The server is live, but the model has not completed loading."
                    )
            except (httpx.RemoteProtocolError, httpx.ConnectError) as exp:
                # This check is a bit expensive so we don't do it before every request, we
                # do it only if request fails with connection error. If the inference server
                # process is running then we continue waiting for it to start (by retrying),
                # otherwise we bail.
                if (
                    inference_server_process_controller.inference_server_ever_started()
                    and not inference_server_process_controller.is_inference_server_running()
                ):
                    error_msg = (
                        "It appears your model has stopped running. This often means' \
                        ' it crashed and may need a fix to get it running again."
                    )
                    return JSONResponse(error_msg, 503)
                raise exp

    return _ProxyResponse(resp)


def inference_retries(
    retry_condition: Callable[[RetryCallState], bool] = BASE_RETRY_EXCEPTIONS,
):
    yield from Retrying(
        retry=retry_condition,
        stop=_custom_stop_strategy,
        wait=wait_fixed(1),
        reraise=True,
    )


async def _safe_close_ws(
    ws: CloseableWebsocket,
    logger: logging.Logger,
    code: int,
    reason: Optional[str] = None,
):
    try:
        await ws.close(code, reason)
    except RuntimeError as close_error:
        logger.debug(f"Duplicate close of websocket: `{close_error}`.")


async def forward_to_server(
    client_ws: WebSocket, server_ws: AsyncWebSocketSession
) -> None:
    while True:
        message = await client_ws.receive()
        if message.get("type") == "websocket.disconnect":
            raise StartletteWebSocketDisconnect(
                message.get("code", 1000), message.get("reason")
            )
        if "text" in message:
            await server_ws.send_text(message["text"])
        elif "bytes" in message:
            await server_ws.send_bytes(message["bytes"])


async def forward_to_client(client_ws: WebSocket, server_ws: AsyncWebSocketSession):
    while True:
        message = await server_ws.receive()
        if isinstance(message, TextMessage):
            await client_ws.send_text(message.data)
        elif isinstance(message, BytesMessage):
            await client_ws.send_bytes(message.data)


# NB(nikhil): _handle_websocket_forwarding uses some py311 specific syntax, but in newer
# versions of truss we're guaranteed to be running the control server with at least that version.
async def _handle_websocket_forwarding(
    client_ws: WebSocket, server_ws: AsyncWebSocketSession
):
    logger = client_ws.app.state.logger
    try:
        async with asyncio.TaskGroup() as tg:  # type: ignore[attr-defined]
            tg.create_task(forward_to_client(client_ws, server_ws))
            tg.create_task(forward_to_server(client_ws, server_ws))
    except ExceptionGroup as eg:  # type: ignore[name-defined] # noqa: F821
        # NB(nikhil): The first websocket proxy method to raise an error will
        # be surfaced here, and that contains the information we want to forward to the
        # other websocket. Further errors might raise as a result of cancellation, but we
        # can safely ignore those.
        exc = eg.exceptions[0]
        if isinstance(exc, WebSocketDisconnect):
            await _safe_close_ws(client_ws, logger, exc.code, exc.reason)
        elif isinstance(exc, StartletteWebSocketDisconnect):
            await _safe_close_ws(server_ws, logger, exc.code, exc.reason)
        else:
            logger.warning(f"Ungraceful websocket close: {exc}")
    finally:
        # NB(nikhil): In most common cases, both websockets would have been successfully
        # closed with applicable codes above, these lines are just a failsafe.
        await _safe_close_ws(client_ws, logger, code=WEBSOCKET_SERVER_ERROR_CODE)
        await _safe_close_ws(server_ws, logger, code=WEBSOCKET_SERVER_ERROR_CODE)


async def _attempt_websocket_proxy(
    client_ws: WebSocket, proxy_client: httpx.AsyncClient, logger
):
    async with aconnect_ws(  # type: ignore[var-annotated]
        "/v1/websocket", proxy_client, max_message_size_bytes=WS_MAX_MSG_SZ_BYTES
    ) as server_ws:
        await client_ws.accept()
        await _handle_websocket_forwarding(client_ws, server_ws)


async def proxy_ws(client_ws: WebSocket):
    proxy_client: httpx.AsyncClient = client_ws.app.state.proxy_client
    logger = client_ws.app.state.logger

    for attempt in inference_retries():
        with attempt:
            try:
                await _attempt_websocket_proxy(client_ws, proxy_client, logger)
            except httpx_ws_exceptions.HTTPXWSException as e:
                logger.warning(f"WebSocket connection rejected: {e}")
                await _safe_close_ws(client_ws, logger, WEBSOCKET_SERVER_ERROR_CODE)
                break


control_app.add_websocket_route("/v1/websocket", proxy_ws)
control_app.add_route("/v1/{path:path}", proxy_http, ["GET", "POST"])
control_app.add_route("/metrics/", proxy_http, ["GET"])


@control_app.post("/control/patch")
async def patch(request: Request) -> dict[str, str]:
    request.app.state.logger.info("Patch request received.")
    patch_request = await request.json()
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(
        None,
        lambda: request.app.state.inference_server_controller.apply_patch(
            patch_request
        ),
    )
    # If all patches have hot_reload set, apply_patch above skipped the
    # process restart, so signal the inference server to reload
    patches = patch_request.get("patches", [])
    if patches and all(p.get("body", {}).get("hot_reload", False) for p in patches):
        client: httpx.AsyncClient = request.app.state.proxy_client
        resp = await client.post("/hot-reload")
        if resp.status_code == 422:
            # User code error (syntax, missing class, etc.) — model is
            # still running with the old code.
            error_msg = resp.json().get("error", "unknown error")
            raise PatchFailedRecoverable(f"Hot reload failed: {error_msg}")
        resp.raise_for_status()
    request.app.state.logger.info("Patch applied successfully")
    return {"msg": "Patch applied successfully"}


@control_app.get("/control/truss_hash")
async def truss_hash(request: Request) -> dict[str, Any]:
    t_hash = request.app.state.inference_server_controller.truss_hash()
    return {"result": t_hash}


@control_app.post("/control/restart_inference_server")
async def restart_inference_server(request: Request) -> dict[str, str]:
    request.app.state.inference_server_controller.restart()

    return {"msg": "Inference server started successfully"}


@control_app.get("/control/has_partially_applied_patch")
async def has_partially_applied_patch(request: Request) -> dict[str, Any]:
    app_has_partially_applied_patch = (
        request.app.state.inference_server_controller.has_partially_applied_patch()
    )
    return {"result": app_has_partially_applied_patch}


@control_app.post("/control/stop_inference_server")
async def stop_inference_server(request: Request) -> dict[str, str]:
    request.app.state.inference_server_controller.stop()
    return {"msg": "Inference server stopped successfully"}


async def _is_model_not_ready(resp: httpx.Response) -> bool:
    # The inference server emits a short, unencoded JSON readiness error.
    if (
        resp.status_code != 503
        or resp.headers.get("content-encoding", "identity").lower() != "identity"
    ):
        return False
    length = resp.headers.get("content-length", "")
    if "transfer-encoding" in resp.headers or not (
        0 < len(length) <= 4
        and length.isascii()
        and length.isdigit()
        and int(length) <= 4096
    ):
        return False
    return b"model is not ready" in await resp.aread()


def _reroute_if_health_check(path: str) -> str:
    """
    Reroutes calls from the Operator to the inference server's health check endpoint (/v1/models/model) to /v1/models/model/loaded instead.
    This is done to avoid running custom health checks when the Operator is checking if the inference server is ready.
    """
    if path == "/v1/models/model":
        path = "/v1/models/model/loaded"
    return path


def _is_health_check(path: str) -> bool:
    """
    Checks if the request path is for the health check endpoint.
    """
    return path == "/v1/models/model/loaded"


def _custom_stop_strategy(retry_state: RetryCallState) -> bool:
    # Stop after 10 attempts for ModelNotReady
    if retry_state.outcome is not None and isinstance(
        retry_state.outcome.exception(), ModelNotReady
    ):
        # Check if the retry limit for ModelNotReady has been reached
        return retry_state.attempt_number >= 10
    # For all other exceptions, stop after INFERENCE_SERVER_START_WAIT_SECS
    seconds_since_start = (
        retry_state.seconds_since_start
        if retry_state.seconds_since_start is not None
        else 0.0
    )
    return seconds_since_start >= INFERENCE_SERVER_START_WAIT_SECS
