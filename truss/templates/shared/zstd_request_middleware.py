from http import HTTPStatus

from pyzstd import DParameter, EndlessZstdDecompressor, ZstdError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

MAX_REQUEST_BODY_BYTES = 100 * 1024 * 1024


def _decompress(data: bytearray, max_body_size: int) -> bytes:
    decoder = EndlessZstdDecompressor(option={DParameter.windowLogMax: 27})
    body = decoder.decompress(data, max_body_size + 1)
    if len(body) <= max_body_size and (not data or not decoder.at_frame_edge):
        raise ZstdError("Incomplete zstd request body")
    return body


class ZstdRequestMiddleware:
    """Decode zstd request bodies before FastAPI parses or forwards them."""

    def __init__(
        self, app: ASGIApp, max_body_size: int = MAX_REQUEST_BODY_BYTES
    ) -> None:
        self.app = app
        self.max_body_size = max_body_size

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        encodings = [
            coding.strip().lower()
            for value in Headers(scope=scope).getlist("content-encoding")
            for coding in value.split(",")
        ]
        if "zstd" not in encodings:
            await self.app(scope, receive, send)
            return
        if encodings != ["zstd"]:
            response = JSONResponse(
                {"detail": "zstd must be the only request content encoding"},
                status_code=HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
            )
            await response(scope, receive, send)
            return

        encoded = bytearray()
        try:
            async for chunk in Request(scope, receive).stream():
                if len(chunk) > self.max_body_size - len(encoded):
                    await self._too_large(scope, receive, send)
                    return
                encoded.extend(chunk)
            body = await run_in_threadpool(_decompress, encoded, self.max_body_size)
        except ClientDisconnect:
            return
        except ZstdError:
            response = JSONResponse(
                {"detail": "Invalid zstd request body"},
                status_code=HTTPStatus.BAD_REQUEST,
            )
            await response(scope, receive, send)
            return

        del encoded
        if len(body) > self.max_body_size:
            await self._too_large(scope, receive, send)
            return

        scope = dict(scope)
        headers = MutableHeaders(scope=scope)
        del headers["content-encoding"]
        del headers["transfer-encoding"]
        headers["content-length"] = str(len(body))

        body_sent = False

        async def receive_body() -> Message:
            nonlocal body_sent
            if body_sent:
                return await receive()
            body_sent = True
            return {"type": "http.request", "body": body, "more_body": False}

        await self.app(scope, receive_body, send)

    async def _too_large(self, scope: Scope, receive: Receive, send: Send) -> None:
        response = JSONResponse(
            {"detail": "zstd request body exceeds the size limit"},
            status_code=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
        )
        await response(scope, receive, send)
