from fastapi import HTTPException
from pyzstd import DParameter, EndlessZstdDecompressor, ZstdError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

MAX_REQUEST_BODY_BYTES = 100 * 1024 * 1024


class ZstdRequestMiddleware:
    def __init__(
        self, app: ASGIApp, max_body_size: int = MAX_REQUEST_BODY_BYTES
    ) -> None:
        self.app = app
        self.max_body_size = max_body_size

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request = Request(scope, receive)
        encodings = [
            coding.strip().lower()
            for value in request.headers.getlist("content-encoding")
            for coding in value.split(",")
        ]
        if "zstd" not in encodings:
            await self.app(scope, receive, send)
            return

        try:
            if encodings != ["zstd"]:
                raise HTTPException(
                    415, "zstd must be the only request content encoding"
                )
            body = await self._decode_request(request)
        except ClientDisconnect:
            return
        except HTTPException as exc:
            await JSONResponse({"detail": exc.detail}, exc.status_code)(
                scope, receive, send
            )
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

    async def _decode_request(self, request: Request) -> bytes:
        encoded = bytearray()
        async for chunk in request.stream():
            if len(encoded) + len(chunk) > self.max_body_size:
                raise HTTPException(413, "zstd request body exceeds the size limit")
            encoded.extend(chunk)

        decoder = EndlessZstdDecompressor(option={DParameter.windowLogMax: 27})
        try:
            body = await run_in_threadpool(
                decoder.decompress, encoded, self.max_body_size + 1
            )
        except ZstdError as exc:
            raise HTTPException(400, "Invalid zstd request body") from exc
        if len(body) > self.max_body_size:
            raise HTTPException(413, "zstd request body exceeds the size limit")
        if not encoded or not decoder.at_frame_edge:
            raise HTTPException(400, "Invalid zstd request body")
        return body
