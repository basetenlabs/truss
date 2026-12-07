from typing import Optional

import zstandard
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send


def _header_tokens(headers: Headers, name: str) -> set[str]:
    return {
        token.strip().lower()
        for value in headers.getlist(name)
        for token in value.split(",")
    }


def _accepts_zstd(headers: Headers) -> bool:
    quality: dict[str, float] = {}
    for token in _header_tokens(headers, "accept-encoding"):
        coding, _, parameter = token.partition(";")
        coding = coding.strip()
        if coding not in ("zstd", "identity"):
            continue
        weight = 1.0
        if parameter:
            name, _, value = parameter.partition("=")
            try:
                weight = float(value) if name.strip() == "q" else 0.0
            except ValueError:
                weight = 0.0
        if not 0.0 <= weight <= 1.0:
            weight = 0.0
        quality[coding] = min(quality.get(coding, 1.0), weight)

    zstd_weight = quality.get("zstd", 0.0)
    return zstd_weight > 0 and zstd_weight >= quality.get("identity", 0.0)


def _can_encode_response(message: Message) -> bool:
    headers = Headers(raw=message.get("headers", []))
    media_type = headers.get("content-type", "").partition(";")[0].strip().lower()
    return (
        message["status"] >= 200
        and message["status"] not in (204, 205, 206, 304)
        and media_type != "text/event-stream"
        and not any(
            name in headers
            for name in (
                "content-encoding",
                "content-range",
                "etag",
                "content-md5",
                "content-digest",
                "repr-digest",
            )
        )
        and "no-transform" not in _header_tokens(headers, "cache-control")
    )


class ZstdMiddleware:
    """Compress buffered HTTP responses for clients that advertise zstd."""

    def __init__(self, app: ASGIApp, minimum_size: int = 1024) -> None:
        self.app = app
        self.minimum_size = minimum_size

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] == "HEAD":
            await self.app(scope, receive, send)
            return

        start: Optional[Message] = None

        async def send_response(message: Message) -> None:
            nonlocal start
            if message["type"] == "http.response.start" and _can_encode_response(
                message
            ):
                start = message
                return

            if start is not None:
                if message["type"] == "http.response.body" and not message.get(
                    "more_body", False
                ):
                    message = await self._encode_body(scope, start, message)
                await send(start)
                start = None
            await send(message)

        await self.app(scope, receive, send_response)

    async def _encode_body(
        self, scope: Scope, start: Message, message: Message
    ) -> Message:
        body = message.get("body", b"")
        if len(body) < self.minimum_size:
            return message

        headers = MutableHeaders(scope=start)
        vary = _header_tokens(headers, "vary")
        if "accept-encoding" not in vary and "*" not in vary:
            headers.append("Vary", "Accept-Encoding")
        if not _accepts_zstd(Headers(scope=scope)):
            return message

        compressor = zstandard.ZstdCompressor(level=1)
        if len(body) >= 64 * 1024:
            compressed = await run_in_threadpool(compressor.compress, body)
        else:
            compressed = compressor.compress(body)
        if len(compressed) >= len(body):
            return message

        headers["Content-Encoding"] = "zstd"
        headers["Content-Length"] = str(len(compressed))
        return {**message, "body": compressed}
