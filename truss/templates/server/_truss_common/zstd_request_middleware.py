"""Thin adapter around ``starlette-native-compression`` for Truss.

The published package also decodes gzip/brotli request bodies and rejects any
coding other than the configured ones. Truss only opts into zstd request
decompression, so this adapter passes unrelated ``Content-Encoding`` values
through untouched and rejects codings that stack zstd with something else.
"""

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

try:
    from starlette_native_compression import CompressionMiddleware
except ModuleNotFoundError as exc:  # Python < 3.10 does not install this package.
    if exc.name != "starlette_native_compression":
        raise
    CompressionMiddleware = None  # type: ignore[assignment,misc]

ZSTD_REQUEST_DECOMPRESSION_AVAILABLE = CompressionMiddleware is not None
MAX_REQUEST_BODY_BYTES = 100 * 1024 * 1024


def _content_encodings(scope: Scope) -> list[str]:
    headers = Headers(scope=scope)
    return [
        coding.strip().lower()
        for value in headers.getlist("content-encoding")
        for coding in value.split(",")
    ]


class ZstdRequestMiddleware:
    """Decode zstd request bodies and leave other encodings untouched."""

    def __init__(
        self, app: ASGIApp, max_body_size: int = MAX_REQUEST_BODY_BYTES
    ) -> None:
        if CompressionMiddleware is None:  # pragma: no cover - guarded by caller
            raise RuntimeError(
                "starlette-native-compression is required for zstd request "
                "decompression"
            )
        self.app = app
        self._decode = CompressionMiddleware(
            app,
            encodings=("zstd",),
            decompress_requests=True,
            compress_responses=False,
            max_compressed_size=max_body_size,
            max_decoded_size=max_body_size,
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        encodings = _content_encodings(scope)
        if "zstd" not in encodings:
            await self.app(scope, receive, send)
            return

        if encodings != ["zstd"]:
            response = JSONResponse(
                {"detail": "zstd must be the only request content encoding"},
                status_code=415,
            )
            await response(scope, receive, send)
            return

        # The ASGI server already removed the wire-level transfer framing.
        headers = [
            (name, value)
            for name, value in scope["headers"]
            if name.lower() != b"transfer-encoding"
        ]
        await self._decode({**scope, "headers": headers}, receive, send)
