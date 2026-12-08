from starlette.types import ASGIApp, Receive, Scope, Send
from starlette_native_compression import CompressionMiddleware

MAX_REQUEST_BODY_BYTES = 100 * 1024 * 1024


def zstd_request_middleware(app: ASGIApp) -> ASGIApp:
    decode = CompressionMiddleware(
        app,
        encodings=("zstd",),
        compress_responses=False,
        max_compressed_size=MAX_REQUEST_BODY_BYTES,
        max_decoded_size=MAX_REQUEST_BODY_BYTES,
    )

    async def handle(scope: Scope, receive: Receive, send: Send) -> None:
        headers = scope.get("headers", [])
        if scope["type"] != "http" or not any(
            coding.strip() == b"zstd"
            for name, value in headers
            if name.lower() == b"content-encoding"
            for coding in value.lower().split(b",")
        ):
            await app(scope, receive, send)
            return

        # The ASGI server has already consumed transfer framing.
        headers = [
            (key, value)
            for key, value in headers
            if key.lower() != b"transfer-encoding"
        ]
        await decode({**scope, "headers": headers}, receive, send)

    return handle
