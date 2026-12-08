import sys

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI, Request

from truss.templates.server._truss_common.zstd_request_middleware import (
    ZstdRequestMiddleware,
)

try:
    from starlette_native_compression import _native
except ImportError:  # pragma: no cover - Python < 3.10
    _native = None

pytestmark = pytest.mark.skipif(
    _native is None or sys.version_info < (3, 10),
    reason="starlette-native-compression requires Python >= 3.10",
)


async def _zstd_compress(body: bytes) -> bytes:
    return await _native.compress(body, "zstd")


@pytest_asyncio.fixture
async def client():
    app = FastAPI()
    app.add_middleware(ZstdRequestMiddleware, max_body_size=64)

    @app.post("/")
    async def echo(request: Request):
        return {
            "body": (await request.body()).decode(),
            "content_length": request.headers.get("content-length"),
            "content_encoding": request.headers.get("content-encoding"),
            "content_type": request.headers.get("content-type"),
            "transfer_encoding": request.headers.get("transfer-encoding"),
        }

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


@pytest.mark.asyncio
async def test_zstd_decodes_chunked_requests_with_multiple_frames(client):
    first_frame = await _zstd_compress(b"hello ")
    second_frame = await _zstd_compress(b"world")

    async def chunks():
        yield first_frame[:4]
        yield first_frame[4:] + second_frame

    response = await client.post(
        "/",
        headers={
            "Content-Encoding": "ZSTD",
            "Content-Type": "application/octet-stream",
        },
        content=chunks(),
    )

    assert response.status_code == 200
    assert response.json() == {
        "body": "hello world",
        "content_length": "11",
        "content_encoding": None,
        "content_type": "application/octet-stream",
        "transfer_encoding": None,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "status"),
    [
        ("empty", 400),
        ("invalid", 400),
        ("truncated", 400),
        ("trailing_garbage", 400),
        ("compressed_too_large", 413),
        ("decoded_too_large", 413),
        ("frames_too_large", 413),
    ],
)
async def test_zstd_rejects_invalid_or_oversized_requests(client, kind, status):
    if kind == "empty":
        body = b""
    elif kind == "invalid":
        body = b"invalid"
    elif kind == "truncated":
        body = (await _zstd_compress(b"hello"))[:-1]
    elif kind == "trailing_garbage":
        body = (await _zstd_compress(b"hello")) + b"invalid"
    elif kind == "compressed_too_large":
        body = b"x" * 65
    elif kind == "decoded_too_large":
        body = await _zstd_compress(b"x" * 65)
    else:
        frame = await _zstd_compress(b"x" * 33)
        body = frame * 2

    async def chunks():
        yield body

    response = await client.post(
        "/", headers={"Content-Encoding": "zstd"}, content=chunks()
    )
    assert response.status_code == status


@pytest.mark.asyncio
async def test_stacked_zstd_encoding_returns_415(client):
    body = await _zstd_compress(b"hello")

    async def chunks():
        yield body

    response = await client.post(
        "/", headers={"Content-Encoding": "gzip, zstd"}, content=chunks()
    )
    assert response.status_code == 415
    assert response.json() == {
        "detail": "zstd must be the only request content encoding"
    }


@pytest.mark.asyncio
async def test_unrelated_content_encoding_passes_through(client):
    response = await client.post(
        "/",
        headers={"Content-Encoding": "br", "Content-Type": "text/plain"},
        content=b"hello",
    )

    assert response.status_code == 200
    assert response.json() == {
        "body": "hello",
        "content_length": "5",
        "content_encoding": "br",
        "content_type": "text/plain",
        "transfer_encoding": None,
    }
