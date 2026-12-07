import httpx
import pytest
import pytest_asyncio
import pyzstd
from fastapi import FastAPI, Request

from truss.templates.shared.zstd_request_middleware import ZstdRequestMiddleware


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
        }

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


@pytest.mark.asyncio
async def test_zstd_decodes_chunked_requests_with_multiple_frames(client):
    async def chunks():
        first_frame = pyzstd.compress(b"hello ")
        yield first_frame[:4]
        yield first_frame[4:] + pyzstd.compress(b"world")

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
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("encoding", "body", "status"),
    [
        ("zstd", b"", 400),
        ("zstd", b"invalid", 400),
        ("zstd", pyzstd.compress(b"hello")[:-1], 400),
        ("zstd", pyzstd.compress(b"hello") + b"invalid", 400),
        ("zstd", b"x" * 65, 413),
        ("zstd", pyzstd.compress(b"x" * 65), 413),
        ("zstd", pyzstd.compress(b"x" * 33) * 2, 413),
        ("gzip, zstd", pyzstd.compress(b"hello"), 415),
    ],
)
async def test_zstd_rejects_invalid_or_oversized_requests(
    client, encoding, body, status
):
    response = await client.post(
        "/", headers={"Content-Encoding": encoding}, content=body
    )
    assert response.status_code == status


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding", [None, "br"])
async def test_requests_without_zstd_preserve_original_body_and_headers(
    client, encoding
):
    headers = {"Content-Encoding": encoding} if encoding else {}
    response = await client.post("/", headers=headers, content=b"x" * 65)
    assert response.status_code == 200
    assert response.json()["body"] == "x" * 65
    assert response.json()["content_encoding"] == encoding
