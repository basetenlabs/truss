import gzip

import httpx
import pytest
import zstandard
from fastapi import FastAPI
from starlette.responses import Response

from truss.templates.shared.zstd_middleware import ZstdMiddleware

BODY = b"model output" * 300


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("accept_encoding", "expect_zstd"),
    [
        ([], False),
        ([("Accept-Encoding", "gzip, ZSTD;q=0.5")], True),
        ([("Accept-Encoding", "zstd;q=0, *;q=1")], False),
        ([("Accept-Encoding", "zstd;q=0.5"), ("Accept-Encoding", "identity")], False),
    ],
)
async def test_zstd_negotiation(accept_encoding, expect_zstd):
    app = FastAPI()
    app.add_middleware(ZstdMiddleware)

    @app.get("/")
    async def result():
        return Response(BODY, headers={"Vary": "Origin"})

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        request = httpx.Request("GET", client.base_url, headers=accept_encoding)
        response = await client.send(request, stream=True)
        wire_body = b"".join([chunk async for chunk in response.aiter_raw()])

    assert response.headers.get_list("vary") == ["Origin", "Accept-Encoding"]
    assert int(response.headers["content-length"]) == len(wire_body)
    if expect_zstd:
        assert response.headers["content-encoding"] == "zstd"
        assert zstandard.ZstdDecompressor().decompress(wire_body) == BODY
    else:
        assert "content-encoding" not in response.headers
        assert wire_body == BODY


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "status", "headers"),
    [
        (b"small", 200, {}),
        (BODY, 206, {"Content-Range": f"bytes 0-{len(BODY) - 1}/{len(BODY) + 1}"}),
        (BODY, 200, {"Content-Type": "text/event-stream; charset=utf-8"}),
        (gzip.compress(BODY, compresslevel=0), 200, {"Content-Encoding": "gzip"}),
    ],
)
async def test_zstd_passes_through_ineligible_responses(body, status, headers):
    app = FastAPI()
    app.add_middleware(ZstdMiddleware)

    @app.get("/")
    async def result():
        return Response(body, status_code=status, headers=headers)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        async with client.stream(
            "GET", "/", headers={"Accept-Encoding": "zstd"}
        ) as response:
            assert response.status_code == status
            assert response.headers.get("content-encoding") == headers.get(
                "Content-Encoding"
            )
            assert b"".join([chunk async for chunk in response.aiter_raw()]) == body
