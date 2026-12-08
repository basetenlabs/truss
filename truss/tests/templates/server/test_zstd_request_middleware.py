from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from truss.templates.server._truss_common.zstd_request_middleware import (
    zstd_request_middleware,
)


def test_zstd_selector_preserves_other_encodings():
    app = FastAPI()
    app.add_middleware(zstd_request_middleware)

    @app.post("/")
    async def echo(request: Request):
        return {"encoding": request.headers.get("content-encoding")}

    with TestClient(app) as client:
        for encoding in ("br", "custom-zstd"):
            response = client.post("/", headers={"Content-Encoding": encoding})
            assert response.json() == {"encoding": encoding}
        stacked = client.post("/", headers={"Content-Encoding": "gzip, zstd"})
        assert stacked.status_code == 415
