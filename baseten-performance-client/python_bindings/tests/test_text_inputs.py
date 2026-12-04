import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest
from baseten_performance_client import PerformanceClient, RequestProcessingPreference


class _TextHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/embeddings":
            texts = payload["input"]
            response = {
                "object": "list",
                "data": [
                    {
                        "object": "embedding",
                        "embedding": [float(text[0])],
                        "index": index,
                    }
                    for index, text in enumerate(texts)
                ],
                "model": payload["model"],
                "usage": {"prompt_tokens": len(texts), "total_tokens": len(texts)},
            }
        elif self.path == "/rerank":
            texts = payload["texts"]
            response = [
                {"index": index, "score": float(text[0]), "text": text}
                for index, text in enumerate(texts)
            ]
        else:
            assert self.path == "/predict"
            texts = [text for (text,) in payload["inputs"]]
            response = [[{"label": text[0], "score": 0.75}] for text in texts]

        self.server.payloads.append((texts, payload))
        body = json.dumps(response).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-First-Text", texts[0][0])
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def text_endpoint():
    with ThreadingHTTPServer(("127.0.0.1", 0), _TextHandler) as server:
        server.payloads = []
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = PerformanceClient(f"http://127.0.0.1:{server.server_port}", "test")
            yield client, server.payloads
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.anyio
@pytest.mark.parametrize("method", ["embed", "rerank", "classify"])
@pytest.mark.parametrize("async_call", [False, True])
async def test_text_inputs_round_trip(text_endpoint, method, async_call):
    client, requests = text_endpoint
    texts = [
        "0|" + "é" * 23,
        "1|" + "β" * 23,
        "2|" + "🙂" * 23,
        "3|" + "x" * 23,
        "4|" + "🙂" * 70_000,
        "5|",
    ]
    preference = RequestProcessingPreference(
        batch_size=4, max_chars_per_request=50, max_concurrent_requests=4
    )
    options = {"preference": preference, "model": "example"}
    call = getattr(client, f"async_{method}" if async_call else method)
    if method == "rerank":
        response = call("μ ≤ 1", texts, return_text=True, **options)
    else:
        response = call(texts, **options)
    if async_call:
        response = await response

    batches = sorted(requests)
    assert [batch for batch, _ in batches] == [
        texts[:2],
        texts[2:4],
        texts[4:5],
        texts[5:],
    ]
    assert all(payload["model"] == "example" for _, payload in batches)
    assert [headers["x-first-text"] for headers in response.response_headers] == [
        "0",
        "2",
        "4",
        "5",
    ]
    assert len(response.individual_request_times) == 4
    assert all(duration > 0 for duration in response.individual_request_times)
    assert response.total_time >= max(response.individual_request_times)
    if method == "rerank":
        assert all(payload["query"] == "μ ≤ 1" for _, payload in batches)
        assert all(payload["return_text"] is True for _, payload in batches)
        assert [item.index for item in response.data] == list(range(len(texts)))
        assert [item.text for item in response.data] == texts
    elif method == "embed":
        assert [item.index for item in response.data] == list(range(len(texts)))
        assert [item.embedding[0] for item in response.data] == list(range(len(texts)))
    else:
        assert [row[0].label for row in response.data] == list("012345")


@pytest.mark.anyio
async def test_invalid_utf8_input_is_rejected_before_request(text_endpoint):
    client, requests = text_endpoint
    with pytest.raises(UnicodeEncodeError):
        client.classify(["valid", "\ud800"])
    with pytest.raises(UnicodeEncodeError):
        await client.async_classify(["valid", "\ud800"])
    assert not requests
