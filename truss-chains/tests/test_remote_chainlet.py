import asyncio
import gzip
import logging
import random
import re
import sys
import threading
import time
import types

import pytest
import zstandard
from aiohttp import web
from aiohttp.test_utils import TestServer

import truss_chains as chains


@pytest.fixture
def stub_session(event_loop: asyncio.AbstractEventLoop):
    asyncio.set_event_loop(event_loop)
    stub = chains.StubBase(
        service_descriptor=chains.DeployedServiceDescriptor(
            name="TestChainlet",
            internal_url=None,
            predict_url="dummy-URL",
            options=chains.RPCOptions(concurrency_limit=2),
            display_name="TestChainlet",
        ),
        api_key="dummy-API-key",
    )
    stub._sync_semaphore_wrapper._log_interval_sec = 0.1
    stub._async_semaphore_wrapper._log_interval_sec = 0.1
    return stub


def test_waiting_logging_sync(stub_session, caplog):
    def use_sync_client():
        with stub_session._client_sync():
            time.sleep(0.2)

    threads = [threading.Thread(target=use_sync_client) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    time.sleep(0.3)
    with stub_session._client_sync():
        pass

    logs = [r.message for r in caplog.records]
    print("Captured logs:", logs)

    pattern = re.compile(
        r"Queueing calls to `(?P<name>[^`]+)` Chainlet\. "
        r"Momentarily there are (?P<ongoing>\d+) ongoing requests and (?P<waiting_now>\d+) waiting requests\.\n"
        r"Wait stats: p50=(?P<p50>0\.\d{3})s, p90=(?P<p90>0\.\d{3})s\.\n"
        r"Of the last (?P<total>\d+) requests, (?P<waiting>\d+) had to wait\."
    )

    matching_logs = [pattern.search(m) for m in logs if "Queueing calls to" in m]
    matching_logs = [m for m in matching_logs if m]

    assert matching_logs, "Expected logs in expected format. Logs:\n" + "\n".join(logs)

    for match in matching_logs:
        ongoing = int(match.group("ongoing"))
        waiting_now = int(match.group("waiting_now"))
        waiting_total = int(match.group("waiting"))
        total = int(match.group("total"))
        p50 = float(match.group("p50"))
        p90 = float(match.group("p90"))

        assert waiting_total >= 1, (
            f"Expected at least one waiting request, got {waiting_total}"
        )
        assert total >= 3, f"Expected at least 3 requests sampled, got {total}"
        assert 0.0 <= p50 <= p90, f"Invalid p50/p90 values: p50={p50}, p90={p90}"
        assert (
            ongoing + waiting_now
            <= stub_session._sync_semaphore_wrapper._concurrency_limit
            + (total - waiting_total)
        ), (
            f"Inconsistent live state: {ongoing} running + {waiting_now} waiting_now "
            f"vs {waiting_total} waiting of {total} requests"
        )


@pytest.mark.asyncio
async def test_waiting_logging_async(stub_session, caplog):
    async def use_async_client():
        async with stub_session._client_async():
            await asyncio.sleep(0.2)

    await asyncio.gather(*(use_async_client() for _ in range(4)))
    await asyncio.sleep(0.3)
    async with stub_session._client_async():
        pass

    logs = [r.message for r in caplog.records]
    print("Captured logs (async):", logs)

    pattern = re.compile(
        r"Queueing calls to `(?P<name>[^`]+)` Chainlet\. "
        r"Momentarily there are (?P<ongoing>\d+) ongoing requests and (?P<waiting_now>\d+) waiting requests\.\n"
        r"Wait stats: p50=(?P<p50>0\.\d{3})s, p90=(?P<p90>0\.\d{3})s\.\n"
        r"Of the last (?P<total>\d+) requests, (?P<waiting>\d+) had to wait\."
    )

    matching_logs = [pattern.search(m) for m in logs if "Queueing calls to" in m]
    matching_logs = [m for m in matching_logs if m]

    assert matching_logs, "Expected logs in expected format. Logs:\n" + "\n".join(logs)

    for match in matching_logs:
        ongoing = int(match.group("ongoing"))
        waiting_now = int(match.group("waiting_now"))
        waiting_total = int(match.group("waiting"))
        total = int(match.group("total"))
        p50 = float(match.group("p50"))
        p90 = float(match.group("p90"))

        assert waiting_total >= 1, (
            f"Expected at least one waiting request, got {waiting_total}"
        )
        assert total >= 3, f"Expected at least 3 requests sampled, got {total}"
        assert 0.0 <= p50 <= p90, f"Invalid p50/p90 values: p50={p50}, p90={p90}"
        assert (
            ongoing + waiting_now
            <= stub_session._sync_semaphore_wrapper._concurrency_limit
            + (total - waiting_total)
        ), (
            f"Inconsistent live state: {ongoing} running + {waiting_now} waiting_now "
            f"vs {waiting_total} waiting of {total} requests"
        )


def test_no_waiting_logging_sync(stub_session, caplog):
    caplog.set_level(logging.DEBUG)

    for _ in range(2):
        with stub_session._client_sync():
            time.sleep(0.01)

    time.sleep(0.2)
    with stub_session._client_sync():
        pass

    logs = [r.message for r in caplog.records]
    assert any("No queueing" in m for m in logs), logs


def test_nytro_percentiles_match_existing_exclusive_p90(stub_session, monkeypatch, caplog):
    wait_times = [i / 1000 for i in range(384)]
    monkeypatch.delenv("TRUSS_DISABLE_NYTRO", raising=False)
    requested_quantiles = []

    def percentiles(values, quantiles):
        requested_quantiles.extend(quantiles)
        results = []
        for quantile in quantiles:
            position = (len(values) - 1) * quantile
            low = int(position)
            high = min(low + 1, len(values) - 1)
            results.append(values[low] + (values[high] - values[low]) * (position - low))
        return results

    stats_module = types.ModuleType("nytro.stdlib.stats")
    stats_module.percentiles_f64 = percentiles
    stdlib_module = types.ModuleType("nytro.stdlib")
    stdlib_module.stats = stats_module
    nytro_module = types.ModuleType("nytro")
    nytro_module.stdlib = stdlib_module
    monkeypatch.setitem(sys.modules, "nytro", nytro_module)
    monkeypatch.setitem(sys.modules, "nytro.stdlib", stdlib_module)
    monkeypatch.setitem(sys.modules, "nytro.stdlib.stats", stats_module)

    wrapper = stub_session._sync_semaphore_wrapper
    wrapper._wait_times.clear()
    wrapper._wait_times.extend(wait_times)
    wrapper._last_log_time = 0
    wrapper._maybe_log_stats(0, 0)

    assert requested_quantiles == [0.5, (0.9 * 385 - 1) / 383]
    assert any("p90=0.346s" in record.message for record in caplog.records)


@pytest.mark.asyncio
async def test_no_waiting_logging_async(stub_session, caplog):
    caplog.set_level(logging.DEBUG)

    async def use():
        async with stub_session._client_async():
            await asyncio.sleep(0.01)

    await asyncio.gather(use(), use())
    await asyncio.sleep(0.2)
    async with stub_session._client_async():
        pass

    logs = [r.message for r in caplog.records]

    assert any("No queueing" in m for m in logs), logs


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async", "stream"])
@pytest.mark.parametrize("compress_requests", [False, True])
@pytest.mark.parametrize("use_binary", [False, True])
async def test_compressed_rpc(mode, compress_requests, use_binary):
    options = chains.RPCOptions(
        compress_requests=compress_requests, use_binary=use_binary
    )

    async def echo(request):
        body = await request.read()
        if compress_requests:
            assert request.headers["Content-Encoding"] == "zstd"
            body = zstandard.decompress(body)
        else:
            assert "Content-Encoding" not in request.headers
        if mode == "sync":
            assert "zstd" in request.headers["Accept-Encoding"].split(", ")
            return web.Response(
                body=zstandard.compress(body), headers={"Content-Encoding": "zstd"}
            )
        return web.Response(
            body=gzip.compress(body), headers={"Content-Encoding": "gzip"}
        )

    app = web.Application(handler_args={"auto_decompress": False})
    app.router.add_post("/", echo)
    async with TestServer(app) as server:
        stub = chains.StubBase.from_url(str(server.make_url("/")), "key", options)
        inputs = {"text": "héllo" * 1000}
        try:
            if mode == "sync":
                result = await asyncio.to_thread(stub.predict_sync, inputs)
            elif mode == "async":
                result = await stub.predict_async(inputs)
            else:
                stream = await stub.predict_async_stream(inputs)
                result = stub._response_to_json(
                    b"".join([part async for part in stream])
                )
            assert result == inputs
        finally:
            if stub._cached_sync_client:
                stub._cached_sync_client[0].close()
            if stub._cached_async_client:
                await stub._cached_async_client[0].close()


@pytest.mark.parametrize("data", [b"x", random.Random(42).randbytes(8192)])
def test_skip_small_or_incompressible_request(data):
    stub = chains.StubBase.from_url(
        "http://localhost",
        "key",
        chains.RPCOptions(compress_requests=True, use_binary=True),
    )
    assert "Content-Encoding" not in stub._make_request_params(data)["headers"]
