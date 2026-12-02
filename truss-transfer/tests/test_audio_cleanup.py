import asyncio
import base64
import io
import os
import shutil
import stat
import struct
import wave

import pytest
import truss_transfer

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Uses POSIX file modes")

PAYLOAD = b"audio cleanup test"


@pytest.fixture
def audio_tmpdir(tmp_path, monkeypatch):
    directory = tmp_path / "audio"
    directory.mkdir(mode=0o700)
    monkeypatch.setenv("TMPDIR", str(directory))
    return directory


@pytest.fixture
def fake_ffmpeg(tmp_path, monkeypatch):
    binary = tmp_path / "ffmpeg"
    binary.write_text(
        """#!/usr/bin/env python3
import os
import sys
import time
from pathlib import Path

if sys.argv[1:] == ["-version"]:
    sys.exit(0)
assert Path(sys.argv[2]).read_bytes() == b"audio cleanup test"
mode = os.environ["TEST_FFMPEG_MODE"]
if mode == "fail":
    sys.stderr.write("test decoder failure")
    sys.exit(1)
if mode == "wait":
    ready = Path(os.environ["TEST_FFMPEG_READY"])
    pending = ready.with_suffix(".tmp")
    pending.write_text(str(os.getpid()))
    pending.replace(ready)
    time.sleep(30)
"""
    )
    binary.chmod(0o700)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("TEST_FFMPEG_MODE", "success")
    ready = tmp_path / "ready"
    monkeypatch.setenv("TEST_FFMPEG_READY", str(ready))
    return ready


async def wait_until(predicate):
    for _ in range(500):
        if predicate():
            return
        await asyncio.sleep(0.01)
    assert predicate()


def process_bytes(timeout_secs=10):
    processor = truss_transfer.MultimodalProcessor(timeout_secs=timeout_secs)
    return processor.process_audio_from_bytes(PAYLOAD, truss_transfer.AudioConfig())


@pytest.mark.asyncio
async def test_audio_input_removed_after_success_and_failure(
    audio_tmpdir, fake_ffmpeg, monkeypatch
):
    for _ in range(3):
        samples, _ = await process_bytes()
        assert samples.size == 0
        assert not list(audio_tmpdir.iterdir())

    monkeypatch.setenv("TEST_FFMPEG_MODE", "fail")
    with pytest.raises(Exception, match="test decoder failure"):
        await process_bytes()
    assert not list(audio_tmpdir.iterdir())


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [True, False], ids=["cancelled", "timed-out"])
async def test_audio_input_private_and_removed_when_processing_stops(
    audio_tmpdir, fake_ffmpeg, monkeypatch, cancel
):
    monkeypatch.setenv("TEST_FFMPEG_MODE", "wait")
    pending = process_bytes(timeout_secs=10 if cancel else 2)
    await wait_until(fake_ffmpeg.exists)
    (input_file,) = audio_tmpdir.iterdir()
    assert stat.S_IMODE(input_file.stat().st_mode) == 0o600
    pid = int(fake_ffmpeg.read_text())

    if cancel:
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
    else:
        with pytest.raises(Exception, match="Audio processing timed out"):
            await pending
    await wait_until(lambda: not input_file.exists())

    def child_exited():
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        return False

    await wait_until(child_exited)


@pytest.mark.asyncio
async def test_audio_input_removed_when_download_is_cancelled(
    audio_tmpdir, monkeypatch
):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    disconnected = asyncio.Event()

    async def serve_partial_audio(reader, writer):
        try:
            await reader.readuntil(b"\r\n\r\n")
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n" + PAYLOAD)
            await writer.drain()
            await reader.read()
        finally:
            writer.close()
            await writer.wait_closed()
            disconnected.set()

    server = await asyncio.start_server(serve_partial_audio, "127.0.0.1", 0)
    async with server:
        port = server.sockets[0].getsockname()[1]
        processor = truss_transfer.MultimodalProcessor(timeout_secs=10)
        pending = processor.process_audio_from_url(
            f"http://127.0.0.1:{port}", truss_transfer.AudioConfig()
        )
        try:
            await wait_until(lambda: any(audio_tmpdir.iterdir()))
        finally:
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        await wait_until(lambda: not list(audio_tmpdir.iterdir()))
        await asyncio.wait_for(disconnected.wait(), timeout=5)


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="Requires ffmpeg")
async def test_real_audio_decodes_and_cleans_up(audio_tmpdir):
    wav = io.BytesIO()
    frames = [0, 16384, -16384] * 16
    with wave.open(wav, "wb") as file:
        file.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        file.writeframes(struct.pack(f"<{len(frames)}h", *frames))
    payload = wav.getvalue()
    processor = truss_transfer.MultimodalProcessor(timeout_secs=10)
    config = truss_transfer.AudioConfig()
    samples, timing = await processor.process_audio_from_bytes(payload, config)
    assert samples.tolist() == [sample / 32768 for sample in frames]
    assert timing.total_us >= timing.processing_us > 0
    assert not list(audio_tmpdir.iterdir())

    samples, _ = await processor.process_audio_from_base64(
        base64.b64encode(payload).decode("ascii"), config
    )
    assert samples.tolist() == [sample / 32768 for sample in frames]
    assert not list(audio_tmpdir.iterdir())
