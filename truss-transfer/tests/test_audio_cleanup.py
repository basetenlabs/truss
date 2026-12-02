import asyncio
import os
import stat

import pytest
import truss_transfer

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Uses POSIX file modes")


@pytest.fixture
def audio_paths(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    monkeypatch.setenv("TMPDIR", str(inputs))
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    return inputs, tmp_path / "ffmpeg"


def process_audio():
    processor = truss_transfer.MultimodalProcessor(timeout_secs=10)
    return processor.process_audio_from_bytes(
        b"audio test", truss_transfer.AudioConfig()
    )


async def wait_for_path(path, exists):
    while path.exists() != exists:
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_audio_input_removed_after_success(audio_paths):
    inputs, ffmpeg = audio_paths
    ffmpeg.write_text('#!/bin/sh\ntest -f "$2"\n')
    ffmpeg.chmod(0o700)

    await process_audio()

    assert not list(inputs.iterdir())


@pytest.mark.asyncio
async def test_audio_cancellation_reaps_decoder_and_removes_private_input(
    audio_paths, monkeypatch
):
    inputs, ffmpeg = audio_paths
    pid_file = ffmpeg.with_name("decoder.pid")
    monkeypatch.setenv("TEST_DECODER_PID", str(pid_file))
    ffmpeg.write_text(
        '#!/bin/sh\necho "$$" > "$TEST_DECODER_PID.tmp"\n'
        'mv "$TEST_DECODER_PID.tmp" "$TEST_DECODER_PID"\nexec sleep 30\n'
    )
    ffmpeg.chmod(0o700)

    pending = process_audio()
    try:
        await asyncio.wait_for(wait_for_path(pid_file, True), timeout=5)
        pid = int(pid_file.read_text())
        (input_file,) = inputs.iterdir()
        assert stat.S_IMODE(input_file.stat().st_mode) == 0o600
    finally:
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending

    await asyncio.wait_for(wait_for_path(input_file, False), timeout=5)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
