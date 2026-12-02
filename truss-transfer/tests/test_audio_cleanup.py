import os

import pytest
import truss_transfer


@pytest.mark.asyncio
@pytest.mark.skipif(os.name != "posix", reason="Uses a shell stub for ffmpeg")
async def test_audio_does_not_retain_input(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    ffmpeg = tmp_path / "ffmpeg"
    ffmpeg.write_text('#!/bin/sh\ntest -f "$2"\n')
    ffmpeg.chmod(0o700)
    monkeypatch.setenv("TMPDIR", str(inputs))
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")

    processor = truss_transfer.MultimodalProcessor()
    await processor.process_audio_from_bytes(
        b"audio test", truss_transfer.AudioConfig()
    )

    assert not list(inputs.iterdir())
