from unittest.mock import Mock
from urllib.parse import unquote, urlsplit

from google.cloud import storage

from truss.contexts.image_builder import cache_warmer


def test_public_gcs_cache_uses_the_full_object_name(tmp_path, monkeypatch):
    object_name = "checkpoint/model #16%?.safetensors"
    repo_name = "gs://model-weights/checkpoint"
    bucket = storage.Bucket(client=None, name="model-weights")
    client = Mock()
    client.bucket.return_value = bucket

    monkeypatch.setattr(
        cache_warmer, "GCS_CREDENTIALS", tmp_path / "missing-credentials"
    )
    # The shipped cache_warmer.py sets this global from its command-line arguments.
    monkeypatch.setattr(cache_warmer, "repo_name", repo_name, raising=False)
    monkeypatch.setattr(cache_warmer, "Path", lambda _path: tmp_path)
    monkeypatch.setattr(storage.Client, "create_anonymous_client", lambda: client)
    monkeypatch.setattr(storage.Blob, "exists", lambda _blob, _client: True)
    download = Mock()
    monkeypatch.setattr(cache_warmer, "download_file_using_b10cp", download)

    cache_warmer.download_file(repo_name, object_name)

    download.assert_called_once()
    url, destination, file_name = download.call_args.args
    parsed = urlsplit(url)
    assert parsed.hostname == "storage.googleapis.com"
    assert not parsed.fragment and not parsed.query
    assert unquote(parsed.path) == f"/model-weights/{object_name}"
    assert destination == tmp_path / object_name
    assert file_name == object_name
