from unittest.mock import MagicMock

from truss.cli.logs.model_log_watcher import ModelDeploymentLogWatcher

RAW_LOG = {"timestamp": "2026-12-28T10:00:00Z", "message": "deployment started", "replica": "r1"}


def _watcher(api, deployment_id="dep-1"):
    return ModelDeploymentLogWatcher(api, model_id="model-1", deployment_id=deployment_id)


def test_two_watchers_each_see_their_own_logs():
    """A second watcher must not treat the first one's logs as duplicates."""
    api = MagicMock()
    api.get_model_deployment_logs.return_value = [RAW_LOG]

    first = list(_watcher(api).fetch_and_parse_logs(None, None))
    second = list(_watcher(api, deployment_id="dep-2").fetch_and_parse_logs(None, None))

    assert [log.message for log in first] == ["deployment started"]
    assert [log.message for log in second] == ["deployment started"]


def test_one_watcher_still_drops_its_own_duplicates():
    api = MagicMock()
    api.get_model_deployment_logs.return_value = [RAW_LOG]
    watcher = _watcher(api)

    assert len(list(watcher.fetch_and_parse_logs(None, None))) == 1
    assert list(watcher.fetch_and_parse_logs(None, None)) == []


def test_the_dedup_set_and_cursors_start_empty_on_every_watcher():
    api = MagicMock()
    first = _watcher(api)
    second = _watcher(api, deployment_id="dep-2")

    assert first._log_hashes == set()
    assert second._log_hashes == set()
    assert first._log_hashes is not second._log_hashes
    assert first._last_poll_time_ms is None
    assert second._last_poll_time_ms is None
