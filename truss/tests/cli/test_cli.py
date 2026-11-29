import errno
import io
import json
import os
import stat
import sys
import tarfile
import threading
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import click
import pytest
import requests
import yaml
from click.testing import CliRunner

from truss.base.truss_config import BISLLM, EgressRestrictions, Runtime, TrussConfig
from truss.cli.cli import (
    _confirm_bis_egress_allowlist,
    _extract_request_data,
    _publish_downloaded_archive,
    truss_cli,
)
from truss.cli.utils import common
from truss.remote.baseten.custom_types import AwsAssumeRoleInfo, OidcInfo, OidcTeamInfo
from truss.remote.baseten.service import BasetenService
from truss.remote.truss_remote import RemoteUser


@pytest.mark.parametrize(
    "args,interactive",
    [
        (["--non-interactive", "upgrade"], False),
        (["upgrade", "--non-interactive"], False),
        (["--non-interactive", "upgrade", "--non-interactive"], False),
        (["upgrade"], True),
    ],
)
def test_upgrade_respects_non_interactive_flag(args, interactive, monkeypatch):
    monkeypatch.setenv("TRUSS_NO_UPDATE_CHECK", "1")
    with patch("truss.cli.cli.self_upgrade.run_upgrade") as mock_upgrade:
        result = CliRunner().invoke(truss_cli, args)

    assert result.exit_code == 0, result.output
    mock_upgrade.assert_called_once_with(None, interactive=interactive)


def test_push_with_grpc_transport_fails_for_development_deployment():
    mock_truss = Mock()
    mock_truss.spec.config.runtime.transport.kind = "grpc"

    runner = CliRunner()

    with patch("truss.cli.cli._get_truss_from_directory", return_value=mock_truss):
        with patch("truss.cli.remote_cli.inquire_remote_name", return_value="remote1"):
            result = runner.invoke(
                truss_cli,
                [
                    "push",
                    "test_truss",
                    "--remote",
                    "remote1",
                    "--model-name",
                    "name",
                    "--watch",
                ],
            )

    assert result.exit_code == 2
    assert (
        "Truss with gRPC transport cannot be used as a development deployment"
        in result.output
    )


_BIS_CONFIG_MISSING_HF_HOSTS = TrussConfig(
    bis_llm=BISLLM(config={"model": "test-llm"}),
    runtime=Runtime(egress_restrictions=EgressRestrictions()),
)


@pytest.mark.parametrize(
    ("config", "interactive", "output_format", "prompted"),
    [
        (_BIS_CONFIG_MISSING_HF_HOSTS, True, "text", True),
        # CI and --non-interactive only warn.
        (_BIS_CONFIG_MISSING_HF_HOSTS, False, "text", False),
        # JSON output reserves stdout for the result.
        (_BIS_CONFIG_MISSING_HF_HOSTS, True, "json", False),
        # Nothing missing: nothing to ask.
        (
            TrussConfig(bis_llm=BISLLM(config={"model": "test-llm"})),
            True,
            "text",
            False,
        ),
    ],
)
def test_confirm_bis_egress_allowlist_prompts_only_when_someone_can_answer(
    config, interactive, output_format, prompted
):
    with (
        patch.object(common, "check_is_interactive", return_value=interactive),
        patch("truss.cli.cli.click.confirm") as mock_confirm,
    ):
        _confirm_bis_egress_allowlist(config, output_format)

    assert mock_confirm.called == prompted


def test_confirm_bis_egress_allowlist_aborts_when_declined():
    with (
        patch.object(common, "check_is_interactive", return_value=True),
        patch("truss.cli.cli.click.confirm", side_effect=click.Abort),
    ):
        with pytest.raises(click.Abort):
            _confirm_bis_egress_allowlist(_BIS_CONFIG_MISSING_HF_HOSTS, "text")


# keepalive_loop tests


def test_successful_ping_resets_failure_count():
    """A 200 response should reset consecutive 5xx failures to 0."""
    stop_event = threading.Event()
    call_count = 0

    def mock_get(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        resp = Mock()
        if call_count <= 2:
            # First two calls fail with 5xx
            resp.status_code = 500
        elif call_count == 3:
            # Third call succeeds - should reset counter
            resp.status_code = 200
        else:
            # Fourth call: stop
            stop_event.set()
            resp.status_code = 200
        return resp

    with patch("truss.cli.utils.common.requests_lib.get", side_effect=mock_get):
        with patch("truss.cli.utils.common.console"):
            # Use a very short wait so the test runs fast
            with patch.object(stop_event, "wait", side_effect=lambda timeout: None):
                common.keepalive_loop(
                    "http://fake",
                    lambda: {"Authorization": "Api-Key test_api_key"},
                    stop_event,
                )
    assert call_count == 4  # All calls were made, no early exit


def test_exits_after_max_consecutive_failures():
    """Should call os._exit(1) after max consecutive 5xx failures."""
    stop_event = threading.Event()
    mock_resp = Mock()
    mock_resp.status_code = 500
    with patch("truss.cli.utils.common.requests_lib.get", return_value=mock_resp):
        with patch("truss.cli.utils.common.console") as _mock_console:
            with patch(
                "truss.cli.utils.common.os._exit",
                side_effect=lambda code: stop_event.set(),
            ) as mock_exit:
                with patch.object(stop_event, "wait", side_effect=lambda timeout: None):
                    common.keepalive_loop(
                        "http://fake",
                        lambda: {"Authorization": "Api-Key test_api_key"},
                        stop_event,
                    )
    mock_exit.assert_called_once_with(1)


def test_failed_token_exchange_counts_as_failure():
    """A failed access token exchange must not end the keepalive thread."""
    from truss.remote.baseten.oauth import WorkloadIdentityError

    stop_event = threading.Event()

    def failing_header_provider():
        raise WorkloadIdentityError("exchange failed")

    with patch("truss.cli.utils.common.requests_lib.get") as mock_get:
        with patch("truss.cli.utils.common.console"):
            with patch(
                "truss.cli.utils.common.os._exit",
                side_effect=lambda code: stop_event.set(),
            ) as mock_exit:
                with patch.object(stop_event, "wait", side_effect=lambda timeout: None):
                    common.keepalive_loop(
                        "http://fake", failing_header_provider, stop_event
                    )
    mock_exit.assert_called_once_with(1)
    mock_get.assert_not_called()


def test_failed_oauth_refresh_still_ends_the_keepalive_thread():
    """Only workload identity failures count; an OAuth refresh error propagates."""
    from truss.remote.baseten.oauth import OAuthError

    stop_event = threading.Event()

    def failing_header_provider():
        raise OAuthError("refresh failed")

    with patch("truss.cli.utils.common.console"):
        with patch(
            "truss.cli.utils.common.os._exit",
            side_effect=AssertionError("the OAuth error was counted as a failure"),
        ):
            with patch.object(stop_event, "wait", side_effect=lambda timeout: None):
                with pytest.raises(OAuthError, match="refresh failed"):
                    common.keepalive_loop(
                        "http://fake", failing_header_provider, stop_event
                    )


def test_wake_lets_a_failed_oauth_refresh_propagate():
    from truss.remote.baseten.oauth import OAuthError

    remote = MagicMock()
    remote.fetch_auth_header.side_effect = OAuthError("refresh failed")
    with patch("truss.cli.utils.common.requests_lib.post") as mock_post:
        with pytest.raises(OAuthError, match="refresh failed"):
            common.wait_for_development_model_ready(
                "http://fake", "model", "version", remote, MagicMock()
            )
    mock_post.assert_not_called()
    remote.api.get_deployment.assert_not_called()


def test_wake_is_best_effort_on_a_failed_token_exchange():
    from truss.remote.baseten.oauth import WorkloadIdentityError

    remote = MagicMock()
    remote.fetch_auth_header.side_effect = WorkloadIdentityError("exchange failed")
    remote.api.get_deployment.return_value = {"status": "ACTIVE"}
    with patch("truss.cli.utils.common.requests_lib.post") as mock_post:
        with patch("truss.cli.utils.common.time.sleep"):
            common.wait_for_development_model_ready(
                "http://fake", "model", "version", remote, MagicMock()
            )
    mock_post.assert_not_called()
    remote.api.get_deployment.assert_called_once_with("model", "version")


def test_request_exception_counts_as_failure():
    """Network errors should count toward consecutive failures."""
    stop_event = threading.Event()

    with patch(
        "truss.cli.utils.common.requests_lib.get",
        side_effect=requests.RequestException("connection error"),
    ):
        with patch("truss.cli.utils.common.console"):
            with patch(
                "truss.cli.utils.common.os._exit",
                side_effect=lambda code: stop_event.set(),
            ) as mock_exit:
                with patch.object(stop_event, "wait", side_effect=lambda timeout: None):
                    common.keepalive_loop(
                        "http://fake",
                        lambda: {"Authorization": "Api-Key test_api_key"},
                        stop_event,
                    )

    mock_exit.assert_called_once_with(1)


def test_model_not_ready_does_not_count_as_failure():
    """4xx errors (like model not ready during patching) should be ignored."""
    stop_event = threading.Event()
    call_count = 0

    def mock_get(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        resp = Mock()
        if call_count <= 25:
            # 4xx errors should be ignored
            resp.status_code = 400
        else:
            stop_event.set()
            resp.status_code = 200
        return resp

    with patch("truss.cli.utils.common.requests_lib.get", side_effect=mock_get):
        with patch("truss.cli.utils.common.console"):
            with patch(
                "truss.cli.utils.common.os._exit",
                side_effect=lambda code: stop_event.set(),
            ) as mock_exit:
                with patch.object(stop_event, "wait", side_effect=lambda timeout: None):
                    common.keepalive_loop(
                        "http://fake",
                        lambda: {"Authorization": "Api-Key test_api_key"},
                        stop_event,
                    )

    mock_exit.assert_not_called()


def test_5xx_errors_count_as_failures():
    """5xx errors should count toward consecutive failures."""
    stop_event = threading.Event()
    mock_resp = Mock()
    mock_resp.status_code = 503  # Service unavailable

    with patch("truss.cli.utils.common.requests_lib.get", return_value=mock_resp):
        with patch("truss.cli.utils.common.console"):
            with patch(
                "truss.cli.utils.common.os._exit",
                side_effect=lambda code: stop_event.set(),
            ) as mock_exit:
                with patch.object(stop_event, "wait", side_effect=lambda timeout: None):
                    common.keepalive_loop(
                        "http://fake",
                        lambda: {"Authorization": "Api-Key test_api_key"},
                        stop_event,
                    )

    mock_exit.assert_called_once_with(1)


def test_keepalive_loop_emits_30min_warning():
    """Test that keepalive loop emits a warning 30 minutes before the 24-hour exit."""
    stop_event = threading.Event()

    # Mock time.time() to simulate being just past 23.5 hours (to trigger warning)
    time_23_5_hours_plus = (23.5 * 60 * 60) + 1  # 84601 seconds

    iteration_count = [0]

    def mock_time():
        """First call returns 0 (start_time), subsequent calls return 23.5+ hours"""
        if iteration_count[0] == 0:
            iteration_count[0] += 1
            return 0.0
        return time_23_5_hours_plus

    def mock_wait(timeout=None):
        """Stop after first iteration"""
        stop_event.set()
        return False

    with patch("truss.cli.utils.common.time.time", side_effect=mock_time):
        with patch("truss.cli.utils.common.requests_lib") as mock_requests:
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_requests.get.return_value = mock_response
            mock_requests.RequestException = requests.RequestException

            with patch("truss.cli.utils.common.console.print") as mock_console_print:
                # Patch the wait method to stop after first call
                stop_event.wait = mock_wait

                common.keepalive_loop(
                    keepalive_url="https://test.baseten.co/development/sync/v1/models/model",
                    header_provider=lambda: {"Authorization": "Api-Key test-key"},
                    stop_event=stop_event,
                )

                # Verify the warning was printed
                mock_console_print.assert_any_call(
                    "⚠️  Keepalive will automatically exit in 30 minutes (24 hour limit).",
                    style="yellow",
                )


# truss watch --no-sleep tests


def _make_watch_mocks(
    model_hostname="https://model-abc123.api.baseten.co", hostname_present=True
):
    """Helper to create common mocks for watch --no-sleep tests."""
    resolved_model = {
        "id": "model_id",
        "name": "test_model",
        "hostname": model_hostname if hostname_present else None,
        "versions": [{"id": "dev_version_id", "is_draft": True, "is_primary": False}],
    }
    versions = resolved_model["versions"]
    dev_version = versions[0]

    mock_tr = Mock()
    mock_tr.spec.config.model_name = "test_model"
    mock_tr.spec.config.docker_server = None

    remote_provider = MagicMock()
    remote_provider.fetch_auth_header.return_value = {
        "Authorization": "Api-Key test_key"
    }
    remote_provider.remote_url = "https://app.baseten.co"
    remote_provider.api.get_deployment.return_value = {"status": "ACTIVE"}

    return resolved_model, versions, dev_version, mock_tr, remote_provider


def _patch_watch_common(
    remote_provider, mock_tr, resolved_model, versions, dev_version
):
    """Returns a contextmanager-like stack of patches for watch tests."""
    from contextlib import ExitStack

    stack = ExitStack()
    stack.enter_context(
        patch("truss.cli.cli.RemoteFactory.create", return_value=remote_provider)
    )
    stack.enter_context(
        patch("truss.cli.cli._get_truss_from_directory", return_value=mock_tr)
    )
    stack.enter_context(
        patch(
            "truss.cli.cli.resolve_model_for_watch",
            return_value=(resolved_model, versions),
        )
    )
    stack.enter_context(
        patch("truss.cli.cli.get_dev_version_from_versions", return_value=dev_version)
    )
    stack.enter_context(
        patch("truss.cli.cli.RemoteFactory.get_remote_team", return_value=None)
    )
    stack.enter_context(patch("truss.cli.cli.time.sleep"))
    return stack


def test_watch_sends_wake_request():
    """Watch command should POST to /development/wake before waiting (regardless of --no-sleep)."""
    resolved_model, versions, dev_version, mock_tr, remote_provider = (
        _make_watch_mocks()
    )
    runner = CliRunner()

    with _patch_watch_common(
        remote_provider, mock_tr, resolved_model, versions, dev_version
    ):
        # Need to patch requests_lib in common.py now since wake is called from there
        with patch("truss.cli.utils.common.requests_lib") as mock_requests:
            mock_requests.post.return_value = Mock(status_code=202)
            mock_requests.RequestException = requests.RequestException
            with patch("truss.cli.utils.common.start_keepalive"):
                with patch.object(
                    remote_provider, "sync_truss_to_dev_version_with_model"
                ):
                    _result = runner.invoke(
                        truss_cli, ["watch", "/tmp/fake", "--remote", "baseten"]
                    )

    mock_requests.post.assert_called_once_with(
        "https://model-abc123.api.baseten.co/development/wake",
        headers={"Authorization": "Api-Key test_key"},
        timeout=10,
    )


def test_watch_resends_wake_once_when_baseten_refuses_the_token():
    resolved_model, versions, dev_version, mock_tr, remote_provider = (
        _make_watch_mocks()
    )
    refused = Mock(
        status_code=401,
        headers={"WWW-Authenticate": 'Bearer realm="baseten", error="invalid_token"'},
    )

    with _patch_watch_common(
        remote_provider, mock_tr, resolved_model, versions, dev_version
    ):
        with patch("truss.cli.utils.common.requests_lib") as mock_requests:
            mock_requests.post.side_effect = [refused, refused, refused]
            mock_requests.RequestException = requests.RequestException
            with patch("truss.cli.utils.common.start_keepalive"):
                with patch.object(
                    remote_provider, "sync_truss_to_dev_version_with_model"
                ):
                    CliRunner().invoke(
                        truss_cli, ["watch", "/tmp/fake", "--remote", "baseten"]
                    )

    # One resend, not a loop.
    assert mock_requests.post.call_count == 2


def test_watch_no_sleep_starts_keepalive_thread():
    """No-sleep is default, so keepalive thread should start without explicit flag."""
    resolved_model, versions, dev_version, mock_tr, remote_provider = (
        _make_watch_mocks()
    )
    runner = CliRunner()

    with _patch_watch_common(
        remote_provider, mock_tr, resolved_model, versions, dev_version
    ):
        with patch("truss.cli.utils.common.requests_lib") as mock_requests:
            mock_requests.post.return_value = Mock(status_code=202)
            mock_requests.get.return_value = Mock(status_code=200)
            mock_requests.RequestException = requests.RequestException
            with patch("truss.cli.utils.common.threading.Thread") as mock_thread_cls:
                mock_thread = Mock()
                mock_thread_cls.return_value = mock_thread
                with patch.object(
                    remote_provider, "sync_truss_to_dev_version_with_model"
                ):
                    _result = runner.invoke(
                        truss_cli, ["watch", "/tmp/fake", "--remote", "baseten"]
                    )

    mock_thread_cls.assert_called_once()
    _, kwargs = mock_thread_cls.call_args
    assert kwargs["daemon"] is True
    assert kwargs["target"] == common.keepalive_loop
    thread_args = kwargs["args"]
    assert (
        thread_args[0]
        == "https://model-abc123.api.baseten.co/development/sync/v1/models/model"
    )
    assert thread_args[1] is remote_provider.fetch_auth_header
    mock_thread.start.assert_called_once()


def test_keepalive_loop_constructs_correct_url():
    """Keepalive loop should construct the correct health check URL from hostname."""
    stop_event = threading.Event()

    with patch("truss.cli.utils.common.time.time") as mock_time:
        # First call: start_time, subsequent calls: still within duration
        mock_time.side_effect = [0.0, 100.0, 200.0]

        with patch("truss.cli.utils.common.requests_lib") as mock_requests:
            mock_requests.RequestException = requests.RequestException
            mock_response = Mock(status_code=200)
            mock_requests.get.return_value = mock_response

            # Stop after first iteration
            def stop_after_first(*args, **kwargs):
                stop_event.set()
                return False

            with patch.object(stop_event, "wait", side_effect=stop_after_first):
                common.keepalive_loop(
                    keepalive_url="https://model-abc123.api.baseten.co/development/sync/v1/models/model",
                    header_provider=lambda: {"Authorization": "Api-Key test-key"},
                    stop_event=stop_event,
                )

            # Verify the URL was constructed correctly
            mock_requests.get.assert_called_once_with(
                "https://model-abc123.api.baseten.co/development/sync/v1/models/model",
                headers={"Authorization": "Api-Key test-key"},
                timeout=10,
            )


def test_watch_no_sleep_waits_for_active_status():
    """--no-sleep should poll deployment status until ACTIVE."""
    resolved_model, versions, dev_version, mock_tr, remote_provider = (
        _make_watch_mocks()
    )
    remote_provider.api.get_deployment.side_effect = [
        {"status": "SCALED_TO_ZERO"},
        {"status": "WAKING_UP"},
        {"status": "ACTIVE"},
    ]
    runner = CliRunner()

    with _patch_watch_common(
        remote_provider, mock_tr, resolved_model, versions, dev_version
    ):
        with patch("truss.cli.utils.common.requests_lib") as mock_requests:
            mock_requests.post.return_value = Mock(status_code=202)
            mock_requests.get.return_value = Mock(status_code=200)
            mock_requests.RequestException = requests.RequestException
            with patch("truss.cli.utils.common.threading.Thread") as mock_thread_cls:
                mock_thread_cls.return_value = Mock()
                with patch.object(
                    remote_provider, "sync_truss_to_dev_version_with_model"
                ):
                    result = runner.invoke(
                        truss_cli, ["watch", "/tmp/fake", "--remote", "baseten"]
                    )

    assert result.exit_code == 0
    assert remote_provider.api.get_deployment.call_count == 3


def test_watch_no_sleep_exits_on_failed_deployment():
    """--no-sleep should exit if deployment reaches a terminal failure status."""
    resolved_model, versions, dev_version, mock_tr, remote_provider = (
        _make_watch_mocks()
    )
    remote_provider.api.get_deployment.return_value = {"status": "FAILED"}
    runner = CliRunner()

    with _patch_watch_common(
        remote_provider, mock_tr, resolved_model, versions, dev_version
    ):
        with patch("truss.cli.utils.common.requests_lib") as mock_requests:
            mock_requests.post.return_value = Mock(status_code=202)
            mock_requests.RequestException = requests.RequestException
            result = runner.invoke(
                truss_cli, ["watch", "/tmp/fake", "--remote", "baseten"]
            )

    assert result.exit_code != 0
    assert "Development model failed with status FAILED" in result.output


def test_watch_without_no_sleep_does_not_start_thread():
    """With --no-sleep=false, no keepalive thread should be started."""
    resolved_model, versions, dev_version, mock_tr, remote_provider = (
        _make_watch_mocks()
    )
    runner = CliRunner()

    with _patch_watch_common(
        remote_provider, mock_tr, resolved_model, versions, dev_version
    ):
        with patch("truss.cli.utils.common.requests_lib") as mock_requests:
            mock_requests.post.return_value = Mock(status_code=202)
            mock_requests.RequestException = requests.RequestException
            with patch(
                "truss.cli.utils.common.start_keepalive"
            ) as mock_start_keepalive:
                with patch.object(
                    remote_provider, "sync_truss_to_dev_version_with_model"
                ):
                    _result = runner.invoke(
                        truss_cli,
                        [
                            "watch",
                            "/tmp/fake",
                            "--remote",
                            "baseten",
                            "--no-sleep=false",
                        ],
                    )

    mock_start_keepalive.assert_not_called()


def test_watch_with_tail_starts_background_tail():
    """Test that watch --tail starts tail in background."""
    resolved_model, versions, dev_version, mock_tr, remote_provider = (
        _make_watch_mocks()
    )
    runner = CliRunner()

    with _patch_watch_common(
        remote_provider, mock_tr, resolved_model, versions, dev_version
    ):
        with patch("truss.cli.utils.common.requests_lib") as mock_requests:
            mock_requests.post.return_value = Mock(status_code=202)
            mock_requests.RequestException = requests.RequestException
            with patch("truss.cli.cli._start_tail") as mock_start_tail:
                with patch.object(
                    remote_provider, "sync_truss_to_dev_version_with_model"
                ):
                    result = runner.invoke(
                        truss_cli,
                        ["watch", "/tmp/fake", "--remote", "baseten", "--tail"],
                    )

    assert result.exit_code == 0, result.output
    mock_start_tail.assert_called_once_with(
        remote_provider, "model_id", "dev_version_id", in_background=True
    )


def test_keepalive_loop_continues_before_max_duration():
    """Keepalive loop should keep running before 24 hours."""
    stop_event = threading.Event()

    with patch("truss.cli.utils.common.requests_lib") as mock_requests:
        mock_requests.get.return_value = Mock(status_code=200)
        mock_requests.RequestException = requests.RequestException

        with patch("truss.cli.utils.common.time.time") as mock_time:
            mock_time.side_effect = [
                0,  # start_time = 0
                100,  # iteration 1: elapsed_time check
                100,  # iteration 1: max duration check (100 < 86400 → continue)
                200,  # iteration 2: elapsed_time check
                200,  # iteration 2: max duration check (200 < 86400 → continue)
                86401,  # iteration 3: elapsed_time check
                86401,  # iteration 3: max duration check (86401 > 86400 → exit)
            ]
            with patch(
                "truss.cli.utils.common.os._exit", side_effect=SystemExit(0)
            ) as mock_exit:
                with patch.object(stop_event, "wait"):
                    with pytest.raises(SystemExit):
                        common.keepalive_loop(
                            "https://model-abc123.api.baseten.co",
                            lambda: {"Authorization": "Api-Key fake_key"},
                            stop_event,
                        )

    assert mock_requests.get.call_count == 2
    mock_exit.assert_called_once_with(0)


def test_cli_push_passes_deploy_timeout_minutes_to_create_truss_service(
    custom_model_truss_dir_with_pre_and_post,
    remote,
    mock_baseten_requests,
    mock_upload_truss,
    mock_create_truss_service,
):
    runner = CliRunner()
    with patch("truss.cli.cli.RemoteFactory.create", return_value=remote):
        remote.api.get_teams = Mock(return_value={})
        with patch("truss.cli.cli.resolve_model_team_name", return_value=(None, None)):
            result = runner.invoke(
                truss_cli,
                [
                    "push",
                    str(custom_model_truss_dir_with_pre_and_post),
                    "--remote",
                    "baseten",
                    "--model-name",
                    "model_name",
                    "--deploy-timeout-minutes",
                    "450",
                ],
            )

    assert result.exit_code == 0
    mock_create_truss_service.assert_called_once()
    _, kwargs = mock_create_truss_service.call_args
    assert kwargs["deploy_timeout_minutes"] == 450


def test_cli_push_passes_none_deploy_timeout_minutes_when_not_specified(
    custom_model_truss_dir_with_pre_and_post,
    remote,
    mock_baseten_requests,
    mock_upload_truss,
    mock_create_truss_service,
):
    runner = CliRunner()
    with patch("truss.cli.cli.RemoteFactory.create", return_value=remote):
        remote.api.get_teams = Mock(return_value={})
        with patch("truss.cli.cli.resolve_model_team_name", return_value=(None, None)):
            result = runner.invoke(
                truss_cli,
                [
                    "push",
                    str(custom_model_truss_dir_with_pre_and_post),
                    "--remote",
                    "baseten",
                    "--model-name",
                    "model_name",
                ],
            )

    assert result.exit_code == 0
    mock_create_truss_service.assert_called_once()
    _, kwargs = mock_create_truss_service.call_args
    assert kwargs.get("deploy_timeout_minutes") is None


def test_cli_push_integration_deploy_timeout_minutes_propagated(
    custom_model_truss_dir_with_pre_and_post,
    remote,
    mock_baseten_requests,
    mock_upload_truss,
    mock_create_truss_service,
):
    runner = CliRunner()
    with patch("truss.cli.cli.RemoteFactory.create", return_value=remote):
        remote.api.get_teams = Mock(return_value={})
        with patch("truss.cli.cli.resolve_model_team_name", return_value=(None, None)):
            result = runner.invoke(
                truss_cli,
                [
                    "push",
                    str(custom_model_truss_dir_with_pre_and_post),
                    "--remote",
                    "baseten",
                    "--model-name",
                    "model_name",
                    "--environment",
                    "staging",
                    "--deploy-timeout-minutes",
                    "750",
                ],
            )

    assert result.exit_code == 0
    mock_create_truss_service.assert_called_once()
    _, kwargs = mock_create_truss_service.call_args
    assert kwargs["deploy_timeout_minutes"] == 750
    assert kwargs["environment"] == "staging"


def test_cli_push_api_integration_deploy_timeout_minutes_propagated(
    custom_model_truss_dir_with_pre_and_post,
    mock_remote_factory,
    temp_trussrc_dir,
    mock_available_config_names,
):
    mock_service = MagicMock()
    mock_service.model_id = "model_id"
    mock_service.model_version_id = "version_id"
    mock_remote_factory.push.return_value = mock_service

    runner = CliRunner()
    with patch(
        "truss.cli.cli.RemoteFactory.get_available_config_names",
        return_value=["baseten"],
    ):
        result = runner.invoke(
            truss_cli,
            [
                "push",
                str(custom_model_truss_dir_with_pre_and_post),
                "--remote",
                "baseten",
                "--model-name",
                "test_model",
                "--deploy-timeout-minutes",
                "1200",
            ],
        )

    assert result.exit_code == 0
    mock_remote_factory.push.assert_called_once()
    _, push_kwargs = mock_remote_factory.push.call_args
    assert push_kwargs.get("deploy_timeout_minutes") == 1200


def test_whoami_basic():
    """Test basic whoami command."""
    runner = CliRunner()

    mock_user = RemoteUser("test_workspace", "user@example.com")

    with patch("truss.cli.remote_cli.inquire_remote_name", return_value="baseten"):
        with patch("truss.api.whoami", return_value=mock_user) as mock_whoami_fn:
            result = runner.invoke(truss_cli, ["whoami", "--remote", "baseten"])

    assert result.exit_code == 0
    assert "test_workspace\\user@example.com" in result.output
    mock_whoami_fn.assert_called_once_with("baseten")


def test_whoami_with_show_oidc():
    """Test whoami command with --show-oidc flag displays OIDC information."""
    runner = CliRunner()

    mock_user = RemoteUser("test_workspace", "user@example.com")
    mock_oidc_info = OidcInfo(
        org_id="PJAd5Q0",
        teams=[
            OidcTeamInfo(id="wgeyxoq", name="Default Team"),
            OidcTeamInfo(id="abc123", name="ML Team"),
        ],
        issuer="https://oidc.baseten.co",
        audience="oidc.baseten.co",
        workload_types=["model_container", "model_build"],
    )

    mock_remote = MagicMock()
    mock_remote.get_oidc_info.return_value = mock_oidc_info

    with patch("truss.cli.remote_cli.inquire_remote_name", return_value="baseten"):
        with patch("truss.api.whoami", return_value=mock_user):
            with patch("truss.cli.cli.RemoteFactory.create", return_value=mock_remote):
                result = runner.invoke(
                    truss_cli, ["whoami", "--remote", "baseten", "--show-oidc"]
                )

    assert result.exit_code == 0
    assert "test_workspace\\user@example.com" in result.output
    assert "OIDC Configuration for Workload Identity" in result.output
    assert "PJAd5Q0" in result.output
    assert "wgeyxoq (Default Team)" in result.output
    assert "abc123 (ML Team)" in result.output
    assert "https://oidc.baseten.co" in result.output
    assert "oidc.baseten.co" in result.output


def test_whoami_with_show_aws_assume_role():
    """Test whoami --show-aws-assume-role prints the role ARN and external ID."""
    runner = CliRunner()

    mock_user = RemoteUser("test_workspace", "user@example.com")
    mock_remote = MagicMock()
    mock_remote.get_aws_assume_role_info.return_value = AwsAssumeRoleInfo(
        role_arn="arn:aws:iam::337139236424:role/baseten-customer-access",
        external_id="baseten-2fdd8a01c4c34e6bb92a2b96fca29b70",
    )

    with patch("truss.cli.remote_cli.inquire_remote_name", return_value="baseten"):
        with patch("truss.api.whoami", return_value=mock_user):
            with patch("truss.cli.cli.RemoteFactory.create", return_value=mock_remote):
                result = runner.invoke(
                    truss_cli,
                    ["whoami", "--remote", "baseten", "--show-aws-assume-role"],
                )

    assert result.exit_code == 0
    assert "test_workspace\\user@example.com" in result.output
    assert (
        "Baseten Role ARN: arn:aws:iam::337139236424:role/baseten-customer-access"
        in result.output
    )
    assert "AWS External ID: baseten-2fdd8a01c4c34e6bb92a2b96fca29b70" in result.output


def test_whoami_show_aws_assume_role_not_enabled():
    """Test whoami --show-aws-assume-role fails clearly when the method is not
    enabled for the organization."""
    runner = CliRunner()

    mock_user = RemoteUser("test_workspace", "user@example.com")
    mock_remote = MagicMock()
    mock_remote.get_aws_assume_role_info.return_value = None

    with patch("truss.cli.remote_cli.inquire_remote_name", return_value="baseten"):
        with patch("truss.api.whoami", return_value=mock_user):
            with patch("truss.cli.cli.RemoteFactory.create", return_value=mock_remote):
                result = runner.invoke(
                    truss_cli,
                    ["whoami", "--remote", "baseten", "--show-aws-assume-role"],
                )

    assert result.exit_code != 0
    assert "not enabled for this organization" in result.output


def test_push_defaults_to_published(
    custom_model_truss_dir_with_pre_and_post,
    remote,
    mock_baseten_requests,
    mock_upload_truss,
    mock_create_truss_service,
):
    """Test that push defaults to published deployment (is_draft=False)."""
    runner = CliRunner()
    with patch("truss.cli.cli.RemoteFactory.create", return_value=remote):
        remote.api.get_teams = Mock(return_value={})
        with patch("truss.cli.cli.resolve_model_team_name", return_value=(None, None)):
            result = runner.invoke(
                truss_cli,
                [
                    "push",
                    str(custom_model_truss_dir_with_pre_and_post),
                    "--remote",
                    "baseten",
                    "--model-name",
                    "model_name",
                ],
            )

    assert result.exit_code == 0
    mock_create_truss_service.assert_called_once()
    _, kwargs = mock_create_truss_service.call_args
    assert kwargs["is_draft"] is False


def test_push_no_cache_sets_build_no_cache_on_config(
    custom_model_truss_dir_with_pre_and_post,
    remote,
    mock_baseten_requests,
    mock_upload_truss,
    mock_create_truss_service,
):
    runner = CliRunner()
    mock_service = MagicMock()
    mock_service.is_draft = False
    mock_service.logs_url = "https://example.com/logs"
    remote.push = Mock(return_value=mock_service)

    with patch("truss.cli.cli.RemoteFactory.create", return_value=remote):
        remote.api.get_teams = Mock(return_value={})
        with patch("truss.cli.cli.resolve_model_team_name", return_value=(None, None)):
            result = runner.invoke(
                truss_cli,
                [
                    "push",
                    str(custom_model_truss_dir_with_pre_and_post),
                    "--remote",
                    "baseten",
                    "--model-name",
                    "model_name",
                    "--no-cache",
                ],
            )

    assert result.exit_code == 0
    remote.push.assert_called_once()
    truss_handle = remote.push.call_args[1]["truss_handle"]
    assert truss_handle.spec.config.build.no_cache is True


def test_push_without_no_cache_leaves_build_no_cache_false(
    custom_model_truss_dir_with_pre_and_post,
    remote,
    mock_baseten_requests,
    mock_upload_truss,
    mock_create_truss_service,
):
    runner = CliRunner()
    mock_service = MagicMock()
    mock_service.is_draft = False
    mock_service.logs_url = "https://example.com/logs"
    remote.push = Mock(return_value=mock_service)

    with patch("truss.cli.cli.RemoteFactory.create", return_value=remote):
        remote.api.get_teams = Mock(return_value={})
        with patch("truss.cli.cli.resolve_model_team_name", return_value=(None, None)):
            result = runner.invoke(
                truss_cli,
                [
                    "push",
                    str(custom_model_truss_dir_with_pre_and_post),
                    "--remote",
                    "baseten",
                    "--model-name",
                    "model_name",
                ],
            )

    assert result.exit_code == 0
    remote.push.assert_called_once()
    truss_handle = remote.push.call_args[1]["truss_handle"]
    assert truss_handle.spec.config.build.no_cache is False


def test_push_publish_flag_shows_deprecation_warning(
    custom_model_truss_dir_with_pre_and_post,
    remote,
    mock_baseten_requests,
    mock_upload_truss,
    mock_create_truss_service,
):
    """Test that --publish flag shows deprecation warning."""
    runner = CliRunner()
    with patch("truss.cli.cli.RemoteFactory.create", return_value=remote):
        remote.api.get_teams = Mock(return_value={})
        with patch("truss.cli.cli.resolve_model_team_name", return_value=(None, None)):
            result = runner.invoke(
                truss_cli,
                [
                    "push",
                    str(custom_model_truss_dir_with_pre_and_post),
                    "--remote",
                    "baseten",
                    "--model-name",
                    "model_name",
                    "--publish",
                ],
            )

    assert result.exit_code == 0
    assert "DEPRECATED" in result.output


def test_push_output_shows_model_id_deployment_id_and_endpoint(
    custom_model_truss_dir_with_pre_and_post,
    remote,
    mock_baseten_requests,
    mock_upload_truss,
    mock_create_truss_service,
):
    """A successful push surfaces model_id, deployment_id, and endpoint as
    labeled lines so first-time users don't have to parse them out of the
    logs URL."""
    runner = CliRunner()
    remote.push = Mock(return_value=_make_mock_service())

    with patch("truss.cli.cli.RemoteFactory.create", return_value=remote):
        remote.api.get_teams = Mock(return_value={})
        with patch("truss.cli.cli.resolve_model_team_name", return_value=(None, None)):
            result = runner.invoke(
                truss_cli,
                [
                    "push",
                    str(custom_model_truss_dir_with_pre_and_post),
                    "--remote",
                    "baseten",
                    "--model-name",
                    "model_name",
                ],
            )

    assert result.exit_code == 0, result.output
    assert "Model ID:" in result.output
    assert "model_id" in result.output
    assert "Deployment ID:" in result.output
    assert "version_id" in result.output
    assert "Endpoint:" in result.output
    assert "https://model-model_id.api.baseten.co" in result.output
    assert "Logs:" in result.output
    assert "https://app.baseten.co/models/model_id/logs/version_id" in result.output


def test_push_watch_creates_development_deployment(
    custom_model_truss_dir_with_pre_and_post,
    remote,
    mock_baseten_requests,
    mock_upload_truss,
    mock_create_truss_service,
):
    """Test that --watch creates a development deployment (is_draft=True)."""
    runner = CliRunner()

    # Mock the service to return is_draft=True and have poll_deployment_status
    mock_service = MagicMock()
    mock_service.is_draft = True
    mock_service.logs_url = "https://example.com/logs"
    mock_service.poll_deployment.return_value = iter([{"status": "MODEL_READY"}])
    remote.push = Mock(return_value=mock_service)

    with patch("truss.cli.cli.RemoteFactory.create", return_value=remote):
        remote.api.get_teams = Mock(return_value={})
        with patch("truss.cli.cli.resolve_model_team_name", return_value=(None, None)):
            with patch.object(remote, "sync_truss_to_dev_version_by_name"):
                _result = runner.invoke(
                    truss_cli,
                    [
                        "push",
                        str(custom_model_truss_dir_with_pre_and_post),
                        "--remote",
                        "baseten",
                        "--model-name",
                        "model_name",
                        "--watch",
                    ],
                )

    # Check push was called with publish=False
    remote.push.assert_called_once()
    _, kwargs = remote.push.call_args
    assert kwargs["publish"] is False


def test_push_watch_with_promote_fails():
    """Test that --watch with --promote fails."""
    mock_truss = Mock()
    mock_truss.spec.config.runtime.transport.kind = "http"
    mock_truss.spec.config.resources.instance_type = None
    mock_truss.spec.config.build = None
    mock_truss.spec.config.trt_llm = None

    runner = CliRunner()

    with patch("truss.cli.cli._get_truss_from_directory", return_value=mock_truss):
        result = runner.invoke(
            truss_cli,
            [
                "push",
                "test_truss",
                "--remote",
                "remote1",
                "--model-name",
                "name",
                "--watch",
                "--promote",
            ],
        )

    assert result.exit_code == 2
    assert "Cannot use --watch with --promote" in result.output or (
        result.exception
        and "Cannot use --watch with --promote" in str(result.exception.__context__)
    )


def test_push_watch_with_environment_fails():
    """Test that --watch with --environment fails."""
    mock_truss = Mock()
    mock_truss.spec.config.runtime.transport.kind = "http"
    mock_truss.spec.config.resources.instance_type = None
    mock_truss.spec.config.build = None
    mock_truss.spec.config.trt_llm = None

    runner = CliRunner()

    with patch("truss.cli.cli._get_truss_from_directory", return_value=mock_truss):
        result = runner.invoke(
            truss_cli,
            [
                "push",
                "test_truss",
                "--remote",
                "remote1",
                "--model-name",
                "name",
                "--watch",
                "--environment",
                "staging",
            ],
        )

    assert result.exit_code == 2
    assert "Cannot use --watch with --environment" in result.output or (
        result.exception
        and "Cannot use --watch with --environment" in str(result.exception.__context__)
    )


def test_push_watch_with_tail_starts_background_tail(
    custom_model_truss_dir_with_pre_and_post,
    remote,
    mock_baseten_requests,
    mock_upload_truss,
    mock_create_truss_service,
):
    """Test that --watch with --tail starts tail in background."""
    runner = CliRunner()

    mock_service = MagicMock(spec=BasetenService)
    mock_service.is_draft = True
    mock_service.logs_url = "https://example.com/logs"
    mock_service.model_id = "model_id"
    mock_service.model_version_id = "version_id"
    mock_service.poll_deployment.return_value = iter([{"status": "LOADING_MODEL"}])
    remote.push = Mock(return_value=mock_service)

    mock_resolve = Mock(
        return_value=(
            {
                "id": "model_id",
                "name": "model_name",
                "hostname": "https://model.api.baseten.co",
            },
            [{"id": "version_id", "is_draft": True}],
        )
    )

    with patch("truss.cli.cli.RemoteFactory.create", return_value=remote):
        remote.api.get_teams = Mock(return_value={})
        with patch("truss.cli.cli.resolve_model_team_name", return_value=(None, None)):
            with patch("truss.cli.cli.resolve_model_for_watch", mock_resolve):
                with patch("truss.cli.cli._start_watch_mode"):
                    with patch("truss.cli.cli._start_tail") as mock_start_tail:
                        result = runner.invoke(
                            truss_cli,
                            [
                                "push",
                                str(custom_model_truss_dir_with_pre_and_post),
                                "--remote",
                                "baseten",
                                "--model-name",
                                "model_name",
                                "--watch",
                                "--tail",
                            ],
                        )

    assert result.exit_code == 0, result.output
    mock_start_tail.assert_called_once_with(
        remote, "model_id", "version_id", in_background=True
    )


def test_push_watch_with_publish_fails():
    """Test that --watch with --publish fails."""
    mock_truss = Mock()
    mock_truss.spec.config.runtime.transport.kind = "http"
    mock_truss.spec.config.resources.instance_type = None
    mock_truss.spec.config.build = None
    mock_truss.spec.config.trt_llm = None

    runner = CliRunner()

    with patch("truss.cli.cli._get_truss_from_directory", return_value=mock_truss):
        result = runner.invoke(
            truss_cli,
            [
                "push",
                "test_truss",
                "--remote",
                "remote1",
                "--model-name",
                "name",
                "--watch",
                "--publish",
            ],
        )

    assert result.exit_code == 2
    assert "Cannot use --watch with --publish" in result.output or (
        result.exception
        and "Cannot use --watch with --publish" in str(result.exception.__context__)
    )


def test_push_watch_no_sleep_without_watch_fails():
    """--watch-no-sleep without --watch should fail."""
    mock_truss = Mock()
    mock_truss.spec.config.runtime.transport.kind = "http"
    mock_truss.spec.config.resources.instance_type = None
    mock_truss.spec.config.build = None
    mock_truss.spec.config.trt_llm = None

    runner = CliRunner()

    with patch("truss.cli.cli._get_truss_from_directory", return_value=mock_truss):
        result = runner.invoke(
            truss_cli,
            [
                "push",
                "test_truss",
                "--remote",
                "remote1",
                "--model-name",
                "name",
                "--watch-no-sleep=false",
            ],
        )

    assert result.exit_code != 0
    assert "--watch-no-sleep requires --watch" in result.output or (
        result.exception
        and "--watch-no-sleep requires --watch" in str(result.exception.__context__)
    )


def test_push_watch_no_sleep_starts_keepalive(
    custom_model_truss_dir_with_pre_and_post,
    remote,
    mock_baseten_requests,
    mock_upload_truss,
    mock_create_truss_service,
):
    """Test that --watch starts the keepalive thread by default before entering watch mode."""
    runner = CliRunner()

    mock_service = MagicMock()
    mock_service.is_draft = True
    mock_service.logs_url = "https://example.com/logs"
    mock_service.poll_deployment.return_value = iter([{"status": "LOADING_MODEL"}])
    remote.push = Mock(return_value=mock_service)

    mock_resolve = Mock(
        return_value=(
            {
                "id": "model_id",
                "name": "model_name",
                "hostname": "https://model.api.baseten.co",
            },
            [{"id": "version_id", "is_draft": True}],
        )
    )
    mock_start_watch = Mock()
    mock_start_keepalive = Mock()

    with patch("truss.cli.cli.RemoteFactory.create", return_value=remote):
        remote.api.get_teams = Mock(return_value={})
        with patch("truss.cli.cli.resolve_model_team_name", return_value=(None, None)):
            with patch("truss.cli.cli.resolve_model_for_watch", mock_resolve):
                with patch("truss.cli.cli._start_watch_mode", mock_start_watch):
                    with patch(
                        "truss.cli.cli.common.start_keepalive", mock_start_keepalive
                    ):
                        result = runner.invoke(
                            truss_cli,
                            [
                                "push",
                                str(custom_model_truss_dir_with_pre_and_post),
                                "--remote",
                                "baseten",
                                "--model-name",
                                "model_name",
                                "--watch",
                            ],
                        )

    assert result.exit_code == 0
    mock_start_keepalive.assert_called_once_with(
        "https://model.api.baseten.co",
        remote.fetch_auth_header,
        ping_path="v1/models/model",
        on_response=remote.note_auth_response,
    )
    mock_start_watch.assert_called_once()


def test_push_wait_with_tail_starts_background_tail(
    custom_model_truss_dir_with_pre_and_post,
    remote,
    mock_baseten_requests,
    mock_upload_truss,
    mock_create_truss_service,
):
    """Test that --wait with --tail starts tail in background."""
    runner = CliRunner()

    mock_service = MagicMock(spec=BasetenService)
    mock_service.is_draft = False
    mock_service.logs_url = "https://example.com/logs"
    mock_service.model_id = "model_id"
    mock_service.model_version_id = "version_id"
    mock_service.poll_deployment.return_value = iter([{"status": "ACTIVE"}])
    remote.push = Mock(return_value=mock_service)

    with patch("truss.cli.cli.RemoteFactory.create", return_value=remote):
        remote.api.get_teams = Mock(return_value={})
        with patch("truss.cli.cli.resolve_model_team_name", return_value=(None, None)):
            with patch("truss.cli.cli._start_tail") as mock_start_tail:
                result = runner.invoke(
                    truss_cli,
                    [
                        "push",
                        str(custom_model_truss_dir_with_pre_and_post),
                        "--remote",
                        "baseten",
                        "--model-name",
                        "model_name",
                        "--wait",
                        "--tail",
                    ],
                )

    assert result.exit_code == 0, result.output
    mock_start_tail.assert_called_once_with(
        remote, "model_id", "version_id", in_background=True
    )


def test_push_watch_enters_watch_mode_on_deploying_status(
    custom_model_truss_dir_with_pre_and_post,
    remote,
    mock_baseten_requests,
    mock_upload_truss,
    mock_create_truss_service,
):
    """Test that --watch enters watch mode early when status is LOADING_MODEL,
    without waiting for ACTIVE."""
    runner = CliRunner()

    mock_service = MagicMock()
    mock_service.is_draft = True
    mock_service.logs_url = "https://example.com/logs"
    # Simulate: BUILDING -> LOADING_MODEL — never reaches ACTIVE
    mock_service.poll_deployment.return_value = iter(
        [{"status": "BUILDING"}, {"status": "LOADING_MODEL"}]
    )
    remote.push = Mock(return_value=mock_service)

    mock_resolve = Mock(
        return_value=(
            {
                "id": "model_id",
                "name": "model_name",
                "hostname": "https://model.api.baseten.co",
            },
            [{"id": "version_id", "is_draft": True}],
        )
    )
    mock_start_watch = Mock()

    with patch("truss.cli.cli.RemoteFactory.create", return_value=remote):
        remote.api.get_teams = Mock(return_value={})
        with patch("truss.cli.cli.resolve_model_team_name", return_value=(None, None)):
            with patch("truss.cli.cli.resolve_model_for_watch", mock_resolve):
                with patch("truss.cli.cli._start_watch_mode", mock_start_watch):
                    with patch("truss.cli.cli.common.start_keepalive"):
                        result = runner.invoke(
                            truss_cli,
                            [
                                "push",
                                str(custom_model_truss_dir_with_pre_and_post),
                                "--remote",
                                "baseten",
                                "--model-name",
                                "model_name",
                                "--watch",
                            ],
                        )

    assert result.exit_code == 0
    mock_start_watch.assert_called_once()


def test_push_watch_still_exits_on_deploy_failed(
    custom_model_truss_dir_with_pre_and_post,
    remote,
    mock_baseten_requests,
    mock_upload_truss,
    mock_create_truss_service,
):
    """Test that --watch still sys.exit(1) on a real failure like DEPLOY_FAILED."""
    runner = CliRunner()

    mock_service = MagicMock()
    mock_service.is_draft = True
    mock_service.logs_url = "https://example.com/logs"
    mock_service.poll_deployment.return_value = iter(
        [{"status": "BUILDING"}, {"status": "DEPLOY_FAILED"}]
    )
    remote.push = Mock(return_value=mock_service)

    with patch("truss.cli.cli.RemoteFactory.create", return_value=remote):
        remote.api.get_teams = Mock(return_value={})
        with patch("truss.cli.cli.resolve_model_team_name", return_value=(None, None)):
            result = runner.invoke(
                truss_cli,
                [
                    "push",
                    str(custom_model_truss_dir_with_pre_and_post),
                    "--remote",
                    "baseten",
                    "--model-name",
                    "model_name",
                    "--watch",
                ],
            )

    # Should still exit with error on a hard failure
    assert result.exit_code == 1


def test_push_with_model_name_flag_does_not_write_to_config(
    custom_model_truss_dir_with_pre_and_post,
    remote,
    mock_baseten_requests,
    mock_upload_truss,
    mock_create_truss_service,
):
    """--model-name should be used for the push but not written back to config.yaml."""
    runner = CliRunner()
    with patch("truss.cli.cli.RemoteFactory.create", return_value=remote):
        remote.api.get_teams = Mock(return_value={})
        with patch("truss.cli.cli.resolve_model_team_name", return_value=(None, None)):
            with patch(
                "truss.base.truss_config.TrussConfig.write_to_yaml_file"
            ) as mock_write:
                result = runner.invoke(
                    truss_cli,
                    [
                        "push",
                        str(custom_model_truss_dir_with_pre_and_post),
                        "--remote",
                        "baseten",
                        "--model-name",
                        "override-name",
                    ],
                )

    assert result.exit_code == 0
    mock_write.assert_not_called()
    _, kwargs = mock_create_truss_service.call_args
    assert kwargs["model_name"] == "override-name"


def test_watch_model_name_flag_overrides_config(
    custom_model_truss_dir_with_pre_and_post,
):
    """--model-name on `truss watch` should be passed to resolve_model_for_watch."""
    resolved_model, versions, dev_version, mock_tr, remote_provider = (
        _make_watch_mocks()
    )
    # Config has a different name than what --model-name provides
    mock_tr.spec.config.model_name = "config-name"

    runner = CliRunner()
    with _patch_watch_common(
        remote_provider, mock_tr, resolved_model, versions, dev_version
    ):
        with patch("truss.cli.cli.resolve_model_for_watch") as mock_resolve:
            mock_resolve.return_value = (resolved_model, versions)
            with patch("truss.cli.utils.common.requests_lib") as mock_requests:
                mock_requests.post.return_value = Mock(status_code=202)
                mock_requests.RequestException = __import__("requests").RequestException
                with patch("truss.cli.utils.common.start_keepalive"):
                    with patch.object(
                        remote_provider, "sync_truss_to_dev_version_with_model"
                    ):
                        runner.invoke(
                            truss_cli,
                            [
                                "watch",
                                "/tmp/fake",
                                "--remote",
                                "baseten",
                                "--model-name",
                                "flag-name",
                            ],
                        )

    # The flag value should be used, not the config value
    first_call_args = mock_resolve.call_args_list[0]
    assert first_call_args[0][1] == "flag-name"


def _make_mock_service(**overrides):
    mock_service = MagicMock(spec=BasetenService)
    mock_service.is_draft = False
    mock_service.model_id = "model_id"
    mock_service.model_version_id = "version_id"
    mock_service.hostname = "https://model-model_id.api.baseten.co"
    mock_service.predict_url = (
        "https://model.api.baseten.co/deployment/version_id/predict"
    )
    mock_service.logs_url = "https://app.baseten.co/models/model_id/logs/version_id"
    for k, v in overrides.items():
        setattr(mock_service, k, v)
    return mock_service


def _invoke_push_json(runner, truss_dir, remote, extra_args=None):
    args = [
        "push",
        str(truss_dir),
        "--remote",
        "baseten",
        "--model-name",
        "model_name",
        "--output",
        "json",
    ]
    if extra_args:
        args.extend(extra_args)

    with patch("truss.cli.cli.RemoteFactory.create", return_value=remote):
        remote.api.get_teams = Mock(return_value={})
        with patch("truss.cli.cli.resolve_model_team_name", return_value=(None, None)):
            return runner.invoke(truss_cli, args)


@pytest.mark.skipif(
    sys.version_info < (3, 10),
    reason="needs click>=8.2 CliRunner stdout/stderr split, only available on Python 3.10+",
)
def test_push_json_output_success(custom_model_truss_dir_with_pre_and_post, remote):
    runner = CliRunner()
    remote.push = Mock(return_value=_make_mock_service())
    result = _invoke_push_json(runner, custom_model_truss_dir_with_pre_and_post, remote)

    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert data["model_id"] == "model_id"
    assert data["model_version_id"] == "version_id"
    assert "predict_url" in data
    assert "logs_url" in data
    assert data["is_draft"] is False
    assert "deployment" not in data


@pytest.mark.skipif(
    sys.version_info < (3, 10),
    reason="needs click>=8.2 CliRunner stdout/stderr split, only available on Python 3.10+",
)
def test_push_json_output_wait_success(
    custom_model_truss_dir_with_pre_and_post, remote
):
    runner = CliRunner()
    deployment_response = {"status": "ACTIVE", "id": "deploy_id", "replicas": 1}
    mock_service = _make_mock_service()
    mock_service.poll_deployment.return_value = iter([deployment_response])
    remote.push = Mock(return_value=mock_service)
    result = _invoke_push_json(
        runner, custom_model_truss_dir_with_pre_and_post, remote, ["--wait"]
    )

    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert data["model_id"] == "model_id"
    assert data["deployment"] == deployment_response


@pytest.mark.skipif(
    sys.version_info < (3, 10),
    reason="needs click>=8.2 CliRunner stdout/stderr split, only available on Python 3.10+",
)
def test_push_json_output_wait_deploy_failed(
    custom_model_truss_dir_with_pre_and_post, remote
):
    runner = CliRunner()
    failed_deployment = {"status": "DEPLOY_FAILED", "id": "deploy_id", "error": "OOM"}
    mock_service = _make_mock_service()
    mock_service.poll_deployment.return_value = iter(
        [{"status": "BUILDING"}, failed_deployment]
    )
    remote.push = Mock(return_value=mock_service)
    result = _invoke_push_json(
        runner, custom_model_truss_dir_with_pre_and_post, remote, ["--wait"]
    )

    assert result.exit_code == 1
    data = json.loads(result.stdout)
    assert "error" in data
    assert data["error"]["message"] == "Deployment failed with status DEPLOY_FAILED."
    assert data["error"]["deployment"] == failed_deployment


@pytest.mark.skipif(
    sys.version_info < (3, 10),
    reason="needs click>=8.2 CliRunner stdout/stderr split, only available on Python 3.10+",
)
def test_push_json_output_wait_deploy_failed_includes_failure_reason(
    custom_model_truss_dir_with_pre_and_post, remote
):
    runner = CliRunner()
    failed_deployment = {
        "status": "DEPLOY_FAILED",
        "id": "deploy_id",
        "failure_reason": "hf://org/repo@main: No files found to mirror",
    }
    mock_service = _make_mock_service()
    mock_service.poll_deployment.return_value = iter([failed_deployment])
    remote.push = Mock(return_value=mock_service)
    result = _invoke_push_json(
        runner, custom_model_truss_dir_with_pre_and_post, remote, ["--wait"]
    )

    assert result.exit_code == 1
    assert json.loads(result.stdout)["error"]["message"] == (
        "Deployment failed with status DEPLOY_FAILED. "
        "Reason: hf://org/repo@main: No files found to mirror"
    )


def _invoke_download(args):
    runner = CliRunner()
    return runner.invoke(truss_cli, ["download", *args])


def test_download_requires_out_file_or_out_dir():
    result = _invoke_download(["--model-id", "m", "--deployment-id", "d"])
    assert result.exit_code != 0
    assert "--out-file" in result.output
    assert "--out-dir" in result.output


def test_download_rejects_both_out_file_and_out_dir():
    result = _invoke_download(
        [
            "--model-id",
            "m",
            "--deployment-id",
            "d",
            "--out-file",
            "f.tar",
            "--out-dir",
            "dir",
        ]
    )
    assert result.exit_code != 0
    assert "--out-file" in result.output
    assert "--out-dir" in result.output


def test_download_rejects_missing_parent_dir(tmp_path):
    result = _invoke_download(
        [
            "--model-id",
            "m",
            "--deployment-id",
            "d",
            "--out-file",
            str(tmp_path / "nonexistent" / "f.tar"),
        ]
    )
    assert result.exit_code != 0
    assert "Parent directory does not exist" in result.output


def test_download_rejects_existing_file_without_overwrite(tmp_path):
    existing = tmp_path / "model.tar"
    existing.touch()
    result = _invoke_download(
        ["--model-id", "m", "--deployment-id", "d", "--out-file", str(existing)]
    )
    assert result.exit_code != 0
    assert "File already exists" in result.output
    assert "--overwrite" in result.output


@pytest.mark.parametrize("existing", [False, True])
def test_failed_archive_download_preserves_destination(tmp_path, existing):
    output = tmp_path / "model.tar"
    if existing:
        output.write_bytes(b"previous model archive")

    def interrupted_stream(chunk_size):
        yield b"partial new archive"
        raise requests.exceptions.ChunkedEncodingError("connection lost")

    response = MagicMock()
    response.__enter__.return_value = response
    response.iter_content.side_effect = interrupted_stream
    args = ["--model-id", "m", "--deployment-id", "d", "--out-file", str(output)]
    if existing:
        args.append("--overwrite")

    with (
        patch("truss.cli.cli.RemoteFactory.create"),
        patch("truss.cli.remote_cli.inquire_remote_name", return_value="remote1"),
        patch("truss.cli.cli.requests.get", return_value=response),
    ):
        result = _invoke_download(args)
        assert result.exit_code != 0
        assert "connection lost" in result.output
        if existing:
            assert output.read_bytes() == b"previous model archive"
        else:
            assert not output.exists()

        response.iter_content.side_effect = None
        response.iter_content.return_value = [b"complete ", b"new archive"]
        result = _invoke_download(args)
        assert result.exit_code == 0, result.output
        assert output.read_bytes() == b"complete new archive"
        assert list(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize("hard_links_supported", [True, False])
def test_download_cannot_overwrite_archive_created_while_streaming(
    tmp_path, monkeypatch, hard_links_supported
):
    output = tmp_path / "model.tar"
    if not hard_links_supported:
        monkeypatch.setattr(
            "truss.cli.cli.os.link", Mock(side_effect=OSError(errno.EOPNOTSUPP, "link"))
        )

    def stream(chunk_size):
        yield b"new archive"
        output.write_bytes(b"another download")

    response = MagicMock()
    response.__enter__.return_value = response
    response.iter_content.side_effect = stream
    with (
        patch("truss.cli.cli.RemoteFactory.create"),
        patch("truss.cli.remote_cli.inquire_remote_name", return_value="remote1"),
        patch("truss.cli.cli.requests.get", return_value=response),
    ):
        result = _invoke_download(
            ["--model-id", "m", "--deployment-id", "d", "--out-file", str(output)]
        )

    assert result.exit_code != 0
    assert "File already exists" in result.output
    assert output.read_bytes() == b"another download"
    assert list(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize("replace_fails", [False, True])
def test_archive_publication_when_hard_links_are_unavailable(
    tmp_path, monkeypatch, replace_fails
):
    staged = tmp_path / "staged"
    staged.write_bytes(b"complete archive")
    output = tmp_path / "model.tar"
    monkeypatch.setattr(
        "truss.cli.cli.os.link", Mock(side_effect=OSError(errno.EOPNOTSUPP, "link"))
    )

    if replace_fails:
        monkeypatch.setattr(
            Path, "replace", Mock(side_effect=PermissionError("rename"))
        )
        with pytest.raises(PermissionError, match="rename"):
            _publish_downloaded_archive(staged, output, overwrite=False)
        assert not output.exists()
    else:
        _publish_downloaded_archive(staged, output, overwrite=False)
        assert output.read_bytes() == b"complete archive"


def test_download_rejects_nonempty_dir_without_overwrite(tmp_path):
    out = tmp_path / "model"
    out.mkdir()
    (out / "something.txt").touch()
    result = _invoke_download(
        ["--model-id", "m", "--deployment-id", "d", "--out-dir", str(out)]
    )
    assert result.exit_code != 0
    assert "Directory is not empty" in result.output
    assert "--overwrite" in result.output


def test_download_allows_existing_empty_dir(tmp_path):
    out = tmp_path / "model"
    out.mkdir()
    mock_remote = MagicMock()
    mock_remote.api.get_deployment_download_url.return_value = (
        "https://presigned.example.com"
    )
    mock_response = MagicMock()
    mock_response.raw = MagicMock()
    with (
        patch("truss.cli.cli.RemoteFactory.create", return_value=mock_remote),
        patch("truss.cli.remote_cli.inquire_remote_name", return_value="remote1"),
        patch("truss.cli.cli.requests.get", return_value=mock_response),
        patch("truss.cli.cli.tarfile.open"),
    ):
        result = _invoke_download(
            ["--model-id", "m", "--deployment-id", "d", "--out-dir", str(out)]
        )
    assert result.exit_code == 0
    assert "Extracted to" in result.output


def _invoke_download_with_tar(out: Path, members: dict[str, bytes]):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    buf.seek(0)
    mock_remote = MagicMock()
    mock_remote.api.get_deployment_download_url.return_value = (
        "https://presigned.example.com"
    )
    mock_response = MagicMock()
    mock_response.raw = buf
    mock_response.__enter__.return_value = mock_response
    with (
        patch("truss.cli.cli.RemoteFactory.create", return_value=mock_remote),
        patch("truss.cli.remote_cli.inquire_remote_name", return_value="remote1"),
        patch("truss.cli.cli.requests.get", return_value=mock_response),
    ):
        return _invoke_download(
            ["--model-id", "m", "--deployment-id", "d", "--out-dir", str(out)]
        )


def test_download_extracts_out_dir(tmp_path):
    out = tmp_path / "model"
    result = _invoke_download_with_tar(out, {"model/model.py": b"hello"})
    assert result.exit_code == 0, result.output
    assert (out / "model" / "model.py").read_bytes() == b"hello"


def test_download_out_dir_rejects_path_traversal(tmp_path):
    out = tmp_path / "model"
    result = _invoke_download_with_tar(out, {"../escape.txt": b"x"})
    assert result.exit_code != 0
    assert "OutsideDestinationError" in result.output
    assert not (tmp_path / "escape.txt").exists()


def _invoke_model_config(args):
    runner = CliRunner()
    return runner.invoke(truss_cli, ["model-config", *args])


def _patch_model_config_remote(response):
    mock_remote = MagicMock()
    mock_remote.api.get_deployment_config.return_value = response
    return mock_remote


def test_model_config_text_prefers_raw():
    mock_remote = _patch_model_config_remote(
        {"config": {"model_name": "foo"}, "raw_config": "model_name: foo  # neat\n"}
    )
    with (
        patch("truss.cli.cli.RemoteFactory.create", return_value=mock_remote),
        patch("truss.cli.remote_cli.inquire_remote_name", return_value="remote1"),
    ):
        result = _invoke_model_config(["--model-id", "m", "--deployment-id", "d"])
    assert result.exit_code == 0
    assert result.output == "model_name: foo  # neat\n"
    mock_remote.api.get_deployment_config.assert_called_once_with("m", "d")


def test_model_config_text_falls_back_to_parsed_when_raw_null():
    mock_remote = _patch_model_config_remote(
        {"config": {"model_name": "foo", "resources": {"cpu": "1"}}, "raw_config": None}
    )
    with (
        patch("truss.cli.cli.RemoteFactory.create", return_value=mock_remote),
        patch("truss.cli.remote_cli.inquire_remote_name", return_value="remote1"),
    ):
        result = _invoke_model_config(["--model-id", "m", "--deployment-id", "d"])
    assert result.exit_code == 0
    # Output is a TrussConfig roundtrip with verbose=False: caller-set fields are present,
    # but TrussConfig.to_dict always emits resources and python_version blocks.
    parsed = yaml.safe_load(result.output)
    assert parsed["model_name"] == "foo"
    assert parsed["resources"]["cpu"] == "1"
    assert "python_version" in parsed


def test_model_config_text_with_empty_config_and_no_raw():
    mock_remote = _patch_model_config_remote({"config": {}, "raw_config": None})
    with (
        patch("truss.cli.cli.RemoteFactory.create", return_value=mock_remote),
        patch("truss.cli.remote_cli.inquire_remote_name", return_value="remote1"),
    ):
        result = _invoke_model_config(["--model-id", "m", "--deployment-id", "d"])
    assert result.exit_code == 0
    parsed = yaml.safe_load(result.output)
    # Empty input still emits the always-included blocks from TrussConfig.to_dict.
    assert "resources" in parsed
    assert "python_version" in parsed


@pytest.mark.skipif(
    sys.version_info < (3, 10),
    reason="needs click>=8.2 CliRunner stdout/stderr split, only available on Python 3.10+",
)
def test_model_config_json_output():
    response = {"config": {"model_name": "foo"}, "raw_config": "model_name: foo\n"}
    mock_remote = _patch_model_config_remote(response)
    with (
        patch("truss.cli.cli.RemoteFactory.create", return_value=mock_remote),
        patch("truss.cli.remote_cli.inquire_remote_name", return_value="remote1"),
    ):
        result = _invoke_model_config(
            ["--model-id", "m", "--deployment-id", "d", "--output", "json"]
        )
    assert result.exit_code == 0
    assert json.loads(result.stdout) == response


@pytest.mark.skipif(
    sys.version_info < (3, 10),
    reason="needs click>=8.2 CliRunner stdout/stderr split, only available on Python 3.10+",
)
def test_model_config_json_output_on_error():
    mock_remote = MagicMock()
    mock_remote.api.get_deployment_config.side_effect = RuntimeError("boom")
    with (
        patch("truss.cli.cli.RemoteFactory.create", return_value=mock_remote),
        patch("truss.cli.remote_cli.inquire_remote_name", return_value="remote1"),
    ):
        result = _invoke_model_config(
            ["--model-id", "m", "--deployment-id", "d", "--output", "json"]
        )
    assert result.exit_code == 1
    data = json.loads(result.stdout)
    assert data["error"]["message"] == "boom"


def test_model_config_requires_model_id_and_deployment_id():
    result = _invoke_model_config([])
    assert result.exit_code != 0
    assert "--model-id" in result.output


def test_model_logs_passes_filters():
    mock_remote = Mock()
    mock_remote.api.get_model_deployment_logs.return_value = []
    runner = CliRunner()
    with patch("truss.cli.cli.RemoteFactory.create", return_value=mock_remote):
        result = runner.invoke(
            truss_cli,
            [
                "model-logs",
                "--remote",
                "remote1",
                "--model-id",
                "m1",
                "--deployment-id",
                "d1",
                "--min-level",
                "info",  # lower-case input normalized to the backend's casing
                "--replica",
                "abcde",
                "--request-id",
                "r1",
                "--search-pattern",
                "oops.*",
                "--includes",
                "foo",
                "--includes",
                "bar",
                "--excludes",
                "noise",
            ],
        )

    assert result.exit_code == 0, result.output
    mock_remote.api.get_model_deployment_logs.assert_called_once_with(
        "m1",
        "d1",
        None,
        None,
        min_level="INFO",
        replica="abcde",
        request_id="r1",
        search_pattern="oops.*",
        includes=["foo", "bar"],
        excludes=["noise"],
    )


def test_model_logs_defaults_omit_filters():
    mock_remote = Mock()
    mock_remote.api.get_model_deployment_logs.return_value = []
    runner = CliRunner()
    with patch("truss.cli.cli.RemoteFactory.create", return_value=mock_remote):
        result = runner.invoke(
            truss_cli,
            [
                "model-logs",
                "--remote",
                "remote1",
                "--model-id",
                "m1",
                "--deployment-id",
                "d1",
            ],
        )

    assert result.exit_code == 0, result.output
    mock_remote.api.get_model_deployment_logs.assert_called_once_with(
        "m1",
        "d1",
        None,
        None,
        min_level=None,
        replica=None,
        request_id=None,
        search_pattern=None,
        includes=[],
        excludes=[],
    )


def test_model_logs_tail_with_filter_errors():
    mock_remote = Mock()
    runner = CliRunner()
    with patch("truss.cli.cli.RemoteFactory.create", return_value=mock_remote):
        result = runner.invoke(
            truss_cli,
            [
                "model-logs",
                "--remote",
                "remote1",
                "--model-id",
                "m1",
                "--deployment-id",
                "d1",
                "--tail",
                "--min-level",
                "info",
            ],
        )

    assert result.exit_code != 0
    assert "cannot be combined" in result.output
    mock_remote.api.get_model_deployment_logs.assert_not_called()


class TestExtractRequestData:
    """`truss predict` request-data parsing (-d / -f)."""

    def test_data_only(self):
        assert _extract_request_data(data='{"x": 1}', file=None) == {"x": 1}

    def test_file_only(self, tmp_path):
        f = tmp_path / "req.json"
        f.write_text('{"y": 2}')
        assert _extract_request_data(data=None, file=f) == {"y": 2}

    def test_both_provided_raises(self, tmp_path):
        # Passing both -d and -f previously silently used -d and ignored -f;
        # the "exactly one" contract must be enforced instead.
        f = tmp_path / "req.json"
        f.write_text('{"y": 2}')
        with pytest.raises(click.UsageError, match="exactly one"):
            _extract_request_data(data='{"x": 1}', file=f)

    def test_neither_provided_raises(self):
        with pytest.raises(click.UsageError, match="exactly one"):
            _extract_request_data(data=None, file=None)

    def test_invalid_json_raises(self):
        with pytest.raises(click.UsageError, match="valid json"):
            _extract_request_data(data="{not json}", file=None)


def test_configure_writes_owner_only(trussrc, monkeypatch):
    monkeypatch.setenv("TRUSS_NO_UPDATE_CHECK", "1")
    monkeypatch.setattr("truss.cli.cli.USER_TRUSSRC_PATH", trussrc)
    # Existing file left world-readable by an older truss version.
    trussrc.write_text("[old]\napi_key = old\n")
    os.chmod(trussrc, 0o644)
    edited = "[new]\napi_key = new\n"
    with patch("truss.cli.cli.click.edit", return_value=edited):
        result = CliRunner().invoke(truss_cli, ["configure"])
    assert result.exit_code == 0, result.output
    # Windows has no POSIX permission bits, so only check the mode elsewhere.
    if sys.platform != "win32":
        assert stat.S_IMODE(trussrc.stat().st_mode) == 0o600
    assert trussrc.read_text() == edited
