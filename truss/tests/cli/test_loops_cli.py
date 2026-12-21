"""Tests for truss loops CLI commands."""

from __future__ import annotations

import inspect
import json
import os
import re
from unittest.mock import Mock, patch

import pytest
from click.testing import CliRunner

from truss.cli.cli import truss_cli
from truss.cli.train.types import DeploySuccessModelVersion

_LOCALIZED_TIMESTAMP_RE = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")


@pytest.fixture
def mock_remote():
    remote = Mock()
    remote.create_loops_session.return_value = {"id": "session_abc123"}
    remote.create_loops_run.return_value = {
        "id": "abc123",
        "base_url": "https://trainer-xyz456.api.baseten.co/trainer",
        "sampler": {
            "id": "sampler_def789",
            "base_url": "https://model-def789.api.baseten.co/deployment/v1/sync",
        },
    }
    remote.fetch_auth_header.return_value = {"Authorization": "Api-Key test_key"}
    # Default: no standalone samplers. `usage` fetches these on every run;
    # tests that exercise standalone samplers override this.
    remote.api.list_loops_samplers.return_value = []
    return remote


def _invoke_loops_push(args, mock_remote):
    runner = CliRunner()
    with patch(
        "truss.remote.remote_factory.RemoteFactory.create", return_value=mock_remote
    ):
        return runner.invoke(truss_cli, ["loops", "push"] + args)


def test_push_basic(mock_remote):
    result = _invoke_loops_push(
        ["Qwen/Qwen3-8B", "--remote", "test_remote"], mock_remote
    )

    assert result.exit_code == 0, result.output
    mock_remote.create_loops_session.assert_called_once_with(training_project_id=None)
    mock_remote.create_loops_run.assert_called_once_with(
        session_id="session_abc123",
        base_model="Qwen/Qwen3-8B",
        replicas=None,
        sampler_num_replicas=None,
    )
    assert "Qwen/Qwen3-8B" in result.output


def test_push_with_replicas(mock_remote):
    result = _invoke_loops_push(
        ["Qwen/Qwen3-8B", "--remote", "test_remote", "--replicas", "4"], mock_remote
    )

    assert result.exit_code == 0, result.output
    mock_remote.create_loops_run.assert_called_once_with(
        session_id="session_abc123",
        base_model="Qwen/Qwen3-8B",
        replicas=4,
        sampler_num_replicas=None,
    )


def test_push_rejects_non_positive_replicas(mock_remote):
    result = _invoke_loops_push(
        ["Qwen/Qwen3-8B", "--remote", "test_remote", "--replicas", "0"], mock_remote
    )

    assert result.exit_code != 0
    mock_remote.create_loops_run.assert_not_called()


def test_push_with_sampler_num_replicas(mock_remote):
    result = _invoke_loops_push(
        ["Qwen/Qwen3-8B", "--remote", "test_remote", "--sampler-num-replicas", "3"],
        mock_remote,
    )

    assert result.exit_code == 0, result.output
    call_kwargs = mock_remote.create_loops_run.call_args.kwargs
    assert call_kwargs["sampler_num_replicas"] == 3


@pytest.mark.parametrize(
    "flags",
    [
        ["--sampler-num-replicas", "-1"],
        ["--sampler-num-replicas", "0"],
        ["--max-sampler-replicas", "2"],
    ],
)
def test_push_rejects_invalid_sampler_num_replicas(mock_remote, flags):
    result = _invoke_loops_push(
        ["Qwen/Qwen3-8B", "--remote", "test_remote", *flags], mock_remote
    )

    assert result.exit_code != 0
    mock_remote.create_loops_session.assert_not_called()
    mock_remote.create_loops_run.assert_not_called()


def test_push_with_project_id(mock_remote):
    result = _invoke_loops_push(
        ["Qwen/Qwen3-8B", "--remote", "test_remote", "--project-id", "proj_abc"],
        mock_remote,
    )

    assert result.exit_code == 0, result.output
    mock_remote.create_loops_session.assert_called_once_with(
        training_project_id="proj_abc"
    )


def test_push_uses_inquire_when_remote_not_provided(mock_remote):
    runner = CliRunner()
    with patch(
        "truss.remote.remote_factory.RemoteFactory.create", return_value=mock_remote
    ):
        with patch(
            "truss.cli.remote_cli.inquire_remote_name", return_value="inquired_remote"
        ) as mock_inquire:
            result = runner.invoke(truss_cli, ["loops", "push", "Qwen/Qwen3-8B"])

    assert result.exit_code == 0, result.output
    mock_inquire.assert_called_once()


def test_push_fails_when_base_model_missing():
    runner = CliRunner()
    result = runner.invoke(truss_cli, ["loops", "push", "--remote", "test_remote"])

    assert result.exit_code != 0
    assert "Missing argument" in result.output


def test_push_propagates_session_creation_error(mock_remote):
    mock_remote.create_loops_session.side_effect = RuntimeError(
        "session creation failed"
    )

    result = _invoke_loops_push(
        ["Qwen/Qwen3-8B", "--remote", "test_remote"], mock_remote
    )

    assert result.exit_code != 0


def test_push_propagates_loops_run_creation_error(mock_remote):
    mock_remote.create_loops_run.side_effect = RuntimeError(
        "active Loops deployment already exists"
    )

    result = _invoke_loops_push(
        ["Qwen/Qwen3-8B", "--remote", "test_remote"], mock_remote
    )

    assert result.exit_code != 0


def test_push_help():
    env = os.environ.copy()
    env["COLUMNS"] = "200"
    runner = CliRunner(env=env)
    result = runner.invoke(truss_cli, ["loops", "push", "--help"])

    assert result.exit_code == 0
    assert "--project-id" in result.output


def _invoke_loops_deactivate(args, mock_remote, input=None):
    runner = CliRunner()
    with patch(
        "truss.remote.remote_factory.RemoteFactory.create", return_value=mock_remote
    ):
        return runner.invoke(truss_cli, ["loops", "deactivate"] + args, input=input)


def test_deactivate_basic(mock_remote):
    result = _invoke_loops_deactivate(
        ["--run-id", "run_abc", "--remote", "test_remote", "--yes"], mock_remote
    )

    assert result.exit_code == 0, result.output
    mock_remote.api.deactivate_loops_run.assert_called_once_with("run_abc")
    assert "deactivated" in result.output


def test_deactivate_confirms_before_proceeding(mock_remote):
    result = _invoke_loops_deactivate(
        ["--run-id", "run_abc", "--remote", "test_remote"], mock_remote, input="y\n"
    )

    assert result.exit_code == 0, result.output
    mock_remote.api.deactivate_loops_run.assert_called_once_with("run_abc")


def test_deactivate_aborts_on_no_confirmation(mock_remote):
    result = _invoke_loops_deactivate(
        ["--run-id", "run_abc", "--remote", "test_remote"], mock_remote, input="n\n"
    )

    assert result.exit_code != 0
    mock_remote.api.deactivate_loops_run.assert_not_called()


def test_deactivate_uses_inquire_when_remote_not_provided(mock_remote):
    runner = CliRunner()
    with patch(
        "truss.remote.remote_factory.RemoteFactory.create", return_value=mock_remote
    ):
        with patch(
            "truss.cli.remote_cli.inquire_remote_name", return_value="inquired_remote"
        ) as mock_inquire:
            runner.invoke(
                truss_cli, ["loops", "deactivate", "--run-id", "run_abc", "--yes"]
            )

    mock_inquire.assert_called_once()


def test_deactivate_propagates_error(mock_remote):
    mock_remote.api.deactivate_loops_run.side_effect = RuntimeError(
        "deactivation failed"
    )

    result = _invoke_loops_deactivate(
        ["--run-id", "run_abc", "--remote", "test_remote", "--yes"], mock_remote
    )

    assert result.exit_code != 0


def test_deactivate_requires_run_id(mock_remote):
    result = _invoke_loops_deactivate(["--remote", "test_remote", "--yes"], mock_remote)

    assert result.exit_code != 0
    mock_remote.api.deactivate_loops_run.assert_not_called()


def test_deactivate_deprecated_deployment_id_positional(mock_remote):
    result = _invoke_loops_deactivate(
        ["dep_abc", "--remote", "test_remote", "--yes"], mock_remote
    )

    assert result.exit_code == 0, result.output
    mock_remote.api.deactivate_loops_deployment.assert_called_once_with("dep_abc")
    mock_remote.api.deactivate_loops_run.assert_not_called()
    assert "DEPRECATED" in result.output


def test_deactivate_rejects_both_run_id_and_deployment_id(mock_remote):
    result = _invoke_loops_deactivate(
        ["dep_abc", "--run-id", "run_abc", "--remote", "test_remote", "--yes"],
        mock_remote,
    )

    assert result.exit_code != 0
    mock_remote.api.deactivate_loops_run.assert_not_called()
    mock_remote.api.deactivate_loops_deployment.assert_not_called()


def _invoke(args, mock_remote, separate_stderr=False):
    env = os.environ.copy()
    env["COLUMNS"] = "200"
    runner_kwargs = {}
    # Older click mixes stderr into result.stdout unless told not to.
    if separate_stderr and "mix_stderr" in inspect.signature(CliRunner).parameters:
        runner_kwargs["mix_stderr"] = False
    runner = CliRunner(env=env, **runner_kwargs)
    with patch(
        "truss.remote.remote_factory.RemoteFactory.create", return_value=mock_remote
    ):
        return runner.invoke(truss_cli, args)


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _flatten(output: str) -> str:
    """Collapse rich-click ANSI color, box borders, and wrapping so a message
    substring matches regardless of render width or forced color (CI)."""
    return " ".join(_ANSI_RE.sub("", output).replace("│", " ").split())


def _run(
    run_id: str, status_name: str, created_at: str = "2026-07-01T00:00:00Z"
) -> dict:
    return {
        "id": run_id,
        "base_model": "Qwen/Qwen3-0.6B",
        "status": {"name": status_name},
        "created_at": created_at,
    }


def test_view_lists_active_runs(mock_remote):
    mock_remote.api.list_loops_runs.return_value = [
        {
            "id": "nwxpzqy",
            "base_model": "Qwen/Qwen3-0.6B",
            "status": {"name": "ACTIVE"},
            "created_at": "2026-07-01T22:47:00Z",
        }
    ]
    result = _invoke(["loops", "view", "--remote", "test_remote"], mock_remote)
    assert result.exit_code == 0, result.output
    assert "nwxpzqy" in result.output
    assert "Qwen/Qwen3-0.6B" in result.output
    assert "ACTIVE" in result.output
    # Run-focused view no longer surfaces sampler/deployment columns.
    assert "Sampler" not in result.output


def test_view_renders_localized_created_at(mock_remote):
    mock_remote.api.list_loops_runs.return_value = [_run("nwxpzqy", "ACTIVE")]
    result = _invoke(["loops", "view", "--remote", "test_remote"], mock_remote)
    assert result.exit_code == 0, result.output
    # The raw ISO suffix should be replaced by the localized format.
    assert "2026-07-01T00:00:00Z" not in result.output
    assert _LOCALIZED_TIMESTAMP_RE.search(result.output) is not None


def test_view_with_no_runs_prints_friendly_message(mock_remote):
    mock_remote.api.list_loops_runs.return_value = []
    result = _invoke(["loops", "view", "--remote", "test_remote"], mock_remote)
    assert result.exit_code == 0, result.output
    assert "No Loops runs" in result.output
    # Truly empty: don't suggest --all since there's nothing to reveal.
    assert "--all" not in result.output


def test_view_filters_inactive_by_default(mock_remote):
    mock_remote.api.list_loops_runs.return_value = [
        _run("run_active", "ACTIVE"),
        _run("run_inactive", "INACTIVE"),
    ]
    result = _invoke(["loops", "view", "--remote", "test_remote"], mock_remote)
    assert result.exit_code == 0, result.output
    assert "run_active" in result.output
    assert "run_inactive" not in result.output


def test_view_all_flag_includes_inactive_states(mock_remote):
    mock_remote.api.list_loops_runs.return_value = [
        _run("run_active", "ACTIVE"),
        _run("run_inactive", "INACTIVE"),
    ]
    result = _invoke(["loops", "view", "--all", "--remote", "test_remote"], mock_remote)
    assert result.exit_code == 0, result.output
    assert "run_active" in result.output
    assert "run_inactive" in result.output


def test_view_empty_after_filter_hints_at_all_flag(mock_remote):
    mock_remote.api.list_loops_runs.return_value = [_run("run_inactive", "INACTIVE")]
    result = _invoke(["loops", "view", "--remote", "test_remote"], mock_remote)
    assert result.exit_code == 0, result.output
    assert "No active Loops runs" in result.output
    assert "--all" in result.output


def test_view_all_flag_with_no_runs(mock_remote):
    mock_remote.api.list_loops_runs.return_value = []
    result = _invoke(["loops", "view", "--all", "--remote", "test_remote"], mock_remote)
    assert result.exit_code == 0, result.output
    assert "No Loops runs" in result.output
    assert "--all" not in result.output


def test_view_default_puts_newest_at_bottom(mock_remote):
    mock_remote.api.list_loops_runs.return_value = [
        _run("run_new", "ACTIVE", created_at="2026-07-07T00:00:00Z"),
        _run("run_old", "ACTIVE", created_at="2026-07-01T00:00:00Z"),
    ]
    result = _invoke(["loops", "view", "--remote", "test_remote"], mock_remote)
    assert result.exit_code == 0, result.output
    assert result.output.index("run_old") < result.output.index("run_new")


def test_view_reverse_puts_newest_first(mock_remote):
    mock_remote.api.list_loops_runs.return_value = [
        _run("run_old", "ACTIVE", created_at="2026-07-01T00:00:00Z"),
        _run("run_new", "ACTIVE", created_at="2026-07-07T00:00:00Z"),
    ]
    result = _invoke(
        ["loops", "view", "--reverse", "--remote", "test_remote"], mock_remote
    )
    assert result.exit_code == 0, result.output
    assert result.output.index("run_new") < result.output.index("run_old")


def _parse_jsonl(output: str) -> list[dict]:
    return [json.loads(line) for line in output.splitlines() if line.strip()]


def test_view_json_output_emits_one_object_per_run(mock_remote):
    mock_remote.api.list_loops_runs.return_value = [
        {
            "id": "nwxpzqy",
            "base_model": "Qwen/Qwen3-0.6B",
            "status": {"name": "ACTIVE"},
            "created_at": "2026-07-01T22:47:00Z",
        }
    ]
    result = _invoke(
        ["loops", "view", "--remote", "test_remote", "-o", "json"], mock_remote
    )
    assert result.exit_code == 0, result.output
    records = _parse_jsonl(result.output)
    assert records == [
        {
            "id": "nwxpzqy",
            "base_model": "Qwen/Qwen3-0.6B",
            "status": "ACTIVE",
            "created_at": "2026-07-01T22:47:00Z",
        }
    ]


def test_view_json_output_with_no_runs_emits_nothing(mock_remote):
    # JSONL stream of zero records: no stdout content, and crucially no
    # friendly "No Loops runs." message that would corrupt the stream.
    mock_remote.api.list_loops_runs.return_value = []
    result = _invoke(
        ["loops", "view", "--remote", "test_remote", "-o", "json"], mock_remote
    )
    assert result.exit_code == 0, result.output
    assert result.output.strip() == ""


def test_view_json_output_filters_inactive_states_by_default(mock_remote):
    mock_remote.api.list_loops_runs.return_value = [
        _run("run_active", "ACTIVE"),
        _run("run_inactive", "INACTIVE"),
    ]
    result = _invoke(
        ["loops", "view", "--remote", "test_remote", "-o", "json"], mock_remote
    )
    assert result.exit_code == 0, result.output
    records = _parse_jsonl(result.output)
    assert [r["id"] for r in records] == ["run_active"]


def test_view_json_output_filter_to_empty_emits_nothing(mock_remote):
    # Raw list non-empty but the default filter empties it; JSON consumers
    # should get an empty stream — no "pass --all" hint that the table prints.
    mock_remote.api.list_loops_runs.return_value = [_run("run_inactive", "INACTIVE")]
    result = _invoke(
        ["loops", "view", "--remote", "test_remote", "-o", "json"], mock_remote
    )
    assert result.exit_code == 0, result.output
    assert result.output.strip() == ""
    assert "--all" not in result.output


def test_view_json_output_all_flag_includes_inactive_states(mock_remote):
    mock_remote.api.list_loops_runs.return_value = [
        _run("run_active", "ACTIVE"),
        _run("run_inactive", "INACTIVE"),
    ]
    result = _invoke(
        ["loops", "view", "--all", "--remote", "test_remote", "-o", "json"], mock_remote
    )
    assert result.exit_code == 0, result.output
    records = _parse_jsonl(result.output)
    assert sorted(r["id"] for r in records) == ["run_active", "run_inactive"]


def test_view_default_requests_caller_scope(mock_remote):
    mock_remote.api.list_loops_runs.return_value = []
    result = _invoke(["loops", "view", "--remote", "test_remote"], mock_remote)
    assert result.exit_code == 0, result.output
    mock_remote.api.list_loops_runs.assert_called_once_with(scope=None)


def test_view_org_flag_requests_org_scope(mock_remote):
    mock_remote.api.list_loops_runs.return_value = []
    result = _invoke(["loops", "view", "--org", "--remote", "test_remote"], mock_remote)
    assert result.exit_code == 0, result.output
    mock_remote.api.list_loops_runs.assert_called_once_with(scope="org")


def test_view_org_flag_renders_owner_column(mock_remote):
    mock_remote.api.list_loops_runs.return_value = [
        {
            "id": "nwxpzqy",
            "base_model": "Qwen/Qwen3-0.6B",
            "status": {"name": "ACTIVE"},
            "created_at": "2026-07-01T22:47:00Z",
            "user": {"email": "owner@baseten.co"},
        }
    ]
    result = _invoke(["loops", "view", "--org", "--remote", "test_remote"], mock_remote)
    assert result.exit_code == 0, result.output
    assert "Owner" in result.output
    assert "owner@baseten.co" in result.output


def test_view_without_org_flag_hides_owner_column(mock_remote):
    mock_remote.api.list_loops_runs.return_value = [
        {
            "id": "nwxpzqy",
            "base_model": "Qwen/Qwen3-0.6B",
            "status": {"name": "ACTIVE"},
            "created_at": "2026-07-01T22:47:00Z",
            "user": {"email": "owner@baseten.co"},
        }
    ]
    result = _invoke(["loops", "view", "--remote", "test_remote"], mock_remote)
    assert result.exit_code == 0, result.output
    assert "Owner" not in result.output
    assert "owner@baseten.co" not in result.output


def test_view_org_flag_owner_placeholder_when_user_missing(mock_remote):
    # Older backend with no ``user`` field: Owner degrades to a placeholder.
    mock_remote.api.list_loops_runs.return_value = [_run("nwxpzqy", "ACTIVE")]
    result = _invoke(["loops", "view", "--org", "--remote", "test_remote"], mock_remote)
    assert result.exit_code == 0, result.output
    assert "Owner" in result.output
    assert "nwxpzqy" in result.output


def test_runs_view_no_filters_calls_search_with_none(mock_remote):
    mock_remote.api.list_loops_runs.return_value = [
        {"id": "trnr_xyz", "session_id": "sess_abc", "base_model": "Qwen/Qwen3-8B"}
    ]
    result = _invoke(["loops", "runs", "view", "--remote", "test_remote"], mock_remote)
    assert result.exit_code == 0, result.output
    mock_remote.api.list_loops_runs.assert_called_once_with(
        run_id=None, base_model=None
    )
    assert "trnr_xyz" in result.output


def test_runs_view_prints_deprecation_notice(mock_remote):
    mock_remote.api.list_loops_runs.return_value = []
    result = _invoke(["loops", "runs", "view", "--remote", "test_remote"], mock_remote)
    assert result.exit_code == 0, result.output
    assert "DEPRECATED" in result.output
    assert "truss loops view" in result.output


def test_runs_view_with_run_id_filter(mock_remote):
    mock_remote.api.list_loops_runs.return_value = [
        {"id": "trnr_xyz", "session_id": "sess_abc", "base_model": "Qwen/Qwen3-8B"}
    ]
    result = _invoke(
        ["loops", "runs", "view", "--remote", "test_remote", "--run-id", "trnr_xyz"],
        mock_remote,
    )
    assert result.exit_code == 0, result.output
    mock_remote.api.list_loops_runs.assert_called_once_with(
        run_id="trnr_xyz", base_model=None
    )


def test_runs_view_with_base_model_filter(mock_remote):
    mock_remote.api.list_loops_runs.return_value = []
    result = _invoke(
        [
            "loops",
            "runs",
            "view",
            "--remote",
            "test_remote",
            "--base-model",
            "Qwen/Qwen3-8B",
        ],
        mock_remote,
    )
    assert result.exit_code == 0, result.output
    mock_remote.api.list_loops_runs.assert_called_once_with(
        run_id=None, base_model="Qwen/Qwen3-8B"
    )
    assert "No Loops runs found" in result.output


def test_samplers_view_lists_samplers(mock_remote):
    mock_remote.api.list_loops_samplers.return_value = [
        {
            "id": "sampler_def",
            "base_url": "https://model-def.api.baseten.co/deployment/v1/sync",
        }
    ]
    result = _invoke(
        ["loops", "samplers", "view", "--remote", "test_remote"], mock_remote
    )
    assert result.exit_code == 0, result.output
    mock_remote.api.list_loops_samplers.assert_called_once_with()
    assert "sampler_def" in result.output


def test_samplers_view_prints_deprecation_notice(mock_remote):
    mock_remote.api.list_loops_samplers.return_value = []
    result = _invoke(
        ["loops", "samplers", "view", "--remote", "test_remote"], mock_remote
    )
    assert result.exit_code == 0, result.output
    assert "DEPRECATED" in result.output
    assert "truss loops usage" in result.output


def test_samplers_view_no_samplers_prints_friendly_message(mock_remote):
    mock_remote.api.list_loops_samplers.return_value = []
    result = _invoke(
        ["loops", "samplers", "view", "--remote", "test_remote"], mock_remote
    )
    assert result.exit_code == 0, result.output
    assert "No Loops samplers found" in result.output


def test_runs_view_renders_base_url_and_localized_created_at(mock_remote):
    mock_remote.api.list_loops_runs.return_value = [
        {
            "id": "trnr_xyz",
            "session_id": "sess_abc",
            "base_model": "Qwen/Qwen3-8B",
            "base_url": "https://trainer-xyz.api.baseten.co/trainer",
            "created_at": "2026-05-07T12:34:56Z",
        }
    ]
    result = _invoke(["loops", "runs", "view", "--remote", "test_remote"], mock_remote)
    assert result.exit_code == 0, result.output
    assert "trainer-xyz.api.baseten.co" in result.output
    # The raw ISO suffix should be replaced by the localized format.
    assert "2026-05-07T12:34:56Z" not in result.output
    assert _LOCALIZED_TIMESTAMP_RE.search(result.output) is not None


def test_runs_view_default_puts_newest_at_bottom(mock_remote):
    mock_remote.api.list_loops_runs.return_value = [
        {
            "id": "trnr_old",
            "session_id": "sess_a",
            "base_model": "Qwen/Qwen3-8B",
            "created_at": "2026-05-01T00:00:00Z",
        },
        {
            "id": "trnr_new",
            "session_id": "sess_b",
            "base_model": "Qwen/Qwen3-8B",
            "created_at": "2026-05-07T00:00:00Z",
        },
    ]
    result = _invoke(["loops", "runs", "view", "--remote", "test_remote"], mock_remote)
    assert result.exit_code == 0, result.output
    assert result.output.index("trnr_old") < result.output.index("trnr_new")


def test_runs_view_reverse_puts_newest_first(mock_remote):
    mock_remote.api.list_loops_runs.return_value = [
        {
            "id": "trnr_old",
            "session_id": "sess_a",
            "base_model": "Qwen/Qwen3-8B",
            "created_at": "2026-05-01T00:00:00Z",
        },
        {
            "id": "trnr_new",
            "session_id": "sess_b",
            "base_model": "Qwen/Qwen3-8B",
            "created_at": "2026-05-07T00:00:00Z",
        },
    ]
    result = _invoke(
        ["loops", "runs", "view", "--remote", "test_remote", "--reverse"], mock_remote
    )
    assert result.exit_code == 0, result.output
    assert result.output.index("trnr_new") < result.output.index("trnr_old")


def test_samplers_view_default_puts_newest_at_bottom(mock_remote):
    mock_remote.api.list_loops_samplers.return_value = [
        {
            "id": "sampler_old",
            "base_model": "Qwen/Qwen3-8B",
            "base_url": "https://model-old.api.baseten.co/deployment/v1/sync",
            "created_at": "2026-05-01T00:00:00Z",
        },
        {
            "id": "sampler_new",
            "base_model": "Qwen/Qwen3-8B",
            "base_url": "https://model-new.api.baseten.co/deployment/v1/sync",
            "created_at": "2026-05-07T00:00:00Z",
        },
    ]
    result = _invoke(
        ["loops", "samplers", "view", "--remote", "test_remote"], mock_remote
    )
    assert result.exit_code == 0, result.output
    assert result.output.index("sampler_old") < result.output.index("sampler_new")
    # Verify localized timestamp formatting (ISO suffix replaced).
    assert "2026-05-01T00:00:00Z" not in result.output
    assert _LOCALIZED_TIMESTAMP_RE.search(result.output) is not None


def test_samplers_view_reverse_puts_newest_first(mock_remote):
    mock_remote.api.list_loops_samplers.return_value = [
        {
            "id": "sampler_old",
            "base_model": "Qwen/Qwen3-8B",
            "base_url": "https://model-old.api.baseten.co/deployment/v1/sync",
            "created_at": "2026-05-01T00:00:00Z",
        },
        {
            "id": "sampler_new",
            "base_model": "Qwen/Qwen3-8B",
            "base_url": "https://model-new.api.baseten.co/deployment/v1/sync",
            "created_at": "2026-05-07T00:00:00Z",
        },
    ]
    result = _invoke(
        ["loops", "samplers", "view", "--remote", "test_remote", "--reverse"],
        mock_remote,
    )
    assert result.exit_code == 0, result.output
    assert result.output.index("sampler_new") < result.output.index("sampler_old")


def test_checkpoints_view_requires_run_id_or_base_model(mock_remote):
    result = _invoke(
        ["loops", "checkpoints", "view", "--remote", "test_remote"], mock_remote
    )
    assert result.exit_code != 0
    mock_remote.api.list_loops_checkpoints.assert_not_called()
    mock_remote.api.list_loops_runs.assert_not_called()


def test_checkpoints_view_rejects_both_run_id_and_base_model(mock_remote):
    result = _invoke(
        [
            "loops",
            "checkpoints",
            "view",
            "--remote",
            "test_remote",
            "--run-id",
            "trnr_xyz",
            "--base-model",
            "Qwen/Qwen3-8B",
        ],
        mock_remote,
    )
    assert result.exit_code != 0
    mock_remote.api.list_loops_checkpoints.assert_not_called()
    mock_remote.api.list_loops_runs.assert_not_called()


def test_checkpoints_view_with_run_id_calls_list_loops_checkpoints(mock_remote):
    mock_remote.api.list_loops_checkpoints.return_value = {
        "checkpoints": [
            {
                "id": "vL3pQrS8",
                "checkpoint_id": "step-100",
                "checkpoint_type": "lora",
                "base_model": "Qwen/Qwen3-8B",
                "size_bytes": 1234,
                "created_at": "2026-05-07T12:34:56Z",
            }
        ]
    }
    result = _invoke(
        [
            "loops",
            "checkpoints",
            "view",
            "--remote",
            "test_remote",
            "--run-id",
            "trnr_xyz",
        ],
        mock_remote,
    )
    assert result.exit_code == 0, result.output
    mock_remote.api.list_loops_checkpoints.assert_called_once_with(run_id="trnr_xyz")
    assert "step-100" in result.output  # checkpoint name
    assert "vL3pQrS8" in result.output  # Loops checkpoint PK
    assert "trnr_xyz" in result.output  # table title shows the run id


def test_checkpoints_view_with_base_model_picks_most_recent_run(mock_remote):
    mock_remote.api.list_loops_runs.return_value = [
        {"id": "trnr_old", "created_at": "2026-05-01T00:00:00Z"},
        {"id": "trnr_new", "created_at": "2026-05-07T00:00:00Z"},
    ]
    mock_remote.api.list_loops_checkpoints.return_value = {"checkpoints": []}
    result = _invoke(
        [
            "loops",
            "checkpoints",
            "view",
            "--remote",
            "test_remote",
            "--base-model",
            "Qwen/Qwen3-8B",
        ],
        mock_remote,
    )
    assert result.exit_code == 0, result.output
    mock_remote.api.list_loops_runs.assert_called_once_with(base_model="Qwen/Qwen3-8B")
    mock_remote.api.list_loops_checkpoints.assert_called_once_with(run_id="trnr_new")


def test_checkpoints_view_base_model_no_runs(mock_remote):
    mock_remote.api.list_loops_runs.return_value = []
    result = _invoke(
        [
            "loops",
            "checkpoints",
            "view",
            "--remote",
            "test_remote",
            "--base-model",
            "Qwen/Qwen3-8B",
        ],
        mock_remote,
    )
    assert result.exit_code != 0
    mock_remote.api.list_loops_checkpoints.assert_not_called()


def test_checkpoints_view_json_format_emits_run_id_key(mock_remote):
    mock_remote.api.list_loops_checkpoints.return_value = {
        "checkpoints": [
            {
                "id": "vL3pQrS8",
                "checkpoint_id": "step-100",
                "checkpoint_type": "lora",
                "base_model": "Qwen/Qwen3-8B",
                "size_bytes": 1234,
                "created_at": "2026-05-07T12:34:56Z",
            }
        ]
    }
    result = _invoke(
        [
            "loops",
            "checkpoints",
            "view",
            "--remote",
            "test_remote",
            "--run-id",
            "trnr_xyz",
            "-o",
            "json",
        ],
        mock_remote,
    )
    assert result.exit_code == 0, result.output
    assert '"run_id": "trnr_xyz"' in result.output
    assert '"job_id"' not in result.output
    assert '"id": "vL3pQrS8"' in result.output


def test_checkpoints_deploy_requires_run_id_or_config(mock_remote):
    with patch(
        "truss.cli.loops_commands.train_cli.create_model_version_from_inference_template"
    ) as mock_create:
        result = _invoke(
            ["loops", "checkpoints", "deploy", "--remote", "test_remote"], mock_remote
        )
    assert result.exit_code != 0
    mock_create.assert_not_called()


def test_checkpoints_deploy_with_run_id_invokes_shared_path(mock_remote):
    with (
        patch(
            "truss.cli.loops_commands.train_cli.create_model_version_from_inference_template"
        ) as mock_create,
        patch(
            "truss.cli.loops_commands.train_cli.print_deploy_checkpoints_success_message"
        ),
    ):
        mock_create.return_value = Mock(deploy_config=Mock(), truss_config=None)
        result = _invoke(
            [
                "loops",
                "checkpoints",
                "deploy",
                "--remote",
                "test_remote",
                "--run-id",
                "trnr_xyz",
                "--dry-run",
            ],
            mock_remote,
        )
    assert result.exit_code == 0, result.output
    args = mock_create.call_args
    deploy_args = args[0][1]
    assert deploy_args.run_id == "trnr_xyz"
    assert deploy_args.project_id is None
    assert deploy_args.job_id is None
    assert deploy_args.is_loops_command is True
    assert deploy_args.dry_run is True


def test_checkpoints_deploy_json_output(mock_remote):
    with (
        patch(
            "truss.cli.loops_commands.train_cli.create_model_version_from_inference_template"
        ) as mock_create,
        patch(
            "truss.cli.loops_commands.train_cli.print_deploy_checkpoints_success_message"
        ) as mock_success,
    ):
        mock_create.return_value = Mock(
            deploy_config=Mock(
                checkpoint_details=Mock(checkpoints=[Mock(checkpoint_name="step-100")])
            ),
            truss_config=Mock(),
            model_version=DeploySuccessModelVersion(
                id="dep1", name="my-deployment", model_id="model1", extra="trimmed"
            ),
        )
        result = _invoke(
            [
                "loops",
                "checkpoints",
                "deploy",
                "--remote",
                "test_remote",
                "--run-id",
                "trnr_xyz",
                "--output-format",
                "json",
            ],
            mock_remote,
            separate_stderr=True,
        )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        "model_version": {"id": "dep1", "name": "my-deployment", "model_id": "model1"},
        "checkpoint_names": ["step-100"],
    }
    # The JSON carries what the success message would say.
    mock_success.assert_not_called()


def test_checkpoints_deploy_json_dry_run_includes_truss_config(mock_remote):
    with patch(
        "truss.cli.loops_commands.train_cli.create_model_version_from_inference_template"
    ) as mock_create:
        mock_create.return_value = Mock(
            deploy_config=Mock(checkpoint_details=Mock(checkpoints=[])),
            truss_config=Mock(to_dict=Mock(return_value={"model_name": "m"})),
            model_version=None,
        )
        result = _invoke(
            [
                "loops",
                "checkpoints",
                "deploy",
                "--remote",
                "test_remote",
                "--run-id",
                "trnr_xyz",
                "--dry-run",
                "--output-format",
                "json",
            ],
            mock_remote,
            separate_stderr=True,
        )
    assert result.exit_code == 0, result.output
    # The config replaces the YAML text mode prints, so stdout is the JSON alone.
    assert json.loads(result.stdout) == {
        "model_version": None,
        "checkpoint_names": [],
        "truss_config": {"model_name": "m"},
    }


def test_checkpoints_deploy_with_checkpoint_ids_parses_and_forwards(mock_remote):
    with (
        patch(
            "truss.cli.loops_commands.train_cli.create_model_version_from_inference_template"
        ) as mock_create,
        patch(
            "truss.cli.loops_commands.train_cli.print_deploy_checkpoints_success_message"
        ),
    ):
        mock_create.return_value = Mock(deploy_config=Mock(), truss_config=None)
        result = _invoke(
            [
                "loops",
                "checkpoints",
                "deploy",
                "--remote",
                "test_remote",
                "--checkpoint-ids",
                "vL3pQrS8, wK4tUvW9 ,xM5yZaB0",
                "--dry-run",
            ],
            mock_remote,
        )
    assert result.exit_code == 0, result.output
    deploy_args = mock_create.call_args[0][1]
    assert deploy_args.checkpoint_ids == ["vL3pQrS8", "wK4tUvW9", "xM5yZaB0"]
    assert deploy_args.run_id is None
    assert deploy_args.deploy_config_path is None


_DEPLOYABLE_CHECKPOINTS = {
    "checkpoints": [
        {"id": "pk_50", "checkpoint_id": "step-50", "target": "sampler"},
        {"id": "pk_100", "checkpoint_id": "step-100", "target": "sampler"},
        {"id": "pk_trainer", "checkpoint_id": "step-100", "target": "trainer"},
    ]
}


def test_checkpoints_deploy_with_checkpoints_resolves_names_to_ids(mock_remote):
    mock_remote.api.list_loops_checkpoints.return_value = _DEPLOYABLE_CHECKPOINTS
    with (
        patch(
            "truss.cli.loops_commands.train_cli.create_model_version_from_inference_template"
        ) as mock_create,
        patch(
            "truss.cli.loops_commands.train_cli.print_deploy_checkpoints_success_message"
        ),
    ):
        mock_create.return_value = Mock(deploy_config=Mock(), truss_config=None)
        result = _invoke(
            [
                "loops",
                "checkpoints",
                "deploy",
                "--remote",
                "test_remote",
                "--run-id",
                "trnr_xyz",
                "--checkpoints",
                "step-50, step-100",
                "--dry-run",
            ],
            mock_remote,
        )
    assert result.exit_code == 0, result.output
    mock_remote.api.list_loops_checkpoints.assert_called_once_with(run_id="trnr_xyz")
    deploy_args = mock_create.call_args[0][1]
    # Names map to their database IDs; run_id is consumed during resolution.
    assert deploy_args.checkpoint_ids == ["pk_50", "pk_100"]
    assert deploy_args.run_id is None


def test_checkpoints_deploy_checkpoints_requires_run_id(mock_remote):
    with patch(
        "truss.cli.loops_commands.train_cli.create_model_version_from_inference_template"
    ) as mock_create:
        result = _invoke(
            [
                "loops",
                "checkpoints",
                "deploy",
                "--remote",
                "test_remote",
                "--checkpoints",
                "step-50",
            ],
            mock_remote,
        )
    assert result.exit_code != 0
    assert "requires --run-id" in _flatten(result.output)
    mock_create.assert_not_called()


def test_checkpoints_deploy_rejects_checkpoints_with_checkpoint_ids(mock_remote):
    with patch(
        "truss.cli.loops_commands.train_cli.create_model_version_from_inference_template"
    ) as mock_create:
        result = _invoke(
            [
                "loops",
                "checkpoints",
                "deploy",
                "--remote",
                "test_remote",
                "--run-id",
                "trnr_xyz",
                "--checkpoints",
                "step-50",
                "--checkpoint-ids",
                "pk_50",
            ],
            mock_remote,
        )
    assert result.exit_code != 0
    assert "mutually exclusive" in _flatten(result.output)
    mock_create.assert_not_called()


def test_checkpoints_deploy_unknown_checkpoint_name_lists_available(mock_remote):
    mock_remote.api.list_loops_checkpoints.return_value = _DEPLOYABLE_CHECKPOINTS
    with patch(
        "truss.cli.loops_commands.train_cli.create_model_version_from_inference_template"
    ) as mock_create:
        result = _invoke(
            [
                "loops",
                "checkpoints",
                "deploy",
                "--remote",
                "test_remote",
                "--run-id",
                "trnr_xyz",
                "--checkpoints",
                "step-999",
            ],
            mock_remote,
        )
    assert result.exit_code != 0
    assert "step-999" in result.output
    # The error lists the deployable names, excluding trainer targets.
    assert "step-50" in result.output
    assert "step-100" in result.output
    mock_create.assert_not_called()


def test_checkpoints_deploy_rejects_checkpoints_with_config(mock_remote, tmp_path):
    config_path = tmp_path / "deploy.py"
    config_path.write_text("")
    with patch(
        "truss.cli.loops_commands.train_cli.create_model_version_from_inference_template"
    ) as mock_create:
        result = _invoke(
            [
                "loops",
                "checkpoints",
                "deploy",
                "--remote",
                "test_remote",
                "--run-id",
                "trnr_xyz",
                "--checkpoints",
                "step-50",
                "--config",
                str(config_path),
            ],
            mock_remote,
        )
    assert result.exit_code != 0
    mock_create.assert_not_called()


def test_checkpoints_deploy_rejects_checkpoint_ids_with_run_id(mock_remote):
    with patch(
        "truss.cli.loops_commands.train_cli.create_model_version_from_inference_template"
    ) as mock_create:
        result = _invoke(
            [
                "loops",
                "checkpoints",
                "deploy",
                "--remote",
                "test_remote",
                "--run-id",
                "trnr_xyz",
                "--checkpoint-ids",
                "vL3pQrS8",
            ],
            mock_remote,
        )
    assert result.exit_code != 0
    mock_create.assert_not_called()


def test_checkpoints_deploy_rejects_whitespace_only_checkpoint_ids(mock_remote):
    with patch(
        "truss.cli.loops_commands.train_cli.create_model_version_from_inference_template"
    ) as mock_create:
        result = _invoke(
            [
                "loops",
                "checkpoints",
                "deploy",
                "--remote",
                "test_remote",
                "--checkpoint-ids",
                " , ,",
            ],
            mock_remote,
        )
    assert result.exit_code != 0
    mock_create.assert_not_called()


def test_checkpoints_deploy_rejects_checkpoint_ids_with_config(mock_remote, tmp_path):
    config_path = tmp_path / "deploy.py"
    config_path.write_text("")
    with patch(
        "truss.cli.loops_commands.train_cli.create_model_version_from_inference_template"
    ) as mock_create:
        result = _invoke(
            [
                "loops",
                "checkpoints",
                "deploy",
                "--remote",
                "test_remote",
                "--checkpoint-ids",
                "vL3pQrS8",
                "--config",
                str(config_path),
            ],
            mock_remote,
        )
    assert result.exit_code != 0
    mock_create.assert_not_called()


def test_checkpoints_deploy_non_interactive_fails_without_prompting(mock_remote):
    """A non-TTY (or --non-interactive) deploy that is missing prompted values
    should fail fast with a clear message instead of crashing in a prompt."""
    mock_remote.api.list_loops_runs.return_value = [
        {"id": "trnr_xyz", "base_model": "Qwen/Qwen3-0.6B"}
    ]
    # A single deployable checkpoint skips the checkpoint picker, so the first
    # value we still need to prompt for is the model name.
    mock_remote.api.list_loops_checkpoints.return_value = {
        "checkpoints": [
            {"id": "ckpt_pk_1", "checkpoint_id": "checkpoint-100", "target": "sampler"}
        ]
    }

    result = _invoke(
        [
            "loops",
            "checkpoints",
            "deploy",
            "--remote",
            "test_remote",
            "--run-id",
            "trnr_xyz",
            "--non-interactive",
        ],
        mock_remote,
    )

    assert result.exit_code != 0
    assert "non-interactive" in result.output.lower()
    assert "Model name" in result.output
    # We must not have reached the deploy mutation.
    mock_remote.api.create_model_version_from_inference_template.assert_not_called()


def _loops_run(with_sampler: bool = True) -> dict:
    """A run object shaped like ``GET /v1/loops/runs/<run_id>`` returns.

    Both log halves are resolvable from this single object: ``deployment_id``
    is the run's own deployment, and the nested ``sampler`` carries the
    sampler's inference deployment id plus its companion model id.
    """
    run = {"id": "run_abc", "deployment_id": "trainer_dep_1"}
    run["sampler"] = (
        {"id": "sampler_1", "deployment_id": "sampler_dep_1", "model_id": "model_1"}
        if with_sampler
        else None
    )
    return run


def test_logs_requires_run_id(mock_remote):
    result = _invoke(["loops", "logs", "--remote", "test_remote"], mock_remote)
    assert result.exit_code != 0
    mock_remote.api.get_loops_run.assert_not_called()


def test_logs_default_fetches_run_deployment_logs(mock_remote):
    mock_remote.api.get_loops_run.return_value = _loops_run()
    mock_remote.api.get_loops_deployment_logs.return_value = []
    result = _invoke(
        ["loops", "logs", "--run-id", "run_abc", "--remote", "test_remote"], mock_remote
    )
    assert result.exit_code == 0, result.output
    mock_remote.api.get_loops_run.assert_called_once_with("run_abc")
    mock_remote.api.get_loops_deployment_logs.assert_called_once_with("trainer_dep_1")
    mock_remote.api.get_model_deployment_logs.assert_not_called()


def test_logs_sampler_flag_fetches_sampler_logs(mock_remote):
    mock_remote.api.get_loops_run.return_value = _loops_run()
    mock_remote.api.get_model_deployment_logs.return_value = []
    result = _invoke(
        [
            "loops",
            "logs",
            "--run-id",
            "run_abc",
            "--sampler",
            "--remote",
            "test_remote",
        ],
        mock_remote,
    )
    assert result.exit_code == 0, result.output
    mock_remote.api.get_loops_run.assert_called_once_with("run_abc")
    mock_remote.api.get_model_deployment_logs.assert_called_once_with(
        "model_1", "sampler_dep_1"
    )
    mock_remote.api.get_loops_deployment_logs.assert_not_called()


def test_logs_sampler_flag_errors_without_paired_sampler(mock_remote):
    mock_remote.api.get_loops_run.return_value = _loops_run(with_sampler=False)
    result = _invoke(
        [
            "loops",
            "logs",
            "--run-id",
            "run_abc",
            "--sampler",
            "--remote",
            "test_remote",
        ],
        mock_remote,
    )
    assert result.exit_code != 0
    assert "no paired sampler" in result.output
    mock_remote.api.get_model_deployment_logs.assert_not_called()


def test_logs_errors_when_run_has_no_deployment(mock_remote):
    run = _loops_run()
    del run["deployment_id"]
    mock_remote.api.get_loops_run.return_value = run
    result = _invoke(
        ["loops", "logs", "--run-id", "run_abc", "--remote", "test_remote"], mock_remote
    )
    assert result.exit_code != 0
    assert "no trainer logs" in result.output
    mock_remote.api.get_loops_deployment_logs.assert_not_called()


def test_logs_default_tail_uses_loops_watcher(mock_remote):
    mock_remote.api.get_loops_run.return_value = _loops_run()
    with patch(
        "truss.cli.loops_commands.LoopsDeploymentLogWatcher"
    ) as mock_watcher_cls:
        mock_watcher_cls.return_value.watch.return_value = iter([])
        result = _invoke(
            [
                "loops",
                "logs",
                "--run-id",
                "run_abc",
                "--tail",
                "--remote",
                "test_remote",
            ],
            mock_remote,
        )
    assert result.exit_code == 0, result.output
    mock_watcher_cls.assert_called_once_with(mock_remote.api, "trainer_dep_1")
    mock_remote.api.get_loops_deployment_logs.assert_not_called()


def test_logs_sampler_tail_uses_model_watcher(mock_remote):
    mock_remote.api.get_loops_run.return_value = _loops_run()
    with patch(
        "truss.cli.loops_commands.ModelDeploymentLogWatcher"
    ) as mock_watcher_cls:
        mock_watcher_cls.return_value.watch.return_value = iter([])
        result = _invoke(
            [
                "loops",
                "logs",
                "--run-id",
                "run_abc",
                "--sampler",
                "--tail",
                "--remote",
                "test_remote",
            ],
            mock_remote,
        )
    assert result.exit_code == 0, result.output
    mock_watcher_cls.assert_called_once_with(
        mock_remote.api, "model_1", "sampler_dep_1"
    )
    mock_remote.api.get_model_deployment_logs.assert_not_called()


def test_logs_help_is_run_focused():
    env = os.environ.copy()
    env["COLUMNS"] = "200"
    runner = CliRunner(env=env)
    result = runner.invoke(truss_cli, ["loops", "logs", "--help"])
    assert result.exit_code == 0
    assert "--run-id" in result.output
    assert "--sampler" in result.output
    # The deployment-id flags remain as deprecated aliases for compatibility.
    assert "--loops-deployment-id" in result.output
    assert "--sampler-deployment-id" in result.output
    assert "[DEPRECATED]" in result.output


def test_logs_deprecated_loops_deployment_id_flag(mock_remote):
    mock_remote.api.get_loops_deployment_logs.return_value = []
    result = _invoke(
        ["loops", "logs", "--loops-deployment-id", "dep_1", "--remote", "test_remote"],
        mock_remote,
    )
    assert result.exit_code == 0, result.output
    mock_remote.api.get_loops_deployment_logs.assert_called_once_with("dep_1")
    mock_remote.api.get_loops_run.assert_not_called()
    assert "DEPRECATED" in result.output


def test_logs_deprecated_sampler_deployment_id_flag(mock_remote):
    mock_remote.api.list_loops_deployments.return_value = [
        {"sampler": {"deployment_id": "sdep_1", "model_id": "model_9"}}
    ]
    mock_remote.api.get_model_deployment_logs.return_value = []
    result = _invoke(
        [
            "loops",
            "logs",
            "--sampler-deployment-id",
            "sdep_1",
            "--remote",
            "test_remote",
        ],
        mock_remote,
    )
    assert result.exit_code == 0, result.output
    mock_remote.api.get_model_deployment_logs.assert_called_once_with(
        "model_9", "sdep_1"
    )
    mock_remote.api.get_loops_run.assert_not_called()
    assert "DEPRECATED" in result.output


def test_logs_rejects_multiple_selectors(mock_remote):
    result = _invoke(
        [
            "loops",
            "logs",
            "--run-id",
            "run_abc",
            "--loops-deployment-id",
            "dep_1",
            "--remote",
            "test_remote",
        ],
        mock_remote,
    )
    assert result.exit_code != 0
    mock_remote.api.get_loops_run.assert_not_called()
    mock_remote.api.get_loops_deployment_logs.assert_not_called()


# Sentinel so callers can request a null gpu (pass None) distinctly from the
# default single-node H100 allocation.
_DEFAULT_GPU = object()


def _split_gpu(gpu: dict | None) -> tuple[dict | None, int]:
    """Split a test gpu dict into the backend's instance_type + node_count shape."""
    if not gpu:
        return None, 1
    instance_type = {"gpu_type": gpu["gpu_type"], "gpu_count": gpu["gpu_count"]}
    return instance_type, gpu.get("node_count", 1)


def _usage_deployment(
    deployment_id: str,
    status_name: str = "RUNNING",
    *,
    active_run_id: str | None = "run_abc",
    latest_run_id: str | None = None,
    base_model: str = "Qwen/Qwen3-8B",
    owner_email: str = "owner@baseten.co",
    trainer_gpu=_DEFAULT_GPU,
    sampler_status: str | None = "ACTIVE",
    sampler_gpu: dict | None = None,
    created_at: str = "2026-07-01T00:00:00Z",
) -> dict:
    if trainer_gpu is _DEFAULT_GPU:
        trainer_gpu = {"gpu_type": "H100", "gpu_count": 8, "node_count": 1}
    trainer_instance_type, trainer_node_count = _split_gpu(trainer_gpu)
    sampler = None
    if sampler_status is not None:
        sampler_instance_type, sampler_node_count = _split_gpu(sampler_gpu)
        sampler = {
            "status": {"name": sampler_status},
            "instance_type": sampler_instance_type,
            "node_count": sampler_node_count,
        }
    return {
        "id": deployment_id,
        "active_run_id": active_run_id,
        "latest_run_id": latest_run_id,
        "base_model": base_model,
        "created_at": created_at,
        "status": {"name": status_name},
        "user": {"email": owner_email},
        "instance_type": trainer_instance_type,
        "node_count": trainer_node_count,
        "sampler": sampler,
    }


def _standalone_sampler(
    sampler_id: str,
    *,
    base_model: str = "Qwen/Qwen3-8B",
    status_name: str = "ACTIVE",
    owner_email: str = "owner@baseten.co",
    gpu: dict | None = None,
    created_at: str = "2026-07-01T00:00:00Z",
) -> dict:
    if gpu is None:
        gpu = {"gpu_type": "H100", "gpu_count": 2, "node_count": 1}
    instance_type, node_count = _split_gpu(gpu)
    return {
        "id": sampler_id,
        "base_model": base_model,
        "status": {"name": status_name},
        "user": {"email": owner_email},
        "instance_type": instance_type,
        "node_count": node_count,
        "created_at": created_at,
    }


def test_usage_renders_gpu_statuses_and_owner(mock_remote):
    mock_remote.api.list_loops_deployments.return_value = [
        _usage_deployment(
            "dep_abc",
            active_run_id="run_xyz",
            trainer_gpu={"gpu_type": "H100", "gpu_count": 8, "node_count": 2},
            sampler_status="ACTIVE",
            sampler_gpu={"gpu_type": "H100", "gpu_count": 2, "node_count": 1},
        )
    ]
    result = _invoke(["loops", "usage", "--remote", "test_remote"], mock_remote)
    assert result.exit_code == 0, result.output
    flat = _flatten(result.output)
    assert "run_xyz" in flat
    assert "owner@baseten.co" in flat
    assert "Qwen/Qwen3-8B" in flat
    # Multi-node trainer allocation shows the node-count suffix.
    assert "H100:8 ×2" in flat
    assert "H100:2" in flat
    # Raw statuses (RUNNING) collapse to the UI buckets (ACTIVE/INACTIVE).
    assert "RUNNING" not in flat
    assert "ACTIVE" in flat
    # Org-wide is the default.
    mock_remote.api.list_loops_deployments.assert_called_once_with(scope="org")


def test_usage_collapses_statuses_to_ui_buckets(mock_remote):
    # Trainer scaled-to-zero reads INACTIVE (mimics the run status); a coming-up
    # sampler (WAKING_UP) reads ACTIVE.
    mock_remote.api.list_loops_deployments.return_value = [
        _usage_deployment(
            "dep_a",
            status_name="SCALED_TO_ZERO",
            active_run_id=None,
            latest_run_id="run_a",
            sampler_status="WAKING_UP",
            sampler_gpu={"gpu_type": "L4", "gpu_count": 1, "node_count": 1},
        )
    ]
    result = _invoke(
        ["loops", "usage", "--remote", "test_remote", "-o", "json"], mock_remote
    )
    assert result.exit_code == 0, result.output
    record = _parse_jsonl(result.output)[0]
    assert record["status"] == "INACTIVE"  # trainer SCALED_TO_ZERO -> INACTIVE
    assert record["sampler_status"] == "ACTIVE"  # sampler WAKING_UP -> ACTIVE


def test_usage_all_shows_failed_sampler_as_inactive(mock_remote):
    # A failed/unhealthy sampler collapses to INACTIVE (shown with --all).
    mock_remote.api.list_loops_deployments.return_value = []
    mock_remote.api.list_loops_samplers.return_value = [
        _standalone_sampler("samp_bad", status_name="DEPLOY_FAILED")
    ]
    result = _invoke(
        ["loops", "usage", "--all", "--remote", "test_remote", "-o", "json"],
        mock_remote,
    )
    assert result.exit_code == 0, result.output
    assert _parse_jsonl(result.output)[0]["sampler_status"] == "INACTIVE"


def test_usage_mine_drops_owner_and_uses_caller_scope(mock_remote):
    mock_remote.api.list_loops_deployments.return_value = [
        _usage_deployment("dep_abc", owner_email="me@baseten.co")
    ]
    result = _invoke(
        ["loops", "usage", "--mine", "--remote", "test_remote"], mock_remote
    )
    assert result.exit_code == 0, result.output
    flat = _flatten(result.output)
    assert "Owner" not in flat
    assert "me@baseten.co" not in flat
    mock_remote.api.list_loops_deployments.assert_called_once_with(scope=None)


def test_usage_user_filters_to_matching_owner(mock_remote):
    mock_remote.api.list_loops_deployments.return_value = [
        _usage_deployment(
            "dep_mine", active_run_id="run_mine", owner_email="a@baseten.co"
        ),
        _usage_deployment(
            "dep_other", active_run_id="run_other", owner_email="b@baseten.co"
        ),
    ]
    result = _invoke(
        ["loops", "usage", "--user", "a@baseten.co", "--remote", "test_remote"],
        mock_remote,
    )
    assert result.exit_code == 0, result.output
    flat = _flatten(result.output)
    assert "run_mine" in flat
    assert "run_other" not in flat
    # --user still queries org-wide, filtering client-side.
    mock_remote.api.list_loops_deployments.assert_called_once_with(scope="org")


def test_usage_mine_and_user_are_mutually_exclusive(mock_remote):
    result = _invoke(
        [
            "loops",
            "usage",
            "--mine",
            "--user",
            "a@baseten.co",
            "--remote",
            "test_remote",
        ],
        mock_remote,
    )
    assert result.exit_code != 0
    mock_remote.api.list_loops_deployments.assert_not_called()


def test_usage_hides_terminal_deployments_by_default(mock_remote):
    mock_remote.api.list_loops_deployments.return_value = [
        _usage_deployment(
            "dep_run", active_run_id="run_running", status_name="RUNNING"
        ),
        _usage_deployment(
            "dep_stop",
            active_run_id="run_stopped",
            status_name="STOPPED",
            sampler_status=None,
        ),
        _usage_deployment(
            "dep_fail",
            active_run_id="run_failed",
            status_name="FAILED",
            sampler_status=None,
        ),
    ]
    result = _invoke(["loops", "usage", "--remote", "test_remote"], mock_remote)
    assert result.exit_code == 0, result.output
    flat = _flatten(result.output)
    assert "run_running" in flat
    assert "run_stopped" not in flat
    assert "run_failed" not in flat


def test_usage_all_flag_includes_terminal_deployments(mock_remote):
    mock_remote.api.list_loops_deployments.return_value = [
        _usage_deployment(
            "dep_run", active_run_id="run_running", status_name="RUNNING"
        ),
        _usage_deployment(
            "dep_stop", active_run_id="run_stopped", status_name="STOPPED"
        ),
    ]
    result = _invoke(
        ["loops", "usage", "--all", "--remote", "test_remote"], mock_remote
    )
    assert result.exit_code == 0, result.output
    flat = _flatten(result.output)
    assert "run_running" in flat
    assert "run_stopped" in flat


def test_usage_renders_placeholders_when_gpu_and_sampler_null(mock_remote):
    mock_remote.api.list_loops_deployments.return_value = [
        _usage_deployment(
            "dep_orphan", active_run_id=None, trainer_gpu=None, sampler_status=None
        )
    ]
    result = _invoke(["loops", "usage", "--remote", "test_remote"], mock_remote)
    assert result.exit_code == 0, result.output
    flat = _flatten(result.output)
    # active_run_id, trainer gpu, sampler gpu, and sampler status all show "—".
    assert "—" in flat


def test_usage_summary_aggregates_trainer_and_sampler_gpus(mock_remote):
    mock_remote.api.list_loops_deployments.return_value = [
        # Trainer in use: 8 * 2 = 16; sampler in use: 2.
        _usage_deployment(
            "dep_1",
            active_run_id="run_1",
            status_name="RUNNING",
            trainer_gpu={"gpu_type": "H100", "gpu_count": 8, "node_count": 2},
            sampler_status="ACTIVE",
            sampler_gpu={"gpu_type": "H100", "gpu_count": 2, "node_count": 1},
        ),
        # Trainer scaled to zero: 8; sampler scaled to zero: 4.
        _usage_deployment(
            "dep_2",
            active_run_id="run_2",
            status_name="SCALED_TO_ZERO",
            trainer_gpu={"gpu_type": "H100", "gpu_count": 8, "node_count": 1},
            sampler_status="SCALED_TO_ZERO",
            sampler_gpu={"gpu_type": "H100", "gpu_count": 4, "node_count": 1},
        ),
    ]
    result = _invoke(["loops", "usage", "--remote", "test_remote"], mock_remote)
    assert result.exit_code == 0, result.output
    flat = _flatten(result.output)
    assert "Trainer GPUs: 16 in use, 8 scaled to zero" in flat
    assert "Sampler GPUs: 2 in use, 4 scaled to zero" in flat


def test_usage_summary_excludes_terminal_deployments(mock_remote):
    # With --all a terminal deployment is listed but must not inflate capacity.
    mock_remote.api.list_loops_deployments.return_value = [
        _usage_deployment(
            "dep_run",
            active_run_id="run_running",
            status_name="RUNNING",
            trainer_gpu={"gpu_type": "H100", "gpu_count": 8, "node_count": 1},
            sampler_status=None,
        ),
        _usage_deployment(
            "dep_stop",
            active_run_id="run_stopped",
            status_name="STOPPED",
            trainer_gpu={"gpu_type": "H100", "gpu_count": 8, "node_count": 1},
            sampler_status=None,
        ),
    ]
    result = _invoke(
        ["loops", "usage", "--all", "--remote", "test_remote"], mock_remote
    )
    assert result.exit_code == 0, result.output
    flat = _flatten(result.output)
    assert "Trainer GPUs: 8 in use, 0 scaled to zero" in flat


def test_usage_summary_excludes_dead_samplers(mock_remote):
    # A deactivated/failed sampler still carries its last instance type but holds
    # no live GPUs, so it must not count toward sampler capacity.
    mock_remote.api.list_loops_deployments.return_value = [
        _usage_deployment(
            "dep_1",
            active_run_id=None,
            status_name="SCALED_TO_ZERO",
            trainer_gpu={"gpu_type": "L4", "gpu_count": 1, "node_count": 1},
            sampler_status="INACTIVE",
            sampler_gpu={"gpu_type": "L4", "gpu_count": 1, "node_count": 1},
        ),
        _usage_deployment(
            "dep_2",
            active_run_id=None,
            status_name="SCALED_TO_ZERO",
            trainer_gpu={"gpu_type": "L4", "gpu_count": 1, "node_count": 1},
            sampler_status="DEPLOY_FAILED",
            sampler_gpu={"gpu_type": "L4", "gpu_count": 1, "node_count": 1},
        ),
    ]
    result = _invoke(["loops", "usage", "--remote", "test_remote"], mock_remote)
    assert result.exit_code == 0, result.output
    assert "Sampler GPUs: 0 in use, 0 scaled to zero" in _flatten(result.output)


def test_usage_json_output_shape(mock_remote):
    mock_remote.api.list_loops_deployments.return_value = [
        _usage_deployment(
            "dep_abc",
            active_run_id="run_xyz",
            owner_email="owner@baseten.co",
            trainer_gpu={"gpu_type": "H100", "gpu_count": 8, "node_count": 2},
            sampler_status="ACTIVE",
            sampler_gpu={"gpu_type": "H100", "gpu_count": 2, "node_count": 1},
            created_at="2026-07-01T00:00:00Z",
        )
    ]
    result = _invoke(
        ["loops", "usage", "--remote", "test_remote", "-o", "json"], mock_remote
    )
    assert result.exit_code == 0, result.output
    records = _parse_jsonl(result.output)
    assert records == [
        {
            "id": "dep_abc",
            "active_run_id": "run_xyz",
            "latest_run_id": None,
            "base_model": "Qwen/Qwen3-8B",
            "status": "ACTIVE",
            "owner": "owner@baseten.co",
            "trainer_instance_type": {"gpu_type": "H100", "gpu_count": 8},
            "trainer_node_count": 2,
            "sampler_status": "ACTIVE",
            "sampler_instance_type": {"gpu_type": "H100", "gpu_count": 2},
            "sampler_node_count": 1,
            "created_at": "2026-07-01T00:00:00Z",
        }
    ]


def test_usage_run_id_falls_back_to_latest_when_no_active_run(mock_remote):
    # An idle (scaled-to-zero) deployment has no active run but should still
    # show its latest run as a usable handle (--all to reveal the idle row).
    mock_remote.api.list_loops_deployments.return_value = [
        _usage_deployment(
            "dep_idle",
            status_name="SCALED_TO_ZERO",
            active_run_id=None,
            latest_run_id="run_latest",
            sampler_status=None,
        )
    ]
    result = _invoke(
        ["loops", "usage", "--all", "--remote", "test_remote"], mock_remote
    )
    assert result.exit_code == 0, result.output
    assert "run_latest" in _flatten(result.output)


def test_usage_json_output_renders_null_gpu_and_sampler(mock_remote):
    mock_remote.api.list_loops_deployments.return_value = [
        _usage_deployment(
            "dep_orphan", active_run_id=None, trainer_gpu=None, sampler_status=None
        )
    ]
    result = _invoke(
        ["loops", "usage", "--remote", "test_remote", "-o", "json"], mock_remote
    )
    assert result.exit_code == 0, result.output
    records = _parse_jsonl(result.output)
    assert records[0]["active_run_id"] is None
    assert records[0]["trainer_instance_type"] is None
    assert records[0]["sampler_status"] == "—"  # no sampler
    assert records[0]["sampler_instance_type"] is None


def test_usage_json_output_no_summary_line(mock_remote):
    mock_remote.api.list_loops_deployments.return_value = [_usage_deployment("dep_abc")]
    result = _invoke(
        ["loops", "usage", "--remote", "test_remote", "-o", "json"], mock_remote
    )
    assert result.exit_code == 0, result.output
    assert "Trainer GPUs:" not in result.output


def test_usage_empty_prints_friendly_message(mock_remote):
    mock_remote.api.list_loops_deployments.return_value = []
    result = _invoke(["loops", "usage", "--remote", "test_remote"], mock_remote)
    assert result.exit_code == 0, result.output
    assert "No Loops deployments or samplers" in _flatten(result.output)


def test_usage_all_idle_shows_summary_and_hidden_note(mock_remote):
    # Every allocation is idle: the table is empty but the summary still reports
    # the scaled-to-zero total and a note says how many rows were hidden.
    mock_remote.api.list_loops_deployments.return_value = [
        _usage_deployment(
            "dep_idle",
            active_run_id=None,
            latest_run_id="run_idle",
            status_name="SCALED_TO_ZERO",
            sampler_status="SCALED_TO_ZERO",
            sampler_gpu={"gpu_type": "L4", "gpu_count": 1, "node_count": 1},
        )
    ]
    result = _invoke(["loops", "usage", "--remote", "test_remote"], mock_remote)
    assert result.exit_code == 0, result.output
    flat = _flatten(result.output)
    assert "Sampler GPUs: 0 in use, 1 scaled to zero" in flat
    assert "1 idle or inactive allocation hidden" in flat
    assert "run_idle" not in flat  # hidden from the table by default


def test_usage_includes_standalone_samplers(mock_remote):
    mock_remote.api.list_loops_deployments.return_value = []
    mock_remote.api.list_loops_samplers.return_value = [
        _standalone_sampler(
            "samp_solo",
            base_model="meta-llama/Llama-3-8B",
            status_name="ACTIVE",
            gpu={"gpu_type": "H100", "gpu_count": 2, "node_count": 1},
        )
    ]
    result = _invoke(["loops", "usage", "--remote", "test_remote"], mock_remote)
    assert result.exit_code == 0, result.output
    flat = _flatten(result.output)
    # Sampler-only row: base model + sampler GPU show, and it counts toward the
    # sampler capacity summary.
    assert "meta-llama/Llama-3-8B" in flat
    assert "H100:2" in flat
    assert "Sampler GPUs: 2 in use" in flat
    mock_remote.api.list_loops_samplers.assert_called_once_with(scope="org")


def test_usage_dedupes_samplers_already_paired_to_a_deployment(mock_remote):
    mock_remote.api.list_loops_deployments.return_value = [
        _usage_deployment("dep1", sampler_status="ACTIVE")
    ]
    # The deployment's paired sampler ("samp_paired") also appears in the
    # samplers list; only the genuinely standalone one becomes its own row.
    mock_remote.api.list_loops_deployments.return_value[0]["sampler"]["id"] = (
        "samp_paired"
    )
    mock_remote.api.list_loops_samplers.return_value = [
        _standalone_sampler("samp_paired"),
        _standalone_sampler("samp_solo"),
    ]
    result = _invoke(
        ["loops", "usage", "--remote", "test_remote", "-o", "json"], mock_remote
    )
    assert result.exit_code == 0, result.output
    ids = {record["id"] for record in _parse_jsonl(result.output)}
    assert ids == {"dep1", "samp_solo"}


def test_usage_user_filters_standalone_samplers_by_owner(mock_remote):
    mock_remote.api.list_loops_deployments.return_value = [
        _usage_deployment("dep1", owner_email="target@baseten.co")
    ]
    mock_remote.api.list_loops_samplers.return_value = [
        _standalone_sampler("samp_mine", owner_email="target@baseten.co"),
        _standalone_sampler("samp_other", owner_email="someone@baseten.co"),
    ]
    result = _invoke(
        [
            "loops",
            "usage",
            "--remote",
            "test_remote",
            "--user",
            "target@baseten.co",
            "-o",
            "json",
        ],
        mock_remote,
    )
    assert result.exit_code == 0, result.output
    # Samplers now carry an owner, so --user keeps the matching standalone
    # sampler and drops the others.
    ids = {record["id"] for record in _parse_jsonl(result.output)}
    assert ids == {"dep1", "samp_mine"}


@pytest.mark.parametrize("dead_status", ["INACTIVE", "DEPLOY_FAILED", "BUILD_FAILED"])
def test_usage_hides_dead_standalone_samplers_by_default(mock_remote, dead_status):
    mock_remote.api.list_loops_deployments.return_value = []
    mock_remote.api.list_loops_samplers.return_value = [
        _standalone_sampler("samp_dead", status_name=dead_status)
    ]
    result = _invoke(["loops", "usage", "--remote", "test_remote"], mock_remote)
    assert result.exit_code == 0, result.output
    flat = _flatten(result.output)
    # Hidden from the table (dead), but reported as a hidden allocation.
    assert "H100:2" not in flat  # its GPU cell would show if it were rendered
    assert "1 idle or inactive allocation hidden" in flat


def test_usage_all_flag_includes_inactive_standalone_samplers(mock_remote):
    mock_remote.api.list_loops_deployments.return_value = []
    mock_remote.api.list_loops_samplers.return_value = [
        _standalone_sampler(
            "samp_dead", base_model="mistral/Mistral-7B", status_name="INACTIVE"
        )
    ]
    result = _invoke(
        ["loops", "usage", "--remote", "test_remote", "--all"], mock_remote
    )
    assert result.exit_code == 0, result.output
    assert "mistral/Mistral-7B" in _flatten(result.output)


def test_usage_mine_scopes_samplers_to_caller(mock_remote):
    mock_remote.api.list_loops_deployments.return_value = [_usage_deployment("dep1")]
    result = _invoke(
        ["loops", "usage", "--remote", "test_remote", "--mine"], mock_remote
    )
    assert result.exit_code == 0, result.output
    mock_remote.api.list_loops_samplers.assert_called_once_with(scope=None)
