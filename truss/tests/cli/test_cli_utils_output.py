import inspect
import json
import sys

import click
import pytest
from click.testing import CliRunner

from truss.cli.utils.output import json_command, print_json


@click.command()
@click.option("--output-format", "output_format", default="text")
@click.option("--fail", is_flag=True)
@json_command
def _command(output_format: str, fail: bool) -> None:
    # Flushed because older click's runner reads its stderr capture unflushed.
    print("stray", flush=True)
    if fail:
        raise RuntimeError("boom")
    print_json({"ok": True})


def _runner() -> CliRunner:
    # Older click mixes stderr into result.stdout unless told not to.
    if "mix_stderr" in inspect.signature(CliRunner).parameters:
        return CliRunner(mix_stderr=False)
    return CliRunner()


def test_json_mode_sends_stray_output_to_stderr():
    result = _runner().invoke(_command, ["--output-format", "json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"ok": True}
    assert "stray" in result.stderr


def test_json_mode_reports_errors_on_stdout():
    result = _runner().invoke(_command, ["--output-format", "json", "--fail"])

    assert result.exit_code == 1
    assert json.loads(result.stdout) == {"error": {"message": "boom"}}
    assert "stray" in result.stderr


def test_json_mode_restores_stdout():
    stdout = sys.stdout

    _command.callback(output_format="json", fail=False)
    assert sys.stdout is stdout

    with pytest.raises(SystemExit):
        _command.callback(output_format="json", fail=True)
    assert sys.stdout is stdout


def test_text_mode_is_passthrough():
    result = _runner().invoke(_command, [])

    assert result.exit_code == 0, result.output
    assert result.stdout.startswith("stray\n")
    assert result.stderr == ""
