import os
import subprocess
import sys
from unittest.mock import Mock

import pytest

from truss.util import user_config


def test_import_truss_does_not_create_config_dir(tmp_path):
    """Regression test: `import truss` must not create ~/.config/truss as a side effect."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import pathlib, os; "
                "import truss; "
                "config_dir = pathlib.Path(os.environ['XDG_CONFIG_HOME']) / 'truss'; "
                "assert not config_dir.exists(), "
                "f'{config_dir} was created as an import side effect'"
            ),
        ],
        env={**os.environ, "XDG_CONFIG_HOME": str(tmp_path)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("files", "latest", "recommended"),
    [
        ([{"yanked": True}, {"yanked": False}], "1.0.1", False),
        ([{"yanked": True}, {"yanked": True}], "1.0.0", True),
        ([{"yanked": False}], "1.0.1", False),
        ([], "1.0.0", False),
    ],
)
def test_upgrade_notice_only_treats_fully_yanked_release_as_yanked(
    tmp_path, monkeypatch, files, latest, recommended
):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setattr(user_config, "_truss_is_git_branch", lambda: False)
    response = Mock()
    response.json.return_value = {
        "info": {"version": latest},
        "releases": {"1.0.1": files},
    }
    monkeypatch.setattr(user_config.requests, "get", Mock(return_value=response))

    assert (
        user_config._StateWrapper.read_or_create()
        .should_upgrade("1.0.1")
        .upgrade_recommended
        is recommended
    )

    # The CLI should make the same decision when it reads its cached release data.
    assert (
        user_config._StateWrapper.read_or_create()
        .should_upgrade("1.0.1")
        .upgrade_recommended
        is recommended
    )
