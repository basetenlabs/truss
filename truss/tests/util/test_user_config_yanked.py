from unittest import mock

import pytest

from truss.util import user_config


def _pypi_response(releases: dict) -> mock.Mock:
    response = mock.Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"info": {"version": "0.18.0"}, "releases": releases}
    return response


@pytest.fixture
def wrapper(tmp_path, monkeypatch):
    monkeypatch.setattr(
        user_config._StateWrapper, "_path", staticmethod(lambda: tmp_path / "state")
    )
    monkeypatch.setattr(user_config, "_truss_is_git_branch", lambda: False)
    return user_config._StateWrapper(user_config.State())


def _should_upgrade(wrapper, releases, current_version):
    with mock.patch.object(
        user_config.requests, "get", return_value=_pypi_response(releases)
    ):
        return wrapper.should_upgrade(current_version)


def test_one_yanked_file_does_not_make_the_release_yanked(wrapper):
    releases = {
        "0.18.0": [{"yanked": False}, {"yanked": False}],
        "0.17.0": [{"yanked": True}, {"yanked": False}],
    }
    info = _should_upgrade(wrapper, releases, "0.17.0")

    assert info.upgrade_recommended
    assert "yanked" not in info.reason
    assert "outdated" in info.reason


def test_a_release_whose_every_file_is_yanked_is_yanked(wrapper):
    releases = {
        "0.18.0": [{"yanked": False}],
        "0.17.0": [{"yanked": True}, {"yanked": True}],
    }
    info = _should_upgrade(wrapper, releases, "0.17.0")

    assert info.upgrade_recommended
    assert "yanked" in info.reason


def test_a_release_without_files_is_not_yanked(wrapper):
    releases = {"0.18.0": [{"yanked": False}], "0.17.0": []}
    info = _should_upgrade(wrapper, releases, "0.17.0")

    assert "yanked" not in info.reason
