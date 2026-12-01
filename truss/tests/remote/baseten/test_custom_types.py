import os
import shutil
import subprocess

import pytest

import truss
from truss.remote.baseten.custom_types import TrussUserEnv


@pytest.fixture(autouse=True)
def isolate_git_environment(monkeypatch):
    for name in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_COMMON_DIR",
        "GIT_CONFIG_PARAMETERS",
        "GIT_CONFIG_COUNT",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


def test_collect_user_env_without_git(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    assert shutil.which("git") is None

    user_env = TrussUserEnv.collect_with_git_info(tmp_path)

    assert user_env.git_info is None
    assert user_env.truss_client_version == truss.__version__
    assert user_env.python_version


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_collect_user_env_outside_git_repository(tmp_path):
    assert TrussUserEnv.collect_with_git_info(tmp_path).git_info is None


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_collect_user_env_from_git_repository(tmp_path):
    def git(*args):
        return subprocess.check_output(
            [
                "git",
                "-c",
                "user.name=Truss Test",
                "-c",
                "user.email=truss-test@example.com",
                "-c",
                "commit.gpgsign=false",
                *args,
            ],
            cwd=tmp_path,
            text=True,
        ).strip()

    git("init", "--quiet", "--template=")
    git("commit", "--quiet", "--allow-empty", "-m", "Initial commit")
    git("tag", "test-version")
    git("commit", "--quiet", "--allow-empty", "-m", "Second commit")

    git_info = TrussUserEnv.collect_with_git_info(tmp_path).git_info
    assert git_info is not None
    assert git_info.latest_commit_sha == git("rev-parse", "HEAD")
    assert git_info.latest_tag == "test-version"
    assert git_info.commits_since_tag == 1
    assert git_info.has_uncommitted_changes is False

    (tmp_path / "untracked.txt").write_text("uncommitted change")
    git_info = TrussUserEnv.collect_with_git_info(tmp_path).git_info
    assert git_info is not None
    assert git_info.has_uncommitted_changes is True
