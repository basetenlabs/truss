import os
from contextlib import contextmanager
from pathlib import Path

import pytest

from truss.templates.shared.secrets_resolver import SecretNotFound, SecretsResolver

CONFIG = {"secrets": {"secret_key": "default_secret_value"}}


def test_resolve_default_value():
    secrets = SecretsResolver.get_secrets(CONFIG)
    assert secrets["secret_key"] == "default_secret_value"


def test_resolve_env_var():
    secrets = SecretsResolver.get_secrets(CONFIG)
    with _override_env_var("TRUSS_SECRET_secret_key", "secret_value_from_env"):
        assert secrets["secret_key"] == "secret_value_from_env"


def test_resolve_mounted_secrets(tmp_path):
    secrets = SecretsResolver.get_secrets(CONFIG)
    with (tmp_path / "secret_key").open("w") as f:
        f.write("secret_value_from_mounted_secrets")
    with (
        _secrets_mount_dir(tmp_path),
        _override_env_var("TRUSS_SECRET_secret_key", "secret_value_from_env"),
    ):
        assert secrets["secret_key"] == "secret_value_from_mounted_secrets"


def test_resolve_list_mounted_secrets(tmp_path):
    secrets = SecretsResolver.get_secrets({"secrets": ["secret_key", "missing_key"]})
    with (tmp_path / "secret_key").open("w") as f:
        f.write("secret_value_from_mounted_secrets")
    with _secrets_mount_dir(tmp_path):
        assert secrets["secret_key"] == "secret_value_from_mounted_secrets"
        with pytest.raises(SecretNotFound):
            secrets["missing_key"]
        with pytest.raises(SecretNotFound):
            secrets["undeclared_key"]


@pytest.mark.parametrize(
    "runtime_secrets",
    [["secret_key", "missing_key"], {"secret_key": None, "missing_key": None}],
)
def test_resolve_runtime_secrets(tmp_path, runtime_secrets):
    secrets = SecretsResolver.get_secrets(
        {"secrets": {}, "runtime_secrets": runtime_secrets}
    )
    with (tmp_path / "secret_key").open("w") as f:
        f.write("secret_value_from_mounted_secrets")
    with _secrets_mount_dir(tmp_path):
        assert secrets["secret_key"] == "secret_value_from_mounted_secrets"
        with pytest.raises(SecretNotFound, match="'runtime_secrets' section"):
            secrets["missing_key"]
        with pytest.raises(SecretNotFound, match="'runtime_secrets' section"):
            secrets["undeclared_key"]


def test_resolve_runtime_secrets_default_value():
    secrets = SecretsResolver.get_secrets(
        {"runtime_secrets": {"secret_key": "default_secret_value"}}
    )
    assert secrets["secret_key"] == "default_secret_value"


def test_secrets_used_when_runtime_secrets_is_null(tmp_path):
    secrets = SecretsResolver.get_secrets(
        {"secrets": ["secret_key"], "runtime_secrets": None}
    )
    with (tmp_path / "secret_key").open("w") as f:
        f.write("secret_value_from_mounted_secrets")
    with _secrets_mount_dir(tmp_path):
        assert secrets["secret_key"] == "secret_value_from_mounted_secrets"
        with pytest.raises(SecretNotFound, match="'secrets' section"):
            secrets["undeclared_key"]


@contextmanager
def _secrets_mount_dir(path: Path):
    orig_secrets_mount_dir = SecretsResolver.SECRETS_MOUNT_DIR
    SecretsResolver.SECRETS_MOUNT_DIR = str(path)
    try:
        yield
    finally:
        SecretsResolver.SECRETS_MOUNT_DIR = orig_secrets_mount_dir


@contextmanager
def _override_env_var(key: str, value: str):
    orig_value = os.environ.get(key, None)
    try:
        os.environ[key] = value
        yield
    finally:
        if orig_value is not None:
            os.environ[key] = orig_value
        else:
            del os.environ[key]
