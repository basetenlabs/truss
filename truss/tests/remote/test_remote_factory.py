import configparser
import json
import os
import stat
import sys
from unittest import mock

import pytest

from truss.remote import remote_factory as rf_module
from truss.remote.baseten.oauth import AccessToken
from truss.remote.remote_factory import KEYRING_SERVICE, RemoteFactory
from truss.remote.truss_remote import RemoteConfig, RemoteUser, TrussRemote

SAMPLE_CONFIG = {"api_key": "test_key", "remote_url": "http://test.com"}

SAMPLE_TRUSSRC = """
[test]
remote_provider=test_remote
api_key=test_key
remote_url=http://test.com
"""

SAMPLE_TRUSSRC_NO_REMOTE = """
[test]
api_key=test_key
remote_url=http://test.com
"""

SAMPLE_TRUSSRC_NO_PARAMS = """
[test]
remote_provider=test_remote
"""

SAMPLE_TRUSSRC_WITH_TEAM = """
[test_team]
remote_provider=test_remote
api_key=test_key
remote_url=http://test.com
team=my-team-name
"""

SAMPLE_TRUSSRC_WITH_TEAM_SPACES = """
[test_team_spaces]
remote_provider=test_remote
api_key=test_key
remote_url=http://test.com
team=my team with spaces
"""

SAMPLE_TRUSSRC_EXTRA_PARAM = """
[test_extra]
remote_provider=test_remote
api_key=test_key
remote_url=http://test.com
extra_field=some_value
"""


class TrussTestRemote(TrussRemote):
    def __init__(self, api_key, remote_url):
        self.api_key = api_key

    def authenticate(self):
        return {"Authorization": self.api_key}

    def push(self):
        return {"status": "success"}

    def get_service(self, **kwargs):
        raise NotImplementedError

    def sync_truss_to_dev_version_by_name(self, model_name: str, target_directory: str):
        raise NotImplementedError

    def whoami(self) -> RemoteUser:
        return RemoteUser("test_user", "test_email")


def mock_service_config():
    return RemoteConfig(
        name="mock-service", configs={"remote_provider": "test_remote", **SAMPLE_CONFIG}
    )


def mock_incorrect_service_config():
    return RemoteConfig(
        name="mock-incorrect-service",
        configs={"remote_provider": "nonexistent_remote", **SAMPLE_CONFIG},
    )


@mock.patch.dict(RemoteFactory.REGISTRY, {"test_remote": TrussTestRemote}, clear=True)
@mock.patch(
    "truss.remote.remote_factory.RemoteFactory.load_remote_config",
    return_value=mock_service_config(),
)
def test_create(mock_load_remote_config):
    service_name = "test_service"
    remote = RemoteFactory.create(service_name)
    mock_load_remote_config.assert_called_once_with(
        service_name, without_stored_credential=False
    )
    assert isinstance(remote, TrussTestRemote)


@mock.patch.dict(RemoteFactory.REGISTRY, {"test_remote": TrussTestRemote}, clear=True)
@mock.patch(
    "truss.remote.remote_factory.RemoteFactory.load_remote_config",
    return_value=mock_incorrect_service_config(),
)
def test_create_no_service(mock_load_remote_config):
    service_name = "nonexistent_service"
    with pytest.raises(ValueError):
        RemoteFactory.create(service_name)


@mock.patch.dict(RemoteFactory.REGISTRY, {"test_remote": TrussTestRemote}, clear=True)
@mock.patch("builtins.open", new_callable=mock.mock_open, read_data=SAMPLE_TRUSSRC)
@mock.patch("pathlib.Path.exists", return_value=True)
def test_load_remote_config(mock_exists, mock_open):
    service = RemoteFactory.load_remote_config("test")
    assert service.name == "test"
    assert service.configs == {"remote_provider": "test_remote", **SAMPLE_CONFIG}


@mock.patch.dict(RemoteFactory.REGISTRY, {"test_remote": TrussTestRemote}, clear=True)
@mock.patch("builtins.open", new_callable=mock.mock_open, read_data=SAMPLE_TRUSSRC)
@mock.patch("pathlib.Path.exists", return_value=False)
def test_load_remote_config_no_file(mock_exists, mock_open):
    with pytest.raises(FileNotFoundError):
        RemoteFactory.load_remote_config("test")


@mock.patch.dict(RemoteFactory.REGISTRY, {"test_remote": TrussTestRemote}, clear=True)
@mock.patch("builtins.open", new_callable=mock.mock_open, read_data=SAMPLE_TRUSSRC)
@mock.patch("pathlib.Path.exists", return_value=True)
def test_load_remote_config_no_service(mock_exists, mock_open):
    with pytest.raises(ValueError):
        RemoteFactory.load_remote_config("nonexistent_service")


@mock.patch.dict(RemoteFactory.REGISTRY, {"test_remote": TrussTestRemote}, clear=True)
@mock.patch(
    "builtins.open", new_callable=mock.mock_open, read_data=SAMPLE_TRUSSRC_EXTRA_PARAM
)
@mock.patch("pathlib.Path.exists", return_value=True)
def test_create_with_extra_param(mock_exists, mock_open):
    remote = RemoteFactory.create("test_extra")
    assert isinstance(remote, TrussTestRemote)
    assert remote.api_key == "test_key"


@mock.patch.dict(RemoteFactory.REGISTRY, {"test_remote": TrussTestRemote}, clear=True)
@mock.patch(
    "builtins.open", new_callable=mock.mock_open, read_data=SAMPLE_TRUSSRC_NO_REMOTE
)
@mock.patch("pathlib.Path.exists", return_value=True)
def test_create_no_remote_param(mock_exists, mock_open):
    with pytest.raises(ValueError, match="remote_provider"):
        RemoteFactory.create("test")


@mock.patch.dict(RemoteFactory.REGISTRY, {"test_remote": TrussTestRemote}, clear=True)
@mock.patch(
    "builtins.open", new_callable=mock.mock_open, read_data=SAMPLE_TRUSSRC_NO_PARAMS
)
@mock.patch("pathlib.Path.exists", return_value=True)
def test_create_missing_required_param(mock_exists, mock_open):
    with pytest.raises(ValueError, match="Missing required parameter"):
        RemoteFactory.create("test")


@mock.patch(
    "builtins.open", new_callable=mock.mock_open, read_data=SAMPLE_TRUSSRC_WITH_TEAM
)
@mock.patch("pathlib.Path.exists", return_value=True)
def test_get_remote_team_returns_team_when_configured(mock_exists, mock_open):
    team = RemoteFactory.get_remote_team("test_team")
    assert team == "my-team-name"


@mock.patch("builtins.open", new_callable=mock.mock_open, read_data=SAMPLE_TRUSSRC)
@mock.patch("pathlib.Path.exists", return_value=True)
def test_get_remote_team_returns_none_when_not_configured(mock_exists, mock_open):
    team = RemoteFactory.get_remote_team("test")
    assert team is None


@mock.patch("pathlib.Path.exists", return_value=False)
def test_get_remote_team_returns_none_when_file_not_found(mock_exists):
    team = RemoteFactory.get_remote_team("nonexistent")
    assert team is None


@mock.patch("builtins.open", new_callable=mock.mock_open, read_data=SAMPLE_TRUSSRC)
@mock.patch("pathlib.Path.exists", return_value=True)
def test_get_remote_team_returns_none_when_remote_not_found(mock_exists, mock_open):
    team = RemoteFactory.get_remote_team("nonexistent_remote")
    assert team is None


@mock.patch(
    "builtins.open",
    new_callable=mock.mock_open,
    read_data=SAMPLE_TRUSSRC_WITH_TEAM_SPACES,
)
@mock.patch("pathlib.Path.exists", return_value=True)
def test_get_remote_team_returns_team_with_spaces(mock_exists, mock_open):
    team = RemoteFactory.get_remote_team("test_team_spaces")
    assert team == "my team with spaces"


def test_update_config_writes_owner_only(trussrc):
    def write_and_check(api_key):
        config = configparser.ConfigParser()
        config["test"] = {"api_key": api_key, "remote_url": "http://x"}
        rf_module.update_config(config)
        # Windows has no POSIX permission bits, so only check the mode elsewhere.
        if sys.platform != "win32":
            assert stat.S_IMODE(trussrc.stat().st_mode) == 0o600
        # Newlines must be translated once, like open(), not doubled on Windows.
        assert b"\r\r\n" not in trussrc.read_bytes()
        assert rf_module.load_config()["test"]["api_key"] == api_key

    # New file.
    write_and_check("first")
    # Existing file left world-readable by an older truss version.
    os.chmod(trussrc, 0o644)
    write_and_check("second")


def test_legacy_plaintext_round_trip(trussrc):
    RemoteFactory.update_remote_config(
        RemoteConfig(
            name="legacy",
            configs={
                "remote_provider": "baseten",
                "remote_url": "http://x",
                "api_key": "plain",
            },
        )
    )
    assert "api_key = plain" in trussrc.read_text()
    loaded = RemoteFactory.load_remote_config("legacy")
    assert loaded.configs["api_key"] == "plain"
    assert "auth_type" not in loaded.configs


def test_api_key_stays_plaintext(memory_keyring, trussrc):
    # API keys are deliberately kept inline in the trussrc (never offloaded to
    # the keyring) so the SSH proxy command can read them; only OAuth offloads.
    RemoteFactory.update_remote_config(
        RemoteConfig(
            name="baseten",
            configs={
                "remote_provider": "baseten",
                "auth_type": "api_key",
                "api_key": "secret",
                "remote_url": "http://x",
            },
        )
    )
    text = trussrc.read_text()
    assert "api_key = secret" in text
    assert "auth_type = api_key" in text
    assert memory_keyring.get_password(KEYRING_SERVICE, "baseten") is None

    loaded = RemoteFactory.load_remote_config("baseten")
    assert loaded.configs["api_key"] == "secret"
    assert loaded.configs["auth_type"] == "api_key"


def test_legacy_keyring_api_key_still_reads(memory_keyring, trussrc):
    # API keys stored in the keyring by an older truss version (auth_type set,
    # nothing inline) must still load for normal operations even though new
    # logins no longer offload api_keys. SSH is the only thing that can't use
    # these, since its proxy command reads the plaintext trussrc directly.
    trussrc.write_text(
        "[baseten]\n"
        "remote_provider = baseten\n"
        "auth_type = api_key\n"
        "remote_url = http://x\n"
    )
    memory_keyring.set_password(
        KEYRING_SERVICE,
        "baseten",
        json.dumps({"auth_type": "api_key", "api_key": "secret"}),
    )
    loaded = RemoteFactory.load_remote_config("baseten")
    assert loaded.configs["api_key"] == "secret"


def test_keyring_offload_round_trip(memory_keyring, trussrc):
    RemoteFactory.update_remote_config(
        RemoteConfig(
            name="baseten",
            configs={
                "remote_provider": "baseten",
                "auth_type": "oauth",
                "oauth_access_token": "access",
                "oauth_refresh_token": "refresh",
                "oauth_expires_at": "123",
                "remote_url": "http://x",
            },
        )
    )
    text = trussrc.read_text()
    assert "oauth_access_token = " not in text
    assert "auth_type = oauth" in text
    assert memory_keyring.get_password(KEYRING_SERVICE, "baseten") is not None

    loaded = RemoteFactory.load_remote_config("baseten")
    assert loaded.configs["oauth_access_token"] == "access"
    assert loaded.configs["auth_type"] == "oauth"


def test_env_disabled_keeps_inline_silently(
    memory_keyring, trussrc, monkeypatch, caplog
):
    monkeypatch.setenv(rf_module.KEYRING_DISABLED_ENV, "1")
    with caplog.at_level("WARNING", logger=rf_module.logger.name):
        RemoteFactory.update_remote_config(
            RemoteConfig(
                name="baseten",
                configs={
                    "remote_provider": "baseten",
                    "auth_type": "oauth",
                    "oauth_access_token": "access",
                    "oauth_refresh_token": "refresh",
                    "oauth_expires_at": "123",
                    "remote_url": "http://x",
                },
            )
        )
    assert caplog.records == []
    assert "oauth_access_token = access" in trussrc.read_text()
    assert memory_keyring.get_password(KEYRING_SERVICE, "baseten") is None

    loaded = RemoteFactory.load_remote_config("baseten")
    assert loaded.configs["oauth_access_token"] == "access"


def test_unusable_backend_warns_and_keeps_inline(fail_keyring, trussrc, caplog):
    with caplog.at_level("WARNING", logger=rf_module.logger.name):
        RemoteFactory.update_remote_config(
            RemoteConfig(
                name="baseten",
                configs={
                    "remote_provider": "baseten",
                    "auth_type": "oauth",
                    "oauth_access_token": "access",
                    "oauth_refresh_token": "refresh",
                    "oauth_expires_at": "123",
                    "remote_url": "http://x",
                },
            )
        )
    assert any("plaintext" in r.message for r in caplog.records)
    assert "oauth_access_token = access" in trussrc.read_text()

    loaded = RemoteFactory.load_remote_config("baseten")
    assert loaded.configs["oauth_access_token"] == "access"


def test_write_failure_warns_once_per_process(write_error_keyring, trussrc, caplog):
    def update(token):
        RemoteFactory.update_remote_config(
            RemoteConfig(
                name="baseten",
                configs={
                    "remote_provider": "baseten",
                    "auth_type": "oauth",
                    "oauth_access_token": token,
                    "oauth_refresh_token": "refresh",
                    "oauth_expires_at": "123",
                    "remote_url": "http://x",
                },
            )
        )

    with caplog.at_level("WARNING", logger=rf_module.logger.name):
        update("access1")
        update("access2")
        update("access3")

    # A long-running command refreshes its OAuth token repeatedly; only the
    # first failed write should be reported.
    warnings = [r for r in caplog.records if "keyring write failed" in r.message]
    assert len(warnings) == 1
    # Every refresh still persists to the trussrc.
    assert "oauth_access_token = access3" in trussrc.read_text()


def test_load_raises_when_secret_missing_and_keyring_unavailable(fail_keyring, trussrc):
    trussrc.write_text(
        "[baseten]\n"
        "remote_provider = baseten\n"
        "auth_type = api_key\n"
        "remote_url = http://x\n"
    )
    with pytest.raises(ValueError, match="keyring is unavailable"):
        RemoteFactory.load_remote_config("baseten")


def test_get_remote_team_ignores_unreadable_stored_credential(fail_keyring, trussrc):
    trussrc.write_text(
        "[baseten]\n"
        "remote_provider = baseten\n"
        "auth_type = api_key\n"
        "remote_url = http://x\n"
        "team = Team A\n"
    )
    assert RemoteFactory.get_remote_team("baseten") == "Team A"


def test_load_raises_when_keyring_entry_missing(memory_keyring, trussrc):
    trussrc.write_text(
        "[baseten]\n"
        "remote_provider = baseten\n"
        "auth_type = api_key\n"
        "remote_url = http://x\n"
    )
    with pytest.raises(ValueError, match="No credentials in keyring"):
        RemoteFactory.load_remote_config("baseten")


def test_load_raises_when_keyring_entry_malformed(memory_keyring, trussrc):
    trussrc.write_text(
        "[baseten]\n"
        "remote_provider = baseten\n"
        "auth_type = api_key\n"
        "remote_url = http://x\n"
    )
    memory_keyring.set_password(KEYRING_SERVICE, "baseten", "not-json")
    with pytest.raises(ValueError, match="not valid JSON"):
        RemoteFactory.load_remote_config("baseten")


def test_remove_remote_config_drops_section_and_keyring(memory_keyring, trussrc):
    RemoteFactory.update_remote_config(
        RemoteConfig(
            name="baseten",
            configs={
                "remote_provider": "baseten",
                "auth_type": "oauth",
                "oauth_access_token": "access",
                "oauth_refresh_token": "refresh",
                "oauth_expires_at": "123",
                "remote_url": "http://x",
            },
        )
    )
    assert memory_keyring.get_password(KEYRING_SERVICE, "baseten") is not None

    RemoteFactory.remove_remote_config("baseten")

    assert "[baseten]" not in trussrc.read_text()
    assert memory_keyring.get_password(KEYRING_SERVICE, "baseten") is None


def test_remove_remote_config_missing_is_noop(memory_keyring, trussrc):
    trussrc.write_text("[other]\nremote_provider = baseten\n")
    RemoteFactory.remove_remote_config("baseten")
    assert "[other]" in trussrc.read_text()


@pytest.fixture
def env_remote(monkeypatch):
    monkeypatch.setenv(rf_module.REMOTE_URL_ENV, "https://app.test.com")
    monkeypatch.setenv(rf_module.API_KEY_ENV, "env_key")


def test_env_remote_config_unset_is_none(trussrc):
    assert rf_module.env_remote_config() is None


@pytest.mark.parametrize("set_env", [rf_module.REMOTE_URL_ENV, rf_module.API_KEY_ENV])
def test_env_remote_config_partial_raises(trussrc, monkeypatch, set_env):
    monkeypatch.setenv(set_env, "value")
    with pytest.raises(ValueError, match="set both or neither"):
        rf_module.env_remote_config()


def test_load_remote_config_from_env_without_trussrc(trussrc, env_remote):
    config = RemoteFactory.load_remote_config(rf_module.ENV_REMOTE_NAME)
    assert config.configs == {
        "remote_provider": "baseten",
        "remote_url": "https://app.test.com",
        "api_key": "env_key",
        "api_key_use_bearer": True,
    }
    assert not trussrc.exists()


def test_load_remote_config_from_env_shadows_trussrc(trussrc, env_remote):
    trussrc.write_text(SAMPLE_TRUSSRC)
    config = RemoteFactory.load_remote_config(rf_module.ENV_REMOTE_NAME)
    assert config.configs["remote_url"] == "https://app.test.com"


def test_load_remote_config_from_env_rejects_named_remote(trussrc, env_remote):
    trussrc.write_text(SAMPLE_TRUSSRC)
    with pytest.raises(ValueError, match=rf_module.REMOTE_URL_ENV):
        RemoteFactory.load_remote_config("test")


def test_get_available_config_names_from_env(trussrc, env_remote):
    trussrc.write_text(SAMPLE_TRUSSRC)
    assert RemoteFactory.get_available_config_names() == [rf_module.ENV_REMOTE_NAME]


def test_create_from_env_sends_bearer(trussrc, env_remote):
    remote = RemoteFactory.create(rf_module.ENV_REMOTE_NAME)
    assert remote.fetch_auth_header() == {"Authorization": "Bearer env_key"}


def test_env_remote_cannot_be_written_or_removed(trussrc, env_remote):
    with pytest.raises(ValueError, match=rf_module.API_KEY_ENV):
        RemoteFactory.remove_remote_config(rf_module.ENV_REMOTE_NAME)
    with pytest.raises(ValueError, match=rf_module.API_KEY_ENV):
        RemoteFactory.update_remote_config(
            RemoteConfig(name=rf_module.ENV_REMOTE_NAME, configs={})
        )
    assert not trussrc.exists()


BASETEN_TRUSSRC = """
[baseten]
remote_provider=baseten
api_key=trussrc_key
remote_url=https://app.baseten.co
"""


@pytest.fixture
def workload_identity(tmp_path, monkeypatch):
    token_file = tmp_path / "identity-token"
    token_file.write_text("idp-jwt")
    monkeypatch.setenv("BASETEN_WORKLOAD_IDENTITY_TOKEN_FILE", str(token_file))
    monkeypatch.setenv("BASETEN_WORKLOAD_IDENTITY_TRUST_RULE_ID", "rule-1")
    exchanges = []

    def fake_exchange(api_url, assertion, trust_rule_id, assertion_source):
        exchanges.append(api_url)
        return AccessToken(access_token="wif_token", expires_at=9999999999)

    monkeypatch.setattr(
        "truss.remote.baseten.auth.exchange_identity_token", fake_exchange
    )
    return exchanges


def test_workload_identity_wins_over_trussrc(trussrc, workload_identity):
    trussrc.write_text(BASETEN_TRUSSRC)
    remote = RemoteFactory.create("baseten")
    assert remote.fetch_auth_header() == {"Authorization": "Bearer wif_token"}
    assert workload_identity == ["https://api.baseten.co"]


def test_baseten_api_key_with_workload_identity_raises(
    trussrc, workload_identity, monkeypatch
):
    trussrc.write_text(BASETEN_TRUSSRC)
    monkeypatch.setenv("BASETEN_API_KEY", "env_key")
    with pytest.raises(ValueError, match="Both BASETEN_API_KEY and workload identity"):
        RemoteFactory.create("baseten")
    assert workload_identity == []


def test_env_remote_url_with_workload_identity(trussrc, workload_identity, monkeypatch):
    monkeypatch.setenv(rf_module.REMOTE_URL_ENV, "https://app.baseten.co")
    assert RemoteFactory.get_available_config_names() == [rf_module.ENV_REMOTE_NAME]
    remote = RemoteFactory.create(rf_module.ENV_REMOTE_NAME)
    assert remote.fetch_auth_header() == {"Authorization": "Bearer wif_token"}


def test_half_configured_workload_identity_raises(trussrc, monkeypatch):
    trussrc.write_text(BASETEN_TRUSSRC)
    monkeypatch.setenv("BASETEN_WORKLOAD_IDENTITY_TRUST_RULE_ID", "rule-1")
    with pytest.raises(ValueError, match="BASETEN_WORKLOAD_IDENTITY_TOKEN_FILE"):
        RemoteFactory.create("baseten")


def test_default_remote_name_is_the_env_remote_when_set(trussrc, env_remote):
    trussrc.write_text(SAMPLE_TRUSSRC)
    assert RemoteFactory.default_remote_name() == rf_module.ENV_REMOTE_NAME


def test_default_remote_name_is_baseten_without_the_env_remote(trussrc):
    trussrc.write_text(SAMPLE_TRUSSRC)
    assert RemoteFactory.default_remote_name() == "baseten"
