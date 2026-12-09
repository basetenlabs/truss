from truss.base.truss_spec import TrussSpec
from truss.truss_handle.truss_handle import TrussHandle


def test_add_secret_list(custom_model_truss_dir):
    handle = TrussHandle(custom_model_truss_dir)
    handle._update_config(secrets=["existing"])
    handle.add_secret("new")
    handle.add_secret("new")
    assert TrussSpec(custom_model_truss_dir).config.secrets == ["existing", "new"]
    # A default value can't be expressed in list form.
    handle.add_secret("with_value", "value")
    assert TrussSpec(custom_model_truss_dir).config.secrets == {
        "existing": None,
        "new": None,
        "with_value": "value",
    }


def test_add_secret_keeps_secrets_without_runtime_secrets(custom_model_truss_dir):
    handle = TrussHandle(custom_model_truss_dir)
    handle._update_config(secrets={"existing": None})
    handle.add_secret("new", "value")
    config = TrussSpec(custom_model_truss_dir).config
    assert config.secrets == {"existing": None, "new": "value"}
    assert config.runtime_secrets is None


def test_add_secret_runtime_secrets_list(custom_model_truss_dir):
    handle = TrussHandle(custom_model_truss_dir)
    handle._update_config(runtime_secrets=["existing"])
    handle.add_secret("new")
    handle.add_secret("new")
    config = TrussSpec(custom_model_truss_dir).config
    assert config.runtime_secrets == ["existing", "new"]
    assert config.secrets == {}
    handle.add_secret("with_value", "value")
    assert TrussSpec(custom_model_truss_dir).config.runtime_secrets == {
        "existing": None,
        "new": None,
        "with_value": "value",
    }


def test_add_secret_runtime_secrets_map(custom_model_truss_dir):
    handle = TrussHandle(custom_model_truss_dir)
    handle._update_config(runtime_secrets={"existing": "default"})
    handle.add_secret("new")
    config = TrussSpec(custom_model_truss_dir).config
    assert config.runtime_secrets == {"existing": "default", "new": ""}
    assert config.secrets == {}
