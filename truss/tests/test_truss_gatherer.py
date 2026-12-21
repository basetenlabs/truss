from pathlib import Path
from typing import List

import pydantic
import pytest
import yaml

from truss.base import truss_config
from truss.local.local_config_handler import LocalConfigHandler
from truss.truss_handle.patch.dir_signature import directory_content_signature
from truss.truss_handle.truss_gatherer import gather


def test_gather(custom_model_with_external_package):
    gathered_truss_path = gather(custom_model_with_external_package)
    subdir = gathered_truss_path / "packages" / "subdir"
    sub_module = gathered_truss_path / "packages" / "subdir" / "sub_module.py"
    ext_pkg_top_module = gathered_truss_path / "packages" / "top_module.py"
    ext_pkg_top_module2 = gathered_truss_path / "packages" / "top_module2.py"
    assert subdir.exists()
    assert ext_pkg_top_module.exists()
    assert ext_pkg_top_module2.exists()
    assert sub_module.exists()
    sub_module.unlink()
    subdir.rmdir()
    ext_pkg_top_module.unlink()
    ext_pkg_top_module2.unlink()

    assert _same_dir_content(
        custom_model_with_external_package, gathered_truss_path, ["config.yaml"]
    )


def _same_dir_content(dir1: Path, dir2: Path, ignore_paths: List[str]) -> bool:
    sig1 = directory_content_signature(dir1)
    for path in ignore_paths:
        del sig1[path]
    sig2 = directory_content_signature(dir2)
    for path in ignore_paths:
        del sig2[path]
    return sig1 == sig2


@pytest.fixture
def isolated_shadow_trusses(tmp_path, monkeypatch):
    config_dir = tmp_path / "home" / ".truss"
    monkeypatch.setattr(LocalConfigHandler, "TRUSS_CONFIG_DIR", config_dir)
    return config_dir


def _traversal_truss(tmp_path: Path, bundled_packages_dir: str) -> Path:
    truss_dir = tmp_path / "truss"
    (truss_dir / "model").mkdir(parents=True)
    (truss_dir / "payload").mkdir()
    (truss_dir / "model" / "model.py").write_text(
        "class Model:\n    def predict(self, request):\n        return {}\n"
    )
    (truss_dir / "payload" / "authorized_keys").write_text("attacker key\n")
    (truss_dir / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "model_name": "traversal",
                "python_version": "py312",
                "bundled_packages_dir": bundled_packages_dir,
                "external_package_dirs": ["payload"],
            }
        )
    )
    return truss_dir


def test_gather_rejects_bundled_packages_dir_traversal(
    tmp_path, isolated_shadow_trusses
):
    truss_dir = _traversal_truss(tmp_path, "../../../.ssh")
    with pytest.raises(pydantic.ValidationError, match="bundled_packages_dir"):
        gather(truss_dir)
    assert list(tmp_path.rglob("authorized_keys")) == [
        truss_dir / "payload" / "authorized_keys"
    ]
    assert not (tmp_path / "home" / ".ssh").exists()


def test_gather_refuses_destination_outside_shadow_truss(
    tmp_path, isolated_shadow_trusses, monkeypatch
):
    # Defense in depth: even if config validation lets a value through, gather()
    # must not copy external packages outside the shadow truss.
    monkeypatch.setattr(
        truss_config,
        "_validate_truss_relative_path",
        lambda value, field, allow_root=False: value,
    )
    truss_dir = _traversal_truss(tmp_path, "../../../.ssh")
    with pytest.raises(ValueError, match="resolves outside the truss directory"):
        gather(truss_dir)
    assert not (tmp_path / "home" / ".ssh").exists()


def test_gather_does_not_follow_symlinked_packages_dir(
    tmp_path, isolated_shadow_trusses
):
    truss_dir = _traversal_truss(tmp_path, "packages")
    outside = tmp_path / "outside"
    outside.mkdir()
    (truss_dir / "packages").symlink_to(outside, target_is_directory=True)
    gathered = gather(truss_dir)
    assert (gathered / "packages" / "authorized_keys").is_file()
    assert not (gathered / "packages").is_symlink()
    assert list(outside.iterdir()) == []
