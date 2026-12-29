from pathlib import Path

from truss.contexts.image_builder.serving_image_builder import (
    _copy_requirements_includes,
)


def _truss(tmp_path: Path) -> Path:
    truss_dir = tmp_path / "truss"
    (truss_dir / "deps").mkdir(parents=True)
    return truss_dir


def test_a_relative_include_is_staged_at_the_context_root(tmp_path):
    truss_dir = _truss(tmp_path)
    requirements = truss_dir / "deps" / "requirements.txt"
    requirements.write_text("-r runtime.txt\npackaging==26.4\n")
    (truss_dir / "deps" / "runtime.txt").write_text("packaging==26.4\n")
    build_dir = tmp_path / "build"
    build_dir.mkdir()

    _copy_requirements_includes(truss_dir, requirements, build_dir)

    assert (build_dir / "runtime.txt").read_text() == "packaging==26.4\n"


def test_an_include_inside_an_include_is_staged_too(tmp_path):
    truss_dir = _truss(tmp_path)
    requirements = truss_dir / "deps" / "requirements.txt"
    requirements.write_text("-r runtime.txt\n")
    (truss_dir / "deps" / "runtime.txt").write_text("-r more.txt\n")
    (truss_dir / "deps" / "more.txt").write_text("packaging==26.4\n")
    build_dir = tmp_path / "build"
    build_dir.mkdir()

    _copy_requirements_includes(truss_dir, requirements, build_dir)

    assert (build_dir / "runtime.txt").read_text() == "-r more.txt\n"
    assert (build_dir / "more.txt").read_text() == "packaging==26.4\n"


def test_an_include_in_a_subdirectory_keeps_its_path(tmp_path):
    truss_dir = _truss(tmp_path)
    requirements = truss_dir / "deps" / "requirements.txt"
    requirements.write_text("-r sub/pins.txt\n")
    (truss_dir / "deps" / "sub").mkdir()
    (truss_dir / "deps" / "sub" / "pins.txt").write_text("packaging==26.4\n")
    build_dir = tmp_path / "build"
    build_dir.mkdir()

    _copy_requirements_includes(truss_dir, requirements, build_dir)

    assert (build_dir / "sub" / "pins.txt").read_text() == "packaging==26.4\n"


def test_absolute_url_and_escaping_includes_are_left_alone(tmp_path):
    truss_dir = _truss(tmp_path)
    (tmp_path / "outside.txt").write_text("packaging==26.4\n")
    requirements = truss_dir / "deps" / "requirements.txt"
    requirements.write_text(
        "-r /etc/pins.txt\n"
        "-r https://example.test/pins.txt\n"
        "-r ../../../outside.txt\n"
        "packaging==26.4\n"
    )
    build_dir = tmp_path / "build"
    build_dir.mkdir()

    _copy_requirements_includes(truss_dir, requirements, build_dir)

    assert list(build_dir.iterdir()) == []


def test_a_constraint_include_is_staged(tmp_path):
    truss_dir = _truss(tmp_path)
    requirements = truss_dir / "deps" / "requirements.txt"
    requirements.write_text("--constraint pins.txt\n")
    (truss_dir / "deps" / "pins.txt").write_text("packaging==26.4\n")
    build_dir = tmp_path / "build"
    build_dir.mkdir()

    _copy_requirements_includes(truss_dir, requirements, build_dir)

    assert (build_dir / "pins.txt").read_text() == "packaging==26.4\n"


def test_the_build_context_holds_the_included_file(tmp_path):
    """The Dockerfile installs user_requirements.txt at the context root."""
    import yaml

    from truss.truss_handle.build import init_directory
    from truss.truss_handle.truss_handle import TrussHandle

    truss_dir = tmp_path / "truss"
    init_directory(truss_dir)
    (truss_dir / "deps").mkdir()
    (truss_dir / "deps" / "requirements.txt").write_text("-r runtime.txt\n")
    (truss_dir / "deps" / "runtime.txt").write_text("packaging==26.4\n")
    config = yaml.safe_load((truss_dir / "config.yaml").read_text())
    config["requirements_file"] = "deps/requirements.txt"
    (truss_dir / "config.yaml").write_text(yaml.safe_dump(config))
    build_dir = tmp_path / "build"

    TrussHandle(truss_dir).build_docker_build_context(build_dir=build_dir)

    assert (build_dir / "user_requirements.txt").read_text() == "-r runtime.txt\n"
    assert (build_dir / "runtime.txt").read_text() == "packaging==26.4\n"
