import filecmp
import json
import os
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
import yaml

from truss.base.constants import (
    TEMPLATES_DIR,
    TRTLLM_PREDICT_CONCURRENCY,
    TRTLLM_TRUSS_DIR,
)
from truss.base.truss_config import (
    DockerServer,
    ModelCache,
    ModelRepo,
    RemoteSSH,
    TrussConfig,
)
from truss.contexts.image_builder.serving_image_builder import (
    CLOUD_BUCKET_CACHE,
    HF_ACCESS_TOKEN_FILE_NAME,
    CachedFile,
    ServingImageBuilderContext,
    _resolve_cache_mount_id,
    generate_docker_server_nginx_config,
    get_files_to_model_cache_v1,
)
from truss.tests.test_testing_utilities_for_other_tests import ensure_kill_all
from truss.truss_handle.build import init_directory
from truss.truss_handle.truss_handle import TrussHandle
from truss.util.jinja import (
    dockerfile_copy_path,
    dockerfile_env_value,
    dockerfile_shell_value,
    read_template_from_fs,
)

BASE_DIR = Path(__file__).parent


def test_tpu_build_context_uses_custom_image(custom_model_truss_dir, tmp_path):
    config_path = custom_model_truss_dir / "config.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["resources"] = {"accelerator": "TPU_V6E:8"}
    config["base_image"] = {"image": "example.com/tpu-runtime:preview"}
    config_path.write_text(yaml.safe_dump(config))

    builder = ServingImageBuilderContext.run(custom_model_truss_dir)
    builder.prepare_image_build_dir(tmp_path)

    dockerfile = (tmp_path / "Dockerfile").read_text()
    assert "FROM example.com/tpu-runtime:preview" in dockerfile
    assert "cuda" not in dockerfile.lower()
    assert "nvidia" not in dockerfile.lower()
    built_config = yaml.safe_load((tmp_path / "config.yaml").read_text())
    assert built_config["resources"]["accelerator"] == "TPU_V6E:8"


def _external_data_curl_lines(dockerfile: str) -> list[str]:
    # `curl -L ` (space) avoids the uv bootstrap `curl -LsSf`.
    return [
        line
        for line in dockerfile.splitlines()
        if line.strip().startswith("RUN")
        and "curl -L " in line
        and "/app/data/" in line
    ]


@patch("platform.machine", return_value="amd")
def test_serving_image_dockerfile_from_user_base_image(
    mock_machine, test_data_path, custom_model_truss_dir, monkeypatch
):
    # Golden file records the default mirror. CI sets BT_APT_MIRROR_URL.
    monkeypatch.delenv("BT_APT_MIRROR_URL", raising=False)
    th = TrussHandle(custom_model_truss_dir)
    # The test fixture python varies with host version, need to pin here.
    th.update_python_version("py313")
    th.set_base_image("baseten/truss-server-base:3.13-v0.4.3", "/usr/local/bin/python3")
    builder_context = ServingImageBuilderContext
    image_builder = builder_context.run(th.spec.truss_dir)
    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        image_builder.prepare_image_build_dir(tmp_path)
        with open(tmp_path / "Dockerfile", "r") as f:
            gen_docker_lines = f.readlines()
        with open(test_data_path / "server.Dockerfile", "r") as f:
            server_docker_lines = f.readlines()

        # Remove both empty lines + comments
        def filter_unneeded_lines(lines):
            return [
                stripped
                for line in lines
                if (stripped := line.strip()) and not stripped.startswith("#")
            ]

        gen_docker_lines = filter_unneeded_lines(gen_docker_lines)
        server_docker_lines = filter_unneeded_lines(server_docker_lines)
        assert gen_docker_lines == server_docker_lines


@patch("platform.machine", return_value="amd")
def test_apt_mirror_url_override(mock_machine, custom_model_truss_dir, monkeypatch):
    monkeypatch.setenv("BT_APT_MIRROR_URL", "mirror://mirrors.ubuntu.com/JP.txt")
    th = TrussHandle(custom_model_truss_dir)
    th.update_python_version("py313")
    th.set_base_image("baseten/truss-server-base:3.13-v0.4.3", "/usr/local/bin/python3")
    image_builder = ServingImageBuilderContext.run(th.spec.truss_dir)

    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        image_builder.prepare_image_build_dir(tmp_path)
        dockerfile = (tmp_path / "Dockerfile").read_text()

    assert "mirror://mirrors.ubuntu.com/JP.txt" in dockerfile
    assert "mirror://mirrors.ubuntu.com/US.txt" not in dockerfile
    assert (
        r"s|http://security\.ubuntu\.com/ubuntu/*|https://security.ubuntu.com/ubuntu/|g"
        in dockerfile
    )


@patch("platform.machine", return_value="amd")
def test_external_data_url_shell_metacharacters_escaped_in_dockerfile(
    mock_machine, custom_model_truss_dir
):
    """external_data URLs are embedded in a shell RUN curl; metacharacters must not break out."""
    malicious_url = 'http://example.com/model" ; echo pwned ; echo "'
    local_data_path = "weights/model.bin"
    th = TrussHandle(custom_model_truss_dir)
    th.update_python_version("py313")
    th.set_base_image("baseten/truss-server-base:3.13-v0.4.3", "/usr/local/bin/python3")
    th.add_external_data_item(url=malicious_url, local_data_path=local_data_path)
    image_builder = ServingImageBuilderContext.run(th.spec.truss_dir)

    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        image_builder.prepare_image_build_dir(tmp_path)
        dockerfile = (tmp_path / "Dockerfile").read_text()

    curl_lines = _external_data_curl_lines(dockerfile)
    assert len(curl_lines) == 1
    curl_line = curl_lines[0]

    expected_url = dockerfile_shell_value(malicious_url)
    expected_dst = dockerfile_shell_value(
        str(PurePosixPath("/app/data") / local_data_path)
    )
    assert f"curl -L {expected_url} -o {expected_dst}" in curl_line
    assert "; echo pwned ;" not in curl_line.replace(expected_url, "")


@patch("platform.machine", return_value="amd")
def test_external_data_url_backticks_escaped_in_dockerfile(
    mock_machine, custom_model_truss_dir
):
    """dockerfile_env_value leaves backticks live in RUN; shlex quoting must not."""
    malicious_url = "http://example.com/`id`"
    local_data_path = "weights/model.bin"
    th = TrussHandle(custom_model_truss_dir)
    th.update_python_version("py313")
    th.set_base_image("baseten/truss-server-base:3.13-v0.4.3", "/usr/local/bin/python3")
    th.add_external_data_item(url=malicious_url, local_data_path=local_data_path)
    image_builder = ServingImageBuilderContext.run(th.spec.truss_dir)

    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        image_builder.prepare_image_build_dir(tmp_path)
        dockerfile = (tmp_path / "Dockerfile").read_text()

    curl_lines = _external_data_curl_lines(dockerfile)
    assert len(curl_lines) == 1
    curl_line = curl_lines[0]

    expected_url = dockerfile_shell_value(malicious_url)
    assert f"curl -L {expected_url}" in curl_line
    assert expected_url == "'http://example.com/`id`'"


@patch("platform.machine", return_value="amd")
def test_external_data_dest_is_posix_container_path(
    mock_machine, custom_model_truss_dir
):
    """Dest must stay /app/data/... on every host OS. Path.resolve() on Windows
    turns that into C:\\app\\data\\... and curl writes to the wrong place."""
    local_data_path = "weights/model.bin"
    curl_line = _render_external_data_curl_line(
        custom_model_truss_dir, "http://example.com/model.bin", local_data_path
    )
    expected_dst = dockerfile_shell_value(
        str(PurePosixPath("/app/data") / local_data_path)
    )
    assert f"-o {expected_dst}" in curl_line
    assert "/app/data/weights" in curl_line
    assert ":\\app\\data" not in curl_line
    assert ":/app/data" not in curl_line


def _render_external_data_curl_line(truss_dir, url: str, local_data_path: str) -> str:
    th = TrussHandle(truss_dir)
    th.update_python_version("py313")
    th.set_base_image("baseten/truss-server-base:3.13-v0.4.3", "/usr/local/bin/python3")
    th.add_external_data_item(url=url, local_data_path=local_data_path)
    image_builder = ServingImageBuilderContext.run(th.spec.truss_dir)
    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        image_builder.prepare_image_build_dir(tmp_path)
        dockerfile = (tmp_path / "Dockerfile").read_text()
    curl_lines = _external_data_curl_lines(dockerfile)
    assert len(curl_lines) == 1
    return curl_lines[0]


@patch("platform.machine", return_value="amd")
@pytest.mark.skipif(sys.platform == "win32", reason="/bin/sh is not on Windows CI")
@pytest.mark.parametrize(
    "url",
    [
        "http://example.com/model.bin",
        'http://example.com/x" ; touch PWNED ; echo "',
        "http://example.com/`touch PWNED`",
        "http://example.com/$(touch PWNED)",
        "http://example.com/$HOME/weights.bin",
        "http://example.com/it's.bin",
    ],
)
def test_external_data_run_line_is_safe_under_posix_sh(
    mock_machine, custom_model_truss_dir, url
):
    """Execute the generated RUN under /bin/sh (dash here; Docker's default)."""
    with TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        pwned = tmp_path / "pwned"
        data_root = tmp_path / "data"
        argv_file = tmp_path / "argv"
        resolved_url = url.replace("PWNED", str(pwned))
        curl_line = _render_external_data_curl_line(
            custom_model_truss_dir, resolved_url, "weights/model.bin"
        )
        run_body = (
            curl_line.strip().removeprefix("RUN ").replace("/app/data", str(data_root))
        )
        curl = tmp_path / "curl"
        curl.write_text(f"#!/bin/sh\nprintf '%s\\0' \"$@\" > '{argv_file}'\n")
        curl.chmod(0o755)
        env = os.environ.copy()
        env["PATH"] = f"{tmp_path}:{env['PATH']}"
        subprocess.run(
            ["/bin/sh", "-c", run_body], env=env, check=True, capture_output=True
        )
        argv = [a.decode() for a in argv_file.read_bytes().split(b"\0") if a]
        assert argv[1] == resolved_url
        assert pwned.exists() is False


@patch("platform.machine", return_value="amd")
def test_clean_uv_env_passes_proxy_and_ca_vars(mock_machine, custom_model_truss_dir):
    th = TrussHandle(custom_model_truss_dir)
    th.update_python_version("py313")
    th.set_base_image("baseten/truss-server-base:3.13-v0.4.3", "/usr/local/bin/python3")
    th.live_reload(True)
    image_builder = ServingImageBuilderContext.run(th.spec.truss_dir)

    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        image_builder.prepare_image_build_dir(tmp_path)
        dockerfile = (tmp_path / "Dockerfile").read_text()

    uv_env_lines = [
        line for line in dockerfile.splitlines() if "env -i" in line and " uv " in line
    ]
    assert uv_env_lines, (
        "expected `env -i ... uv ...` lines for live_reload control env"
    )
    for line in uv_env_lines:
        for var in (
            'HTTP_PROXY="$HTTP_PROXY"',
            'HTTPS_PROXY="$HTTPS_PROXY"',
            'NO_PROXY="$NO_PROXY"',
            'SSL_CERT_FILE="$SSL_CERT_FILE"',
            'REQUESTS_CA_BUNDLE="$REQUESTS_CA_BUNDLE"',
            'PIP_CERT="$PIP_CERT"',
        ):
            assert var in line, f"{var} missing from: {line}"


@pytest.mark.parametrize("env_value", [None, ""])
@patch("platform.machine", return_value="amd")
def test_apt_mirror_url_default(
    mock_machine, custom_model_truss_dir, monkeypatch, env_value
):
    if env_value is None:
        monkeypatch.delenv("BT_APT_MIRROR_URL", raising=False)
    else:
        monkeypatch.setenv("BT_APT_MIRROR_URL", env_value)
    th = TrussHandle(custom_model_truss_dir)
    th.update_python_version("py313")
    th.set_base_image("baseten/truss-server-base:3.13-v0.4.3", "/usr/local/bin/python3")
    image_builder = ServingImageBuilderContext.run(th.spec.truss_dir)

    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        image_builder.prepare_image_build_dir(tmp_path)
        dockerfile = (tmp_path / "Dockerfile").read_text()

    assert "mirror://mirrors.ubuntu.com/US.txt" in dockerfile


@patch("platform.machine", return_value="amd")
def test_cache_mount_id_disabled(mock_machine, custom_model_truss_dir, monkeypatch):
    """When TRUSS_CACHE_MOUNT_ID is unset, the Dockerfile keeps --no-cache-dir
    and apt cleanup, and contains no BuildKit cache mounts."""
    monkeypatch.delenv("TRUSS_CACHE_MOUNT_ID", raising=False)
    th = TrussHandle(custom_model_truss_dir)
    th.update_python_version("py313")
    th.set_base_image("baseten/truss-server-base:3.13-v0.4.3", "/usr/local/bin/python3")
    image_builder = ServingImageBuilderContext.run(th.spec.truss_dir)

    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        image_builder.prepare_image_build_dir(tmp_path)
        dockerfile = (tmp_path / "Dockerfile").read_text()

    assert "--mount=type=cache" not in dockerfile
    assert "--no-cache-dir" in dockerfile
    assert "rm -rf /var/lib/apt/lists/*" in dockerfile
    assert "/etc/apt/apt.conf.d/docker-clean" not in dockerfile
    assert "UV_CACHE_DIR" not in dockerfile
    assert "PIP_CACHE_DIR" not in dockerfile


@patch("platform.machine", return_value="amd")
def test_cache_mount_id_enabled(mock_machine, custom_model_truss_dir, monkeypatch):
    """When TRUSS_CACHE_MOUNT_ID is set, the Dockerfile injects BuildKit cache
    mounts with the provided id, drops --no-cache-dir, defeats apt's
    docker-clean config, and stops removing the apt list cache."""
    monkeypatch.setenv("TRUSS_CACHE_MOUNT_ID", "test123")
    th = TrussHandle(custom_model_truss_dir)
    th.update_python_version("py313")
    th.set_base_image("baseten/truss-server-base:3.13-v0.4.3", "/usr/local/bin/python3")
    th.add_python_requirement("numpy")
    image_builder = ServingImageBuilderContext.run(th.spec.truss_dir)

    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        image_builder.prepare_image_build_dir(tmp_path)
        dockerfile = (tmp_path / "Dockerfile").read_text()

    # apt, pip, and uv cache mounts with the right id
    assert (
        "--mount=type=cache,id=truss-apt-cache-test123,target=/var/cache/apt,sharing=locked"
        in dockerfile
    )
    assert (
        "--mount=type=cache,id=truss-apt-lib-test123,target=/var/lib/apt,sharing=locked"
        in dockerfile
    )
    assert "--mount=type=cache,id=truss-uv-test123,target=/root/.cache/uv" in dockerfile
    # No --no-cache-dir flags should remain.
    assert "--no-cache-dir" not in dockerfile
    # docker-clean must be removed and keep-cache configured.
    assert "rm -f /etc/apt/apt.conf.d/docker-clean" in dockerfile
    assert "Keep-Downloaded-Packages" in dockerfile
    # apt list cleanup must NOT run when cache mounts are active.
    assert "rm -rf /var/lib/apt/lists/*" not in dockerfile
    # uv/pip cache dirs must be scoped to build RUN commands, never persisted via ENV.
    assert "ENV UV_CACHE_DIR" not in dockerfile
    assert "ENV PIP_CACHE_DIR" not in dockerfile
    assert (
        "--mount=type=cache,id=truss-uv-test123,target=/root/.cache/uv "
        "UV_CACHE_DIR=/root/.cache/uv UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-300} uv pip install"
    ) in dockerfile


@patch("platform.machine", return_value="amd")
def test_cache_mount_id_enabled_with_system_pkgs_ssh_and_docker_server(
    mock_machine, custom_model_truss_dir, monkeypatch
):
    """Exercise the conditional apt-cleanup branches that the basic
    enabled-state test doesn't cover: system_packages, openssh, and
    docker_server (which also wraps uv installs in `clean_uv_env`). These
    paths each have a distinct shape for the conditional trailing `\\`,
    so we want at least one render that proves all three are well-formed
    and free of orphaned line continuations when caching is on.
    """
    monkeypatch.setenv("TRUSS_CACHE_MOUNT_ID", "combo")
    th = TrussHandle(custom_model_truss_dir)
    th.update_python_version("py313")
    th.set_base_image("baseten/truss-server-base:3.13-v0.4.3", "/usr/local/bin/python3")
    th.add_system_package("ffmpeg")
    th.add_python_requirement("numpy")
    th._update_config(
        runtime=th.spec.config.runtime.model_copy(
            update={"remote_ssh": RemoteSSH(enabled=True)}
        ),
        docker_server=DockerServer(
            start_command='sh -c "python -m http.server 8000"',
            server_port=8000,
            predict_endpoint="/predict",
            readiness_endpoint="/health",
            liveness_endpoint="/health",
        ),
    )
    image_builder = ServingImageBuilderContext.run(th.spec.truss_dir)

    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        image_builder.prepare_image_build_dir(tmp_path)
        dockerfile = (tmp_path / "Dockerfile").read_text()

    # System packages install gets the apt cache mount and skips list cleanup.
    assert (
        "--mount=type=cache,id=truss-apt-cache-combo,target=/var/cache/apt,sharing=locked "
        "--mount=type=cache,id=truss-apt-lib-combo,target=/var/lib/apt,sharing=locked "
        "apt-get update && apt-get install --yes --no-install-recommends "
        "$(cat system_packages.txt)"
    ) in dockerfile
    # openssh install gets the apt cache mount; the trailing `\` chain must
    # still flow into `chmod +x` (no orphaned `\` if the conditional skipped).
    assert (
        "--mount=type=cache,id=truss-apt-cache-combo,target=/var/cache/apt,sharing=locked "
        "--mount=type=cache,id=truss-apt-lib-combo,target=/var/lib/apt,sharing=locked "
        "apt-get update && apt-get install --yes --no-install-recommends openssh-server \\"
    ) in dockerfile
    assert "chmod +x /usr/local/bin/baseten-ssh-server.sh" in dockerfile
    # docker_server apt install: nginx + curl with apt mount, no list cleanup.
    assert (
        "--mount=type=cache,id=truss-apt-cache-combo,target=/var/cache/apt,sharing=locked "
        "--mount=type=cache,id=truss-apt-lib-combo,target=/var/lib/apt,sharing=locked "
        "apt-get update -y && apt-get install -y --no-install-recommends "
    ) in dockerfile
    # The default-site removal must stay chained into the install RUN (same
    # layer) so no overlayfs whiteout is emitted for it.
    assert "&& rm -f /etc/nginx/sites-enabled/default" in dockerfile
    assert "RUN rm -f /etc/nginx/sites-enabled/default" not in dockerfile
    # docker_server uv install must combine the uv cache mount with
    # `clean_uv_env` and scope UV_CACHE_DIR directly onto the RUN command.
    assert (
        "--mount=type=cache,id=truss-uv-combo,target=/root/.cache/uv "
        'env -i PATH="$PATH" HOME="$HOME" '
        'HTTP_PROXY="$HTTP_PROXY" HTTPS_PROXY="$HTTPS_PROXY" NO_PROXY="$NO_PROXY" '
        'SSL_CERT_FILE="$SSL_CERT_FILE" REQUESTS_CA_BUNDLE="$REQUESTS_CA_BUNDLE" PIP_CERT="$PIP_CERT" '
        "UV_CACHE_DIR=/root/.cache/uv "
        "uv --no-config pip install --python /docker_server/.venv/bin/python "
        "-r /app/docker_server_requirements.txt"
    ) in dockerfile
    # Unmounted uv python install / uv venv must not receive UV_CACHE_DIR.
    for line in dockerfile.splitlines():
        if "uv python install" in line or "uv venv" in line:
            assert "UV_CACHE_DIR" not in line
            assert "PIP_CACHE_DIR" not in line
    assert "ENV UV_CACHE_DIR" not in dockerfile
    assert "ENV PIP_CACHE_DIR" not in dockerfile
    # Sanity: no --no-cache-dir anywhere, no list cleanup anywhere, no
    # orphaned ` \\\n\\s+&&` followed by `chmod` (i.e. no broken continuations).
    assert "--no-cache-dir" not in dockerfile
    assert "rm -rf /var/lib/apt/lists/*" not in dockerfile


@patch("platform.machine", return_value="amd")
def test_cache_mount_id_enabled_non_root_live_reload(
    mock_machine, custom_model_truss_dir, monkeypatch
):
    """Non-root live-reload containers must not inherit ENV UV_CACHE_DIR=/root/.cache/uv,
    which would cause runtime `uv pip` patching as UID 60000 to fail with EACCES."""
    monkeypatch.setenv("BT_USE_NON_ROOT_USER", "1")
    monkeypatch.setenv("TRUSS_CACHE_MOUNT_ID", "nonroot")
    th = TrussHandle(custom_model_truss_dir)
    th.update_python_version("py313")
    th.set_base_image("baseten/truss-server-base:3.13-v0.4.3", "/usr/local/bin/python3")
    th.live_reload(True)
    th.add_python_requirement("numpy")
    image_builder = ServingImageBuilderContext.run(th.spec.truss_dir)

    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        image_builder.prepare_image_build_dir(tmp_path)
        dockerfile = (tmp_path / "Dockerfile").read_text()

    assert "ENV HOME=${HOME:-/home/app}" in dockerfile
    assert "chown -R 60000:60000 ${HOME}" in dockerfile
    assert "\nUSER 60000\n" in dockerfile
    assert "ENV UV_CACHE_DIR" not in dockerfile
    assert "ENV PIP_CACHE_DIR" not in dockerfile

    # Every uv cache mount RUN line must scope UV_CACHE_DIR=/root/.cache/uv.
    uv_mount_lines = [
        line
        for line in dockerfile.splitlines()
        if "--mount=type=cache,id=truss-uv-nonroot,target=/root/.cache/uv" in line
    ]
    assert len(uv_mount_lines) >= 3
    for line in uv_mount_lines:
        assert "UV_CACHE_DIR=/root/.cache/uv " in line

    # Control server install combines uv cache mount, clean_uv_env, and literal UV_CACHE_DIR.
    assert (
        "--mount=type=cache,id=truss-uv-nonroot,target=/root/.cache/uv "
        'env -i PATH="$PATH" HOME="$HOME" '
        'HTTP_PROXY="$HTTP_PROXY" HTTPS_PROXY="$HTTPS_PROXY" NO_PROXY="$NO_PROXY" '
        'SSL_CERT_FILE="$SSL_CERT_FILE" REQUESTS_CA_BUNDLE="$REQUESTS_CA_BUNDLE" PIP_CERT="$PIP_CERT" '
        "UV_CACHE_DIR=/root/.cache/uv "
        "uv pip install -r /control/requirements.txt --python /control/.env/bin/python"
    ) in dockerfile

    # Unmounted clean_uv_env calls must leave UV_CACHE_DIR unset.
    for line in dockerfile.splitlines():
        if "uv python install" in line or "uv venv" in line:
            assert "UV_CACHE_DIR" not in line


@patch("platform.machine", return_value="amd")
def test_cache_mount_id_enabled_non_root_custom_docker_server_uid(
    mock_machine, custom_model_truss_dir, monkeypatch
):
    """Custom docker_server.run_as_user_id with cache mounts must not emit ENV cache dirs."""
    monkeypatch.setenv("TRUSS_CACHE_MOUNT_ID", "customuid")
    th = TrussHandle(custom_model_truss_dir)
    th.update_python_version("py313")
    th.set_base_image("baseten/truss-server-base:3.13-v0.4.3", "/usr/local/bin/python3")
    th._update_config(
        docker_server=DockerServer(
            start_command='sh -c "python -m http.server 8000"',
            server_port=8000,
            predict_endpoint="/predict",
            readiness_endpoint="/health",
            liveness_endpoint="/health",
            run_as_user_id=1000,
        )
    )
    image_builder = ServingImageBuilderContext.run(th.spec.truss_dir)

    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        image_builder.prepare_image_build_dir(tmp_path)
        dockerfile = (tmp_path / "Dockerfile").read_text()

    assert "chown -R 1000:1000 ${HOME}" in dockerfile
    assert "\nUSER 1000\n" in dockerfile
    assert "ENV UV_CACHE_DIR" not in dockerfile
    assert "ENV PIP_CACHE_DIR" not in dockerfile
    assert (
        "--mount=type=cache,id=truss-uv-customuid,target=/root/.cache/uv "
        'env -i PATH="$PATH" HOME="$HOME" '
        'HTTP_PROXY="$HTTP_PROXY" HTTPS_PROXY="$HTTPS_PROXY" NO_PROXY="$NO_PROXY" '
        'SSL_CERT_FILE="$SSL_CERT_FILE" REQUESTS_CA_BUNDLE="$REQUESTS_CA_BUNDLE" PIP_CERT="$PIP_CERT" '
        "UV_CACHE_DIR=/root/.cache/uv "
        "uv --no-config pip install --python /docker_server/.venv/bin/python "
        "-r /app/docker_server_requirements.txt"
    ) in dockerfile


@patch("platform.machine", return_value="amd")
def test_cache_mount_id_enabled_model_cache_v1_scopes_pip_cache_dir(
    mock_machine, custom_model_truss_dir, monkeypatch
):
    """cache.Dockerfile.jinja scopes PIP_CACHE_DIR to the pip install RUN without ENV."""
    monkeypatch.setenv("TRUSS_CACHE_MOUNT_ID", "mc1")
    dockerfile = _render_model_cache_v1_dockerfile(
        custom_model_truss_dir, ["weights.bin"]
    )

    assert "ENV PIP_CACHE_DIR" not in dockerfile
    assert "ENV UV_CACHE_DIR" not in dockerfile
    assert (
        "RUN --mount=type=cache,id=truss-pip-mc1,target=/root/.cache/pip,sharing=locked "
        "PIP_CACHE_DIR=/root/.cache/pip "
        "pip install -r ${APP_HOME}/cache_requirements.txt\n"
    ) in dockerfile


@patch("platform.machine", return_value="amd")
def test_cache_mount_id_enabled_uv_lock_scopes_both_commands(
    mock_machine, custom_model_truss_dir, monkeypatch
):
    """For uv.lock builds, both `uv export` and `uv pip install` in the chained RUN
    must receive UV_CACHE_DIR=/root/.cache/uv without persisting ENV UV_CACHE_DIR."""
    monkeypatch.setenv("TRUSS_CACHE_MOUNT_ID", "uvlock")
    (custom_model_truss_dir / "pyproject.toml").write_text(
        '[project]\nname = "demo"\nversion = "0.1.0"\n'
    )
    (custom_model_truss_dir / "uv.lock").write_text("version = 1\n")
    th = TrussHandle(custom_model_truss_dir)
    th.update_python_version("py313")
    th.set_base_image("baseten/truss-server-base:3.13-v0.4.3", "/usr/local/bin/python3")
    th._update_config(requirements_file="uv.lock")
    image_builder = ServingImageBuilderContext.run(th.spec.truss_dir)

    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        image_builder.prepare_image_build_dir(tmp_path)
        dockerfile = (tmp_path / "Dockerfile").read_text()

    assert "ENV UV_CACHE_DIR" not in dockerfile
    assert (
        "RUN --mount=type=cache,id=truss-uv-uvlock,target=/root/.cache/uv "
        "UV_CACHE_DIR=/root/.cache/uv uv export --frozen --format requirements-txt > /tmp/uv_requirements.txt && \\\n"
        "    UV_CACHE_DIR=/root/.cache/uv UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-300} "
        "uv pip install --system --break-system-packages --index-strategy unsafe-best-match "
        "--python /usr/local/bin/python3 -r /tmp/uv_requirements.txt && \\\n"
        "    rm -f /tmp/uv_requirements.txt"
    ) in dockerfile


@patch("platform.machine", return_value="amd")
@pytest.mark.skipif(sys.platform == "win32", reason="/bin/sh is not on Windows CI")
def test_clean_uv_env_cache_dir_under_posix_sh(
    mock_machine, custom_model_truss_dir, monkeypatch, tmp_path
):
    """Verify under /bin/sh that mounted clean_uv_env passes UV_CACHE_DIR=/root/.cache/uv
    to uv even when unset/different in parent env, while unmounted clean_uv_env leaves it unset."""
    monkeypatch.setenv("BT_USE_NON_ROOT_USER", "1")
    monkeypatch.setenv("TRUSS_CACHE_MOUNT_ID", "shcheck")
    th = TrussHandle(custom_model_truss_dir)
    th.update_python_version("py313")
    th.set_base_image("baseten/truss-server-base:3.13-v0.4.3", "/usr/local/bin/python3")
    th.live_reload(True)
    image_builder = ServingImageBuilderContext.run(th.spec.truss_dir)

    build_dir = tmp_path / "build"
    build_dir.mkdir()
    image_builder.prepare_image_build_dir(build_dir)
    dockerfile = (build_dir / "Dockerfile").read_text()

    mounted_line = next(
        line
        for line in dockerfile.splitlines()
        if "--mount=type=cache,id=truss-uv-shcheck,target=/root/.cache/uv" in line
        and "env -i" in line
    )
    unmounted_line = next(
        line
        for line in dockerfile.splitlines()
        if "env -i" in line and "uv python install" in line
    )

    out_file = tmp_path / "uv_env.txt"
    stub_uv = tmp_path / "uv"
    stub_uv.write_text(
        f'#!/bin/sh\nprintf "%s" "${{UV_CACHE_DIR-UNSET}}" > "{out_file}"\n'
    )
    stub_uv.chmod(0o755)

    parent_env = os.environ.copy()
    parent_env["PATH"] = f"{tmp_path}:{parent_env['PATH']}"
    parent_env["HOME"] = "/home/app"
    parent_env["UV_CACHE_DIR"] = "/some/base/image/cache"

    mounted_cmd = mounted_line.split("target=/root/.cache/uv ", 1)[1]
    subprocess.run(
        ["/bin/sh", "-c", mounted_cmd], env=parent_env, check=True, capture_output=True
    )
    assert out_file.read_text() == "/root/.cache/uv"

    unmounted_cmd = unmounted_line.removeprefix("RUN ")
    subprocess.run(
        ["/bin/sh", "-c", unmounted_cmd],
        env=parent_env,
        check=True,
        capture_output=True,
    )
    assert out_file.read_text() == "UNSET"


def test_resolve_cache_mount_id_rejects_invalid_chars(monkeypatch):
    """Unsanitized characters in TRUSS_CACHE_MOUNT_ID could inject extra
    `--mount` flags via the `id=` field, so we reject them at resolve time."""
    for bad in [
        "has space",
        "comma,injection",
        "equals=sign",
        "with/slash",
        "semi;colon",
    ]:
        monkeypatch.setenv("TRUSS_CACHE_MOUNT_ID", bad)
        with pytest.raises(ValueError, match="TRUSS_CACHE_MOUNT_ID"):
            _resolve_cache_mount_id()

    for ok in ["abc", "abc-123", "abc_123", "ABC", "0"]:
        monkeypatch.setenv("TRUSS_CACHE_MOUNT_ID", ok)
        assert _resolve_cache_mount_id() == ok

    monkeypatch.delenv("TRUSS_CACHE_MOUNT_ID", raising=False)
    assert _resolve_cache_mount_id() is None


def test_requirements_setup_in_build_dir(custom_model_truss_dir):
    th = TrussHandle(custom_model_truss_dir)
    th.add_python_requirement("numpy")
    builder_context = ServingImageBuilderContext
    image_builder = builder_context.run(th.spec.truss_dir)

    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        image_builder.prepare_image_build_dir(tmp_path)
        with open(tmp_path / "requirements.txt", "r") as f:
            requirements_content = f.read()

        # User-specified "numpy" should be subtracted from base requirements
        # and only appear as the user's appended requirement.
        assert "numpy\n" in requirements_content
        assert "numpy>=1.23.5,<2.0" not in requirements_content
        # All other base requirements should still be present
        assert "fastapi" in requirements_content
        assert "uvicorn" in requirements_content


def test_env_vars_baked_into_image(test_data_path):
    truss_dir = test_data_path / "test_env_vars"
    th = TrussHandle(truss_dir)
    builder_context = ServingImageBuilderContext
    image_builder = builder_context.run(th.spec.truss_dir)

    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        image_builder.prepare_image_build_dir(tmp_path)
        with open(tmp_path / "Dockerfile", "r") as f:
            dockerfile_content = f.read()

        assert "ENV REMOVED_ENV_VAR=removed" not in dockerfile_content
        assert 'ENV PORT="8000"' in dockerfile_content
        assert 'ENV HOSTNAME="my-host"' in dockerfile_content


def flatten_cached_files(local_cache_files):
    return [file.source for file in local_cache_files]


@pytest.mark.skip(reason="Skipping due to HF 429s")
def test_correct_hf_files_accessed_for_caching():
    model = "openai/whisper-small"
    config = TrussConfig(
        model_cache=ModelCache([ModelRepo(repo_id=model, use_volume=False)])
    )

    with TemporaryDirectory() as tmp_dir:
        truss_path = Path(tmp_dir)
        build_path = truss_path / "build"
        build_path.mkdir(parents=True, exist_ok=True)

        hf_path = Path("root/.cache/huggingface/hub")

        model_files, files_to_cache = get_files_to_model_cache_v1(
            config, truss_path, build_path
        )
        files_to_cache = flatten_cached_files(files_to_cache)
        assert str(hf_path / "version.txt") in files_to_cache

        blob_prefix = str(hf_path / "models--openai--whisper-small" / "blobs") + os.sep
        blobs = [blob for blob in files_to_cache if blob.startswith(blob_prefix)]
        assert len(blobs) >= 1

        files = model_files[model]["files"]
        assert "model.safetensors" in files
        assert "tokenizer_config.json" in files


@patch("truss.contexts.image_builder.serving_image_builder.GCSCache.list_files")
def test_correct_gcs_files_accessed_for_caching(mock_list_bucket_files):
    mock_list_bucket_files.return_value = [
        "fake_model-001-of-002.bin",
        "fake_model-002-of-002.bin",
    ]
    model = "gs://crazy-good-new-model-7b"

    config = TrussConfig(
        model_cache=ModelCache([ModelRepo(repo_id=model, use_volume=False)])
    )

    with TemporaryDirectory() as tmp_dir:
        truss_path = Path(tmp_dir)
        build_path = truss_path / "build"
        build_path.mkdir(parents=True, exist_ok=True)

        model_files, files_to_cache = get_files_to_model_cache_v1(
            config, truss_path, build_path
        )
        files_to_cache = flatten_cached_files(files_to_cache)

        assert (
            "/app/model_cache/crazy-good-new-model-7b/fake_model-001-of-002.bin"
            in files_to_cache
        )
        assert (
            "/app/model_cache/crazy-good-new-model-7b/fake_model-002-of-002.bin"
            in files_to_cache
        )

        assert "fake_model-001-of-002.bin" in model_files[model]["files"]
        assert "fake_model-001-of-002.bin" in model_files[model]["files"]


@patch("truss.contexts.image_builder.serving_image_builder.S3Cache.list_files")
def test_correct_s3_files_accessed_for_caching(mock_list_bucket_files):
    mock_list_bucket_files.return_value = [
        "fake_model-001-of-002.bin",
        "fake_model-002-of-002.bin",
    ]
    model = "s3://crazy-good-new-model-7b"

    config = TrussConfig(
        model_cache=ModelCache([ModelRepo(repo_id=model, use_volume=False)])
    )

    with TemporaryDirectory() as tmp_dir:
        truss_path = Path(tmp_dir)
        build_path = truss_path / "build"
        build_path.mkdir(parents=True, exist_ok=True)

        model_files, files_to_cache = get_files_to_model_cache_v1(
            config, truss_path, build_path
        )
        files_to_cache = flatten_cached_files(files_to_cache)

        assert (
            "/app/model_cache/crazy-good-new-model-7b/fake_model-001-of-002.bin"
            in files_to_cache
        )
        assert (
            "/app/model_cache/crazy-good-new-model-7b/fake_model-002-of-002.bin"
            in files_to_cache
        )

        assert "fake_model-001-of-002.bin" in model_files[model]["files"]
        assert "fake_model-001-of-002.bin" in model_files[model]["files"]


@patch("truss.contexts.image_builder.serving_image_builder.GCSCache.list_files")
def test_correct_nested_gcs_files_accessed_for_caching(mock_list_bucket_files):
    mock_list_bucket_files.return_value = [
        "folder_a/folder_b/fake_model-001-of-002.bin",
        "folder_a/folder_b/fake_model-002-of-002.bin",
    ]
    model = "gs://crazy-good-new-model-7b/folder_a/folder_b"

    config = TrussConfig(
        model_cache=ModelCache([ModelRepo(repo_id=model, use_volume=False)])
    )

    with TemporaryDirectory() as tmp_dir:
        truss_path = Path(tmp_dir)
        build_path = truss_path / "build"
        build_path.mkdir(parents=True, exist_ok=True)

        model_files, files_to_cache = get_files_to_model_cache_v1(
            config, truss_path, build_path
        )
        files_to_cache = flatten_cached_files(files_to_cache)

        assert (
            "/app/model_cache/crazy-good-new-model-7b/folder_a/folder_b/fake_model-001-of-002.bin"
            in files_to_cache
        )
        assert (
            "/app/model_cache/crazy-good-new-model-7b/folder_a/folder_b/fake_model-002-of-002.bin"
            in files_to_cache
        )

        assert (
            "folder_a/folder_b/fake_model-001-of-002.bin" in model_files[model]["files"]
        )
        assert (
            "folder_a/folder_b/fake_model-001-of-002.bin" in model_files[model]["files"]
        )


@patch("truss.contexts.image_builder.serving_image_builder.S3Cache.list_files")
def test_correct_nested_s3_files_accessed_for_caching(mock_list_bucket_files):
    mock_list_bucket_files.return_value = [
        "folder_a/folder_b/fake_model-001-of-002.bin",
        "folder_a/folder_b/fake_model-002-of-002.bin",
    ]
    model = "s3://crazy-good-new-model-7b/folder_a/folder_b"

    config = TrussConfig(
        model_cache=ModelCache([ModelRepo(repo_id=model, use_volume=False)])
    )

    with TemporaryDirectory() as tmp_dir:
        truss_path = Path(tmp_dir)
        build_path = truss_path / "build"
        build_path.mkdir(parents=True, exist_ok=True)

        model_files, files_to_cache = get_files_to_model_cache_v1(
            config, truss_path, build_path
        )
        files_to_cache = flatten_cached_files(files_to_cache)

        assert (
            "/app/model_cache/crazy-good-new-model-7b/folder_a/folder_b/fake_model-001-of-002.bin"
            in files_to_cache
        )
        assert (
            "/app/model_cache/crazy-good-new-model-7b/folder_a/folder_b/fake_model-002-of-002.bin"
            in files_to_cache
        )

        assert (
            "folder_a/folder_b/fake_model-001-of-002.bin" in model_files[model]["files"]
        )
        assert (
            "folder_a/folder_b/fake_model-001-of-002.bin" in model_files[model]["files"]
        )


# Deliberately adversarial: names a third-party bucket or HF repo owner controls.
_ODD_REMOTE_FILE_NAMES = [
    "plain.bin",
    "with space.bin",
    "quote'single.bin",
    'quote"double.bin',
    "dollar$X.bin",
    "trailing-backslash\\",
    "<<EOF",
    "back`tick`.bin",
    "semi;colon.bin",
]


def _render_model_cache_v1_dockerfile(truss_dir: Path, file_names: list[str]) -> str:
    config_path = truss_dir / "config.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["model_cache"] = [{"repo_id": "s3://test-bucket", "use_volume": False}]
    config_path.write_text(yaml.safe_dump(config))
    with (
        patch(
            "truss.contexts.image_builder.serving_image_builder.S3Cache.list_files",
            return_value=file_names,
        ),
        TemporaryDirectory() as tmp_dir,
    ):
        tmp_path = Path(tmp_dir)
        ServingImageBuilderContext.run(truss_dir).prepare_image_build_dir(tmp_path)
        return (tmp_path / "Dockerfile").read_text()


def _cache_warmer_run_lines(dockerfile: str) -> list[str]:
    return [
        line.strip()
        for line in dockerfile.splitlines()
        if line.startswith("RUN") and "/cache_warmer.py" in line
    ]


def test_model_cache_v1_quotes_remote_file_names(custom_model_truss_dir):
    dockerfile = _render_model_cache_v1_dockerfile(
        custom_model_truss_dir, _ODD_REMOTE_FILE_NAMES
    )

    assert _cache_warmer_run_lines(dockerfile) == [
        f"RUN python3 /cache_warmer.py {dockerfile_shell_value(name)} s3://test-bucket"
        for name in _ODD_REMOTE_FILE_NAMES
    ]

    copy_lines = [
        line.strip()
        for line in dockerfile.splitlines()
        if "--from=cache_warmer" in line
    ]
    assert len(copy_lines) == len(_ODD_REMOTE_FILE_NAMES)
    for name in _ODD_REMOTE_FILE_NAMES:
        path = dockerfile_copy_path(f"/app/model_cache/test-bucket/{name}")
        assert any(line.endswith(f"[{path}, {path}]") for line in copy_lines)


@pytest.mark.skipif(sys.platform == "win32", reason="/bin/sh is not on Windows CI")
def test_model_cache_v1_run_line_is_safe_under_posix_sh(
    custom_model_truss_dir, tmp_path
):
    pwned = tmp_path / "pwned"
    names = [
        name.replace("PWNED", str(pwned))
        for name in [
            "x;touch PWNED",
            "`touch PWNED`",
            "$(touch PWNED)",
            "x' ; touch PWNED ; echo '",
            'x" ; touch PWNED ; echo "',
            "with space.bin",
            "$HOME",
        ]
    ]
    dockerfile = _render_model_cache_v1_dockerfile(custom_model_truss_dir, names)
    run_lines = _cache_warmer_run_lines(dockerfile)
    assert len(run_lines) == len(names)

    argv_file = tmp_path / "argv"
    python3 = tmp_path / "python3"
    python3.write_text(f"#!/bin/sh\nprintf '%s\\0' \"$@\" > '{argv_file}'\n")
    python3.chmod(0o755)
    env = os.environ.copy()
    env["PATH"] = f"{tmp_path}:{env['PATH']}"
    for name, run_line in zip(names, run_lines):
        subprocess.run(
            ["/bin/sh", "-c", run_line.removeprefix("RUN ")],
            env=env,
            check=True,
            capture_output=True,
        )
        argv = [a.decode() for a in argv_file.read_bytes().split(b"\0") if a]
        assert argv == ["/cache_warmer.py", name, "s3://test-bucket"]
    assert pwned.exists() is False


@pytest.mark.integration
@pytest.mark.skipif(sys.platform == "win32", reason="file names invalid on Windows")
def test_model_cache_v1_copy_lines_keep_remote_file_names(tmp_path):
    # Runs the real COPY template through buildkit, which applies word
    # expansion to JSON-form paths, to check names arrive unchanged.
    files_dir = tmp_path / "files"
    files_dir.mkdir()
    for name in _ODD_REMOTE_FILE_NAMES:
        (files_dir / name).write_text(name)
    cached_files = [
        CachedFile(source=path, dst=path)
        for path in (
            str(CLOUD_BUCKET_CACHE / "test-bucket" / name)
            for name in _ODD_REMOTE_FILE_NAMES
        )
    ]
    copy_lines = read_template_from_fs(
        TEMPLATES_DIR, "copy_cache_files.Dockerfile.jinja"
    ).render(cached_files=cached_files, default_owner="root:root")
    (tmp_path / "Dockerfile").write_text(
        "FROM busybox:1.36 AS cache_warmer\n"
        "COPY files/ /app/model_cache/test-bucket/\n"
        "FROM busybox:1.36\n"
        "ENV X=expanded\n"
        f"{copy_lines}\n"
    )

    out = tmp_path / "out"
    subprocess.run(
        [
            "docker",
            "buildx",
            "build",
            str(tmp_path),
            "--platform=linux/amd64",
            "--output",
            f"type=local,dest={out}",
        ],
        check=True,
    )

    bucket = out / "app" / "model_cache" / "test-bucket"
    assert sorted(p.name for p in bucket.iterdir()) == sorted(_ODD_REMOTE_FILE_NAMES)
    for name in _ODD_REMOTE_FILE_NAMES:
        assert (bucket / name).read_text() == name


def test_cache_dockerfile_hf_access_token_renders_unchanged():
    dockerfile = read_template_from_fs(TEMPLATES_DIR, "cache.Dockerfile.jinja").render(
        hf_access_token="hf_AbCdEf0123456789", models={}
    )

    assert 'ENV HUGGING_FACE_HUB_TOKEN="hf_AbCdEf0123456789"\n' in dockerfile


def test_cache_dockerfile_hf_access_token_rejects_line_breaks():
    # Deliberately adversarial: a secret default that would add a Dockerfile line.
    template = read_template_from_fs(TEMPLATES_DIR, "cache.Dockerfile.jinja")

    with pytest.raises(ValueError, match="line breaks"):
        template.render(hf_access_token='x"\nRUN echo injected', models={})


@pytest.mark.integration
def test_test_truss_server_model_cache_v1(test_data_path):
    with ensure_kill_all():
        truss_dir = test_data_path / "test_truss_server_model_cache_v1"
        tr = TrussHandle(truss_dir)

        container, _ = tr.docker_run_for_test()
        time.sleep(15)
        assert "Downloading model.safetensors:" not in container.logs()


@pytest.mark.integration
def test_test_truss_server_model_cache_v2(test_data_path):
    with ensure_kill_all():
        truss_dir = test_data_path / "test_truss_server_model_cache_v2"
        tr = TrussHandle(truss_dir)

        # TODO(nikhil): Determine a working underlying model, currently 503s.
        container, _ = tr.docker_run_for_test(wait_for_server_ready=False)
        time.sleep(15)
        assert container.logs()


@pytest.mark.skip(reason="Skipping due to HF 429s")
def test_model_cache_dockerfile(test_data_path):
    truss_dir = test_data_path / "test_truss_server_model_cache_v1"
    tr = TrussHandle(truss_dir)
    assert tr.spec.config.model_cache.is_v1
    assert not tr.spec.config.model_cache.is_v2
    builder_context = ServingImageBuilderContext
    image_builder = builder_context.run(tr.spec.truss_dir)

    secret_mount = f"RUN --mount=type=secret,id={HF_ACCESS_TOKEN_FILE_NAME}"
    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        image_builder.prepare_image_build_dir(tmp_path, use_hf_secret=True)
        with open(tmp_path / "Dockerfile", "r") as f:
            gen_docker_file = f.read()
            assert secret_mount in gen_docker_file
            assert "cache_warmer.py" in gen_docker_file
            assert "bptr-manifest" not in gen_docker_file


EXPECTED_CACHE_V2 = [
    {
        "resolution": {
            "resolution_type": "http",
            "url": "https://huggingface.co/julien-c/EsperBERTo-small/resolve/4c7798256a4a6d577738150840c8f728361496d6/.gitattributes",
            "expiration_timestamp": 4044816725,
        },
        "uid": "julien-c/EsperBERTo-small:4c7798256a4a6d577738150840c8f728361496d6:.gitattributes",
        "file_name": "/app/model_cache/julien_c_esper/.gitattributes",
        "hashtype": "etag",
        "hash": "602b71f15d40ed68c5f96330e3f3175a76a32126",
        "size": 445,
        "runtime_secret_name": "hf_access_token",
    },
    {
        "resolution": {
            "resolution_type": "http",
            "url": "https://huggingface.co/julien-c/EsperBERTo-small/resolve/4c7798256a4a6d577738150840c8f728361496d6/README.md",
            "expiration_timestamp": 4044816725,
        },
        "uid": "julien-c/EsperBERTo-small:4c7798256a4a6d577738150840c8f728361496d6:README.md",
        "file_name": "/app/model_cache/julien_c_esper/README.md",
        "hashtype": "etag",
        "hash": "d7edf6bd2a681fb0175f7735299831ee1b22b812",
        "size": 1413,
        "runtime_secret_name": "hf_access_token",
    },
    {
        "resolution": {
            "resolution_type": "http",
            "url": "https://huggingface.co/julien-c/EsperBERTo-small/resolve/4c7798256a4a6d577738150840c8f728361496d6/config.json",
            "expiration_timestamp": 4044816725,
        },
        "uid": "julien-c/EsperBERTo-small:4c7798256a4a6d577738150840c8f728361496d6:config.json",
        "file_name": "/app/model_cache/julien_c_esper/config.json",
        "hashtype": "etag",
        "hash": "c807d42b45f184a2a5eaa545d631318a6dd60c85",
        "size": 480,
        "runtime_secret_name": "hf_access_token",
    },
    {
        "resolution": {
            "resolution_type": "http",
            "url": "https://huggingface.co/julien-c/EsperBERTo-small/resolve/4c7798256a4a6d577738150840c8f728361496d6/merges.txt",
            "expiration_timestamp": 4044816725,
        },
        "uid": "julien-c/EsperBERTo-small:4c7798256a4a6d577738150840c8f728361496d6:merges.txt",
        "file_name": "/app/model_cache/julien_c_esper/merges.txt",
        "hashtype": "etag",
        "hash": "6ee367d875af60a472c7a7b62b2ad1871a148769",
        "size": 510797,
        "runtime_secret_name": "hf_access_token",
    },
    {
        "resolution": {
            "resolution_type": "http",
            "url": "https://huggingface.co/julien-c/EsperBERTo-small/resolve/4c7798256a4a6d577738150840c8f728361496d6/model.safetensors",
            "expiration_timestamp": 4044816725,
        },
        "uid": "julien-c/EsperBERTo-small:4c7798256a4a6d577738150840c8f728361496d6:model.safetensors",
        "file_name": "/app/model_cache/julien_c_esper/model.safetensors",
        "hashtype": "etag",
        "hash": "3bd197b27f13e2f146649d7be97da73cd4876526222d2eddf6f7462e6d7756ff",
        "size": 336392830,
        "runtime_secret_name": "hf_access_token",
    },
    {
        "resolution": {
            "resolution_type": "http",
            "url": "https://huggingface.co/julien-c/EsperBERTo-small/resolve/4c7798256a4a6d577738150840c8f728361496d6/tokenizer_config.json",
            "expiration_timestamp": 4044816725,
        },
        "uid": "julien-c/EsperBERTo-small:4c7798256a4a6d577738150840c8f728361496d6:tokenizer_config.json",
        "file_name": "/app/model_cache/julien_c_esper/tokenizer_config.json",
        "hashtype": "etag",
        "hash": "7072d8c5ec1711e21e191d22976b4454337c5a3d",
        "size": 19,
        "runtime_secret_name": "hf_access_token",
    },
    {
        "resolution": {
            "resolution_type": "http",
            "url": "https://huggingface.co/julien-c/EsperBERTo-small/resolve/4c7798256a4a6d577738150840c8f728361496d6/vocab.json",
            "expiration_timestamp": 4044816725,
        },
        "uid": "julien-c/EsperBERTo-small:4c7798256a4a6d577738150840c8f728361496d6:vocab.json",
        "file_name": "/app/model_cache/julien_c_esper/vocab.json",
        "hashtype": "etag",
        "hash": "9ef72a0a21e4c48042163248d2e44bbcd5598016",
        "size": 1020643,
        "runtime_secret_name": "hf_access_token",
    },
]


@pytest.mark.skip(reason="Skipping due to HF 429s")
def test_model_cache_dockerfile_v2(test_data_path):
    truss_dir = test_data_path / "test_truss_server_model_cache_v2"
    tr = TrussHandle(truss_dir)
    assert not tr.spec.config.model_cache.is_v1
    assert tr.spec.config.model_cache.is_v2
    # assert tr.spec.config.model_cache.is_v2
    builder_context = ServingImageBuilderContext
    image_builder = builder_context.run(tr.spec.truss_dir)

    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        image_builder.prepare_image_build_dir(tmp_path, use_hf_secret=True)
        assert (tmp_path / "bptr-manifest").exists(), "bptr-manifest not found"
        with open(tmp_path / "bptr-manifest", "r") as f:
            json_bptr = json.load(f)["pointers"]
        # sort json_bptr by file_name to ensure consistent order
        # Normalize separators for sorting since backslash sorts differently
        json_bptr = list(
            sorted(json_bptr, key=lambda x: x["file_name"].replace("\\", "/"))
        )

        assert len(json_bptr) == 7, (
            f"bptr-manifest should have 7 entries, found {len(json_bptr)}"
        )
        for i, expected in enumerate(EXPECTED_CACHE_V2):
            assert json_bptr[i]["resolution"]["url"] == expected["resolution"]["url"], (
                f"URL mismatch at index {i}: {json_bptr[i]['resolution']['url']} != {expected['resolution']['url']}"
            )
            assert json_bptr[i]["uid"] == expected["uid"], (
                f"UID mismatch at index {i}: {json_bptr[i]['uid']} != {expected['uid']}"
            )
            # Normalize path separators for cross-platform compatibility
            # (truss-transfer Rust crate uses OS-native separators)
            actual_file_name = json_bptr[i]["file_name"].replace("\\", "/")
            assert actual_file_name == expected["file_name"], (
                f"File name mismatch at index {i}: {actual_file_name} != {expected['file_name']}"
            )
            assert json_bptr[i]["resolution"]["expiration_timestamp"] == 4044816725, (
                f"expected expiration timestamp to be 4044816725, got {json_bptr[i]['resolution']['expiration_timestamp']}"
            )
            assert json_bptr[i]["hashtype"] == expected["hashtype"], (
                f"Hash type mismatch at index {i}: {json_bptr[i]['hashtype']} != {expected['hashtype']}"
            )
            assert json_bptr[i]["hash"] == expected["hash"], (
                f"Hash mismatch at index {i}: {json_bptr[i]['hash']} != {expected['hash']}"
            )
            assert json_bptr[i]["size"] == expected["size"], (
                f"Size mismatch at index {i}: {json_bptr[i]['size']} != {expected['size']}"
            )
            assert (
                json_bptr[i]["runtime_secret_name"] == expected["runtime_secret_name"]
            ), (
                f"Runtime secret name mismatch at index {i}: {json_bptr[i]['runtime_secret_name']} != {expected['runtime_secret_name']}"
            )
        with open(tmp_path / "Dockerfile", "r") as f:
            gen_docker_file = f.read()
            print(gen_docker_file)
            assert "truss-transfer" in gen_docker_file
            assert (
                "COPY --chown=root:root ./bptr-manifest /static-bptr/static-bptr-manifest.json"
                in gen_docker_file
            ), "bptr-manifest copy not found in Dockerfile"
            assert "cache_warmer.py" not in gen_docker_file


def test_ignore_files_during_build_setup(custom_model_truss_dir_with_truss_ignore):
    th = TrussHandle(custom_model_truss_dir_with_truss_ignore)

    builder_context = ServingImageBuilderContext
    image_builder = builder_context.run(th.spec.truss_dir)

    ignore_files = ["random_file_1.txt"]
    ignore_folder = "random_folder_1/"
    do_not_ignore_folder = "random_folder_2/"

    with TemporaryDirectory() as build_dir:
        build_path = Path(build_dir)
        image_builder.prepare_image_build_dir(build_path)

        for file in ignore_files:
            assert not (build_path / file).exists()

        assert not (build_path / ignore_folder).exists()
        assert (build_path / do_not_ignore_folder).exists()


def test_trt_llm_build_dir(custom_model_trt_llm):
    th = TrussHandle(custom_model_trt_llm)
    builder_context = ServingImageBuilderContext
    image_builder = builder_context.run(th.spec.truss_dir)
    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        image_builder.prepare_image_build_dir(tmp_path)
        build_th = TrussHandle(tmp_path)

        # Check that all files were copied
        _assert_copied(
            TRTLLM_TRUSS_DIR / "src", tmp_path / "server" / "extensions" / "trt_llm"
        )
        _assert_copied(TRTLLM_TRUSS_DIR / "packages", tmp_path / "packages")

        assert (
            build_th.spec.config.runtime.predict_concurrency
            == TRTLLM_PREDICT_CONCURRENCY
        )


def test_trt_llm_stackv2_build_dir(custom_model_trt_llm_stack_v2):
    th = TrussHandle(custom_model_trt_llm_stack_v2)
    builder_context = ServingImageBuilderContext
    image_builder = builder_context.run(th.spec.truss_dir)
    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        image_builder.prepare_image_build_dir(tmp_path)
        # build_th = TrussHandle(tmp_path)

        # # Check that all files were copied
        # _assert_copied(
        #     TRTLLM_TRUSS_DIR / "src", tmp_path / "server" / "extensions" / "trt_llm"
        # )
        yaml_config = tmp_path / "config.yaml"
        assert yaml_config.exists(), "config.yaml not found in build directory"
        config_yaml = yaml.safe_load(yaml_config.read_text())
        assert config_yaml["trt_llm"]["inference_stack"] == "v2", (
            "Inference stack v2 not set in config.yaml"
        )


def _assert_copied(src_path: str, dest_path: str):
    for dirpath, dirnames, filenames in os.walk(src_path):
        rel_path = os.path.relpath(dirpath, src_path)
        for filename in filenames:
            src_file = os.path.join(dirpath, filename)
            dest_file = os.path.join(dest_path, rel_path, filename)
            assert os.path.exists(dest_file), f"{dest_file} was not copied"
            assert filecmp.cmp(src_file, dest_file, shallow=False), (
                f"{src_file} and {dest_file} are not the same"
            )


def test_hash_dir_includes_runtime_fields(custom_model_truss_dir):
    th = TrussHandle(custom_model_truss_dir)
    th.add_environment_variable("foo", "bar")
    image_builder = ServingImageBuilderContext.run(th.spec.truss_dir)

    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        image_builder.prepare_image_build_dir(tmp_path)
        # The build hash now reflects the full config (no runtime fields are excluded).
        truss_config = TrussConfig.from_yaml(tmp_path / "build_hash" / "config.yaml")
        assert truss_config.environment_variables == {"foo": "bar"}


class TestDockerServerSupervisordConfig:
    """Tests for supervisord.conf generation with various start_command patterns.

    Uses configparser which properly handles multiline values by indenting
    continuation lines, which supervisord's INI parser interprets correctly.
    """

    @pytest.mark.parametrize(
        "test_id,start_command",
        [
            # Simple single-line commands
            ("simple", "python main.py"),
            ("with_args", "python -u main.py --port 8000"),
            ("sh_wrapper", 'sh -c "vllm serve model --port 8000"'),
            # Single-line with special characters
            ("env_var_inline", "HF_TOKEN=secret python main.py"),
            ("pipe", "echo hello | tee /tmp/log"),
            ("redirect", "python main.py > /tmp/out 2>&1"),
            ("subshell", 'sh -c "echo $(date) starting"'),
            ("command_chain_and", "cd /app && python main.py"),
            ("command_chain_or", "python main.py || echo failed"),
            ("semicolon_chain", "export FOO=bar; python main.py"),
        ],
    )
    def test_single_line_commands(self, tmp_path, test_id, start_command):
        """Test various single-line start_command patterns."""
        import configparser

        from truss.contexts.image_builder.serving_image_builder import (
            generate_docker_server_supervisord_config,
        )

        class MockDockerServer:
            pass

        MockDockerServer.start_command = start_command

        class MockConfig:
            docker_server = MockDockerServer()

        generate_docker_server_supervisord_config(tmp_path, MockConfig())

        cfg = configparser.RawConfigParser()
        cfg.read(tmp_path / "supervisord.conf")

        command = cfg.get("program:model-server", "command")
        assert command == start_command, f"Command mismatch for {test_id}"

    @pytest.mark.parametrize(
        "test_id,start_command,expected_substrings",
        [
            # Environment variable exports
            (
                "env_exports",
                """sh -c "
export HF_TOKEN=$(cat /secrets/hf_access_token)
export CUDA_VISIBLE_DEVICES=0
vllm serve model --port 8000
"
""",
                ["export HF_TOKEN", "export CUDA_VISIBLE_DEVICES", "vllm serve"],
            ),
            # If/then/else conditional
            (
                "if_then_else",
                """sh -c "
if [ -f /config/custom.yaml ]; then
    python main.py --config /config/custom.yaml
else
    python main.py --config /defaults.yaml
fi
"
""",
                ["if [", "then", "else", "fi"],
            ),
            # For loop
            (
                "for_loop",
                """sh -c "
for i in 1 2 3; do
    echo 'Attempt $i'
    python main.py && break
    sleep 5
done
"
""",
                ["for i in", "do", "done", "sleep"],
            ),
            # While loop with retry logic
            (
                "while_retry",
                """sh -c "
while ! curl -s localhost:8080/health; do
    echo 'Waiting for service...'
    sleep 2
done
python main.py
"
""",
                ["while", "curl", "sleep", "done"],
            ),
            # Function definition
            (
                "function_def",
                """sh -c "
setup() {
    export PATH=/opt/bin:$PATH
    export LD_LIBRARY_PATH=/opt/lib
}
setup
python main.py
"
""",
                ["setup()", "export PATH", "setup\n"],
            ),
            # Here-string (simple form)
            (
                "here_string",
                """sh -c "
cat > /tmp/config.json << 'EOF'
{\"model\": \"llama\", \"port\": 8000}
EOF
python main.py
"
""",
                ["cat >", "EOF", '{"model"'],
            ),
            # Trap for signal handling
            (
                "trap_signals",
                """sh -c "
trap 'echo Caught signal; exit 1' SIGTERM SIGINT
python main.py &
wait
"
""",
                ["trap", "SIGTERM", "wait"],
            ),
            # Complex real-world vLLM example
            (
                "vllm_full",
                """sh -c "
export HF_TOKEN=$(cat /secrets/hf_access_token)
export CUDA_VISIBLE_DEVICES=0,1,2,3

# Wait for GPU to be ready
sleep 5

vllm serve meta-llama/Meta-Llama-3.1-70B-Instruct \\
    --port 8000 \\
    --tensor-parallel-size 4 \\
    --max-model-len 8192
"
""",
                ["export HF_TOKEN", "CUDA_VISIBLE_DEVICES", "tensor-parallel-size"],
            ),
            # Case statement
            (
                "case_statement",
                """sh -c "
case $MODEL_SIZE in
    small) python main.py --size 7b ;;
    medium) python main.py --size 13b ;;
    large) python main.py --size 70b ;;
    *) echo 'Unknown size'; exit 1 ;;
esac
"
""",
                ["case", "small)", "esac"],
            ),
            # Arithmetic and test expressions
            (
                "arithmetic",
                """sh -c "
GPU_COUNT=$(nvidia-smi -L | wc -l)
if [ $GPU_COUNT -ge 4 ]; then
    PARALLEL=4
else
    PARALLEL=$GPU_COUNT
fi
python main.py --gpus $PARALLEL
"
""",
                ["GPU_COUNT=", "nvidia-smi", "-ge 4"],
            ),
        ],
    )
    def test_multiline_commands(
        self, tmp_path, test_id, start_command, expected_substrings
    ):
        """Test various multiline start_command patterns with shell constructs."""
        import configparser

        from truss.contexts.image_builder.serving_image_builder import (
            generate_docker_server_supervisord_config,
        )

        class MockDockerServer:
            pass

        MockDockerServer.start_command = start_command

        class MockConfig:
            docker_server = MockDockerServer()

        generate_docker_server_supervisord_config(tmp_path, MockConfig())

        cfg = configparser.RawConfigParser()
        cfg.read(tmp_path / "supervisord.conf")

        command = cfg.get("program:model-server", "command")

        # Verify newlines are preserved
        assert "\n" in command, f"Newlines not preserved for {test_id}"

        # Verify expected substrings are present
        for substring in expected_substrings:
            assert substring in command, (
                f"Expected '{substring}' not found in {test_id}"
            )

        # Verify all sections exist
        assert cfg.has_section("supervisord")
        assert cfg.has_section("program:nginx")
        assert cfg.has_section("eventlistener:quit_on_failure")


def test_nginx_config_disables_disk_writes(tmp_path):
    """Test that nginx configuration disables all disk writes."""

    class MockDockerServer:
        predict_endpoint = "/predict"
        readiness_endpoint = "/readiness"
        liveness_endpoint = "/health"
        server_port = 8090

    class MockTransport:
        kind = "http"

    class MockRuntime:
        transport = MockTransport()

    class MockConfig:
        docker_server = MockDockerServer()
        runtime = MockRuntime()

    generate_docker_server_nginx_config(tmp_path, MockConfig())

    with open(tmp_path / "proxy.conf", "r") as f:
        nginx_config = f.read()

    # Verify logging is disabled
    assert "access_log off;" in nginx_config
    assert "error_log /dev/null;" in nginx_config

    # Verify temp paths use /dev/shm (in-memory filesystem)
    assert "client_body_temp_path /dev/shm/nginx_client_temp;" in nginx_config
    assert "proxy_temp_path /dev/shm/nginx_proxy_temp;" in nginx_config
    assert "fastcgi_temp_path /dev/shm/nginx_fastcgi_temp;" in nginx_config
    assert "uwsgi_temp_path /dev/shm/nginx_uwsgi_temp;" in nginx_config
    assert "scgi_temp_path /dev/shm/nginx_scgi_temp;" in nginx_config


class TestDockerServerSlimBuild:
    def _make_docker_server_truss(
        self,
        tmp_path,
        transport_kind="http",
        start_command="python main.py --port 8000",
        no_build_with_start_script=None,
    ):
        truss_dir = tmp_path / f"docker_server_truss_{transport_kind}"
        th = TrussHandle(init_directory(truss_dir))
        th.update_python_version("py311")
        th.set_base_image("python:3.11-slim", "/usr/local/bin/python3")
        config = th.spec.config
        config.docker_server = DockerServer(
            start_command=start_command,
            server_port=8000,
            predict_endpoint="/predict",
            readiness_endpoint="/health",
            liveness_endpoint="/health",
            no_build_with_start_script=no_build_with_start_script,
        )
        config.runtime.transport = {"kind": transport_kind}
        with (truss_dir / "config.yaml").open("w") as f:
            yaml.dump(config.to_dict(verbose=True), f)
        return truss_dir

    @pytest.mark.parametrize("transport_kind", ["http", "grpc"])
    def test_slim_dockerfile_omits_nginx_and_supervisord(
        self, tmp_path, transport_kind
    ):
        truss_dir = self._make_docker_server_truss(
            tmp_path, transport_kind=transport_kind
        )
        with patch.dict(os.environ, {"BT_USE_DOCKER_SERVER_SLIM": "true"}):
            builder = ServingImageBuilderContext.run(truss_dir)
            build_dir = tmp_path / f"build_{transport_kind}"
            builder.prepare_image_build_dir(build_dir)

        dockerfile = (build_dir / "Dockerfile").read_text()
        assert "SERVER_START_CMD" in dockerfile
        assert 'ENTRYPOINT ["sh", "-c"]' in dockerfile
        assert "nginx" not in dockerfile.lower()
        assert "supervisord" not in dockerfile.lower()
        assert not (build_dir / "proxy.conf").exists()
        assert not (build_dir / "supervisord.conf").exists()
        assert not (build_dir / "docker_server_requirements.txt").exists()

    def test_slim_dockerfile_start_cmd_env_preserves_quotes(self, tmp_path):
        start_command = (
            'sh -c "vllm serve /app/model'
            ' --hf-overrides \'{"text_config": {"sliding_window": 4096}}\''
            ' --port $PORT"'
        )
        truss_dir = self._make_docker_server_truss(
            tmp_path, start_command=start_command
        )
        with patch.dict(os.environ, {"BT_USE_DOCKER_SERVER_SLIM": "true"}):
            builder = ServingImageBuilderContext.run(truss_dir)
            build_dir = tmp_path / "build_quoted_start_cmd"
            builder.prepare_image_build_dir(build_dir)

        dockerfile = (build_dir / "Dockerfile").read_text()
        env_line = next(
            line
            for line in dockerfile.splitlines()
            if line.startswith("ENV SERVER_START_CMD=")
        )
        # tojson would have baked \u0027 (') into ENV, which the Dockerfile
        # parser keeps verbatim. CMD may keep \uXXXX: JSON exec form decodes it.
        assert "\\u00" not in env_line
        assert env_line == "ENV SERVER_START_CMD=" + dockerfile_env_value(start_command)

        cmd_line = next(
            line for line in dockerfile.splitlines() if line.startswith("CMD [")
        )
        assert json.loads(cmd_line[len("CMD ") :]) == [start_command]

    def test_legacy_dockerfile_unchanged_when_flag_off(self, tmp_path):
        truss_dir = self._make_docker_server_truss(tmp_path)
        builder = ServingImageBuilderContext.run(truss_dir)
        build_dir = tmp_path / "build"
        builder.prepare_image_build_dir(build_dir)

        dockerfile = (build_dir / "Dockerfile").read_text()
        assert "supervisord" in dockerfile
        assert "nginx" in dockerfile
        assert (build_dir / "proxy.conf").exists()
        assert (build_dir / "supervisord.conf").exists()
        assert (build_dir / "docker_server_requirements.txt").exists()

    @pytest.mark.parametrize("env_value", ["", "false", "False", "0", "no", "1"])
    def test_legacy_dockerfile_when_flag_value_is_not_true(self, tmp_path, env_value):
        truss_dir = self._make_docker_server_truss(tmp_path)
        with patch.dict(os.environ, {"BT_USE_DOCKER_SERVER_SLIM": env_value}):
            builder = ServingImageBuilderContext.run(truss_dir)
            build_dir = tmp_path / f"build_{env_value or 'empty'}"
            builder.prepare_image_build_dir(build_dir)

        dockerfile = (build_dir / "Dockerfile").read_text()
        assert "supervisord" in dockerfile
        assert "nginx" in dockerfile

    @pytest.mark.parametrize(
        "command, expected",
        [
            ("python main.py", "exec python main.py"),
            ("exec python main.py", "exec python main.py"),
            ("prepare; python main.py", "prepare; python main.py"),
            ("PORT=80 python main.py", "PORT=80 python main.py"),
        ],
    )
    def test_no_build_skips_slim_branch_even_with_flag_on(
        self, tmp_path, command, expected
    ):
        truss_dir = self._make_docker_server_truss(tmp_path, start_command=command)
        config_path = truss_dir / "config.yaml"
        with config_path.open() as f:
            cfg = yaml.safe_load(f)
        cfg["docker_server"]["no_build"] = True
        with config_path.open("w") as f:
            yaml.dump(cfg, f)

        with patch.dict(os.environ, {"BT_USE_DOCKER_SERVER_SLIM": "true"}):
            builder = ServingImageBuilderContext.run(truss_dir)
            build_dir = tmp_path / "build_no_build_slim"
            builder.prepare_image_build_dir(build_dir)

        dockerfile = (build_dir / "Dockerfile").read_text()
        assert f"CMD [{json.dumps(expected)}]" in dockerfile
        assert "SERVER_START_CMD" not in dockerfile
        assert "nginx" not in dockerfile.lower()
        assert "supervisord" not in dockerfile.lower()

    @pytest.mark.parametrize("slim", ["true", "false"])
    def test_no_build_with_start_script_dockerfile_is_from_base_image(
        self, tmp_path, slim
    ):
        truss_dir = self._make_docker_server_truss(
            tmp_path, no_build_with_start_script=True
        )
        with patch.dict(os.environ, {"BT_USE_DOCKER_SERVER_SLIM": slim}):
            builder = ServingImageBuilderContext.run(truss_dir)
            build_dir = tmp_path / f"build_{slim}"
            builder.prepare_image_build_dir(build_dir)

        dockerfile = (build_dir / "Dockerfile").read_text()
        assert dockerfile == "FROM python:3.11-slim"
        assert not (build_dir / "proxy.conf").exists()
        assert not (build_dir / "supervisord.conf").exists()
        assert not (build_dir / "docker_server_requirements.txt").exists()
