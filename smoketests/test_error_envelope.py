import hashlib
import json
import logging
import os
import shutil
import time
from pathlib import Path
from uuid import uuid4

import httpx
import pytest_check
import yaml
import zstandard

from smoketests.utils import BASETEN_API_KEY, BASETEN_REMOTE_URL
from truss.remote.baseten import core
from truss.remote.baseten.core import ModelVersionId
from truss.remote.baseten.remote import BasetenRemote
from truss.truss_handle.build import load

FIXTURE = Path(__file__).parent / "trusses" / "error_envelope"
SERVER = Path(__file__).resolve().parents[1] / "truss" / "templates" / "server"


def test_error_envelopes_through_gateway(tmp_path):
    version = os.environ["SMOKETEST_TRUSS_VERSION"]
    remote = BasetenRemote(BASETEN_REMOTE_URL, BASETEN_API_KEY)
    existing_deployment = os.getenv("SMOKETEST_ERROR_ENVELOPE_DEPLOYMENT")
    if existing_deployment:
        service = remote.get_service(
            model_identifier=ModelVersionId(existing_deployment), published=True
        )
    else:
        truss_dir = tmp_path / "error_envelope"
        shutil.copytree(FIXTURE, truss_dir)
        config_path = truss_dir / "config.yaml"
        config = yaml.safe_load(config_path.read_text())
        config["model_name"] += f"-{uuid4().hex[:8]}"
        config["runtime"] = {"truss_server_version_override": version}
        config_path.write_text(yaml.safe_dump(config))
        service = remote.push(load(truss_dir), config["model_name"], truss_dir)
    logging.info("Waiting for Truss %s at %s", version, service.predict_url)
    deadline = time.monotonic() + 900
    for status in service.poll_deployment_status(sleep_secs=5):
        if status in (core.ACTIVE_STATUS, "SCALED_TO_ZERO"):
            break
        assert status in core.DEPLOYING_STATUSES and time.monotonic() < deadline, (
            f"Deployment did not become ready ({status}). Logs at {service.logs_url}"
        )

    with httpx.Client(headers=service.authenticate(), timeout=90) as client:
        probe = client.post(service.predict_url, json={"case": "runtime"})
        probe.raise_for_status()
        runtime = probe.json()
        assert (
            runtime["server"]
            == hashlib.sha256((SERVER / "truss_server.py").read_bytes()).hexdigest()
        )
        assert (
            runtime["errors"]
            == hashlib.sha256(
                (SERVER / "_truss_common" / "errors.py").read_bytes()
            ).hexdigest()
        )
        logging.info("Verified exact server files with codec %s", runtime["codec"])

        for case, original in (
            ("native", {"error": "fixture error"}),
            ("json", {"detail": "fixture error"}),
            ("text", "fixture error"),
        ):
            for encoding in ("identity", "zstd"):
                accept = "zstd, identity;q=0" if encoding == "zstd" else encoding
                with client.stream(
                    "POST",
                    service.predict_url,
                    json={"case": case},
                    headers={"Accept-Encoding": accept},
                ) as response:
                    wire = b"".join(response.iter_raw())
                actual_encoding = response.headers.get("content-encoding", "identity")
                logging.info(
                    "%s requested with %s returned HTTP %s, %s, %s bytes",
                    case,
                    encoding,
                    response.status_code,
                    actual_encoding,
                    len(wire),
                )
                with pytest_check.check:
                    assert response.status_code == 400
                    assert actual_encoding == encoding
                    marker = response.headers.get("x-baseten-error-format")
                    if marker is not None:
                        assert case == "native"
                        assert marker == "json-envelope-v1"
                        logging.info(
                            "Gateway exposed the Truss envelope marker for %s", encoding
                        )
                    if encoding == "zstd":
                        assert "accept-encoding" in response.headers["vary"].lower()
                        wire = zstandard.ZstdDecompressor().decompress(
                            wire, max_output_size=8192
                        )
                    if case == "text" and encoding == "zstd":
                        assert wire.decode() == original
                    else:
                        expected = (
                            {"error": original}
                            if encoding == "identity" and case != "native"
                            else original
                        )
                        assert json.loads(wire) == expected

        if (
            not existing_deployment
            and not pytest_check.any_failures()
            and os.getenv("LEAVE_DEPLOYMENTS") != "true"
        ):
            client.post(
                f"{remote.api.rest_api_url}/v1/models/{service.model_id}"
                f"/deployments/{service.model_version_id}/deactivate"
            ).raise_for_status()
