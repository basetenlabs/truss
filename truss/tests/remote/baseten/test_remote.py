import base64
import json
import re
from unittest import mock
from unittest.mock import MagicMock, patch

import pydantic
import pytest
import requests_mock

from truss.base.truss_config import (
    BISLLM,
    CheckpointList,
    EgressRestrictions,
    FabricRequirement,
    MetricsEndpoint,
    Runtime,
    TrainingArtifactReference,
    TrussConfig,
    Weights,
    WeightsSource,
)
from truss.remote.baseten import custom_types as b10_types
from truss.remote.baseten.core import (
    ModelId,
    ModelName,
    ModelVersionId,
    create_chain_atomic,
)
from truss.remote.baseten.custom_types import ChainletDataAtomic, OracleData
from truss.remote.baseten.error import RemoteError
from truss.remote.baseten.remote import PatchResult, PatchStatus, retry_patch
from truss.remote.baseten.service import URLConfig
from truss.truss_handle.truss_handle import TrussHandle

_TEST_REMOTE_URL = "http://test_remote.com"
_TEST_REMOTE_GRAPHQL_PATH = "http://test_remote.com/graphql/"

TRUSS_RC_CONTENT = """
[baseten]
remote_provider = baseten
api_key = test_key
remote_url = http://test.com
""".strip()


def assert_request_matches_expected_query(request, expected_query) -> None:
    query = request.json()["query"]
    actual_lines = tuple(
        line.strip() for line in query.strip().split("\n") if line.strip()
    )
    expected_lines = tuple(
        line.strip() for line in expected_query.split("\n") if line.strip()
    )
    assert actual_lines == expected_lines


def test_get_service_by_version_id(remote):
    version = {"id": "version_id", "oracle": {"id": "model_id", "hostname": "hostname"}}
    model_version_response = {"data": {"model_version": version}}

    with requests_mock.Mocker() as m:
        m.post(_TEST_REMOTE_GRAPHQL_PATH, json=model_version_response)
        service = remote.get_service(model_identifier=ModelVersionId("version_id"))

    assert service.model_id == "model_id"
    assert service.model_version_id == "version_id"


def test_get_service_by_version_id_no_version(remote):
    model_version_response = {"errors": [{"message": "error"}]}
    with requests_mock.Mocker() as m:
        m.post(_TEST_REMOTE_GRAPHQL_PATH, json=model_version_response)
        with pytest.raises(RemoteError):
            remote.get_service(model_identifier=ModelVersionId("version_id"))


def test_get_service_by_model_name(remote):
    versions = [
        {"id": "1", "is_draft": False, "is_primary": False},
        {"id": "2", "is_draft": False, "is_primary": True},
        {"id": "3", "is_draft": True, "is_primary": False},
    ]

    # Mock responses for the new team disambiguation flow
    teams_response = {
        "data": {"teams": [{"id": "team1", "name": "Team Alpha", "default": False}]}
    }
    models_response = {
        "data": {
            "models": [
                {
                    "name": "model_name",
                    "id": "model_id",
                    "hostname": "hostname",
                    "team": {"id": "team1", "name": "Team Alpha"},
                    "versions": versions,
                }
            ]
        }
    }
    # Full version info is loaded for only the resolved model by id.
    model_response = {
        "data": {
            "model": {
                "name": "model_name",
                "id": "model_id",
                "hostname": "hostname",
                "team": {"id": "team1", "name": "Team Alpha"},
                "versions": versions,
            }
        }
    }

    with requests_mock.Mocker() as m:
        m.post(
            _TEST_REMOTE_GRAPHQL_PATH,
            [
                {"json": teams_response},
                {"json": models_response},
                {"json": model_response},
                {"json": teams_response},
                {"json": models_response},
                {"json": model_response},
            ],
        )

        # Check that the production version is returned when published is True.
        service = remote.get_service(
            model_identifier=ModelName("model_name"), published=True
        )
        assert service.model_id == "model_id"
        assert service.model_version_id == "2"

        # Check that the development version is returned when published is False.
        service = remote.get_service(
            model_identifier=ModelName("model_name"), published=False
        )
        assert service.model_id == "model_id"
        assert service.model_version_id == "3"


def test_get_service_by_model_name_no_dev_version(remote):
    versions = [{"id": "1", "is_draft": False, "is_primary": True}]

    # Mock responses for the new team disambiguation flow
    teams_response = {
        "data": {"teams": [{"id": "team1", "name": "Team Alpha", "default": False}]}
    }
    models_response = {
        "data": {
            "models": [
                {
                    "name": "model_name",
                    "id": "model_id",
                    "hostname": "hostname",
                    "team": {"id": "team1", "name": "Team Alpha"},
                    "versions": versions,
                }
            ]
        }
    }
    # Full version info is loaded for only the resolved model by id.
    model_response = {
        "data": {
            "model": {
                "name": "model_name",
                "id": "model_id",
                "hostname": "hostname",
                "team": {"id": "team1", "name": "Team Alpha"},
                "versions": versions,
            }
        }
    }

    with requests_mock.Mocker() as m:
        m.post(
            _TEST_REMOTE_GRAPHQL_PATH,
            [
                {"json": teams_response},
                {"json": models_response},
                {"json": model_response},
                {"json": teams_response},
                {"json": models_response},
                {"json": model_response},
            ],
        )

        # Check that the production version is returned when published is True.
        service = remote.get_service(
            model_identifier=ModelName("model_name"), published=True
        )
        assert service.model_id == "model_id"
        assert service.model_version_id == "1"

        # Since no development version exists, calling get_service with
        # published=False should raise an error.
        with pytest.raises(RemoteError):
            remote.get_service(
                model_identifier=ModelName("model_name"), published=False
            )


def test_get_service_by_model_name_no_prod_version(remote):
    versions = [{"id": "1", "is_draft": True, "is_primary": False}]

    # Mock responses for the new team disambiguation flow
    teams_response = {
        "data": {"teams": [{"id": "team1", "name": "Team Alpha", "default": False}]}
    }
    models_response = {
        "data": {
            "models": [
                {
                    "name": "model_name",
                    "id": "model_id",
                    "hostname": "hostname",
                    "team": {"id": "team1", "name": "Team Alpha"},
                    "versions": versions,
                }
            ]
        }
    }
    # Full version info is loaded for only the resolved model by id.
    model_response = {
        "data": {
            "model": {
                "name": "model_name",
                "id": "model_id",
                "hostname": "hostname",
                "team": {"id": "team1", "name": "Team Alpha"},
                "versions": versions,
            }
        }
    }

    with requests_mock.Mocker() as m:
        m.post(
            _TEST_REMOTE_GRAPHQL_PATH,
            [
                {"json": teams_response},
                {"json": models_response},
                {"json": model_response},
                {"json": teams_response},
                {"json": models_response},
                {"json": model_response},
            ],
        )

        # Since no production version exists, calling get_service with
        # published=True should raise an error.
        with pytest.raises(RemoteError):
            remote.get_service(model_identifier=ModelName("model_name"), published=True)

        # Check that the development version is returned when published is False.
        service = remote.get_service(
            model_identifier=ModelName("model_name"), published=False
        )
        assert service.model_id == "model_id"
        assert service.model_version_id == "1"


def test_get_service_by_model_id(remote):
    model_response = {
        "data": {
            "model": {
                "name": "model_name",
                "id": "model_id",
                "primary_version": {"id": "version_id"},
                "hostname": "hostname",
            }
        }
    }

    with requests_mock.Mocker() as m:
        m.post(_TEST_REMOTE_GRAPHQL_PATH, json=model_response)

        service = remote.get_service(model_identifier=ModelId("model_id"))
        assert service.model_id == "model_id"
        assert service.model_version_id == "version_id"


def test_get_service_by_model_id_no_model(remote):
    model_response = {"errors": [{"message": "error"}]}
    with requests_mock.Mocker() as m:
        m.post(_TEST_REMOTE_GRAPHQL_PATH, json=model_response)
        with pytest.raises(RemoteError):
            remote.get_service(model_identifier=ModelId("model_id"))


def test_push_raised_value_error_when_deployment_name_and_not_publish(
    custom_model_truss_dir_with_pre_and_post, remote
):
    model_response = {
        "data": {
            "model": {
                "name": "model_name",
                "id": "model_id",
                "primary_version": {"id": "version_id"},
            }
        }
    }
    with requests_mock.Mocker() as m:
        m.post(_TEST_REMOTE_GRAPHQL_PATH, json=model_response)
        th = TrussHandle(custom_model_truss_dir_with_pre_and_post)

        with pytest.raises(
            ValueError,
            match="Deployment name cannot be used for development deployment",
        ):
            remote.push(
                th,
                "model_name",
                th.truss_dir,
                publish=False,
                promote=False,
                preserve_previous_prod_deployment=False,
                deployment_name="dep_name",
            )


def test_push_raised_value_error_when_deployment_name_is_not_valid(
    custom_model_truss_dir_with_pre_and_post, remote
):
    model_response = {
        "data": {
            "model": {
                "name": "model_name",
                "id": "model_id",
                "primary_version": {"id": "version_id"},
            }
        }
    }
    with requests_mock.Mocker() as m:
        m.post(_TEST_REMOTE_GRAPHQL_PATH, json=model_response)
        th = TrussHandle(custom_model_truss_dir_with_pre_and_post)

        with pytest.raises(
            ValueError,
            match="Deployment name must only contain alphanumeric, -, _ and . characters",
        ):
            remote.push(
                th,
                "model_name",
                th.truss_dir,
                publish=True,
                promote=False,
                preserve_previous_prod_deployment=False,
                deployment_name="dep//name",
            )


def test_push_raised_value_error_when_keep_previous_prod_settings_and_not_promote(
    custom_model_truss_dir_with_pre_and_post, remote
):
    model_response = {
        "data": {
            "model": {
                "name": "model_name",
                "id": "model_id",
                "primary_version": {"id": "version_id"},
            }
        }
    }
    with requests_mock.Mocker() as m:
        m.post(_TEST_REMOTE_GRAPHQL_PATH, json=model_response)
        th = TrussHandle(custom_model_truss_dir_with_pre_and_post)

        with pytest.raises(
            ValueError,
            match="preserve-previous-production-deployment can only be used with the '--promote' option",
        ):
            remote.push(
                th,
                "model_name",
                th.truss_dir,
                publish=False,
                promote=False,
                preserve_previous_prod_deployment=True,
            )


@pytest.mark.parametrize("deploy_timeout_minutes", [9, 1441])
def test_push_raised_value_error_when_deploy_timeout_minutes_is_invalid(
    deploy_timeout_minutes, custom_model_truss_dir_with_pre_and_post, remote
):
    th = TrussHandle(custom_model_truss_dir_with_pre_and_post)

    with pytest.raises(
        ValueError,
        match="deploy-timeout-minutes must be between 10 minutes and 1440 minutes \(24 hours\)",
    ):
        remote.push(
            th,
            "model_name",
            th.truss_dir,
            publish=True,
            promote=False,
            preserve_previous_prod_deployment=False,
            deployment_name="dep_name",
            deploy_timeout_minutes=deploy_timeout_minutes,
        )


def test_create_chain_with_no_publish(remote):
    mock_deploy_response = {
        "chain_deployment": {
            "id": "new-chain-deployment-id",
            "chain": {"id": "new-chain-id", "hostname": "hostname"},
        }
    }

    with (
        mock.patch.object(remote.api, "get_chains", return_value=[]) as mock_get_chains,
        mock.patch.object(
            remote.api, "deploy_chain_atomic", return_value=mock_deploy_response
        ) as mock_deploy,
    ):
        deployment_handle = create_chain_atomic(
            api=remote.api,
            chain_name="draft_chain",
            entrypoint=ChainletDataAtomic(
                name="chainlet-1",
                oracle=OracleData(
                    model_name="model-1",
                    s3_key="s3-key-1",
                    encoded_config_str="encoded-config-str-1",
                ),
            ),
            dependencies=[],
            truss_user_env=b10_types.TrussUserEnv.collect(),
            is_draft=True,
            environment=None,
        )

        mock_get_chains.assert_called_once()
        mock_deploy.assert_called_once()

        call_kwargs = mock_deploy.call_args.kwargs
        assert call_kwargs["chain_name"] == "draft_chain"
        assert call_kwargs.get("is_draft") is True
        assert call_kwargs.get("deploy_timeout_minutes") is None

        assert deployment_handle.chain_id == "new-chain-id"
        assert deployment_handle.chain_deployment_id == "new-chain-deployment-id"


def test_create_chain_no_existing_chain(remote):
    mock_deploy_response = {
        "chain_deployment": {
            "id": "new-chain-deployment-id",
            "chain": {"id": "new-chain-id", "hostname": "hostname"},
        }
    }

    with (
        mock.patch.object(remote.api, "get_chains", return_value=[]) as mock_get_chains,
        mock.patch.object(
            remote.api, "deploy_chain_atomic", return_value=mock_deploy_response
        ) as mock_deploy,
    ):
        deployment_handle = create_chain_atomic(
            api=remote.api,
            chain_name="new_chain",
            entrypoint=ChainletDataAtomic(
                name="chainlet-1",
                oracle=OracleData(
                    model_name="model-1",
                    s3_key="s3-key-1",
                    encoded_config_str="encoded-config-str-1",
                ),
            ),
            dependencies=[],
            truss_user_env=b10_types.TrussUserEnv.collect(),
            is_draft=False,
            environment=None,
        )

        mock_get_chains.assert_called_once()
        mock_deploy.assert_called_once()

        call_kwargs = mock_deploy.call_args.kwargs
        assert call_kwargs["chain_name"] == "new_chain"
        assert call_kwargs.get("is_draft") is not True
        assert call_kwargs.get("deploy_timeout_minutes") is None

        assert deployment_handle.chain_id == "new-chain-id"
        assert deployment_handle.chain_deployment_id == "new-chain-deployment-id"


def test_create_chain_with_deployment_name(remote):
    with requests_mock.Mocker() as m:
        m.post(
            _TEST_REMOTE_GRAPHQL_PATH,
            [
                {"json": {"data": {"chains": []}}},
                {
                    "json": {
                        "data": {
                            "deploy_chain_atomic": {
                                "chain_deployment": {
                                    "id": "new-chain-deployment-id",
                                    "chain": {
                                        "id": "new-chain-id",
                                        "hostname": "hostname",
                                    },
                                }
                            }
                        }
                    }
                },
            ],
        )

        deployment_name = "chain-deployment"
        create_chain_atomic(
            api=remote.api,
            chain_name="new_chain",
            entrypoint=ChainletDataAtomic(
                name="chainlet-1",
                oracle=OracleData(
                    model_name="model-1",
                    s3_key="s3-key-1",
                    encoded_config_str="encoded-config-str-1",
                ),
            ),
            dependencies=[],
            truss_user_env=b10_types.TrussUserEnv.collect(),
            is_draft=False,
            environment=None,
            deployment_name=deployment_name,
        )

        create_chain_graphql_request = m.request_history[1]

        assert (
            'deployment_name: "chain-deployment"'
            in create_chain_graphql_request.json()["query"]
        )


def test_create_chain_with_existing_chain_promote_to_environment_publish_false(remote):
    mock_deploy_response = {
        "chain_deployment": {
            "id": "new-chain-deployment-id",
            "chain": {"id": "new-chain-id", "hostname": "hostname"},
        }
    }

    with (
        mock.patch.object(
            remote.api,
            "get_chains",
            return_value=[{"id": "old-chain-id", "name": "old_chain"}],
        ) as mock_get_chains,
        mock.patch.object(
            remote.api, "deploy_chain_atomic", return_value=mock_deploy_response
        ) as mock_deploy,
    ):
        deployment_handle = create_chain_atomic(
            api=remote.api,
            chain_name="old_chain",
            entrypoint=ChainletDataAtomic(
                name="chainlet-1",
                oracle=OracleData(
                    model_name="model-1",
                    s3_key="s3-key-1",
                    encoded_config_str="encoded-config-str-1",
                ),
            ),
            dependencies=[],
            truss_user_env=b10_types.TrussUserEnv.collect(),
            is_draft=True,
            environment="production",
        )

        mock_get_chains.assert_called_once()
        mock_deploy.assert_called_once()

        call_kwargs = mock_deploy.call_args.kwargs
        assert call_kwargs["chain_id"] == "old-chain-id"
        assert call_kwargs["environment"] == "production"
        assert call_kwargs.get("is_draft") is not True
        assert call_kwargs.get("deploy_timeout_minutes") is None

        assert deployment_handle.chain_id == "new-chain-id"
        assert deployment_handle.chain_deployment_id == "new-chain-deployment-id"


def test_create_chain_existing_chain_publish_true_no_promotion(remote):
    mock_deploy_response = {
        "chain_deployment": {
            "id": "new-chain-deployment-id",
            "chain": {"id": "new-chain-id", "hostname": "hostname"},
        }
    }

    with (
        mock.patch.object(
            remote.api,
            "get_chains",
            return_value=[{"id": "old-chain-id", "name": "old_chain"}],
        ) as mock_get_chains,
        mock.patch.object(
            remote.api, "deploy_chain_atomic", return_value=mock_deploy_response
        ) as mock_deploy,
    ):
        deployment_handle = create_chain_atomic(
            api=remote.api,
            chain_name="old_chain",
            entrypoint=ChainletDataAtomic(
                name="chainlet-1",
                oracle=OracleData(
                    model_name="model-1",
                    s3_key="s3-key-1",
                    encoded_config_str="encoded-config-str-1",
                ),
            ),
            dependencies=[],
            truss_user_env=b10_types.TrussUserEnv.collect(),
            is_draft=False,
            environment=None,
        )

        mock_get_chains.assert_called_once()
        mock_deploy.assert_called_once()

        call_kwargs = mock_deploy.call_args.kwargs
        assert call_kwargs["chain_id"] == "old-chain-id"
        assert call_kwargs.get("is_draft") is not True
        assert call_kwargs.get("deploy_timeout_minutes") is None

        assert deployment_handle.chain_id == "new-chain-id"
        assert deployment_handle.chain_deployment_id == "new-chain-deployment-id"


@pytest.mark.parametrize("publish", [True, False])
def test_push_raised_value_error_when_disable_truss_download_for_existing_model(
    publish, custom_model_truss_dir_with_pre_and_post, remote
):
    models_response = {
        "data": {
            "models": [
                {
                    "id": "model_id",
                    "name": "model_name",
                    "team": {"id": "team_id", "name": "Team Name"},
                    "versions": [],
                }
            ]
        }
    }
    validation_response = {
        "data": {"truss_validation": {"success": True, "details": "{}"}}
    }

    def response_callback(request, context):
        query = request.json().get("query", "")
        if "models(" in query:
            return models_response
        elif "truss_validation" in query:
            return validation_response
        return {"data": {}}

    with requests_mock.Mocker() as m:
        m.post(_TEST_REMOTE_GRAPHQL_PATH, json=response_callback)
        th = TrussHandle(custom_model_truss_dir_with_pre_and_post)

        with pytest.raises(
            ValueError, match="disable-truss-download can only be used for new models"
        ):
            remote.push(
                th,
                "model_name",
                th.truss_dir,
                publish=publish,
                disable_truss_download=True,
            )


def test_push_raised_validation_error_for_extra_fields(tmp_path, remote):
    config_file = tmp_path / "config.yaml"
    config_file.write_text("""
    model_name: Hello
    extra_field: 123
    who_am_i: 0.2
    """)
    th = TrussHandle(tmp_path)
    model_response = {
        "data": {
            "model": {
                "name": "model_name",
                "id": "model_id",
                "primary_version": {"id": "version_id"},
            }
        }
    }
    with requests_mock.Mocker() as m:
        m.post(_TEST_REMOTE_GRAPHQL_PATH, json=model_response)
        with pytest.raises(
            pydantic.ValidationError,
            match="Extra fields not allowed: \[extra_field, who_am_i\]",
        ):
            remote.push(th, "model_name", th.truss_dir)


@pytest.mark.parametrize(
    ("is_disaggregated", "resource_config", "expected_resource_config"),
    [
        (False, None, None),
        (True, None, None),
        (True, {"use_rdma": True}, {"use_rdma": True}),
        (True, {"use_rdma": False}, {"use_rdma": False}),
        (True, {"preferences": ["infiniband"]}, {"preferences": ["infiniband"]}),
        (
            True,
            {"use_rdma": True, "preferences": ["infiniband"]},
            {"use_rdma": True, "preferences": ["infiniband"]},
        ),
    ],
)
def test_push_uses_bis_llm_service_for_bis_llm(
    remote,
    mock_upload_truss,
    mock_truss_handle,
    is_disaggregated,
    resource_config,
    expected_resource_config,
):
    mock_truss_handle.spec.config.bis_llm = BISLLM(
        config={"model": "test-llm", "is_disaggregated": is_disaggregated}, version="v1"
    )
    mock_truss_handle.spec.config.environment_variables = {"HF_TOKEN": "secret"}
    mock_truss_handle.spec.config.model_metadata = {
        "example_model_input": {"model": "test-llm", "messages": []}
    }
    if resource_config is not None:
        mock_truss_handle.spec.config.resources.fabric = (
            FabricRequirement.model_validate(resource_config)
        )
    mock_truss_handle.spec.config.weights = Weights(
        [
            WeightsSource(source="hf://model-1", mount_location="/models/base"),
            WeightsSource(source="hf://model-2", mount_location="/models/adapter"),
        ]
    )

    bis_llm_handle = mock.Mock(
        version_id="bis-llm-deployment-id",
        model_id="bis-llm-model-id",
        hostname="hostname",
        instance_type_name=None,
    )

    with patch(
        "truss.remote.baseten.remote.exists_model", return_value="bis-llm-model-id"
    ):
        with patch(
            "truss.remote.baseten.remote.validate_truss_config_against_backend"
        ) as mock_validate_backend:
            with patch(
                "truss.remote.baseten.remote.create_bis_llm_service",
                return_value=bis_llm_handle,
            ) as mock_create_bis_llm_service:
                with patch(
                    "truss.remote.baseten.remote.create_truss_service"
                ) as mock_create_truss_service:
                    service = remote.push(
                        mock_truss_handle,
                        "model_name",
                        mock_truss_handle.truss_dir,
                        publish=True,
                        labels={"git_sha": "abc123", "environment": "production"},
                        deployment_name="v2",
                    )

    mock_validate_backend.assert_not_called()
    mock_upload_truss.assert_called_once()
    mock_create_truss_service.assert_not_called()
    mock_create_bis_llm_service.assert_called_once()
    _, kwargs = mock_create_bis_llm_service.call_args
    assert kwargs["model_id"] == "bis-llm-model-id"
    assert kwargs["team_id"] is None
    assert kwargs["body"]["llm_config"] == {
        "model": "test-llm",
        "is_disaggregated": is_disaggregated,
    }
    assert kwargs["body"]["llm_version"] == "v1"
    assert kwargs["body"]["weights"] == [
        {"source": "hf://model-1", "mount_location": "/models/base"},
        {"source": "hf://model-2", "mount_location": "/models/adapter"},
    ]
    assert kwargs["body"]["environment_variables"] == {"HF_TOKEN": "secret"}
    assert kwargs["body"]["model_metadata"] == {
        "example_model_input": {"model": "test-llm", "messages": []}
    }
    assert kwargs["body"]["metadata"] == {
        "git_sha": "abc123",
        "environment": "production",
    }
    assert isinstance(kwargs["body"]["resources"], dict)
    if expected_resource_config is None:
        assert "fabric" not in kwargs["body"]["resources"]
    else:
        assert kwargs["body"]["resources"]["fabric"] == expected_resource_config
    assert kwargs["body"]["deployment_name"] == "v2"
    assert "name" not in kwargs["body"]
    assert service.model_id == "bis-llm-model-id"
    assert service.model_version_id == "bis-llm-deployment-id"
    assert service._url_config == URLConfig.BIS_LLM


@pytest.mark.parametrize(
    ("egress_restrictions", "expected"),
    [
        (
            EgressRestrictions(
                fqdn_allow_list=["*.example.com"],
                ip_allow_list=["1.1.1.1", "8.8.8.0/24"],
            ),
            {
                "fqdn_allow_list": ["*.example.com"],
                "ip_allow_list": ["1.1.1.1", "8.8.8.0/24"],
            },
        ),
        (
            EgressRestrictions(ip_allow_list=["1.1.1.1/32"]),
            {"ip_allow_list": ["1.1.1.1/32"]},
        ),
        # An empty block is the BIS opt-in, so it must reach the server, not be dropped.
        (EgressRestrictions(), {}),
    ],
)
def test_prepare_bis_llm_request_body_forwards_egress_restrictions(
    remote, egress_restrictions, expected
):
    config = TrussConfig(
        bis_llm=BISLLM(config={"model": "test-llm"}),
        runtime=Runtime(egress_restrictions=egress_restrictions),
    )

    body = remote._prepare_bis_llm_request_body(
        config=config,
        model_name="model_name",
        model_id=None,
        labels=None,
        deployment_name=None,
    )

    assert body["egress_restrictions"] == expected


@pytest.mark.parametrize(
    "secrets_config, expected",
    [
        (
            {"runtime_secrets": ["openai_api_key"]},
            {"runtime_secrets": ["openai_api_key"]},
        ),
        ({"runtime_secrets": []}, {"runtime_secrets": []}),
        ({"secrets": ["openai_api_key"]}, {"secrets": {"openai_api_key": None}}),
        ({}, {}),
    ],
)
def test_prepare_bis_llm_request_body_forwards_secret_names(
    remote, secrets_config, expected
):
    config = TrussConfig(bis_llm=BISLLM(config={"model": "test-llm"}), **secrets_config)

    body = remote._prepare_bis_llm_request_body(
        config=config,
        model_name="model_name",
        model_id=None,
        labels=None,
        deployment_name=None,
    )

    assert {
        key: body[key] for key in ("secrets", "runtime_secrets") if key in body
    } == expected


@pytest.mark.parametrize("disable_scraping", [False, True])
def test_prepare_bis_llm_request_body_forwards_disable_scraping(
    remote, disable_scraping
):
    config = TrussConfig(
        bis_llm=BISLLM(config={"model": "test-llm"}),
        metrics_endpoint=MetricsEndpoint(disable_scraping=disable_scraping),
    )

    body = remote._prepare_bis_llm_request_body(
        config=config,
        model_name="model_name",
        model_id=None,
        labels=None,
        deployment_name=None,
    )

    assert body.get("metrics_endpoint") == (
        {"disable_scraping": True} if disable_scraping else None
    )


@pytest.mark.parametrize(
    "secrets",
    [
        {"DOCKER_REGISTRY_https://index.docker.io/v1/": "a-default-value"},
        ["DOCKER_REGISTRY_https://index.docker.io/v1/"],
    ],
)
def test_prepare_bis_llm_request_body_forwards_secret_names_without_values(
    remote, secrets
):
    config = TrussConfig(bis_llm=BISLLM(config={"model": "test-llm"}), secrets=secrets)

    body = remote._prepare_bis_llm_request_body(
        config=config,
        model_name="model_name",
        model_id=None,
        labels=None,
        deployment_name=None,
    )

    assert body["secrets"] == {"DOCKER_REGISTRY_https://index.docker.io/v1/": None}


def test_prepare_bis_llm_request_body_omits_secrets_when_none_declared(remote):
    config = TrussConfig(bis_llm=BISLLM(config={"model": "test-llm"}))

    body = remote._prepare_bis_llm_request_body(
        config=config,
        model_name="model_name",
        model_id=None,
        labels=None,
        deployment_name=None,
    )

    assert "secrets" not in body


def test_prepare_bis_llm_request_body_omits_unset_egress_restrictions(remote):
    config = TrussConfig(bis_llm=BISLLM(config={"model": "test-llm"}))

    body = remote._prepare_bis_llm_request_body(
        config=config,
        model_name="model_name",
        model_id=None,
        labels=None,
        deployment_name=None,
    )

    assert "egress_restrictions" not in body


_BDN_SOURCE = "bdn:weights/llama@b3:" + "a" * 64


@pytest.mark.parametrize(
    ("bdn", "expected"),
    [
        (
            {"mounts": [{"source": _BDN_SOURCE, "path": "/models/llama"}]},
            {
                "mounts": [
                    {
                        "source": _BDN_SOURCE,
                        "path": "/models/llama",
                        "include": [],
                        "exclude": [],
                    }
                ],
                "access": [],
                "hotload": {"enabled": False},
            },
        ),
        *(
            (
                {
                    "mounts": [
                        {
                            "source": "bdn:weights/llama:prod",
                            "path": "/models/llama",
                            "update_policy": policy,
                        }
                    ]
                },
                {
                    "mounts": [
                        {
                            "source": "bdn:weights/llama:prod",
                            "path": "/models/llama",
                            "include": [],
                            "exclude": [],
                            **({"update_policy": policy} if policy == "watch" else {}),
                        }
                    ],
                    "access": [],
                    "hotload": {"enabled": False},
                },
            )
            for policy in ("pinned", "watch")
        ),
        (
            {"hotload": {"enabled": True}},
            {"mounts": [], "access": [], "hotload": {"enabled": True}},
        ),
        ({}, {"mounts": [], "access": [], "hotload": {"enabled": False}}),
    ],
)
def test_prepare_bis_llm_request_body_forwards_bdn(remote, bdn, expected):
    config = TrussConfig.model_validate(
        {"bis_llm": {"config": {"model": "test-llm"}}, "bdn": bdn}
    )

    body = remote._prepare_bis_llm_request_body(
        config=config,
        model_name="model_name",
        model_id=None,
        labels=None,
        deployment_name=None,
    )

    assert body["bdn"] == expected


@pytest.mark.parametrize(
    ("resource_config", "expected_resource_config"),
    [
        ({"use_rdma": True}, {"use_rdma": True}),
        ({"use_rdma": False}, {"use_rdma": False}),
        ({"preferences": ["infiniband"]}, {"preferences": ["infiniband"]}),
        (
            {"use_rdma": True, "preferences": ["infiniband"]},
            {"use_rdma": True, "preferences": ["infiniband"]},
        ),
    ],
)
def test_push_forwards_fabric_requirement_for_non_bis_deployments(
    remote,
    mock_baseten_requests,
    mock_upload_truss,
    mock_create_truss_service,
    mock_truss_handle,
    resource_config,
    expected_resource_config,
):
    mock_truss_handle.spec.config.resources.fabric = FabricRequirement.model_validate(
        resource_config
    )

    remote.push(
        mock_truss_handle, "model_name", mock_truss_handle.truss_dir, publish=True
    )

    _, kwargs = mock_create_truss_service.call_args
    config = json.loads(base64.b64decode(kwargs["config"]))
    assert config["resources"]["fabric"] == expected_resource_config


@pytest.mark.parametrize(
    "extra_kwargs,error_message",
    [
        (
            {"publish": False},
            "Development deployment is not supported for BIS LLM models.",
        ),
        ({"promote": True}, "Promotion is not supported for BIS LLM models "),
        (
            {"environment": "staging"},
            "Environment is not supported for BIS LLM models.",
        ),
        (
            {"preserve_previous_prod_deployment": True},
            "Preserve previous production deployment is not supported for BIS LLM models.",
        ),
        (
            {"disable_truss_download": True},
            "Disable truss download is not supported for BIS LLM models.",
        ),
        (
            {"origin": b10_types.ModelOrigin.BASETEN},
            "Origin is not supported for BIS LLM models.",
        ),
        (
            {"deploy_timeout_minutes": 30},
            "Deploy timeout minutes is not supported for BIS LLM models.",
        ),
    ],
)
def test_push_bis_llm_rejects_disallowed_options(
    remote, mock_truss_handle, extra_kwargs, error_message
):
    mock_truss_handle.spec.config.bis_llm = BISLLM(config={"model": "x"})
    kwargs = {"publish": True, **extra_kwargs}
    with pytest.raises(ValueError, match=re.escape(error_message)):
        remote.push(
            mock_truss_handle, "model_name", mock_truss_handle.truss_dir, **kwargs
        )


@pytest.mark.parametrize(
    "metrics_endpoint",
    [
        MetricsEndpoint(port=8002),
        MetricsEndpoint(path="/metrics", disable_scraping=True),
    ],
)
def test_push_bis_llm_rejects_metrics_endpoint_port_and_path(
    remote, mock_truss_handle, metrics_endpoint
):
    mock_truss_handle.spec.config.bis_llm = BISLLM(config={"model": "x"})
    mock_truss_handle.spec.config.metrics_endpoint = metrics_endpoint
    with pytest.raises(
        ValueError, match="Only metrics_endpoint.disable_scraping can be set"
    ):
        remote.push(
            mock_truss_handle, "model_name", mock_truss_handle.truss_dir, publish=True
        )


@pytest.mark.parametrize(
    "training_checkpoints",
    [
        CheckpointList(
            artifact_references=[
                TrainingArtifactReference(
                    training_job_id="job123", paths=["checkpoint-10/*"]
                )
            ]
        ),
        CheckpointList(loops_checkpoint_ids=["loops-checkpoint-id"]),
        # `checkpoints` is not a declared field; the config model keeps it as an extra.
        CheckpointList.model_validate(
            {"checkpoints": [{"training_job_id": "job123", "id": "checkpoint-10"}]}
        ),
    ],
)
def test_push_bis_llm_rejects_training_checkpoints(
    remote, mock_upload_truss, mock_truss_handle, training_checkpoints
):
    mock_truss_handle.spec.config.bis_llm = BISLLM(config={"model": "x"})
    mock_truss_handle.spec.config.training_checkpoints = training_checkpoints

    with patch("truss.remote.baseten.remote.exists_model") as mock_exists_model:
        with pytest.raises(
            ValueError,
            match=re.escape(
                "training_checkpoints is not supported for BIS-LLM models. "
                "Use weights instead."
            ),
        ):
            remote.push(
                mock_truss_handle,
                "model_name",
                mock_truss_handle.truss_dir,
                publish=True,
            )

    mock_exists_model.assert_not_called()
    mock_upload_truss.assert_not_called()


@pytest.mark.parametrize("training_checkpoints", [None, CheckpointList()])
def test_push_bis_llm_allows_empty_training_checkpoints(
    remote, mock_upload_truss, mock_truss_handle, training_checkpoints
):
    mock_truss_handle.spec.config.bis_llm = BISLLM(config={"model": "x"})
    mock_truss_handle.spec.config.training_checkpoints = training_checkpoints
    bis_llm_handle = mock.Mock(
        version_id="bis-llm-deployment-id",
        model_id="bis-llm-model-id",
        hostname="hostname",
        instance_type_name=None,
    )

    with patch(
        "truss.remote.baseten.remote.exists_model", return_value="bis-llm-model-id"
    ):
        with patch(
            "truss.remote.baseten.remote.create_bis_llm_service",
            return_value=bis_llm_handle,
        ) as mock_create_bis_llm_service:
            remote.push(
                mock_truss_handle,
                "model_name",
                mock_truss_handle.truss_dir,
                publish=True,
            )

    mock_create_bis_llm_service.assert_called_once()


def test_push_passes_deploy_timeout_minutes_to_create_truss_service(
    custom_model_truss_dir_with_pre_and_post,
    remote,
    mock_baseten_requests,
    mock_upload_truss,
    mock_create_truss_service,
    mock_truss_handle,
):
    remote.push(
        mock_truss_handle,
        "model_name",
        mock_truss_handle.truss_dir,
        publish=True,
        deploy_timeout_minutes=450,
    )

    mock_create_truss_service.assert_called_once()
    _, kwargs = mock_create_truss_service.call_args
    assert kwargs["deploy_timeout_minutes"] == 450


def test_push_passes_none_deploy_timeout_minutes_when_not_specified(
    custom_model_truss_dir_with_pre_and_post,
    remote,
    mock_baseten_requests,
    mock_upload_truss,
    mock_create_truss_service,
    mock_truss_handle,
):
    remote.push(
        mock_truss_handle, "model_name", mock_truss_handle.truss_dir, publish=True
    )

    mock_create_truss_service.assert_called_once()
    _, kwargs = mock_create_truss_service.call_args
    assert kwargs.get("deploy_timeout_minutes") is None


def test_push_propagates_raw_config_bytes(
    custom_model_truss_dir_with_pre_and_post,
    remote,
    mock_baseten_requests,
    mock_upload_truss,
    mock_create_truss_service,
    mock_truss_handle,
):
    expected = mock_truss_handle.spec.config_path.read_bytes()

    remote.push(
        mock_truss_handle, "model_name", mock_truss_handle.truss_dir, publish=True
    )

    mock_create_truss_service.assert_called_once()
    _, kwargs = mock_create_truss_service.call_args
    assert kwargs["raw_config"] == expected


def test_push_drops_oversize_raw_config(
    custom_model_truss_dir_with_pre_and_post,
    remote,
    mock_baseten_requests,
    mock_upload_truss,
    mock_create_truss_service,
    mock_truss_handle,
    monkeypatch,
    caplog,
):
    monkeypatch.setattr("truss.remote.baseten.remote.RAW_CONFIG_MAX_BYTES", 1)
    with caplog.at_level("WARNING"):
        remote.push(
            mock_truss_handle, "model_name", mock_truss_handle.truss_dir, publish=True
        )

    mock_create_truss_service.assert_called_once()
    _, kwargs = mock_create_truss_service.call_args
    assert kwargs["raw_config"] is None
    assert any("exceeds" in record.message for record in caplog.records)


def test_push_integration_deploy_timeout_minutes_propagated(
    custom_model_truss_dir_with_pre_and_post,
    remote,
    mock_baseten_requests,
    mock_upload_truss,
    mock_create_truss_service,
    mock_truss_handle,
):
    remote.push(
        mock_truss_handle,
        "model_name",
        mock_truss_handle.truss_dir,
        publish=True,
        environment="staging",
        deploy_timeout_minutes=750,
    )

    mock_create_truss_service.assert_called_once()
    _, kwargs = mock_create_truss_service.call_args
    assert kwargs["deploy_timeout_minutes"] == 750
    assert kwargs["environment"] == "staging"


def test_api_push_integration_deploy_timeout_minutes_propagated(
    custom_model_truss_dir_with_pre_and_post,
    mock_remote_factory,
    temp_trussrc_dir,
    mock_available_config_names,
    mock_truss_handle,
):
    from truss.api import push

    push(
        str(mock_truss_handle.truss_dir),
        remote="baseten",
        model_name="test_model",
        deploy_timeout_minutes=1200,
    )

    # Verify the remote.push was called with deploy_timeout_minutes
    mock_remote_factory.push.assert_called_once()
    _, push_kwargs = mock_remote_factory.push.call_args
    assert push_kwargs.get("deploy_timeout_minutes") == 1200


def test_api_push_integration_labels_propagated(
    custom_model_truss_dir_with_pre_and_post,
    mock_remote_factory,
    temp_trussrc_dir,
    mock_available_config_names,
    mock_truss_handle,
):
    from truss.api import push

    labels = {"team": "ml", "run_id": 123, "flags": {"fast": True}}
    push(
        str(mock_truss_handle.truss_dir),
        remote="baseten",
        model_name="test_model",
        labels=labels,
    )

    mock_remote_factory.push.assert_called_once()
    _, push_kwargs = mock_remote_factory.push.call_args
    assert push_kwargs.get("labels") == labels


def _make_baseten_remote_mock(teams, models=None):
    """Helper to create a mock BasetenRemote with teams and optional models."""
    from truss.remote.baseten.remote import BasetenRemote

    mock_remote = MagicMock(spec=BasetenRemote)
    mock_service = MagicMock()
    mock_service.model_id = "model_id"
    mock_service.model_version_id = "version_id"
    mock_remote.push.return_value = mock_service
    mock_remote.api.get_teams.return_value = teams
    mock_remote.api.models.return_value = {"models": models or []}
    return mock_remote


def test_api_push_team_resolved_and_passed(
    custom_model_truss_dir_with_pre_and_post,
    temp_trussrc_dir,
    mock_available_config_names,
    mock_truss_handle,
):
    from truss.api import push
    from truss.remote.baseten.custom_types import TeamType

    mock_remote = _make_baseten_remote_mock(
        teams={
            "my-team": TeamType(id="team_123", name="my-team", default=True),
            "other-team": TeamType(id="team_456", name="other-team", default=False),
        }
    )

    with patch("truss.api.RemoteFactory.create", return_value=mock_remote):
        push(
            str(mock_truss_handle.truss_dir),
            remote="baseten",
            model_name="test_model",
            team="my-team",
        )

    mock_remote.api.get_teams.assert_called_once()
    mock_remote.push.assert_called_once()
    _, push_kwargs = mock_remote.push.call_args
    assert push_kwargs.get("team_id") == "team_123"


def test_api_push_invalid_team_raises_error(
    custom_model_truss_dir_with_pre_and_post,
    temp_trussrc_dir,
    mock_available_config_names,
    mock_truss_handle,
):
    from truss.api import push
    from truss.remote.baseten.custom_types import TeamType

    mock_remote = _make_baseten_remote_mock(
        teams={"my-team": TeamType(id="team_123", name="my-team", default=True)}
    )

    with patch("truss.api.RemoteFactory.create", return_value=mock_remote):
        with pytest.raises(ValueError, match="Team 'nonexistent' does not exist"):
            push(
                str(mock_truss_handle.truss_dir),
                remote="baseten",
                model_name="test_model",
                team="nonexistent",
            )


def test_api_push_single_team_auto_resolved(
    custom_model_truss_dir_with_pre_and_post,
    temp_trussrc_dir,
    mock_available_config_names,
    mock_truss_handle,
):
    from truss.api import push
    from truss.remote.baseten.custom_types import TeamType

    mock_remote = _make_baseten_remote_mock(
        teams={"only-team": TeamType(id="team_789", name="only-team", default=True)}
    )

    with patch("truss.api.RemoteFactory.create", return_value=mock_remote):
        push(
            str(mock_truss_handle.truss_dir), remote="baseten", model_name="test_model"
        )

    mock_remote.push.assert_called_once()
    _, push_kwargs = mock_remote.push.call_args
    assert push_kwargs.get("team_id") == "team_789"


def test_api_push_multiple_teams_no_team_raises_error(
    custom_model_truss_dir_with_pre_and_post,
    temp_trussrc_dir,
    mock_available_config_names,
    mock_truss_handle,
):
    from truss.api import push
    from truss.remote.baseten.custom_types import TeamType

    mock_remote = _make_baseten_remote_mock(
        teams={
            "team-a": TeamType(id="team_a", name="team-a", default=True),
            "team-b": TeamType(id="team_b", name="team-b", default=False),
        }
    )

    with patch("truss.api.RemoteFactory.create", return_value=mock_remote):
        with pytest.raises(ValueError, match="Multiple teams available"):
            push(
                str(mock_truss_handle.truss_dir),
                remote="baseten",
                model_name="new_model",
            )


def test_api_push_existing_model_auto_resolves_team(
    custom_model_truss_dir_with_pre_and_post,
    temp_trussrc_dir,
    mock_available_config_names,
    mock_truss_handle,
):
    from truss.api import push
    from truss.remote.baseten.custom_types import TeamType

    mock_remote = _make_baseten_remote_mock(
        teams={
            "team-a": TeamType(id="team_a", name="team-a", default=True),
            "team-b": TeamType(id="team_b", name="team-b", default=False),
        },
        models=[{"name": "test_model", "team": {"id": "team_b", "name": "team-b"}}],
    )

    with patch("truss.api.RemoteFactory.create", return_value=mock_remote):
        push(
            str(mock_truss_handle.truss_dir), remote="baseten", model_name="test_model"
        )

    mock_remote.push.assert_called_once()
    _, push_kwargs = mock_remote.push.call_args
    assert push_kwargs.get("team_id") == "team_b"


@patch(
    "truss.cli.resolvers.model_team_resolver.RemoteFactory.get_remote_team",
    return_value="team-b",
)
def test_api_push_falls_back_to_trussrc_team(
    mock_get_remote_team,
    custom_model_truss_dir_with_pre_and_post,
    temp_trussrc_dir,
    mock_available_config_names,
    mock_truss_handle,
):
    from truss.api import push
    from truss.remote.baseten.custom_types import TeamType

    mock_remote = _make_baseten_remote_mock(
        teams={
            "team-a": TeamType(id="team_a", name="team-a", default=True),
            "team-b": TeamType(id="team_b", name="team-b", default=False),
        }
    )

    with patch("truss.api.RemoteFactory.create", return_value=mock_remote):
        push(
            str(mock_truss_handle.truss_dir), remote="baseten", model_name="test_model"
        )

    mock_get_remote_team.assert_called_once_with("baseten")
    mock_remote.push.assert_called_once()
    _, push_kwargs = mock_remote.push.call_args
    assert push_kwargs.get("team_id") == "team_b"


def test_api_push_model_in_multiple_teams_raises_error(
    custom_model_truss_dir_with_pre_and_post,
    temp_trussrc_dir,
    mock_available_config_names,
    mock_truss_handle,
):
    from truss.api import push
    from truss.remote.baseten.custom_types import TeamType

    mock_remote = _make_baseten_remote_mock(
        teams={
            "team-a": TeamType(id="team_a", name="team-a", default=True),
            "team-b": TeamType(id="team_b", name="team-b", default=False),
        },
        models=[
            {"name": "test_model", "team": {"id": "team_a", "name": "team-a"}},
            {"name": "test_model", "team": {"id": "team_b", "name": "team-b"}},
        ],
    )

    with patch("truss.api.RemoteFactory.create", return_value=mock_remote):
        with pytest.raises(ValueError, match="Multiple teams available"):
            push(
                str(mock_truss_handle.truss_dir),
                remote="baseten",
                model_name="test_model",
            )


@patch("truss.remote.baseten.remote.time.sleep")
def test_retry_patch_succeeds_first_try(mock_sleep):
    console = MagicMock()
    error_console = MagicMock()
    patch_fn = MagicMock(return_value=PatchResult(PatchStatus.SUCCESS, "ok"))

    retry_patch(patch_fn, console, error_console)

    patch_fn.assert_called_once()
    mock_sleep.assert_not_called()


@patch("truss.remote.baseten.remote.time.sleep")
def test_retry_patch_succeeds_after_failures(mock_sleep):
    console = MagicMock()
    error_console = MagicMock()
    patch_fn = MagicMock(
        side_effect=[
            PatchResult(PatchStatus.FAILED, "server down"),
            PatchResult(PatchStatus.FAILED, "server down"),
            PatchResult(PatchStatus.SUCCESS, "ok"),
        ]
    )

    retry_patch(patch_fn, console, error_console, max_retries=5, retry_delay_seconds=1)

    assert patch_fn.call_count == 3
    assert mock_sleep.call_count == 2


@patch("truss.remote.baseten.remote.time.sleep")
def test_retry_patch_exhausts_retries(mock_sleep):
    console = MagicMock()
    error_console = MagicMock()
    patch_fn = MagicMock(return_value=PatchResult(PatchStatus.FAILED, "server down"))

    with pytest.raises(SystemExit):
        retry_patch(
            patch_fn, console, error_console, max_retries=3, retry_delay_seconds=1
        )

    assert patch_fn.call_count == 3


@patch("truss.remote.baseten.remote.time.sleep")
def test_retry_patch_handles_none_result(mock_sleep):
    """Test file path case where _patch() returns None on exception."""
    console = MagicMock()
    error_console = MagicMock()
    patch_fn = MagicMock(side_effect=[None, PatchResult(PatchStatus.SUCCESS, "ok")])

    retry_patch(patch_fn, console, error_console, max_retries=5, retry_delay_seconds=1)

    assert patch_fn.call_count == 2
