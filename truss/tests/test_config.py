import re
import tempfile
from contextlib import nullcontext as does_not_raise
from pathlib import Path

import packaging.version
import pydantic
import pytest
import yaml

from truss.base import constants
from truss.base.trt_llm_config import TrussTRTLLMQuantizationType
from truss.base.truss_config import (
    DEFAULT_CPU,
    DEFAULT_MEMORY,
    Accelerator,
    AcceleratorSpec,
    BaseImage,
    BDNAccess,
    BDNAccessGrant,
    BDNConfig,
    BDNHotload,
    BDNUpdatePolicy,
    BDNVolumeMount,
    Build,
    CacheInternal,
    CheckpointList,
    DockerAuthSettings,
    DockerAuthType,
    DockerServer,
    EgressRestrictions,
    FabricRequirement,
    HTTPOptions,
    MetricsEndpoint,
    ModelCache,
    ModelRepo,
    ModelRepoCacheInternal,
    Resources,
    Runtime,
    TrainingArtifactReference,
    TransportKind,
    TrussConfig,
    WebsocketOptions,
    Weights,
    WeightsAuth,
    WeightsAuthMethod,
    WeightsSource,
    _map_to_supported_python_version,
)
from truss.truss_handle.truss_handle import TrussHandle


@pytest.mark.parametrize(
    "accelerator",
    [
        None,
        *(
            accelerator
            for accelerator in Accelerator
            if accelerator not in (Accelerator.TPU_V6E, Accelerator.TPU_V7)
        ),
    ],
)
def test_non_tpu_resources(accelerator):
    resources = Resources(accelerator=AcceleratorSpec(accelerator=accelerator))
    assert not resources.is_tpu
    assert resources.use_gpu == (accelerator is not None)
    assert "is_tpu" not in resources.model_dump()
    assert Resources.model_validate(resources.model_dump()) == resources


@pytest.mark.parametrize("accelerator, count", [("TPU_V6E", 8), ("TPU_V7", 4)])
def test_tpu_resources_roundtrip(accelerator, count):
    resources = Resources.model_validate({"accelerator": f"{accelerator}:{count}"})
    assert resources.is_tpu
    assert resources.use_gpu
    assert "is_tpu" not in resources.model_dump()
    assert resources.accelerator.count == count
    assert resources.model_dump()["accelerator"] == f"{accelerator}:{count}"
    assert Resources.model_validate(resources.model_dump()) == resources


@pytest.mark.parametrize("accelerator", ["TPU_V6E:0", "TPU_V6E:abc"])
def test_tpu_rejects_invalid_accelerator_count(accelerator):
    with pytest.raises(ValueError, match="Invalid count"):
        Resources.model_validate({"accelerator": accelerator})


def test_tpu_rejects_missing_custom_base_image():
    with pytest.raises(ValueError, match="custom base_image"):
        TrussConfig.model_validate({"resources": {"accelerator": "TPU_V6E:8"}})


def test_tpu_bei_does_not_require_custom_base_image():
    config = TrussConfig.model_validate(
        {
            "resources": {"accelerator": "TPU_V6E:8"},
            "bei": {
                "backend": "tpu",
                "configuration": [{"checkpoint": "BAAI/bge-small-en-v1.5"}],
            },
            "runtime": {
                "health_checks": {
                    "restart_threshold_seconds": 5,
                    "stop_traffic_threshold_seconds": 5,
                }
            },
        }
    )
    assert config.resources.is_tpu
    assert config.base_image is None


@pytest.mark.parametrize(
    "resource_settings", [{"node_count": 2}, {"fabric": {"use_rdma": True}}]
)
def test_tpu_node_and_fabric_settings_warn(resource_settings, caplog):
    config = TrussConfig.model_validate(
        {
            "resources": {"accelerator": "TPU_V6E:8", **resource_settings},
            "base_image": {"image": "example.com/tpu-runtime:preview"},
        }
    )
    resources = config.resources.model_dump()
    for key, value in resource_settings.items():
        if key == "fabric":
            for fabric_key, fabric_value in value.items():
                assert resources[key][fabric_key] == fabric_value
        else:
            assert resources[key] == value
    assert "Support is validated server side during deployment." in caplog.text


def test_tpu_rejects_nvidia_inference_engine(trtllm_config):
    trtllm_config["resources"]["accelerator"] = "TPU_V6E:8"
    trtllm_config["base_image"] = {"image": "example.com/tpu-runtime:preview"}
    with pytest.raises(ValueError, match="NVIDIA inference engines"):
        TrussConfig.model_validate(trtllm_config)


@pytest.mark.parametrize(
    "input_dict, expect_resources, output_dict",
    [
        (
            {},
            Resources(),
            {
                "cpu": DEFAULT_CPU,
                "memory": DEFAULT_MEMORY,
                "use_gpu": False,
                "accelerator": None,
            },
        ),
        (
            {"accelerator": None},
            Resources(),
            {
                "cpu": DEFAULT_CPU,
                "memory": DEFAULT_MEMORY,
                "use_gpu": False,
                "accelerator": None,
            },
        ),
        (
            {"accelerator": "V100"},
            Resources(
                accelerator=AcceleratorSpec(accelerator=Accelerator.V100, count=1)
            ),
            {
                "cpu": DEFAULT_CPU,
                "memory": DEFAULT_MEMORY,
                "use_gpu": True,
                "accelerator": "V100",
            },
        ),
        (
            {"accelerator": "T4:1"},
            Resources(accelerator=AcceleratorSpec(accelerator=Accelerator.T4, count=1)),
            {
                "cpu": DEFAULT_CPU,
                "memory": DEFAULT_MEMORY,
                "use_gpu": True,
                "accelerator": "T4",
            },
        ),
        (
            {"accelerator": "A10G:4"},
            Resources(
                accelerator=AcceleratorSpec(accelerator=Accelerator.A10G, count=4)
            ),
            {
                "cpu": DEFAULT_CPU,
                "memory": DEFAULT_MEMORY,
                "use_gpu": True,
                "accelerator": "A10G:4",
            },
        ),
        (
            {"node_count": 2},
            Resources(node_count=2),
            {
                "cpu": DEFAULT_CPU,
                "memory": DEFAULT_MEMORY,
                "use_gpu": False,
                "accelerator": None,
                "node_count": 2,
            },
        ),
    ],
)
def test_parse_resources(input_dict, expect_resources, output_dict):
    parsed_result = Resources.model_validate(input_dict)
    assert parsed_result == expect_resources
    assert parsed_result.to_dict(verbose=True) == output_dict


@pytest.mark.parametrize(
    "input_dict, expect_resources, output_dict",
    [
        (
            {"instance_type": "L4:8x32"},
            Resources(instance_type="L4:8x32"),
            {
                "cpu": DEFAULT_CPU,
                "memory": DEFAULT_MEMORY,
                "use_gpu": False,
                "accelerator": None,
                "instance_type": "L4:8x32",
            },
        ),
        (
            {"instance_type": "H100:8x80"},
            Resources(instance_type="H100:8x80"),
            {
                "cpu": DEFAULT_CPU,
                "memory": DEFAULT_MEMORY,
                "use_gpu": False,
                "accelerator": None,
                "instance_type": "H100:8x80",
            },
        ),
        (
            {"instance_type": "CPU:4x16"},
            Resources(instance_type="CPU:4x16"),
            {
                "cpu": DEFAULT_CPU,
                "memory": DEFAULT_MEMORY,
                "use_gpu": False,
                "accelerator": None,
                "instance_type": "CPU:4x16",
            },
        ),
    ],
)
def test_parse_resources_with_instance_type(input_dict, expect_resources, output_dict):
    parsed_result = Resources.model_validate(input_dict)
    assert parsed_result == expect_resources
    assert parsed_result.to_dict(verbose=True) == output_dict


def test_instance_type_not_serialized_when_none():
    """Test that instance_type is omitted from serialization when not set."""
    resources = Resources()
    result = resources.to_dict(verbose=True)
    assert "instance_type" not in result


def test_parse_resource_fabric_preferences():
    resources = Resources.model_validate({"fabric": {"preferences": ["infiniband"]}})

    assert resources.fabric is not None
    assert resources.fabric.preferences == ["infiniband"]
    assert resources.to_dict()["fabric"]["preferences"] == ["infiniband"]


@pytest.mark.parametrize("preferences", [[], ["roce"], ["infiniband", "infiniband"]])
def test_parse_resource_fabric_defers_preference_validation_to_server(preferences):
    resources = Resources.model_validate({"fabric": {"preferences": preferences}})

    assert resources.fabric is not None
    assert resources.fabric.preferences == preferences


@pytest.mark.parametrize("use_rdma", [True, False])
def test_parse_resource_use_rdma_preserves_explicit_value(use_rdma):
    resources = Resources.model_validate({"fabric": {"use_rdma": use_rdma}})

    assert resources.fabric is not None
    assert resources.fabric.use_rdma is use_rdma
    assert resources.to_dict()["fabric"]["use_rdma"] is use_rdma


def test_resource_fabric_not_serialized_when_unset():
    assert "fabric" not in Resources().to_dict(verbose=True)


@pytest.mark.parametrize(
    "fabric_requirement",
    [{"use_rdma": True}, {"use_rdma": False}, {"preferences": ["infiniband"]}],
)
@pytest.mark.parametrize(
    "bis_llm",
    [
        None,
        {"config": {"is_disaggregated": False}},
        {"config": {"is_disaggregated": True}},
    ],
)
def test_fabric_requirements_allow_all_deployment_types(fabric_requirement, bis_llm):
    config_dict = {"resources": {"fabric": fabric_requirement}}
    if bis_llm is not None:
        config_dict["bis_llm"] = bis_llm

    config = TrussConfig.model_validate(config_dict)

    assert config.resources.fabric == FabricRequirement.model_validate(
        fabric_requirement
    )


def test_use_rdma_true_and_fabric_preferences_can_be_combined():
    resources = Resources.model_validate(
        {"fabric": {"use_rdma": True, "preferences": ["infiniband"]}}
    )

    assert resources.fabric is not None
    assert resources.fabric.use_rdma is True
    assert resources.fabric.preferences == ["infiniband"]


@pytest.mark.parametrize(
    "cpu_spec, expected_valid",
    [
        (None, False),
        ("", False),
        ("1", True),
        ("1.5", True),
        ("1.5m", True),
        (1, False),
        ("1m", True),
        ("1M", False),
        ("M", False),
        ("M1", False),
    ],
)
def test_validate_cpu_spec(cpu_spec, expected_valid):
    if not expected_valid:
        with pytest.raises(pydantic.ValidationError):
            Resources(cpu=cpu_spec)
    else:
        Resources(cpu=cpu_spec)


@pytest.mark.parametrize(
    "mem_spec, expected_valid, memory_in_bytes",
    [
        (None, False, None),
        (1, False, None),
        ("1m", False, None),
        ("1k", True, 10**3),
        ("512k", True, 512 * 10**3),
        ("512M", True, 512 * 10**6),
        ("1.5Gi", True, 1.5 * 1024**3),
        ("abc", False, None),
        ("1024", True, 1024),
    ],
)
def test_validate_mem_spec(mem_spec, expected_valid, memory_in_bytes):
    if not expected_valid:
        with pytest.raises(pydantic.ValidationError):
            Resources(memory=mem_spec)
    else:
        assert memory_in_bytes == Resources(memory=mem_spec).memory_in_bytes


@pytest.mark.parametrize(
    "input_str, expected_acc",
    [
        # ("", AcceleratorSpec(accelerator=None, count=0)),
        ("T4", AcceleratorSpec(accelerator=Accelerator.T4, count=1)),
        ("A10G:4", AcceleratorSpec(accelerator=Accelerator.A10G, count=4)),
        ("A100:8", AcceleratorSpec(accelerator=Accelerator.A100, count=8)),
        ("A100_40GB", AcceleratorSpec(accelerator=Accelerator.A100_40GB, count=1)),
        ("H100", AcceleratorSpec(accelerator=Accelerator.H100, count=1)),
        ("H200", AcceleratorSpec(accelerator=Accelerator.H200, count=1)),
        ("H100_40GB", AcceleratorSpec(accelerator=Accelerator.H100_40GB, count=1)),
        ("B200", AcceleratorSpec(accelerator=Accelerator.B200, count=1)),
        ("L40S", AcceleratorSpec(accelerator=Accelerator.L40S, count=1)),
        (
            "RTX_PRO_6000",
            AcceleratorSpec(accelerator=Accelerator.RTX_PRO_6000, count=1),
        ),
        (
            "RTX_PRO_6000_48GB_GFX",
            AcceleratorSpec(accelerator=Accelerator.RTX_PRO_6000_48GB_GFX, count=1),
        ),
        ("B300", AcceleratorSpec(accelerator=Accelerator.B300, count=1)),
        ("GB300:4", AcceleratorSpec(accelerator=Accelerator.GB300, count=4)),
    ],
)
def test_acc_spec_from_str(input_str, expected_acc):
    assert AcceleratorSpec.model_validate(input_str) == expected_acc


@pytest.mark.parametrize(
    "input_dict, expect_base_image, output_dict",
    [
        (
            {},
            BaseImage(),
            {"image": "", "python_executable_path": "", "docker_auth": None},
        ),
        (
            {"image": "custom_base_image", "python_executable_path": "/path/python"},
            BaseImage(image="custom_base_image", python_executable_path="/path/python"),
            {
                "image": "custom_base_image",
                "python_executable_path": "/path/python",
                "docker_auth": None,
            },
        ),
        (
            {
                "image": "custom_base_image",
                "python_executable_path": "/path/python",
                "docker_auth": {
                    "auth_method": "GCP_SERVICE_ACCOUNT_JSON",
                    "secret_name": "some-secret-name",
                    "registry": "some-docker-registry",
                },
            },
            BaseImage(
                image="custom_base_image",
                python_executable_path="/path/python",
                docker_auth=DockerAuthSettings(
                    auth_method=DockerAuthType.GCP_SERVICE_ACCOUNT_JSON,
                    secret_name="some-secret-name",
                    registry="some-docker-registry",
                ),
            ),
            {
                "image": "custom_base_image",
                "python_executable_path": "/path/python",
                "docker_auth": {
                    "auth_method": "GCP_SERVICE_ACCOUNT_JSON",
                    "secret_name": "some-secret-name",
                    "registry": "some-docker-registry",
                    "aws_access_key_id_secret_name": "aws_access_key_id",
                    "aws_secret_access_key_secret_name": ("aws_secret_access_key"),
                    "aws_oidc_role_arn": None,
                    "aws_oidc_region": None,
                    "gcp_oidc_service_account": None,
                    "gcp_oidc_workload_id_provider": None,
                    "aws_assume_role_arn": None,
                    "aws_assume_role_region": None,
                },
            },
        ),
        (
            {
                "image": "custom_base_image",
                "python_executable_path": "/path/python",
                "docker_auth": {
                    "auth_method": "AWS_IAM",
                    "registry": "some-ecr-docker-registry",
                },
            },
            BaseImage(
                image="custom_base_image",
                python_executable_path="/path/python",
                docker_auth=DockerAuthSettings(
                    auth_method=DockerAuthType.AWS_IAM,
                    registry="some-ecr-docker-registry",
                ),
            ),
            {
                "image": "custom_base_image",
                "python_executable_path": "/path/python",
                "docker_auth": {
                    "auth_method": "AWS_IAM",
                    "registry": "some-ecr-docker-registry",
                    "secret_name": None,
                    "aws_access_key_id_secret_name": "aws_access_key_id",
                    "aws_secret_access_key_secret_name": "aws_secret_access_key",
                    "aws_oidc_role_arn": None,
                    "aws_oidc_region": None,
                    "gcp_oidc_service_account": None,
                    "gcp_oidc_workload_id_provider": None,
                    "aws_assume_role_arn": None,
                    "aws_assume_role_region": None,
                },
            },
        ),
        # AWS OIDC authentication
        (
            {
                "image": "123456789.dkr.ecr.us-west-2.amazonaws.com/my-image",
                "python_executable_path": "/usr/bin/python3",
                "docker_auth": {
                    "auth_method": "AWS_OIDC",
                    "aws_oidc_role_arn": "arn:aws:iam::123456789:role/my-role",
                    "aws_oidc_region": "us-west-2",
                    "registry": "123456789.dkr.ecr.us-west-2.amazonaws.com",
                },
            },
            BaseImage(
                image="123456789.dkr.ecr.us-west-2.amazonaws.com/my-image",
                python_executable_path="/usr/bin/python3",
                docker_auth=DockerAuthSettings(
                    auth_method=DockerAuthType.AWS_OIDC,
                    aws_oidc_role_arn="arn:aws:iam::123456789:role/my-role",
                    aws_oidc_region="us-west-2",
                    registry="123456789.dkr.ecr.us-west-2.amazonaws.com",
                ),
            ),
            {
                "image": "123456789.dkr.ecr.us-west-2.amazonaws.com/my-image",
                "python_executable_path": "/usr/bin/python3",
                "docker_auth": {
                    "auth_method": "AWS_OIDC",
                    "registry": "123456789.dkr.ecr.us-west-2.amazonaws.com",
                    "secret_name": None,
                    "aws_access_key_id_secret_name": "aws_access_key_id",
                    "aws_secret_access_key_secret_name": "aws_secret_access_key",
                    "aws_oidc_role_arn": "arn:aws:iam::123456789:role/my-role",
                    "aws_oidc_region": "us-west-2",
                    "gcp_oidc_service_account": None,
                    "gcp_oidc_workload_id_provider": None,
                    "aws_assume_role_arn": None,
                    "aws_assume_role_region": None,
                },
            },
        ),
        # GCP OIDC authentication
        (
            {
                "image": "us-west2-docker.pkg.dev/my-project/my-image",
                "python_executable_path": "/usr/bin/python3",
                "docker_auth": {
                    "auth_method": "GCP_OIDC",
                    "gcp_oidc_service_account": "my-service-account@my-project.iam.gserviceaccount.com",
                    "gcp_oidc_workload_id_provider": "projects/123456/locations/global/workloadIdentityPools/my-pool/providers/my-provider",
                    "registry": "us-west2-docker.pkg.dev",
                },
            },
            BaseImage(
                image="us-west2-docker.pkg.dev/my-project/my-image",
                python_executable_path="/usr/bin/python3",
                docker_auth=DockerAuthSettings(
                    auth_method=DockerAuthType.GCP_OIDC,
                    gcp_oidc_service_account="my-service-account@my-project.iam.gserviceaccount.com",
                    gcp_oidc_workload_id_provider="projects/123456/locations/global/workloadIdentityPools/my-pool/providers/my-provider",
                    registry="us-west2-docker.pkg.dev",
                ),
            ),
            {
                "image": "us-west2-docker.pkg.dev/my-project/my-image",
                "python_executable_path": "/usr/bin/python3",
                "docker_auth": {
                    "auth_method": "GCP_OIDC",
                    "registry": "us-west2-docker.pkg.dev",
                    "secret_name": None,
                    "aws_access_key_id_secret_name": "aws_access_key_id",
                    "aws_secret_access_key_secret_name": "aws_secret_access_key",
                    "aws_oidc_role_arn": None,
                    "aws_oidc_region": None,
                    "gcp_oidc_service_account": "my-service-account@my-project.iam.gserviceaccount.com",
                    "gcp_oidc_workload_id_provider": "projects/123456/locations/global/workloadIdentityPools/my-pool/providers/my-provider",
                    "aws_assume_role_arn": None,
                    "aws_assume_role_region": None,
                },
            },
        ),
        # AWS native assume-role authentication
        (
            {
                "image": "123456789.dkr.ecr.us-west-2.amazonaws.com/my-image",
                "python_executable_path": "/usr/bin/python3",
                "docker_auth": {
                    "auth_method": "AWS_ASSUME_ROLE",
                    "aws_assume_role_arn": "arn:aws:iam::123456789:role/my-role",
                    "aws_assume_role_region": "us-west-2",
                    "registry": "123456789.dkr.ecr.us-west-2.amazonaws.com",
                },
            },
            BaseImage(
                image="123456789.dkr.ecr.us-west-2.amazonaws.com/my-image",
                python_executable_path="/usr/bin/python3",
                docker_auth=DockerAuthSettings(
                    auth_method=DockerAuthType.AWS_ASSUME_ROLE,
                    aws_assume_role_arn="arn:aws:iam::123456789:role/my-role",
                    aws_assume_role_region="us-west-2",
                    registry="123456789.dkr.ecr.us-west-2.amazonaws.com",
                ),
            ),
            {
                "image": "123456789.dkr.ecr.us-west-2.amazonaws.com/my-image",
                "python_executable_path": "/usr/bin/python3",
                "docker_auth": {
                    "auth_method": "AWS_ASSUME_ROLE",
                    "registry": "123456789.dkr.ecr.us-west-2.amazonaws.com",
                    "secret_name": None,
                    "aws_access_key_id_secret_name": "aws_access_key_id",
                    "aws_secret_access_key_secret_name": "aws_secret_access_key",
                    "aws_oidc_role_arn": None,
                    "aws_oidc_region": None,
                    "gcp_oidc_service_account": None,
                    "gcp_oidc_workload_id_provider": None,
                    "aws_assume_role_arn": "arn:aws:iam::123456789:role/my-role",
                    "aws_assume_role_region": "us-west-2",
                },
            },
        ),
    ],
)
def test_parse_base_image(input_dict, expect_base_image, output_dict):
    parsed_result = BaseImage.model_validate(input_dict)
    assert parsed_result == expect_base_image
    assert parsed_result.to_dict(verbose=True) == output_dict


def test_docker_auth_aws_oidc_missing_role_arn():
    with pytest.raises(ValueError, match="aws_oidc_role_arn must be provided"):
        DockerAuthSettings(
            auth_method=DockerAuthType.AWS_OIDC,
            aws_oidc_region="us-west-2",
            registry="123456789.dkr.ecr.us-west-2.amazonaws.com",
        )


def test_docker_auth_aws_oidc_missing_region():
    with pytest.raises(ValueError, match="aws_oidc_region must be provided"):
        DockerAuthSettings(
            auth_method=DockerAuthType.AWS_OIDC,
            aws_oidc_role_arn="arn:aws:iam::123456789:role/my-role",
            registry="123456789.dkr.ecr.us-west-2.amazonaws.com",
        )


def test_docker_auth_aws_assume_role_missing_role_arn():
    with pytest.raises(ValueError, match="aws_assume_role_arn must be provided"):
        DockerAuthSettings(
            auth_method=DockerAuthType.AWS_ASSUME_ROLE,
            aws_assume_role_region="us-west-2",
            registry="123456789.dkr.ecr.us-west-2.amazonaws.com",
        )


def test_docker_auth_aws_assume_role_missing_region():
    with pytest.raises(ValueError, match="aws_assume_role_region must be provided"):
        DockerAuthSettings(
            auth_method=DockerAuthType.AWS_ASSUME_ROLE,
            aws_assume_role_arn="arn:aws:iam::123456789:role/my-role",
            registry="123456789.dkr.ecr.us-west-2.amazonaws.com",
        )


def test_docker_auth_aws_assume_role_with_oidc_params_error():
    """AWS assume-role docker auth cannot have OIDC parameters."""
    with pytest.raises(ValueError, match="aws_oidc_role_arn cannot be specified"):
        DockerAuthSettings(
            auth_method=DockerAuthType.AWS_ASSUME_ROLE,
            aws_assume_role_arn="arn:aws:iam::123456789:role/my-role",
            aws_assume_role_region="us-west-2",
            aws_oidc_role_arn="arn:aws:iam::123456789:role/my-role",
            registry="123456789.dkr.ecr.us-west-2.amazonaws.com",
        )


def test_docker_auth_aws_oidc_with_assume_role_params_error():
    """AWS OIDC docker auth cannot have assume-role parameters."""
    with pytest.raises(ValueError, match="aws_assume_role_arn cannot be specified"):
        DockerAuthSettings(
            auth_method=DockerAuthType.AWS_OIDC,
            aws_oidc_role_arn="arn:aws:iam::123456789:role/my-role",
            aws_oidc_region="us-west-2",
            aws_assume_role_arn="arn:aws:iam::123456789:role/my-role",
            registry="123456789.dkr.ecr.us-west-2.amazonaws.com",
        )


def test_docker_auth_gcp_oidc_missing_service_account():
    with pytest.raises(ValueError, match="gcp_oidc_service_account must be provided"):
        DockerAuthSettings(
            auth_method=DockerAuthType.GCP_OIDC,
            gcp_oidc_workload_id_provider="projects/123456/locations/global/workloadIdentityPools/my-pool/providers/my-provider",
            registry="us-west2-docker.pkg.dev",
        )


def test_docker_auth_gcp_oidc_missing_workload_id_provider():
    with pytest.raises(
        ValueError, match="gcp_oidc_workload_id_provider must be provided"
    ):
        DockerAuthSettings(
            auth_method=DockerAuthType.GCP_OIDC,
            gcp_oidc_service_account="my-service-account@my-project.iam.gserviceaccount.com",
            registry="us-west2-docker.pkg.dev",
        )


def test_docker_auth_aws_oidc_with_gcp_params_error():
    """AWS OIDC docker auth cannot have GCP parameters."""
    with pytest.raises(
        ValueError, match="gcp_oidc_service_account cannot be specified"
    ):
        DockerAuthSettings(
            auth_method=DockerAuthType.AWS_OIDC,
            aws_oidc_role_arn="arn:aws:iam::123456789:role/my-role",
            aws_oidc_region="us-west-2",
            gcp_oidc_service_account="my-service-account@project.iam.gserviceaccount.com",
            registry="123456789.dkr.ecr.us-west-2.amazonaws.com",
        )


def test_docker_auth_gcp_oidc_with_aws_params_error():
    """GCP OIDC docker auth cannot have AWS parameters."""
    with pytest.raises(ValueError, match="aws_oidc_role_arn cannot be specified"):
        DockerAuthSettings(
            auth_method=DockerAuthType.GCP_OIDC,
            gcp_oidc_service_account="my-service-account@project.iam.gserviceaccount.com",
            gcp_oidc_workload_id_provider="projects/123/locations/global/workloadIdentityPools/my-pool/providers/my-provider",
            aws_oidc_role_arn="arn:aws:iam::123456789:role/my-role",
            registry="us-west2-docker.pkg.dev",
        )


def test_default_config_not_crowded_end_to_end():
    config = TrussConfig(python_version="py313", requirements=[])

    config_yaml = """
python_version: py313
resources:
  accelerator: null
  cpu: '1'
  memory: 2Gi
  use_gpu: false
"""

    assert config_yaml.strip() == yaml.dump(config.to_dict(verbose=False)).strip()


def test_null_cache_internal_key():
    config_yaml_dict = {"cache_internal": None}
    with tempfile.NamedTemporaryFile(mode="w", delete=False) as tmp_file:
        yaml.safe_dump(config_yaml_dict, tmp_file)
    config = TrussConfig.from_yaml(Path(tmp_file.name))
    assert config.cache_internal.models == []


def test_empty_model_cache_key():
    config_yaml_dict = {"model_cache": []}
    with tempfile.NamedTemporaryFile(mode="w", delete=False) as tmp_file:
        yaml.safe_dump(config_yaml_dict, tmp_file)
    config = TrussConfig.from_yaml(Path(tmp_file.name))
    assert config.model_cache.models == []


def test_cache_internal_with_models(default_config):
    config = TrussConfig(
        cache_internal=CacheInternal(
            [
                ModelRepoCacheInternal(repo_id="test/model"),
                ModelRepoCacheInternal(repo_id="test/model2"),
            ]
        )
    )
    new_config = default_config
    new_config["cache_internal"] = [
        {"repo_id": "test/model"},
        {"repo_id": "test/model2"},
    ]
    assert new_config == config.to_dict(verbose=False)


def test_huggingface_cache_single_model_default_revision(default_config):
    config = TrussConfig(
        model_cache=ModelCache([ModelRepo(repo_id="test/model", use_volume=False)])
    )

    new_config = default_config
    new_config["model_cache"] = [{"repo_id": "test/model", "use_volume": False}]

    assert new_config == config.to_dict(verbose=False)
    assert config.to_dict(verbose=True)["model_cache"][0].get("revision") == ""


def test_huggingface_cache_single_model_non_default_revision_v1():
    config = TrussConfig(
        requirements=[],
        model_cache=ModelCache(
            [ModelRepo(repo_id="test/model", revision="not-main", use_volume=False)]
        ),
    )

    assert config.to_dict(verbose=False)["model_cache"][0].get("revision") == "not-main"


def test_huggingface_cache_multiple_models_default_revision(default_config):
    config = TrussConfig(
        model_cache=ModelCache(
            [
                ModelRepo(repo_id="test/model1", revision="main", use_volume=False),
                ModelRepo(repo_id="test/model2", use_volume=False),
            ]
        )
    )

    new_config = default_config
    new_config["model_cache"] = [
        {"repo_id": "test/model1", "revision": "main", "use_volume": False},
        {"repo_id": "test/model2", "use_volume": False},
    ]

    assert new_config == config.to_dict(verbose=False)
    assert config.to_dict(verbose=True)["model_cache"], config.to_dict(verbose=True)[
        "model_cache"
    ]
    assert config.to_dict(verbose=True)["model_cache"][0].get("revision") == "main"
    assert config.to_dict(verbose=True)["model_cache"][1].get("revision") == ""


def test_huggingface_cache_multiple_models_mixed_revision(default_config):
    config = TrussConfig(
        model_cache=ModelCache(
            [
                ModelRepo(repo_id="test/model1", use_volume=False),
                ModelRepo(
                    repo_id="test/model2", revision="not-main2", use_volume=False
                ),
            ]
        )
    )

    new_config = default_config
    new_config["model_cache"] = [
        {"repo_id": "test/model1", "use_volume": False},
        {"repo_id": "test/model2", "revision": "not-main2", "use_volume": False},
    ]

    assert new_config == config.to_dict(verbose=False)
    assert config.to_dict(verbose=True)["model_cache"][0].get("revision") == ""
    assert config.to_dict(verbose=True)["model_cache"][1].get("revision") == "not-main2"


def test_huggingface_cache_v2_use_volume(default_config):
    config = TrussConfig(
        requirements=[],
        model_cache=ModelCache(
            [
                dict(
                    repo_id="test/model1",
                    revision="main",
                    use_volume=True,
                    volume_folder="test_model1",
                )
            ]
        ),
    )

    new_config = default_config
    new_config["model_cache"] = [
        {
            "repo_id": "test/model1",
            "revision": "main",
            "volume_folder": "test_model1",
            "use_volume": True,
        }
    ]

    assert new_config == config.to_dict(verbose=False)


def test_empty_config(default_config):
    config = TrussConfig()
    new_config = default_config

    assert new_config == config.to_dict(verbose=False)


def test_from_yaml():
    data = {"description": "this is a test"}
    with tempfile.NamedTemporaryFile(mode="w", delete=False) as yaml_file:
        yaml_path = Path(yaml_file.name)
        yaml.safe_dump(data, yaml_file)

        result = TrussConfig.from_yaml(yaml_path)

        assert result.description == "this is a test"


def test_from_yaml_empty():
    data = {}
    with tempfile.NamedTemporaryFile(mode="w", delete=False) as yaml_file:
        yaml_path = Path(yaml_file.name)
        yaml.safe_dump(data, yaml_file)

        result = TrussConfig.from_yaml(yaml_path)

        # test some attributes (should be default)
        assert result.description is None
        assert result.spec_version == "2.0"
        assert result.bundled_packages_dir == "packages"


def test_from_yaml_no_config():
    with tempfile.TemporaryDirectory() as temp_dir_path:
        yaml_path = Path(temp_dir_path) / "config.yaml"

        with pytest.raises(ValueError) as exc_info:
            TrussConfig.from_yaml(yaml_path)

        print(exc_info.value.args[0])
        assert (
            exc_info.value.args[0]
            == f"Expected a truss configuration file at {yaml_path}"
        )


def test_from_yaml_wrong_extension():
    with tempfile.TemporaryDirectory() as temp_dir_path:
        nonexistent_path = Path(temp_dir_path) / "config.yaml"
        existing_path = Path(temp_dir_path) / "config.yml"
        existing_path.touch()

        with pytest.raises(ValueError) as exc_info:
            TrussConfig.from_yaml(nonexistent_path)

        assert (
            exc_info.value.args[0]
            == "No truss configuration file ending in .yaml but found one ending in .yml. Did you mean to rename it?"
        )


def test_from_yaml_duplicate_keys():
    yaml_content = """
description: first description
model_name: test-model
description: second description
"""
    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".yaml") as f:
        f.write(yaml_content)
        yaml_path = Path(f.name)

    with pytest.warns(UserWarning, match="Detected duplicate key `description`"):
        config = TrussConfig.from_yaml(yaml_path)
    assert config.description == "second description"


def test_from_yaml_duplicate_nested_keys():
    yaml_content = """
resources:
  cpu: "1"
  memory: "2Gi"
  cpu: "2"
"""
    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".yaml") as f:
        f.write(yaml_content)
        yaml_path = Path(f.name)

    with pytest.warns(UserWarning, match="Detected duplicate key `cpu`"):
        config = TrussConfig.from_yaml(yaml_path)
    assert config.resources.cpu == "2"


def test_from_yaml_same_key_at_different_nesting_levels():
    yaml_content = """
model_name: test-model
resources:
  cpu: "1"
  memory: "2Gi"
build:
  model_name: build-model-name
"""
    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".yaml") as f:
        f.write(yaml_content)
        yaml_path = Path(f.name)

    config = TrussConfig.from_yaml(yaml_path)
    assert config.model_name == "test-model"


def test_from_yaml_secrets_as_list():
    data = {"description": "this is a test", "secrets": ["foo", "bar"]}
    with tempfile.NamedTemporaryFile(mode="w", delete=False) as yaml_file:
        yaml_path = Path(yaml_file.name)
        yaml.safe_dump(data, yaml_file)

    config = TrussConfig.from_yaml(yaml_path)
    assert config.secrets == ["foo", "bar"]
    assert config.secret_defaults() == {"foo": None, "bar": None}
    assert config.to_dict(verbose=False)["secrets"] == ["foo", "bar"]


def test_from_yaml_secrets_as_dict():
    data = {"description": "this is a test", "secrets": {"foo": None, "bar": "baz"}}
    with tempfile.NamedTemporaryFile(mode="w", delete=False) as yaml_file:
        yaml_path = Path(yaml_file.name)
        yaml.safe_dump(data, yaml_file)

    config = TrussConfig.from_yaml(yaml_path)
    assert config.secrets == {"foo": None, "bar": "baz"}
    assert config.secret_defaults() == {"foo": None, "bar": "baz"}
    assert config.to_dict(verbose=False)["secrets"] == {"foo": None, "bar": "baz"}


@pytest.mark.parametrize(
    "runtime_secrets, defaults",
    [(["foo", "bar"], {"foo": None, "bar": None}), ([], {})],
)
def test_from_yaml_runtime_secrets(tmp_path, runtime_secrets, defaults):
    yaml_path = tmp_path / "config.yaml"
    yaml_path.write_text(yaml.safe_dump({"runtime_secrets": runtime_secrets}))

    config = TrussConfig.from_yaml(yaml_path)
    config.validate_forbid_extra()
    assert config.runtime_secrets == runtime_secrets
    assert config.secret_defaults() == defaults
    assert config.to_dict(verbose=False)["runtime_secrets"] == runtime_secrets
    assert TrussConfig.from_dict(config.to_dict()).runtime_secrets == runtime_secrets
    assert config.clone().to_dict(verbose=False) == config.to_dict(verbose=False)


@pytest.mark.parametrize("runtime_secrets", [{"foo": None}, {"foo": "bar"}, "foo"])
def test_runtime_secrets_accepts_only_a_list(runtime_secrets):
    with pytest.raises(pydantic.ValidationError):
        TrussConfig.from_dict({"runtime_secrets": runtime_secrets})


def test_runtime_secrets_omitted_by_default():
    config = TrussConfig.from_dict({"secrets": ["foo"]})
    assert config.runtime_secrets is None
    assert "runtime_secrets" not in config.to_dict(verbose=False)
    assert config.clone().secrets == ["foo"]


@pytest.mark.parametrize("secrets", [["foo"], {"foo": None}])
def test_secrets_and_runtime_secrets_are_exclusive(secrets):
    with pytest.raises(
        pydantic.ValidationError, match="only one of `secrets` and `runtime_secrets`"
    ):
        TrussConfig.from_dict({"secrets": secrets, "runtime_secrets": ["foo"]})


@pytest.mark.parametrize("runtime_secrets", [[], ["foo"]])
def test_runtime_secrets_accepted_for_bis_llm(runtime_secrets):
    config = TrussConfig.model_validate(
        {"bis_llm": {"config": {}}, "runtime_secrets": runtime_secrets}
    )

    assert config.runtime_secrets == runtime_secrets


def test_from_yaml_python_version():
    invalid_py_version_data = {
        "description": "this is a test",
        "python_version": "py37",
    }
    with tempfile.NamedTemporaryFile(mode="w", delete=False) as yaml_file:
        yaml_path = Path(yaml_file.name)
        yaml.safe_dump(invalid_py_version_data, yaml_file)

        with pytest.raises(ValueError):
            TrussConfig.from_yaml(yaml_path)

    valid_py_version_data = {"description": "this is a test", "python_version": "py313"}
    with tempfile.NamedTemporaryFile(mode="w", delete=False) as yaml_file:
        yaml_path = Path(yaml_file.name)
        yaml.safe_dump(valid_py_version_data, yaml_file)

        result = TrussConfig.from_yaml(yaml_path)
        assert result.python_version == "py313"


def test_python_version_py39_deprecation_warning():
    with pytest.warns(FutureWarning, match="Python 3.9 is deprecated"):
        TrussConfig(python_version="py39")


def test_from_yaml_environment_variables():
    data = {
        "description": "this is a test",
        "environment_variables": {"foo": "bar", "bool": True, "int": 0},
    }
    with tempfile.NamedTemporaryFile(mode="w", delete=False) as yaml_file:
        yaml_path = Path(yaml_file.name)
        yaml.safe_dump(data, yaml_file)

        result = TrussConfig.from_yaml(yaml_path)
        assert result.environment_variables == {
            "foo": "bar",
            "bool": "true",
            "int": "0",
        }


def test_from_yaml_reserved_environment_variables_warns(caplog):
    data = {"environment_variables": {"PORT": "8080", "MY_VAR": "hello"}}
    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".yaml") as f:
        yaml.safe_dump(data, f)
        path = Path(f.name)

    with caplog.at_level("WARNING"):
        config = TrussConfig.from_yaml(path)

    assert "PORT" in caplog.text
    assert "Warning: the following environment variables" in caplog.text
    assert config.environment_variables == {"PORT": "8080", "MY_VAR": "hello"}


def test_from_yaml_no_reserved_environment_variables_no_warning(caplog):
    data = {"environment_variables": {"MY_VAR": "hello"}}
    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".yaml") as f:
        yaml.safe_dump(data, f)
        path = Path(f.name)

    with caplog.at_level("WARNING"):
        TrussConfig.from_yaml(path)

    assert "Warning: the following environment variables" not in caplog.text


def test_secret_to_path_mapping_correct_type(default_config):
    data = {
        "description": "this is a test",
        "build": {"secret_to_path_mapping": {"foo": "/bar"}},
    }
    with tempfile.NamedTemporaryFile(mode="w", delete=False) as yaml_file:
        yaml_path = Path(yaml_file.name)
        yaml.safe_dump(data, yaml_file)

        truss_config = TrussConfig.from_yaml(yaml_path)
        assert truss_config.build.secret_to_path_mapping == {"foo": "/bar"}


def test_build_no_cache_rejected_from_config(default_config):
    data = {"description": "this is a test", "build": {"no_cache": True}}
    with tempfile.NamedTemporaryFile(mode="w", delete=False) as yaml_file:
        yaml_path = Path(yaml_file.name)
        yaml.safe_dump(data, yaml_file)

        with pytest.raises(ValueError, match="no_cache cannot be specified in config"):
            TrussConfig.from_yaml(yaml_path)


def test_build_no_cache_defaults_to_false(default_config):
    data = {"description": "this is a test", "build": {}}
    with tempfile.NamedTemporaryFile(mode="w", delete=False) as yaml_file:
        yaml_path = Path(yaml_file.name)
        yaml.safe_dump(data, yaml_file)

        truss_config = TrussConfig.from_yaml(yaml_path)
        assert truss_config.build.no_cache is False


@pytest.mark.parametrize(
    "secret_name, should_error",
    [
        (None, True),
        (1, True),
        ("", True),
        (".", True),
        ("..", True),
        ("a" * 253, False),
        ("a" * 254, True),
        ("-", False),
        ("-.", False),
        ("a-.", False),
        ("-.a", False),
        ("a-foo", False),
        ("a.foo", False),
        (".foo", False),
        ("x\\", True),
        ("a_b", False),
        ("_a", False),
        ("a_", False),
        ("sd#^Y5^%", True),
    ],
)
def test_validate_secret_name(secret_name, should_error):
    does_error = False
    try:
        Build.validate_secret_name(secret_name)
    except:  # noqa
        does_error = True

    assert does_error == should_error


def test_secret_to_path_mapping_invalid_secret_name(default_config):
    data = {
        "description": "this is a test",
        "build": {"secret_to_path_mapping": {"!foo_bar": "/bar"}},
    }
    with tempfile.NamedTemporaryFile(mode="w", delete=False) as yaml_file:
        yaml_path = Path(yaml_file.name)
        yaml.safe_dump(data, yaml_file)

        with pytest.raises(ValueError):
            TrussConfig.from_yaml(yaml_path)


def test_secret_to_path_mapping_incorrect_type(default_config):
    data = {
        "description": "this is a test",
        "build": {"secret_to_path_mapping": ["something else"]},
    }
    with tempfile.NamedTemporaryFile(mode="w", delete=False) as yaml_file:
        yaml_path = Path(yaml_file.name)
        yaml.safe_dump(data, yaml_file)

        with pytest.raises(ValueError):
            TrussConfig.from_yaml(yaml_path)


@pytest.mark.parametrize(
    "config_fixture", ["trtllm_config", "trtllm_config_v2", "trtllm_config_encoder"]
)
@pytest.mark.parametrize(
    "runtime",
    [
        None,
        {},
        {"health_checks": {}},
        {
            "health_checks": {
                "stop_traffic_threshold_seconds": None,
                "restart_threshold_seconds": None,
            }
        },
    ],
)
def test_trt_llm_health_check_defaults(config_fixture, runtime, request, tmp_path):
    data = request.getfixturevalue(config_fixture)
    if runtime is None:
        data.pop("runtime", None)
    else:
        data["runtime"] = runtime
    config = TrussConfig.from_dict(data)

    path = tmp_path / "config.yaml"
    config.write_to_yaml_file(path, verbose=False)
    serialized = yaml.safe_load(path.read_text())
    assert serialized["runtime"]["health_checks"] == {
        "stop_traffic_threshold_seconds": 30,
        "restart_threshold_seconds": 60,
    }
    assert (
        TrussConfig.from_yaml(path).runtime.health_checks
        == config.runtime.health_checks
    )


@pytest.mark.parametrize("config_fixture", ["trtllm_config", "trtllm_config_v2"])
@pytest.mark.parametrize(
    "stop_traffic, restart", [(10, 10), (30, 60), (None, 20), (20, None)]
)
def test_trt_llm_health_check_overrides(config_fixture, stop_traffic, restart, request):
    data = request.getfixturevalue(config_fixture)
    data["runtime"] = {
        "predict_concurrency": 8,
        "health_checks": {
            "stop_traffic_threshold_seconds": stop_traffic,
            "restart_threshold_seconds": restart,
            "startup_threshold_seconds": 2400,
        },
    }
    config = TrussConfig.model_validate(data)
    assert config.runtime.health_checks.stop_traffic_threshold_seconds == (
        stop_traffic if stop_traffic is not None else 30
    )
    assert config.runtime.health_checks.restart_threshold_seconds == (
        restart if restart is not None else 60
    )
    assert config.runtime.health_checks.startup_threshold_seconds == 2400
    assert config.runtime.predict_concurrency == 8


@pytest.mark.parametrize("config_fixture", ["trtllm_config", "trtllm_config_v2"])
@pytest.mark.parametrize(
    "field, value, limit",
    [
        ("stop_traffic_threshold_seconds", 31, 30),
        ("restart_threshold_seconds", 61, 60),
        ("stop_traffic_threshold_seconds", 1800, 30),
        ("restart_threshold_seconds", 1800, 60),
    ],
)
def test_trt_llm_health_check_limits(config_fixture, field, value, limit, request):
    data = request.getfixturevalue(config_fixture)
    data["runtime"] = {"health_checks": {field: value}}
    with pytest.raises(
        ValueError,
        match=rf"runtime\.health_checks\.{field} must be <= {limit} seconds when trt_llm is configured",
    ):
        TrussConfig.model_validate(data)


@pytest.mark.parametrize("threshold", [None, 1800])
def test_health_check_limits_without_trt_llm(threshold):
    config = TrussConfig(
        runtime={
            "health_checks": {
                "stop_traffic_threshold_seconds": threshold,
                "restart_threshold_seconds": threshold,
            }
        }
    )
    assert config.runtime.health_checks.stop_traffic_threshold_seconds == threshold
    assert config.runtime.health_checks.restart_threshold_seconds == threshold


def test_max_beam_width_check(trtllm_config):
    trtllm_config["trt_llm"]["build"]["max_beam_width"] = 2
    with pytest.raises(ValueError):
        TrussConfig.model_validate(trtllm_config)


def test_plugin_paged_context_fmha_check(trtllm_config):
    trtllm_config["trt_llm"]["build"]["plugin_configuration"] = {
        "paged_kv_cache": False,
        "use_paged_context_fmha": True,
        "use_fp8_context_fmha": False,
    }
    with pytest.raises(ValueError):
        TrussConfig.model_validate(trtllm_config)


@pytest.mark.parametrize(
    "repo",
    [
        "./llama-3.1-8b",
        "../my-model-is-in-parent-directory",
        "~/.huggingface/my--model--cache/model",
        "foo.git",
        "datasets/foo/bar",
        ".repo_idother..repo..id",
    ],
)
def test_invalid_hf_repo(trtllm_config, repo):
    trtllm_config["trt_llm"]["build"]["checkpoint_repository"]["source"] = "HF"
    trtllm_config["trt_llm"]["build"]["checkpoint_repository"]["repo"] = repo
    with pytest.raises(ValueError):
        TrussConfig.model_validate(trtllm_config)


def test_plugin_paged_fp8_context_fmha_check(trtllm_config):
    trtllm_config["trt_llm"]["build"]["plugin_configuration"] = {
        "paged_kv_cache": False,
        "use_paged_context_fmha": False,
        "use_fp8_context_fmha": True,
    }
    with pytest.raises(ValueError):
        TrussConfig.model_validate(trtllm_config)
    trtllm_config["trt_llm"]["build"]["plugin_configuration"] = {
        "paged_kv_cache": True,
        "use_paged_context_fmha": False,
        "use_fp8_context_fmha": True,
    }
    with pytest.raises(ValueError):
        TrussConfig.model_validate(trtllm_config)


def test_fp8_context_fmha_check_kv_dtype(trtllm_config):
    trtllm_config["trt_llm"]["build"]["plugin_configuration"] = {
        "paged_kv_cache": True,
        "use_paged_context_fmha": True,
        "use_fp8_context_fmha": True,
    }
    trtllm_config["trt_llm"]["build"]["quantization_type"] = (
        TrussTRTLLMQuantizationType.FP8_KV.value
    )
    TrussConfig.model_validate(trtllm_config)


@pytest.mark.parametrize("verbose, expect_equal", [(False, True), (True, False)])
def test_to_dict_trtllm(verbose, expect_equal, trtllm_config):
    expected = {
        **trtllm_config,
        "runtime": Runtime(
            health_checks={
                "stop_traffic_threshold_seconds": 30,
                "restart_threshold_seconds": 60,
            }
        ).to_dict(verbose=False),
    }
    assert (
        TrussConfig.model_validate(trtllm_config).to_dict(verbose=verbose) == expected
    ) == expect_equal


@pytest.mark.parametrize("verbose, expect_equal", [(False, True), (True, False)])
def test_to_dict_trtllm_spec_dec(
    verbose, expect_equal, trtllm_spec_dec_config_lookahead_v1
):
    expected = {
        **trtllm_spec_dec_config_lookahead_v1,
        "runtime": Runtime(
            health_checks={
                "stop_traffic_threshold_seconds": 30,
                "restart_threshold_seconds": 60,
            }
        ).to_dict(verbose=False),
    }
    assert (
        TrussConfig.model_validate(trtllm_spec_dec_config_lookahead_v1).to_dict(
            verbose=verbose
        )
        == expected
    ) == expect_equal


_DOCKER_SERVER = {
    "start_command": "python main.py",
    "server_port": 8000,
    "predict_endpoint": "/predict",
    "readiness_endpoint": "/ready",
    "liveness_endpoint": "/health",
}


_BASE_IMAGE = {"image": "python:3.11-slim"}


def test_docker_server_without_install_fields_is_valid():
    TrussConfig.model_validate({"docker_server": _DOCKER_SERVER})
    TrussConfig.model_validate(
        {
            "docker_server": {**_DOCKER_SERVER, "no_build_with_start_script": True},
            "base_image": _BASE_IMAGE,
        }
    )


def test_docker_server_no_build_with_start_script_requires_base_image():
    with pytest.raises(ValueError, match="base_image"):
        TrussConfig.model_validate(
            {"docker_server": {**_DOCKER_SERVER, "no_build_with_start_script": True}}
        )


def test_docker_server_allows_install_fields_without_no_build_with_start_script():
    TrussConfig.model_validate(
        {"docker_server": _DOCKER_SERVER, "requirements": ["numpy"]}
    )


def test_docker_server_no_build_allows_install_fields():
    TrussConfig.model_validate(
        {
            "docker_server": {**_DOCKER_SERVER, "no_build": True},
            "requirements": ["numpy"],
            "system_packages": ["curl"],
            "build_commands": ["echo hi"],
        }
    )


def test_docker_server_no_build_predict_endpoint(recwarn):
    base = {k: v for k, v in _DOCKER_SERVER.items() if k != "predict_endpoint"}
    cfg = TrussConfig.model_validate({"docker_server": {**base, "no_build": True}})
    assert cfg.docker_server and cfg.docker_server.predict_endpoint is None
    assert not [w for w in recwarn if issubclass(w.category, FutureWarning)]

    with pytest.warns(FutureWarning, match="native_predict_endpoint"):
        TrussConfig.model_validate(
            {"docker_server": {**_DOCKER_SERVER, "no_build": True}}
        )

    for extra in ({}, {"no_build": False}, {"no_build_with_start_script": True}):
        payload = {"docker_server": {**base, **extra}, "base_image": _BASE_IMAGE}
        with pytest.raises(ValueError, match="predict_endpoint is required"):
            TrussConfig.model_validate(payload)


def test_docker_server_rejects_no_build_with_start_script_and_no_build():
    with pytest.raises(ValueError, match="cannot both be true"):
        TrussConfig.model_validate(
            {
                "docker_server": {
                    **_DOCKER_SERVER,
                    "no_build": True,
                    "no_build_with_start_script": True,
                },
                "base_image": _BASE_IMAGE,
            }
        )


@pytest.mark.parametrize("value", [True, False])
def test_docker_server_rejects_rebuild_free(value):
    with pytest.raises(ValueError, match="renamed to"):
        TrussConfig.model_validate(
            {
                "docker_server": {**_DOCKER_SERVER, "rebuild_free": value},
                "base_image": _BASE_IMAGE,
            }
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("requirements", ["numpy"]),
        ("requirements_file", "requirements.txt"),
        ("requirements_file", "pyproject.toml"),
        ("requirements_file", "uv.lock"),
        ("system_packages", ["curl"]),
        ("build_commands", ["echo hi"]),
    ],
)
def test_docker_server_no_build_with_start_script_rejects_install_fields(field, value):
    with pytest.raises(ValueError, match=field):
        TrussConfig.model_validate(
            {
                "docker_server": {**_DOCKER_SERVER, "no_build_with_start_script": True},
                "base_image": _BASE_IMAGE,
                field: value,
            }
        )


def test_from_yaml_invalid_requirements_configuration():
    invalid_requirements = {
        "requirements_file": "requirements.txt",
        "requirements": ["requests"],
    }
    with tempfile.NamedTemporaryFile(mode="w", delete=False) as yaml_file:
        yaml_path = Path(yaml_file.name)
        yaml.safe_dump(invalid_requirements, yaml_file)

        with pytest.raises(ValueError):
            TrussConfig.from_yaml(yaml_path)


@pytest.mark.parametrize(
    "quant_format, accelerator, expectation",
    [
        (TrussTRTLLMQuantizationType.NO_QUANT, Accelerator.A100, does_not_raise()),
        (TrussTRTLLMQuantizationType.FP8, Accelerator.H100, does_not_raise()),
        (TrussTRTLLMQuantizationType.FP8_KV, Accelerator.H100_40GB, does_not_raise()),
        (
            TrussTRTLLMQuantizationType.NO_QUANT,
            Accelerator.T4,
            pytest.raises(pydantic.ValidationError),
        ),
        (
            TrussTRTLLMQuantizationType.NO_QUANT,
            Accelerator.V100,
            pytest.raises(pydantic.ValidationError),
        ),
        (
            TrussTRTLLMQuantizationType.FP8,
            Accelerator.A100,
            pytest.raises(pydantic.ValidationError),
        ),
        (
            TrussTRTLLMQuantizationType.FP8_KV,
            Accelerator.A100,
            pytest.raises(pydantic.ValidationError),
        ),
    ],
)
def test_validate_quant_format_and_accelerator_for_trt_llm_builder(
    quant_format, accelerator, expectation, custom_model_trt_llm
):
    config = TrussHandle(custom_model_trt_llm).spec.config
    config.trt_llm.build.quantization_type = quant_format
    config.resources.accelerator.accelerator = accelerator
    with expectation:
        TrussConfig.model_validate(config.to_dict())


def test_resources_transport_read_from_new_yaml(tmp_path):
    yaml_content = """
    runtime:
      transport:
        kind: websocket
    """
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml_content)

    config = TrussConfig.from_yaml(config_path)
    assert isinstance(config.runtime.transport, WebsocketOptions)
    assert config.runtime.transport.kind == TransportKind.WEBSOCKET
    assert config.runtime.is_websocket_endpoint is True

    config_dict = config.to_dict(verbose=False)
    config_new = TrussConfig.from_dict(config_dict)
    assert config_new.runtime.transport.kind == TransportKind.WEBSOCKET
    assert config_new.runtime.is_websocket_endpoint is True


def test_websocket_options_ping_values(tmp_path):
    yaml_content = """
    runtime:
      transport:
        kind: websocket
        ping_interval_seconds: 5
        ping_timeout_seconds: 10
    """
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml_content)

    config = TrussConfig.from_yaml(config_path)
    assert isinstance(config.runtime.transport, WebsocketOptions)
    assert config.runtime.transport.ping_interval_seconds == 5
    assert config.runtime.transport.ping_timeout_seconds == 10

    out_path = tmp_path / "out.yaml"
    config.write_to_yaml_file(out_path, verbose=False)

    dumped = yaml.safe_load(out_path.read_text())
    assert dumped["runtime"]["transport"]["ping_interval_seconds"] == 5
    assert dumped["runtime"]["transport"]["ping_timeout_seconds"] == 10


@pytest.mark.parametrize("verbose", [False, True])
@pytest.mark.parametrize(
    "settings",
    [None, {}, {"enabled": False}, {"enabled": True, "disable_restore": True}],
)
def test_gpu_snapshot_round_trip(settings, verbose):
    runtime = {} if settings is None else {"gpu_snapshot": settings}
    config = TrussConfig.from_dict({"runtime": runtime})
    config.validate_forbid_extra()
    serialized = config.to_dict(verbose=verbose)
    restored = TrussConfig.from_dict(serialized)

    assert restored.runtime.gpu_snapshot == config.runtime.gpu_snapshot
    assert (restored.runtime.gpu_snapshot is None) == (settings is None)
    if settings is not None:
        assert "gpu_snapshot" in serialized["runtime"]
        assert "mode" not in serialized["runtime"]["gpu_snapshot"]
        assert restored.runtime.gpu_snapshot.enabled == settings.get("enabled", False)


@pytest.mark.parametrize(
    "settings", [{"enabled": "true"}, {"enabled": 1}, {"disable_restore": "false"}]
)
def test_gpu_snapshot_rejects_invalid_settings(settings):
    with pytest.raises(pydantic.ValidationError):
        TrussConfig.from_dict({"runtime": {"gpu_snapshot": settings}})


def test_resources_transport_read_unspecified(tmp_path):
    yaml_content = """
    """
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml_content)

    config = TrussConfig.from_yaml(config_path)
    assert isinstance(config.runtime.transport, HTTPOptions)
    assert config.runtime.transport.kind == TransportKind.HTTP
    assert config.runtime.is_websocket_endpoint is False

    config_dict = config.to_dict(verbose=False)
    config_new = TrussConfig.from_dict(config_dict)
    assert config_new.runtime.transport.kind == TransportKind.HTTP
    assert config_new.runtime.is_websocket_endpoint is False


def test_resources_transport_read_empty(tmp_path):
    yaml_content = """
    runtime:
        transport: {}
    """
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml_content)

    config = TrussConfig.from_yaml(config_path)
    assert isinstance(config.runtime.transport, HTTPOptions)
    assert config.runtime.transport.kind == TransportKind.HTTP
    assert config.runtime.is_websocket_endpoint is False

    config_dict = config.to_dict(verbose=False)
    config_new = TrussConfig.from_dict(config_dict)
    assert config_new.runtime.transport.kind == TransportKind.HTTP
    assert config_new.runtime.is_websocket_endpoint is False


def test_resources_transport_read_from_legacy_yaml(tmp_path):
    yaml_content = """
    runtime:
      is_websocket_endpoint: true
    """
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml_content)

    with pytest.warns(DeprecationWarning, match="is_websocket_endpoint"):
        config = TrussConfig.from_yaml(config_path)
    assert isinstance(config.runtime.transport, WebsocketOptions)
    assert config.runtime.transport.kind == TransportKind.WEBSOCKET
    assert config.runtime.is_websocket_endpoint is True


def test_resources_transport_serialize_from_new_way(tmp_path):
    config = TrussConfig(runtime=Runtime(transport=WebsocketOptions()))
    out_path = tmp_path / "out.yaml"
    config.write_to_yaml_file(out_path, verbose=False)

    dumped = yaml.safe_load(out_path.read_text())
    assert dumped["runtime"]["transport"]["kind"] == "websocket"
    assert dumped["runtime"]["is_websocket_endpoint"] is True


def test_resources_transport_serialize_from_old_way(tmp_path):
    yaml_content = """
    runtime:
      is_websocket_endpoint: true
    """
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml_content)

    config = TrussConfig.from_yaml(config_path)

    out_path = tmp_path / "out.yaml"
    config.write_to_yaml_file(out_path, verbose=False)

    dumped = yaml.safe_load(out_path.read_text())
    assert dumped["runtime"]["transport"]["kind"] == "websocket"
    assert dumped["runtime"]["is_websocket_endpoint"] is True


def test_resources_transport_correct_serialize_from_legacy(tmp_path):
    config = TrussConfig()

    out_path = tmp_path / "out.yaml"
    config.write_to_yaml_file(out_path, verbose=False)

    dumped = yaml.safe_load(out_path.read_text())
    assert "runtime" not in dumped

    config_new = TrussConfig.from_yaml(out_path)
    assert config_new.runtime.transport.kind == TransportKind.HTTP
    assert config_new.runtime.is_websocket_endpoint is False


def test_resources_transport_correct_serialize(tmp_path):
    config = TrussConfig()
    config.runtime.is_websocket_endpoint = True

    out_path = tmp_path / "out.yaml"
    config.write_to_yaml_file(out_path, verbose=False)

    dumped = yaml.safe_load(out_path.read_text())
    assert dumped["runtime"]["transport"]["kind"] == "websocket"
    assert dumped["runtime"]["is_websocket_endpoint"] is True


def test_resources_transport_correct_serialize_from(tmp_path):
    config = TrussConfig()
    config.runtime.transport = WebsocketOptions()

    out_path = tmp_path / "out.yaml"
    config.write_to_yaml_file(out_path, verbose=False)

    dumped = yaml.safe_load(out_path.read_text())
    assert dumped["runtime"]["transport"]["kind"] == "websocket"
    assert dumped["runtime"]["is_websocket_endpoint"] is True


def test_validate_on_assignment():
    config = TrussConfig()
    with pytest.raises(pydantic.ValidationError, match="should be a valid boolean"):
        config.runtime.is_websocket_endpoint = 123

    with pytest.raises(pydantic.ValidationError):
        config.python_version = "3.7"

    with pytest.raises(pydantic.ValidationError):
        config.python_version = "py27"

    with pytest.raises(pydantic.ValidationError):
        config.python_version = "py27"

    with pytest.raises(
        pydantic.ValidationError, match="should be greater than or equal to 1"
    ):
        config.resources.node_count = -10


def test_validate_extra_fields(tmp_path):
    yaml_with_extra_content = """
    model_name: My Model
    what_is_this_field: true
    """
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml_with_extra_content)

    # Plain parsing should pass.
    config = TrussConfig.from_yaml(config_path)
    # Explicit validation with extras not.
    with pytest.raises(
        pydantic.ValidationError,
        match="Extra fields not allowed: \[what_is_this_field\]",
    ):
        config.validate_forbid_extra()


@pytest.mark.parametrize(
    "python_version, expected_python_version",
    [
        ("py39", "py39"),
        ("py310", "py310"),
        ("py311", "py311"),
        ("py312", "py312"),
        ("py313", "py313"),
        ("py314", "py314"),
    ],
)
def test_map_to_supported_python_version(python_version, expected_python_version):
    out_python_version = _map_to_supported_python_version(python_version)
    assert out_python_version == expected_python_version


def test_not_supported_python_minor_versions():
    with pytest.raises(
        ValueError,
        match="Mapping python version 3.6 to 3.9, "
        "the lowest version that Truss currently supports.",
    ):
        _map_to_supported_python_version("py36")
    with pytest.raises(
        ValueError,
        match="Mapping python version 3.7 to 3.9, "
        "the lowest version that Truss currently supports.",
    ):
        _map_to_supported_python_version("py37")


def test_not_supported_python_major_versions():
    with pytest.raises(NotImplementedError, match="Only python version 3 is supported"):
        _map_to_supported_python_version("py211")


def test_supported_versions_are_sorted():
    semvers = [packaging.version.parse(v) for v in constants.SUPPORTED_PYTHON_VERSIONS]
    semvers_sorted = sorted(semvers)
    assert semvers == semvers_sorted, (
        f"{constants.SUPPORTED_PYTHON_VERSIONS} must be sorted ascendingly"
    )


def test_docker_server_start_command_single_line_valid():
    """Single-line start_command should be valid."""
    docker_server = DockerServer(
        start_command='sh -c "vllm serve model --port 8000"',
        server_port=8000,
        predict_endpoint="/v1/chat/completions",
        readiness_endpoint="/health",
        liveness_endpoint="/health",
    )
    assert docker_server.start_command == 'sh -c "vllm serve model --port 8000"'


def test_docker_server_start_command_with_newline_valid():
    """start_command containing newlines should be valid (handled by configparser)."""
    multiline_command = "sh -c '\necho hello\n'"
    docker_server = DockerServer(
        start_command=multiline_command,
        server_port=8000,
        predict_endpoint="/v1/chat/completions",
        readiness_endpoint="/health",
        liveness_endpoint="/health",
    )
    assert docker_server.start_command == multiline_command


@pytest.mark.parametrize("yaml_file", ["literal_block.yaml", "folded_block.yaml"])
def test_docker_server_start_command_yaml_with_newlines_valid(
    test_data_path, yaml_file
):
    """YAML syntaxes that preserve/add newlines (| and >) are now valid."""
    config_path = test_data_path / "docker_server_start_command" / yaml_file

    config = TrussConfig.from_yaml(config_path)
    # These YAML syntaxes preserve newlines, which is now supported
    assert "\n" in config.docker_server.start_command


@pytest.mark.parametrize(
    "yaml_file, expected_command",
    [
        ("folded_chomped.yaml", "sh -c /app/server"),
        ("plain_multiline.yaml", "sh -c /app/server"),
        ("backslash_continuation.yaml", "sh -c \\ /app/minimal-server"),
    ],
)
def test_docker_server_start_command_yaml_folding(
    test_data_path, yaml_file, expected_command
):
    """YAML syntaxes like >- and plain multiline fold newlines to spaces."""
    config_path = test_data_path / "docker_server_start_command" / yaml_file

    config = TrussConfig.from_yaml(config_path)
    assert "\n" not in config.docker_server.start_command
    assert config.docker_server.start_command == expected_command


@pytest.mark.parametrize(
    "run_as_user_id,expected,raises",
    [
        pytest.param(1000, 1000, does_not_raise(), id="valid_nonzero"),
        pytest.param(None, None, does_not_raise(), id="default_none"),
        pytest.param(
            0,
            None,
            pytest.raises(pydantic.ValidationError, match="run_as_user_id cannot be 0"),
            id="zero_rejected",
        ),
    ],
)
def test_docker_server_run_as_user_id(run_as_user_id, expected, raises):
    with raises:
        docker_server = DockerServer(
            start_command="python main.py",
            server_port=8000,
            predict_endpoint="/predict",
            readiness_endpoint="/health",
            liveness_endpoint="/health",
            run_as_user_id=run_as_user_id,
        )
        assert docker_server.run_as_user_id == expected


# =============================================================================
# Weights Configuration Tests
# =============================================================================


class TestWeightsSource:
    """Tests for the new WeightsSource model."""

    @pytest.mark.parametrize("resource", ["acme/private-model", "hf-user"])
    def test_hf_oidc(self, resource):
        source = WeightsSource.model_validate(
            {
                "source": "hf://acme/private-model@main",
                "mount_location": "/models/weights",
                "auth": {"auth_method": "hf_oidc", "hf_oidc_resource": resource},
            },
            context={"forbid_extra": True},
        )
        assert source.auth.auth_method == WeightsAuthMethod.HF_OIDC
        assert source.auth.hf_oidc_resource == resource

    @pytest.mark.parametrize("resource", [None, ""])
    def test_hf_oidc_requires_resource(self, resource):
        with pytest.raises(
            pydantic.ValidationError, match="hf_oidc_resource must be provided"
        ):
            WeightsAuth(auth_method="HF_OIDC", hf_oidc_resource=resource)

    @pytest.mark.parametrize(
        "field",
        [
            "auth_secret_name",
            "aws_oidc_role_arn",
            "aws_oidc_region",
            "gcp_oidc_service_account",
            "gcp_oidc_workload_id_provider",
            "aws_assume_role_arn",
            "aws_assume_role_region",
        ],
    )
    def test_hf_oidc_rejects_other_auth_fields(self, field):
        with pytest.raises(
            pydantic.ValidationError, match=f"{field} cannot be specified"
        ):
            WeightsAuth(
                auth_method="HF_OIDC", hf_oidc_resource="hf-user", **{field: "value"}
            )

    @pytest.mark.parametrize(
        "method", [method for method in WeightsAuthMethod if method != "HF_OIDC"]
    )
    def test_hf_oidc_resource_requires_hf_oidc(self, method):
        with pytest.raises(
            pydantic.ValidationError, match="hf_oidc_resource cannot be specified"
        ):
            WeightsAuth(auth_method=method, hf_oidc_resource="hf-user")

    @pytest.mark.parametrize(
        "source",
        [
            "s3://bucket/model",
            "gs://bucket/model",
            "azure://account/container/model",
            "r2://account.bucket/model",
            "cw://bucket/model",
            "https://example.com/model",
        ],
    )
    def test_hf_oidc_requires_huggingface_source(self, source):
        with pytest.raises(
            pydantic.ValidationError, match="HF_OIDC authentication requires"
        ):
            WeightsSource(
                source=source,
                mount_location="/models/weights",
                auth=WeightsAuth(auth_method="HF_OIDC", hf_oidc_resource="hf-user"),
            )

    def test_hf_oidc_rejects_top_level_secret(self):
        with pytest.raises(
            pydantic.ValidationError,
            match="auth_secret_name cannot be specified when auth_method is HF_OIDC",
        ):
            WeightsSource(
                source="hf://acme/private-model",
                mount_location="/models/weights",
                auth_secret_name="hf-token",
                auth=WeightsAuth(auth_method="HF_OIDC", hf_oidc_resource="hf-user"),
            )

    def test_huggingface_source_basic(self):
        """HuggingFace source with revision in URI should work."""
        source = WeightsSource(
            source="hf://meta-llama/Llama-2-7b@main", mount_location="/models/llama"
        )
        assert source.source == "hf://meta-llama/Llama-2-7b@main"
        assert source.mount_location == "/models/llama"
        assert source.is_huggingface is True
        assert source.auth_secret_name is None

    def test_huggingface_source_with_patterns(self):
        """HuggingFace source with allow/ignore patterns."""
        source = WeightsSource(
            source="hf://meta-llama/Llama-2-7b@main",
            mount_location="/models/llama",
            allow_patterns=["*.safetensors", "config.json"],
            ignore_patterns=["*.md"],
        )
        assert source.allow_patterns == ["*.safetensors", "config.json"]
        assert source.ignore_patterns == ["*.md"]

    def test_s3_source_basic(self):
        """S3 source should work."""
        source = WeightsSource(
            source="s3://my-bucket/models/llama",
            mount_location="/models/llama",
            auth_secret_name="aws_credentials",
        )
        assert source.source == "s3://my-bucket/models/llama"
        assert source.is_huggingface is False

    def test_gcs_source_basic(self):
        """GCS source should work without revision."""
        source = WeightsSource(
            source="gs://my-bucket/models/llama",
            mount_location="/models/llama",
            auth_secret_name="gcp_service_account",
        )
        assert source.source == "gs://my-bucket/models/llama"
        assert source.is_huggingface is False

    def test_azure_source_basic(self):
        """Azure source should work without revision."""
        source = WeightsSource(
            source="azure://myaccount/container/llama",
            mount_location="/models/llama",
            auth_secret_name="azure_credentials",
        )
        assert source.source == "azure://myaccount/container/llama"
        assert source.is_huggingface is False

    def test_r2_source_basic(self):
        """R2 source should work without revision."""
        source = WeightsSource(
            source="r2://account_id.bucket/models/llama",
            mount_location="/models/llama",
            auth_secret_name="r2_credentials",
        )
        assert source.source == "r2://account_id.bucket/models/llama"
        assert source.is_huggingface is False

    def test_cw_source_basic(self):
        """CoreWeave source should work without revision."""
        source = WeightsSource(
            source="cw://my-bucket/models/llama",
            mount_location="/models/llama",
            auth_secret_name="cw_credentials",
        )
        assert source.source == "cw://my-bucket/models/llama"
        assert source.is_huggingface is False

    def test_cw_source_bucket_only(self):
        """CoreWeave source should work with a bucket and no path."""
        source = WeightsSource(source="cw://my-bucket", mount_location="/models/llama")
        assert source.source == "cw://my-bucket"
        assert source.is_huggingface is False

    @pytest.mark.parametrize(
        "uri", ["ngc://my-org/my-team/llama-nim:1.0.3", "ngc://my-org/llama-nim:v2"]
    )
    def test_ngc_source_basic(self, uri):
        """NGC source accepts org[/team]/model:version."""
        source = WeightsSource(
            source=uri, mount_location="/models/llama", auth_secret_name="ngc_api_key"
        )
        assert source.source == uri
        assert source.is_huggingface is False

    @pytest.mark.parametrize(
        "uri",
        [
            "ngc://",
            "ngc://my-org/llama-nim",
            "ngc://my-org/llama-nim:",
            "ngc://llama-nim:1.0",
            "ngc://a/b/c/d:1.0",
            "ngc://my-org//llama-nim:1.0",
            "ngc://my-org/llama-nim@main",
        ],
    )
    def test_invalid_ngc_uri_format(self, uri):
        """NGC URI needs an org, a model and a version."""
        with pytest.raises(pydantic.ValidationError, match="Invalid NGC URI format"):
            WeightsSource(source=uri, mount_location="/models/llama")

    def test_https_source_basic(self):
        """HTTPS source should work for direct URL downloads."""
        source = WeightsSource(
            source="https://example.com/models/weights.bin",
            mount_location="/models/weights.bin",
        )
        assert source.source == "https://example.com/models/weights.bin"
        assert source.is_huggingface is False

    def test_https_source_with_auth(self):
        """HTTPS source with auth secret should work."""
        source = WeightsSource(
            source="https://private.example.com/models/weights.bin",
            mount_location="/models/weights.bin",
            auth_secret_name="http_auth_token",
        )
        assert source.source == "https://private.example.com/models/weights.bin"
        assert source.auth_secret_name == "http_auth_token"

    def test_https_source_invalid_format(self):
        """HTTPS source with invalid format should fail."""
        with pytest.raises(pydantic.ValidationError, match="Invalid HTTPS URL format"):
            WeightsSource(
                source="https:///path/only",  # Missing hostname
                mount_location="/models/weights.bin",
            )

    def test_mount_location_must_be_absolute(self):
        """mount_location must be an absolute path."""
        with pytest.raises(pydantic.ValidationError, match="must be an absolute path"):
            WeightsSource(
                source="hf://meta-llama/Llama-2-7b@main",
                mount_location="models/llama",  # Relative path - should fail
            )

    def test_cloud_storage_rejects_at_symbol(self):
        """Cloud storage sources should reject @ revision syntax."""
        with pytest.raises(
            pydantic.ValidationError,
            match="@ revision syntax is only valid for HuggingFace",
        ):
            WeightsSource(
                source="s3://my-bucket/models/llama@main",
                mount_location="/models/llama",
            )
        with pytest.raises(
            pydantic.ValidationError,
            match="@ revision syntax is only valid for HuggingFace",
        ):
            WeightsSource(
                source="gs://my-bucket/models/llama@main",
                mount_location="/models/llama",
            )
        with pytest.raises(
            pydantic.ValidationError,
            match="@ revision syntax is only valid for HuggingFace",
        ):
            WeightsSource(
                source="azure://myaccount/container/path@main",
                mount_location="/models/llama",
            )
        with pytest.raises(
            pydantic.ValidationError,
            match="@ revision syntax is only valid for HuggingFace",
        ):
            WeightsSource(
                source="r2://account_id.bucket/path@main",
                mount_location="/models/llama",
            )
        with pytest.raises(
            pydantic.ValidationError,
            match="@ revision syntax is only valid for HuggingFace",
        ):
            WeightsSource(
                source="cw://bucket/path@main", mount_location="/models/llama"
            )

    def test_source_cannot_be_empty(self):
        """source must have at least 1 character."""
        with pytest.raises(pydantic.ValidationError):
            WeightsSource(source="", mount_location="/models/llama")

    def test_hf_source_without_revision(self):
        """HuggingFace source should work without revision in URI."""
        source = WeightsSource(
            source="hf://meta-llama/Llama-2-7b", mount_location="/models/llama"
        )
        assert source.is_huggingface is True
        assert source.source == "hf://meta-llama/Llama-2-7b"

    def test_source_missing_scheme(self):
        """Source without URI scheme should error."""
        with pytest.raises(pydantic.ValidationError, match="missing a URI scheme"):
            WeightsSource(
                source="meta-llama/Llama-2-7b", mount_location="/models/llama"
            )

    def test_unsupported_uri_scheme(self):
        """Unsupported URI schemes should error."""
        with pytest.raises(
            pydantic.ValidationError, match="Unsupported source scheme 'ftp://'"
        ):
            WeightsSource(
                source="ftp://server/models/llama", mount_location="/models/llama"
            )

    def test_invalid_s3_uri_format(self):
        """S3 URI without bucket should error."""
        with pytest.raises(pydantic.ValidationError, match="Invalid S3 URI format"):
            WeightsSource(source="s3://", mount_location="/models/llama")

    def test_invalid_gs_uri_format(self):
        """GCS URI without bucket should error."""
        with pytest.raises(pydantic.ValidationError, match="Invalid GS URI format"):
            WeightsSource(source="gs://", mount_location="/models/llama")

    def test_invalid_azure_uri_format(self):
        """Azure URI without account should error."""
        with pytest.raises(pydantic.ValidationError, match="Invalid AZURE URI format"):
            WeightsSource(source="azure://", mount_location="/models/llama")

    def test_invalid_r2_uri_format(self):
        """R2 URI without bucket should error."""
        with pytest.raises(pydantic.ValidationError, match="Invalid R2 URI format"):
            WeightsSource(source="r2://", mount_location="/models/llama")

    def test_invalid_cw_uri_format(self):
        """CoreWeave URI without bucket should error."""
        with pytest.raises(pydantic.ValidationError, match="Invalid CW URI format"):
            WeightsSource(source="cw://", mount_location="/models/llama")

    def test_invalid_hf_uri_format(self):
        """HuggingFace URI without repo should error."""
        with pytest.raises(
            pydantic.ValidationError, match="Invalid HuggingFace URI format"
        ):
            WeightsSource(source="hf://", mount_location="/models/llama")

    def test_aws_oidc_missing_role_arn(self):
        """AWS OIDC without role ARN should error."""
        with pytest.raises(
            pydantic.ValidationError, match="aws_oidc_role_arn must be provided"
        ):
            WeightsAuth(
                auth_method=WeightsAuthMethod.AWS_OIDC, aws_oidc_region="us-west-2"
            )

    def test_aws_oidc_missing_region(self):
        """AWS OIDC without region should error."""
        with pytest.raises(
            pydantic.ValidationError, match="aws_oidc_region must be provided"
        ):
            WeightsAuth(
                auth_method=WeightsAuthMethod.AWS_OIDC,
                aws_oidc_role_arn="arn:aws:iam::123456789:role/my-role",
            )

    def test_gcp_oidc_missing_service_account(self):
        """GCP OIDC without service account should error."""
        with pytest.raises(
            pydantic.ValidationError, match="gcp_oidc_service_account must be provided"
        ):
            WeightsAuth(
                auth_method=WeightsAuthMethod.GCP_OIDC,
                gcp_oidc_workload_id_provider="projects/123456/locations/global/workloadIdentityPools/my-pool/providers/my-provider",
            )

    def test_gcp_oidc_missing_workload_id_provider(self):
        """GCP OIDC without workload identity provider should error."""
        with pytest.raises(
            pydantic.ValidationError,
            match="gcp_oidc_workload_id_provider must be provided",
        ):
            WeightsAuth(
                auth_method=WeightsAuthMethod.GCP_OIDC,
                gcp_oidc_service_account="my-service-account@my-project.iam.gserviceaccount.com",
            )

    def test_auth_secret_name_conflict_error(self):
        """auth_secret_name cannot be specified in both locations."""
        with pytest.raises(pydantic.ValidationError, match="cannot be specified both"):
            WeightsSource(
                source="s3://my-bucket/models/weights",
                mount_location="/models/weights",
                auth_secret_name="my-secret-top",
                auth=WeightsAuth(
                    auth_method=WeightsAuthMethod.CUSTOM_SECRET,
                    auth_secret_name="my-secret-nested",
                ),
            )

    def test_custom_secret_requires_auth_secret_name(self):
        """CUSTOM_SECRET auth_method requires auth_secret_name."""
        with pytest.raises(
            pydantic.ValidationError,
            match="auth_secret_name must be provided when auth_method is CUSTOM_SECRET",
        ):
            WeightsAuth(auth_method=WeightsAuthMethod.CUSTOM_SECRET)

    def test_auth_secret_name_requires_custom_secret_method(self):
        """auth_secret_name requires CUSTOM_SECRET auth_method."""
        with pytest.raises(
            pydantic.ValidationError,
            match="auth_secret_name cannot be specified when auth_method is AWS_OIDC",
        ):
            WeightsAuth(
                auth_method=WeightsAuthMethod.AWS_OIDC,
                auth_secret_name="my-secret",
                aws_oidc_role_arn="arn:aws:iam::123456789:role/my-role",
                aws_oidc_region="us-west-2",
            )

    def test_custom_secret_with_auth_secret_name_valid(self):
        """CUSTOM_SECRET with auth_secret_name should be valid."""
        auth = WeightsAuth(
            auth_method=WeightsAuthMethod.CUSTOM_SECRET, auth_secret_name="my-secret"
        )
        assert auth.auth_method == WeightsAuthMethod.CUSTOM_SECRET
        assert auth.auth_secret_name == "my-secret"

    def test_aws_assume_role_valid(self):
        """AWS_ASSUME_ROLE with role ARN and region is valid."""
        auth = WeightsAuth(
            auth_method=WeightsAuthMethod.AWS_ASSUME_ROLE,
            aws_assume_role_arn="arn:aws:iam::123456789:role/my-role",
            aws_assume_role_region="us-west-2",
        )
        assert auth.auth_method == WeightsAuthMethod.AWS_ASSUME_ROLE
        assert auth.aws_assume_role_arn == "arn:aws:iam::123456789:role/my-role"
        assert auth.aws_assume_role_region == "us-west-2"

    def test_aws_assume_role_missing_role_arn(self):
        """AWS assume-role without role ARN should error."""
        with pytest.raises(
            pydantic.ValidationError, match="aws_assume_role_arn must be provided"
        ):
            WeightsAuth(
                auth_method=WeightsAuthMethod.AWS_ASSUME_ROLE,
                aws_assume_role_region="us-west-2",
            )

    def test_aws_assume_role_missing_region(self):
        """AWS assume-role without region should error."""
        with pytest.raises(
            pydantic.ValidationError, match="aws_assume_role_region must be provided"
        ):
            WeightsAuth(
                auth_method=WeightsAuthMethod.AWS_ASSUME_ROLE,
                aws_assume_role_arn="arn:aws:iam::123456789:role/my-role",
            )

    def test_aws_assume_role_with_oidc_params_error(self):
        """AWS assume-role cannot have OIDC parameters."""
        with pytest.raises(
            pydantic.ValidationError, match="aws_oidc_role_arn cannot be specified"
        ):
            WeightsAuth(
                auth_method=WeightsAuthMethod.AWS_ASSUME_ROLE,
                aws_assume_role_arn="arn:aws:iam::123456789:role/my-role",
                aws_assume_role_region="us-west-2",
                aws_oidc_role_arn="arn:aws:iam::123456789:role/my-role",
            )

    def test_aws_oidc_with_assume_role_params_error(self):
        """AWS OIDC cannot have assume-role parameters."""
        with pytest.raises(
            pydantic.ValidationError, match="aws_assume_role_arn cannot be specified"
        ):
            WeightsAuth(
                auth_method=WeightsAuthMethod.AWS_OIDC,
                aws_oidc_role_arn="arn:aws:iam::123456789:role/my-role",
                aws_oidc_region="us-west-2",
                aws_assume_role_arn="arn:aws:iam::123456789:role/my-role",
            )

    def test_aws_oidc_with_gcp_params_error(self):
        """AWS OIDC cannot have GCP parameters."""
        with pytest.raises(
            pydantic.ValidationError,
            match="gcp_oidc_service_account cannot be specified",
        ):
            WeightsAuth(
                auth_method=WeightsAuthMethod.AWS_OIDC,
                aws_oidc_role_arn="arn:aws:iam::123456789:role/my-role",
                aws_oidc_region="us-west-2",
                gcp_oidc_service_account="my-service-account@project.iam.gserviceaccount.com",
            )

    def test_gcp_oidc_with_aws_params_error(self):
        """GCP OIDC cannot have AWS parameters."""
        with pytest.raises(
            pydantic.ValidationError, match="aws_oidc_role_arn cannot be specified"
        ):
            WeightsAuth(
                auth_method=WeightsAuthMethod.GCP_OIDC,
                gcp_oidc_service_account="my-service-account@project.iam.gserviceaccount.com",
                gcp_oidc_workload_id_provider="projects/123/locations/global/workloadIdentityPools/my-pool/providers/my-provider",
                aws_oidc_role_arn="arn:aws:iam::123456789:role/my-role",
            )


class TestWeights:
    """Tests for the Weights model (list of WeightsSource)."""

    def test_empty_weights(self):
        """Empty weights list should work."""
        weights = Weights([])
        assert weights.sources == []

    def test_single_hf_source(self):
        """Single HuggingFace source."""
        weights = Weights(
            [
                WeightsSource(
                    source="hf://meta-llama/Llama-2-7b@main",
                    mount_location="/models/llama",
                )
            ]
        )
        assert len(weights.sources) == 1
        assert weights.sources[0].is_huggingface is True

    def test_multi_source_weights(self):
        """Multiple sources from different providers."""
        weights = Weights(
            [
                WeightsSource(
                    source="hf://meta-llama/Llama-2-7b@main",
                    mount_location="/models/base",
                ),
                WeightsSource(
                    source="s3://my-bucket/adapters/lora",
                    mount_location="/models/adapter",
                    auth_secret_name="aws_credentials",
                ),
            ]
        )
        assert len(weights.sources) == 2
        assert weights.sources[0].is_huggingface is True
        assert weights.sources[1].is_huggingface is False

    def test_duplicate_mount_location_error(self):
        """Duplicate mount_location should error."""
        with pytest.raises(
            pydantic.ValidationError, match="Duplicate mount_location '/models/llama'"
        ):
            Weights(
                [
                    WeightsSource(
                        source="hf://meta-llama/Llama-2-7b@main",
                        mount_location="/models/llama",
                    ),
                    WeightsSource(
                        source="s3://my-bucket/adapters/lora",
                        mount_location="/models/llama",  # Duplicate - should fail
                        auth_secret_name="aws_credentials",
                    ),
                ]
            )


class TestTrussConfigWeights:
    """Tests for weights field in TrussConfig."""

    @pytest.mark.parametrize("verbose", [False, True])
    def test_hf_oidc_yaml_roundtrip(self, tmp_path, verbose):
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            """
weights:
  - source: hf://acme/private-model@main
    mount_location: /models/weights
    auth:
      auth_method: HF_OIDC
      hf_oidc_resource: acme/private-model
"""
        )
        config = TrussConfig.from_yaml(config_path)
        config.write_to_yaml_file(config_path, verbose=verbose)
        reloaded = TrussConfig.from_yaml(config_path)
        assert reloaded.weights == config.weights
        auth = reloaded.weights.sources[0].auth
        assert auth.auth_method == WeightsAuthMethod.HF_OIDC
        assert auth.hf_oidc_resource == "acme/private-model"

    def test_empty_weights_config(self, default_config):
        """Empty weights should work."""
        config = TrussConfig()
        assert config.weights.sources == []

    def test_weights_from_yaml(self, tmp_path):
        """Weights should be parsed from YAML."""
        yaml_content = """
        weights:
          - source: "hf://meta-llama/Llama-2-7b@main"
            mount_location: "/models/llama"
          - source: "s3://my-bucket/models/adapter"
            mount_location: "/models/adapter"
            auth_secret_name: "aws_credentials"
        """
        config_path = tmp_path / "config.yaml"
        config_path.write_text(yaml_content)

        config = TrussConfig.from_yaml(config_path)
        assert len(config.weights.sources) == 2
        assert config.weights.sources[0].source == "hf://meta-llama/Llama-2-7b@main"
        assert config.weights.sources[1].source == "s3://my-bucket/models/adapter"

    def test_cannot_use_both_model_cache_and_weights(self, tmp_path):
        """Should error if both model_cache and weights are specified."""
        yaml_content = """
        model_cache:
          - repo_id: "test/model"
            use_volume: false
        weights:
          - source: "hf://meta-llama/Llama-2-7b@main"
            mount_location: "/models/llama"
        """
        config_path = tmp_path / "config.yaml"
        config_path.write_text(yaml_content)

        with pytest.raises(ValueError, match="only one of `model_cache` and `weights`"):
            TrussConfig.from_yaml(config_path)

    def test_weights_serialization_roundtrip(self, tmp_path):
        """Weights should serialize and deserialize correctly."""
        config = TrussConfig(
            weights=Weights(
                [
                    WeightsSource(
                        source="hf://meta-llama/Llama-2-7b@main",
                        mount_location="/models/llama",
                        allow_patterns=["*.safetensors"],
                    )
                ]
            )
        )

        out_path = tmp_path / "out.yaml"
        config.write_to_yaml_file(out_path, verbose=True)

        config_new = TrussConfig.from_yaml(out_path)
        assert len(config_new.weights.sources) == 1
        assert config_new.weights.sources[0].source == "hf://meta-llama/Llama-2-7b@main"
        assert config_new.weights.sources[0].mount_location == "/models/llama"
        assert config_new.weights.sources[0].allow_patterns == ["*.safetensors"]


class TestTrussConfigVolumeMounts:
    @pytest.mark.parametrize("verbose", [False, True])
    @pytest.mark.parametrize("policy", [None, "pinned", "watch"])
    @pytest.mark.parametrize("source", ["bdn:weights/llama", "bdn:weights/llama:prod"])
    def test_bdn_mount_update_policy_roundtrip(self, tmp_path, source, policy, verbose):
        mount = {"source": source, "path": "/models/llama"}
        if policy is not None:
            mount["update_policy"] = policy
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump({"bdn": {"mounts": [mount]}}))

        config = TrussConfig.from_yaml(path)
        config.validate_forbid_extra()
        assert config.bdn.mounts[0].update_policy == BDNUpdatePolicy(policy or "pinned")
        config.write_to_yaml_file(path, verbose=verbose)
        serialized = yaml.safe_load(path.read_text())["bdn"]["mounts"][0]
        assert serialized.get("update_policy", "pinned") == (policy or "pinned")
        assert ("update_policy" in serialized) == (policy == "watch")
        request_mount = config.to_dict()["bdn"]["mounts"][0]
        assert ("update_policy" in request_mount) == (policy == "watch")
        if policy == "watch":
            assert request_mount["update_policy"] == "watch"
        assert TrussConfig.from_yaml(path).bdn == config.bdn

    @pytest.mark.parametrize("policy", ["auto", "WATCH", "", None, True, {}])
    def test_bdn_mount_rejects_invalid_update_policy(self, policy):
        with pytest.raises(pydantic.ValidationError, match="update_policy"):
            BDNVolumeMount.model_validate(
                {
                    "source": "bdn:weights/llama:prod",
                    "path": "/models/llama",
                    "update_policy": policy,
                }
            )

    @pytest.mark.parametrize("digest", ["abcdef012345", "b3:" + "a" * 64])
    @pytest.mark.parametrize("policy", ["pinned", "watch"])
    def test_bdn_mount_digest_update_policy(self, digest, policy):
        context = (
            pytest.raises(pydantic.ValidationError, match="requires a tag or head")
            if policy == "watch"
            else does_not_raise()
        )
        with context:
            BDNVolumeMount(
                source=f"bdn:weights/llama@{digest}",
                path="/models/llama",
                update_policy=policy,
            )

    @pytest.mark.parametrize("verbose", [False, True])
    @pytest.mark.parametrize(
        "filters",
        [
            {},
            {"include": [], "exclude": []},
            {"include": ["*.safetensors", "**/*.json", 'quoted"name.json']},
            {"exclude": ["private/"]},
            {"include": ["*.json"], "exclude": ["private/"]},
        ],
    )
    def test_bdn_mount_filters_roundtrip(self, tmp_path, filters, verbose):
        mount = {"source": "bdn:weights/llama:prod", "path": "/models/llama", **filters}
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump({"bdn": {"mounts": [mount]}}))
        config = TrussConfig.from_yaml(path)
        assert config.bdn.mounts[0].include == filters.get("include", [])
        assert config.bdn.mounts[0].exclude == filters.get("exclude", [])
        config.write_to_yaml_file(path, verbose=verbose)
        serialized = yaml.safe_load(path.read_text())["bdn"]["mounts"][0]
        for key in ("include", "exclude"):
            assert serialized.get(key, []) == filters.get(key, [])
        assert TrussConfig.from_yaml(path).bdn == config.bdn

    @pytest.mark.parametrize("field", ["include", "exclude"])
    @pytest.mark.parametrize(
        "value",
        [
            None,
            "*.json",
            [1],
            [None],
            [""],
            [" "],
            ["file "],
            ["/file"],
            ["../file"],
            ["a/./file"],
            ["a//file"],
            ["private//"],
            ["private///"],
            ["a\\file"],
            ["file\0"],
        ],
    )
    def test_bdn_mount_rejects_invalid_filters(self, field, value):
        with pytest.raises(pydantic.ValidationError, match=field):
            BDNVolumeMount.model_validate(
                {"source": "bdn:weights/llama", "path": "/models/llama", field: value}
            )

    def test_bdn_from_yaml(self, tmp_path):
        yaml_content = """
        bdn:
          mounts:
            - source: bdn:weights/some-model:mytag
              path: /models/some-model
          access:
            - namespace: weights
              grants: [pull]
            - namespace: checkpoints
              grants: [pull, push, tag, inspect, delete]
          hotload:
            enabled: true
        """
        config_path = tmp_path / "config.yaml"
        config_path.write_text(yaml_content)

        config = TrussConfig.from_yaml(config_path)

        assert config.bdn.mounts == [
            BDNVolumeMount(
                source="bdn:weights/some-model:mytag", path="/models/some-model"
            )
        ]
        assert config.bdn.access == [
            BDNAccess(namespace="weights", grants=[BDNAccessGrant.PULL]),
            BDNAccess(
                namespace="checkpoints",
                grants=[
                    BDNAccessGrant.PULL,
                    BDNAccessGrant.PUSH,
                    BDNAccessGrant.TAG,
                    BDNAccessGrant.INSPECT,
                    BDNAccessGrant.DELETE,
                ],
            ),
        ]
        assert config.bdn.hotload == BDNHotload(enabled=True)

    def test_bdn_serialization_roundtrip(self, tmp_path):
        config = TrussConfig(
            bdn=BDNConfig(
                mounts=[
                    BDNVolumeMount(
                        source="bdn:weights/some-model:mytag", path="/models/some-model"
                    )
                ],
                access=[
                    BDNAccess(
                        namespace="checkpoints",
                        grants=[BDNAccessGrant.PULL, BDNAccessGrant.PUSH],
                    )
                ],
                hotload=BDNHotload(enabled=True),
            )
        )
        config_path = tmp_path / "config.yaml"
        config.write_to_yaml_file(config_path, verbose=False)

        serialized = yaml.safe_load(config_path.read_text())
        assert serialized["bdn"] == {
            "mounts": [
                {"source": "bdn:weights/some-model:mytag", "path": "/models/some-model"}
            ],
            "access": [{"namespace": "checkpoints", "grants": ["pull", "push"]}],
            "hotload": {"enabled": True},
        }
        parsed_config = TrussConfig.from_yaml(config_path)
        assert parsed_config.bdn == config.bdn

    @pytest.mark.parametrize(
        "source",
        [
            "weights/llama:prod",
            "ftp://weights/llama",
            "bdn://weights/llama:prod",
            "bdn:foo",
            "bdn:/llama:prod",
            "bdn:weights/:prod",
            "bdn:weights/llama:",
            "bdn:weights/models/llama:prod",
            "bdn:weights/llama:prod:extra",
            "bdn:weights/llama@not-a-digest",
            "bdn:weights/llama@abcdef01234",
            "bdn:weights/llama@b3:abcdef01234",
            f"bdn:weights/llama@{'a' * 65}",
            f"bdn:weights/llama@b3:{'a' * 65}",
            "bdn:weights/llama@b3:",
            "bdn:weights/llama@abcdef012345:prod",
        ],
    )
    def test_volume_source_rejects_invalid_reference(self, source):
        with pytest.raises(pydantic.ValidationError):
            BDNVolumeMount(source=source, path="/models/llama")

    @pytest.mark.parametrize(
        "source",
        [
            "bdn:weights/llama",
            "bdn:weights/llama:prod",
            "bdn:weights/llama@abcdef012345",
            "bdn:weights/llama@b3:ABCDEF012345",
            f"bdn:weights/llama@{'a' * 64}",
        ],
    )
    def test_volume_source_accepts_supported_references(self, source):
        volume_mount = BDNVolumeMount(source=source, path="/models/llama")

        assert volume_mount.source == source

    def test_volume_mount_requires_absolute_path(self):
        with pytest.raises(pydantic.ValidationError, match="absolute path"):
            BDNVolumeMount(source="bdn:weights/llama:prod", path="models/llama")

    def test_volume_mount_normalizes_path(self):
        volume_mount = BDNVolumeMount(
            source="bdn:weights/llama:prod", path="/models/./llama/"
        )

        assert volume_mount.path == "/models/llama"

    def test_volume_mount_paths_must_be_unique(self):
        with pytest.raises(
            pydantic.ValidationError, match="Duplicate volume mount path"
        ):
            BDNConfig(
                mounts=[
                    BDNVolumeMount(source="bdn:weights/llama:prod", path="/models"),
                    BDNVolumeMount(source="bdn:weights/mistral:prod", path="/models/"),
                ]
            )

    @pytest.mark.parametrize("grant", list(BDNAccessGrant))
    def test_bdn_access_accepts_supported_grants(self, grant):
        access = BDNAccess(namespace="weights", grants=[grant.value])

        assert access.grants == [grant]

    @pytest.mark.parametrize("grant", ["admin", "tags", "write"])
    def test_bdn_access_rejects_unknown_grants(self, grant):
        with pytest.raises(pydantic.ValidationError):
            BDNAccess(namespace="weights", grants=[grant])

    def test_bdn_access_requires_grants(self):
        with pytest.raises(pydantic.ValidationError):
            BDNAccess(namespace="weights", grants=[])

    def test_bdn_access_grants_must_be_unique(self):
        with pytest.raises(pydantic.ValidationError, match="grants must be unique"):
            BDNAccess(namespace="weights", grants=["pull", "pull"])

    def test_bdn_access_namespaces_must_be_unique(self):
        with pytest.raises(pydantic.ValidationError, match="namespaces must be unique"):
            BDNConfig(
                access=[
                    BDNAccess(namespace="weights", grants=["pull"]),
                    BDNAccess(namespace="weights", grants=["inspect"]),
                ]
            )

    def test_bdn_hotload_defaults_to_disabled(self):
        assert BDNConfig().hotload.enabled is False

    @pytest.mark.parametrize(
        "source",
        [
            "hf://Qwen/Qwen3-Omni-30B-A3B-Instruct",
            "hf://meta-llama/Llama-2-7b@main",
            "s3://bucket/path",
            "gs://bucket/path",
            "azure://account/container/path",
            "r2://account_id.bucket/path",
            "cw://bucket/path",
            "ngc://org/model:1.0",
            "https://example.com/model.bin",
        ],
    )
    def test_volume_mount_rejects_external_source(self, source):
        with pytest.raises(pydantic.ValidationError, match="must use the bdn: scheme"):
            BDNVolumeMount(source=source, path="/models/external")


class TestCheckpointListNoMixing:
    """CheckpointList rejects mixing training-job and loops checkpoint sources."""

    def test_artifact_references_only_accepted(self):
        ckpt_list = CheckpointList(
            artifact_references=[
                TrainingArtifactReference(
                    training_job_id="tj_abc", paths=["rank-0/step-1/"]
                )
            ]
        )
        assert ckpt_list.artifact_references[0].training_job_id == "tj_abc"
        assert ckpt_list.loops_checkpoint_ids == []

    def test_loops_checkpoint_ids_only_accepted(self):
        ckpt_list = CheckpointList(loops_checkpoint_ids=["vL3pQrS8"])
        assert ckpt_list.loops_checkpoint_ids == ["vL3pQrS8"]
        assert ckpt_list.artifact_references == []

    def test_mixing_raises(self):
        with pytest.raises(pydantic.ValidationError, match="Cannot mix"):
            CheckpointList(
                artifact_references=[
                    TrainingArtifactReference(
                        training_job_id="tj_abc", paths=["rank-0/step-1/"]
                    )
                ],
                loops_checkpoint_ids=["vL3pQrS8"],
            )

    def test_empty_lists_accepted(self):
        ckpt_list = CheckpointList()
        assert ckpt_list.artifact_references == []
        assert ckpt_list.loops_checkpoint_ids == []


class TestMetricsEndpoint:
    """The metrics_endpoint block."""

    def test_default_is_none(self):
        assert TrussConfig().metrics_endpoint is None

    def test_from_yaml_round_trip(self, tmp_path):
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            "metrics_endpoint:\n  port: 8002\n  path: /custom/metrics\n  disable_scraping: true\n"
        )

        config = TrussConfig.from_yaml(config_path)
        config.validate_forbid_extra()

        assert config.metrics_endpoint == MetricsEndpoint(
            port=8002, path="/custom/metrics", disable_scraping=True
        )
        assert config.to_dict(verbose=False)["metrics_endpoint"] == {
            "port": 8002,
            "path": "/custom/metrics",
            "disable_scraping": True,
        }

    @pytest.mark.parametrize(
        "block", ['port: "8002"', 'disable_scraping: "true"', "path: 8002"]
    )
    def test_rejects_quoted_or_mistyped_values(self, tmp_path, block):
        config_path = tmp_path / "config.yaml"
        config_path.write_text(f"metrics_endpoint:\n  {block}\n")

        with pytest.raises(pydantic.ValidationError):
            TrussConfig.from_yaml(config_path)


class TestEgressRestrictions:
    """Egress allow lists under runtime.egress_restrictions."""

    def test_default_is_none(self):
        config = TrussConfig()
        assert config.runtime.egress_restrictions is None

    def test_allow_lists_with_ips_and_fqdns(self, tmp_path):
        yaml_content = """
        runtime:
          egress_restrictions:
            ip_allow_list:
              - 1.1.1.1/32
              - 8.8.8.8/32
            fqdn_allow_list:
              - "*.baseten.co"
              - huggingface.co
        """
        config_path = tmp_path / "config.yaml"
        config_path.write_text(yaml_content)

        config = TrussConfig.from_yaml(config_path)
        restrictions = config.runtime.egress_restrictions
        assert restrictions is not None
        assert restrictions.ip_allow_list == ["1.1.1.1/32", "8.8.8.8/32"]
        assert restrictions.fqdn_allow_list == ["*.baseten.co", "huggingface.co"]

    def test_null_allow_lists_block_all_egress(self, tmp_path):
        yaml_content = """
        runtime:
          egress_restrictions:
            ip_allow_list: null
            fqdn_allow_list: null
        """
        config_path = tmp_path / "config.yaml"
        config_path.write_text(yaml_content)

        config = TrussConfig.from_yaml(config_path)
        restrictions = config.runtime.egress_restrictions
        assert restrictions is not None
        assert restrictions.ip_allow_list is None
        assert restrictions.fqdn_allow_list is None

    def test_empty_lists_block_all_egress(self):
        restrictions = EgressRestrictions(ip_allow_list=[], fqdn_allow_list=[])
        assert restrictions.ip_allow_list == []
        assert restrictions.fqdn_allow_list == []

    def test_egress_restrictions_null_means_allow_all(self, tmp_path):
        yaml_content = """
        runtime:
          egress_restrictions: null
        """
        config_path = tmp_path / "config.yaml"
        config_path.write_text(yaml_content)

        config = TrussConfig.from_yaml(config_path)
        assert config.runtime.egress_restrictions is None

    def test_omitted_means_allow_all(self, tmp_path):
        yaml_content = """
        runtime:
          predict_concurrency: 2
        """
        config_path = tmp_path / "config.yaml"
        config_path.write_text(yaml_content)

        config = TrussConfig.from_yaml(config_path)
        assert config.runtime.egress_restrictions is None

    def test_invalid_cidr_raises(self):
        with pytest.raises(pydantic.ValidationError, match="Invalid IP or CIDR"):
            EgressRestrictions(ip_allow_list=["not-an-ip"])

    def test_bare_ip_accepted(self):
        restrictions = EgressRestrictions(ip_allow_list=["1.2.3.4"])
        assert restrictions.ip_allow_list == ["1.2.3.4"]

    def test_cidr_with_host_bits_accepted(self):
        restrictions = EgressRestrictions(ip_allow_list=["10.0.0.5/24"])
        assert restrictions.ip_allow_list == ["10.0.0.5/24"]

    def test_ipv6_rejected(self):
        with pytest.raises(pydantic.ValidationError, match="IPv6 is not supported"):
            EgressRestrictions(ip_allow_list=["2001:db8::/32"])

    def test_invalid_fqdn_raises(self):
        with pytest.raises(pydantic.ValidationError, match="Invalid FQDN"):
            EgressRestrictions(fqdn_allow_list=["-bad.com"])
        with pytest.raises(pydantic.ValidationError, match="Invalid FQDN"):
            EgressRestrictions(fqdn_allow_list=["bad-.com"])
        with pytest.raises(pydantic.ValidationError, match="cannot be empty"):
            EgressRestrictions(fqdn_allow_list=[""])

    def test_wildcards(self):
        EgressRestrictions(fqdn_allow_list=["*.baseten.co"])
        EgressRestrictions(fqdn_allow_list=["foo.*.baseten.co"])
        EgressRestrictions(fqdn_allow_list=["*"])
        EgressRestrictions(fqdn_allow_list=["sub*domain.example.com"])

    def test_underscores_rejected(self):
        with pytest.raises(pydantic.ValidationError, match="Invalid FQDN"):
            EgressRestrictions(fqdn_allow_list=["bad_label.com"])

    def test_trailing_dot_rejected(self):
        with pytest.raises(pydantic.ValidationError, match="Invalid FQDN"):
            EgressRestrictions(fqdn_allow_list=["example.com."])

    def test_label_too_long_rejected(self):
        with pytest.raises(pydantic.ValidationError, match="Invalid FQDN"):
            EgressRestrictions(fqdn_allow_list=["a" * 64 + ".com"])

    def test_single_label_accepted(self):
        EgressRestrictions(fqdn_allow_list=["localhost"])

    def test_serialization_roundtrip(self, tmp_path):
        config = TrussConfig()
        config.runtime.egress_restrictions = EgressRestrictions(
            ip_allow_list=["1.1.1.1/32"], fqdn_allow_list=["huggingface.co"]
        )

        out_path = tmp_path / "out.yaml"
        config.write_to_yaml_file(out_path, verbose=False)

        dumped = yaml.safe_load(out_path.read_text())
        assert dumped["runtime"]["egress_restrictions"]["ip_allow_list"] == [
            "1.1.1.1/32"
        ]
        assert dumped["runtime"]["egress_restrictions"]["fqdn_allow_list"] == [
            "huggingface.co"
        ]

        config_new = TrussConfig.from_yaml(out_path)
        assert config_new.runtime.egress_restrictions is not None
        assert config_new.runtime.egress_restrictions.ip_allow_list == ["1.1.1.1/32"]
        assert config_new.runtime.egress_restrictions.fqdn_allow_list == [
            "huggingface.co"
        ]

    def test_block_all_serialization_roundtrip(self, tmp_path):
        config = TrussConfig()
        config.runtime.egress_restrictions = EgressRestrictions(
            ip_allow_list=None, fqdn_allow_list=None
        )

        out_path = tmp_path / "out.yaml"
        config.write_to_yaml_file(out_path, verbose=True)

        config_new = TrussConfig.from_yaml(out_path)
        assert config_new.runtime.egress_restrictions is not None
        assert config_new.runtime.egress_restrictions.ip_allow_list is None
        assert config_new.runtime.egress_restrictions.fqdn_allow_list is None

    def test_assignment_validation(self):
        config = TrussConfig()
        config.runtime.egress_restrictions = EgressRestrictions(
            ip_allow_list=["1.1.1.1/32"]
        )
        with pytest.raises(pydantic.ValidationError, match="Invalid IP or CIDR"):
            config.runtime.egress_restrictions = EgressRestrictions(
                ip_allow_list=["999.999.999.999/32"]
            )


def _dockerfile_fields_config() -> dict:
    return {
        "base_image": {"image": "img:1", "python_executable_path": "/usr/bin/python3"},
        "model_cache": [{"repo_id": "org/m", "revision": "main", "use_volume": False}],
        "environment_variables": {"PORT": "8080", "HOSTNAME": "host"},
        "build": {"secret_to_path_mapping": {"hf-token": "/secrets/hf"}},
    }


def test_dockerfile_rendered_fields_accept_normal_config():
    TrussConfig.model_validate(_dockerfile_fields_config())


def test_dockerfile_rendered_fields_reject_line_breaks():
    setters = {
        "data_dir": lambda c, v: c.update(data_dir=v),
        "model_module_dir": lambda c, v: c.update(model_module_dir=v),
        "bundled_packages_dir": lambda c, v: c.update(bundled_packages_dir=v),
        "environment_variables.PORT": lambda c, v: c["environment_variables"].update(
            PORT=v
        ),
        "environment_variables.HOSTNAME": lambda c, v: c[
            "environment_variables"
        ].update(HOSTNAME=v),
        "base_image.image": lambda c, v: c["base_image"].update(image=v),
        "base_image.python_executable_path": lambda c, v: c["base_image"].update(
            python_executable_path="/usr/bin/" + v
        ),
        "model_cache[0].repo_id": lambda c, v: c["model_cache"][0].update(repo_id=v),
        "model_cache[0].revision": lambda c, v: c["model_cache"][0].update(revision=v),
    }
    for field, set_value in setters.items():
        for line_break in ("\n", "\r"):
            config = _dockerfile_fields_config()
            set_value(config, f"x{line_break}RUN echo injected")
            with pytest.raises(
                pydantic.ValidationError, match=f"{re.escape(field)} must not"
            ):
                TrussConfig.model_validate(config)


def test_dockerfile_rendered_fields_reject_line_breaks_in_hf_cache():
    config = _dockerfile_fields_config()
    config["hf_cache"] = config.pop("model_cache")
    config["hf_cache"][0]["revision"] = "main\nRUN echo injected"

    with pytest.raises(pydantic.ValidationError, match="line breaks"):
        TrussConfig.model_validate(config)


def test_dockerfile_rendered_fields_reject_unsafe_secret_mount_paths():
    # 0x85 and 0xA0 end a BuildKit flag word like ASCII whitespace does.
    for unsafe in (" ", ",", '"', "\x85", "\xa0", "\n"):
        config = _dockerfile_fields_config()
        config["build"]["secret_to_path_mapping"]["hf-token"] = f"/secrets/a{unsafe}b"
        with pytest.raises(pydantic.ValidationError, match="printable ASCII"):
            TrussConfig.model_validate(config)


def test_dockerfile_rendered_fields_checked_for_python_constructed_config():
    with pytest.raises(pydantic.ValidationError, match="base_image.image"):
        TrussConfig(base_image=BaseImage(image="img:1\nRUN echo injected"))


@pytest.mark.parametrize(
    "field", ["data_dir", "model_module_dir", "bundled_packages_dir"]
)
@pytest.mark.parametrize(
    "value",
    [
        "../../../.ssh",
        "packages/../../escape",
        "..",
        "..\\..\\.ssh",
        "/home/user/.ssh",
        "\\\\server\\share",
        "C:\\Users\\me",
        "C:relative",
        "\\x\\.ssh",
        "\\Users\\victim\\.ssh",
        "/",
        "\\",
        ".",
        "./",
        "./.",
        "...",
        ".. ",
        " ..",
        "packages/.. /x",
        "packages\x00",
        "pack\nages",
        "",
        "  ",
    ],
)
def test_truss_dirs_reject_paths_outside_truss(field, value):
    with pytest.raises(pydantic.ValidationError, match=field):
        TrussConfig.from_dict({field: value})


@pytest.mark.parametrize(
    "field", ["data_dir", "model_module_dir", "bundled_packages_dir"]
)
@pytest.mark.parametrize(
    "value",
    [
        "packages",
        "src/packages",
        "./packages",
        "my..dir",
        "packages/",
        ".hidden",
        "a.b",
    ],
)
def test_truss_dirs_accept_relative_paths(field, value):
    assert getattr(TrussConfig.from_dict({field: value}), field) == value


@pytest.mark.parametrize("value", [".", "./", "./."])
def test_model_module_dir_root_rejected_when_model_py_is_loaded(value):
    with pytest.raises(pydantic.ValidationError, match="docker_server"):
        TrussConfig.from_dict({"model_module_dir": value})


@pytest.mark.parametrize("value", [".", "./", "./."])
def test_model_module_dir_root_allowed_with_docker_server(value):
    config = TrussConfig.from_dict(
        {"model_module_dir": value, "docker_server": _DOCKER_SERVER}
    )
    assert config.model_module_dir == value


@pytest.mark.parametrize("value", [".", "./", "./."])
def test_model_module_dir_root_allowed_with_trt_llm(trtllm_config, value):
    config = TrussConfig.from_dict({**trtllm_config, "model_module_dir": value})
    assert config.model_module_dir == value


@pytest.mark.parametrize("field", ["data_dir", "bundled_packages_dir"])
def test_other_truss_dirs_reject_root_with_docker_server(field):
    with pytest.raises(pydantic.ValidationError, match=field):
        TrussConfig.from_dict({field: ".", "docker_server": _DOCKER_SERVER})


@pytest.mark.parametrize("value", ["../x", "/abs", ".. "])
def test_model_module_dir_escape_rejected_with_docker_server(value):
    with pytest.raises(pydantic.ValidationError, match="model_module_dir"):
        TrussConfig.from_dict(
            {"model_module_dir": value, "docker_server": _DOCKER_SERVER}
        )
