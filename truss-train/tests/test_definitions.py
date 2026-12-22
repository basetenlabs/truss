import json

import pytest
from pydantic import ValidationError

from truss.base import truss_config
from truss.base.truss_config import Accelerator, BDNConfig, BDNVolumeMount
from truss_train import BDNConfig as TrainingBDNConfig
from truss_train.definitions import (
    AvailabilityModel,
    AWSAssumeRoleDockerAuth,
    AWSIAMDockerAuth,
    AWSOIDCDockerAuth,
    BasetenCheckpoint,
    CacheConfig,
    CheckpointList,
    Compute,
    DockerAuth,
    GCPOIDCDockerAuth,
    Image,
    LoadCheckpointConfig,
    LoopsCheckpoint,
    LoRACheckpoint,
    ModelWeightsFormat,
    RegistrySecretDockerAuth,
    Runtime,
    RuntimeOIDC,
    SecretReference,
    TrainingJob,
    TrainingProject,
)


def test_bdn_mount_serialization():
    assert TrainingBDNConfig is BDNConfig
    job = TrainingJob(
        image=Image(base_image="python:3.12"),
        bdn=BDNConfig(
            mounts=[
                BDNVolumeMount(
                    source="bdn:datasets/training-data:prod",
                    path="/data/train",
                    include=["*.parquet"],
                )
            ]
        ),
    )
    payload = job.model_dump()["bdn"]
    assert set(payload) == {"mounts"}
    assert json.loads(job.model_dump_json())["bdn"] == payload
    assert "fetch_mode" not in payload["mounts"][0]
    assert payload["mounts"][0]["include"] == ["*.parquet"]
    assert TrainingJob.model_validate(job.model_dump()).bdn == job.bdn


def test_training_without_bdn_preserves_legacy_payload():
    assert "bdn" not in TrainingJob(image=Image(base_image="python:3.12")).model_dump()


@pytest.mark.parametrize(
    "paths",
    [["/data/train", "/data/train/subset"], ["/data/train/subset", "/data/train"]],
)
def test_training_bdn_rejects_overlapping_mounts(paths):
    with pytest.raises(ValidationError, match="overlap"):
        TrainingJob(
            image=Image(base_image="python:3.12"),
            bdn=BDNConfig(
                mounts=[
                    BDNVolumeMount(source="bdn:datasets/training-data", path=path)
                    for path in paths
                ]
            ),
        )


@pytest.mark.parametrize(
    "config",
    [
        {"access": [{"namespace": "datasets", "grants": ["pull"]}]},
        {"hotload": {"enabled": True}},
    ],
)
def test_training_bdn_rejects_unsupported_options(config):
    with pytest.raises(ValidationError, match="not supported for training jobs"):
        TrainingJob(image=Image(base_image="python:3.12"), bdn=BDNConfig(**config))


def test_training_bdn_mount_limit_is_left_to_server():
    config = BDNConfig(
        mounts=[
            BDNVolumeMount(source=f"bdn:datasets/train-{i}", path=f"/data/train-{i}")
            for i in range(129)
        ]
    )
    job = TrainingJob(image=Image(base_image="python:3.12"), bdn=config)
    assert TrainingJob.model_validate_json(job.model_dump_json()).bdn == config


@pytest.mark.parametrize(
    "project_accelerator,job_accelerator",
    [
        (None, Accelerator.H200),
        (Accelerator.H100, None),
        (Accelerator.H100, Accelerator.H100),
        (Accelerator.H100, Accelerator.H200),
    ],
)
def test_project_accelerator_keeps_job_compute(project_accelerator, job_accelerator):
    job = TrainingJob(
        image=Image(base_image="python:3.11"),
        compute=Compute(
            accelerator=truss_config.AcceleratorSpec(
                accelerator=job_accelerator, count=8
            )
            if job_accelerator is not None
            else None
        ),
    )
    project = TrainingProject(
        name="prep", job=job, project_accelerator=project_accelerator
    )
    assert project.job.compute.accelerator == job.compute.accelerator
    assert project.project_accelerator == project_accelerator


def test_project_accelerator_rejects_strings():
    with pytest.raises(
        ValidationError, match="Input should be an instance of Accelerator"
    ):
        TrainingProject(
            name="prep",
            job=TrainingJob(image=Image(base_image="python:3.11")),
            project_accelerator="H100",
        )


class TestLoopsCheckpoint:
    def test_from_checkpoint_defaults_to_trainer_target(self):
        ckpt = LoopsCheckpoint.from_checkpoint(
            run_id="run123", checkpoint_name="step-100"
        )
        assert ckpt.model_dump() == {
            "typ": "loops_checkpoint",
            "run_id": "run123",
            "checkpoint_name": "step-100",
            "target": "trainer",
        }

    def test_serializes_in_load_checkpoint_config(self):
        config = LoadCheckpointConfig(
            enabled=True,
            checkpoints=[
                LoopsCheckpoint.from_checkpoint(
                    run_id="run123", checkpoint_name="step-100", target="sampler"
                )
            ],
        )
        dumped = config.model_dump()
        assert dumped["checkpoints"][0]["typ"] == "loops_checkpoint"
        assert dumped["checkpoints"][0]["target"] == "sampler"

    def test_invalid_target_raises(self):
        with pytest.raises(ValidationError):
            LoopsCheckpoint.from_checkpoint(
                run_id="run123", checkpoint_name="step-100", target="bogus"
            )

    def test_mixed_checkpoint_types_round_trip(self):
        """A Baseten and a Loops checkpoint in the same list each keep their
        own discriminator through serialization (the SDK union is matched
        left-to-right, so a regression here would silently mis-tag entries)."""
        config = LoadCheckpointConfig(
            enabled=True,
            checkpoints=[
                BasetenCheckpoint.from_named_checkpoint(
                    checkpoint_name="step-1", job_id="lqz4pw4"
                ),
                LoopsCheckpoint.from_checkpoint(
                    run_id="run123", checkpoint_name="step-100", target="sampler"
                ),
            ],
        )
        dumped = config.model_dump()
        assert dumped["checkpoints"][0]["typ"] == "baseten_named_checkpoint"
        assert dumped["checkpoints"][1]["typ"] == "loops_checkpoint"
        assert dumped["checkpoints"][1]["run_id"] == "run123"


class TestComputeAvailabilityModel:
    def test_defaults_to_standard_and_leaves_it_to_the_server(self):
        assert Compute().availability_model == AvailabilityModel.STANDARD
        assert "availability_model" not in Compute().model_dump()

    def test_old_dedicated_name_means_standard(self):
        assert AvailabilityModel.DEDICATED is AvailabilityModel.STANDARD
        assert AvailabilityModel("dedicated") is AvailabilityModel.STANDARD
        assert (
            "availability_model"
            not in Compute(availability_model=AvailabilityModel.DEDICATED).model_dump()
        )

    def test_spot_serializes_to_string_value(self):
        dumped = Compute(availability_model=AvailabilityModel.SPOT).model_dump()
        assert dumped["availability_model"] == "spot"

    def test_invalid_value_raises(self):
        with pytest.raises(ValidationError):
            Compute(availability_model="on_demand")


class TestComputeFabric:
    def test_omitted_when_unset(self):
        assert Compute().fabric is None
        assert "fabric" not in Compute().model_dump()

    def test_use_rdma_serializes_under_fabric(self):
        dumped = Compute(
            fabric=truss_config.FabricRequirement(use_rdma=True)
        ).model_dump()
        assert dumped["fabric"] == {"use_rdma": True}

    def test_preferences_rejected(self):
        with pytest.raises(ValidationError, match="preferences"):
            Compute(fabric=truss_config.FabricRequirement(preferences=["infiniband"]))


def test_aws_oidc_docker_auth_serializes_in_training_image():
    image = Image(
        base_image="123456789012.dkr.ecr.us-west-2.amazonaws.com/training:latest",
        docker_auth=DockerAuth(
            auth_method=truss_config.DockerAuthType.AWS_OIDC,
            registry="123456789012.dkr.ecr.us-west-2.amazonaws.com",
            aws_oidc_docker_auth=AWSOIDCDockerAuth(
                role_arn="arn:aws:iam::123456789012:role/training-image-pull",
                region="us-west-2",
            ),
        ),
    )

    dumped = image.model_dump()

    assert dumped["docker_auth"]["auth_method"] == "AWS_OIDC"
    assert dumped["docker_auth"]["aws_oidc_docker_auth"] == {
        "role_arn": "arn:aws:iam::123456789012:role/training-image-pull",
        "region": "us-west-2",
    }


def test_aws_assume_role_docker_auth_serializes_in_training_image():
    image = Image(
        base_image="123456789012.dkr.ecr.us-west-2.amazonaws.com/training:latest",
        docker_auth=DockerAuth(
            auth_method=truss_config.DockerAuthType.AWS_ASSUME_ROLE,
            registry="123456789012.dkr.ecr.us-west-2.amazonaws.com",
            aws_assume_role_docker_auth=AWSAssumeRoleDockerAuth(
                role_arn="arn:aws:iam::123456789012:role/training-image-pull",
                region="us-west-2",
            ),
        ),
    )

    dumped = image.model_dump()

    assert dumped["docker_auth"]["auth_method"] == "AWS_ASSUME_ROLE"
    assert dumped["docker_auth"]["aws_assume_role_docker_auth"] == {
        "role_arn": "arn:aws:iam::123456789012:role/training-image-pull",
        "region": "us-west-2",
    }


def test_gcp_oidc_docker_auth_serializes_in_training_image():
    image = Image(
        base_image="us-west1-docker.pkg.dev/project/repository/training:latest",
        docker_auth=DockerAuth(
            auth_method=truss_config.DockerAuthType.GCP_OIDC,
            registry="us-west1-docker.pkg.dev",
            gcp_oidc_docker_auth=GCPOIDCDockerAuth(
                service_account="image-pull@example.iam.gserviceaccount.com",
                workload_identity_provider=(
                    "projects/123/locations/global/workloadIdentityPools/pool/providers/provider"
                ),
            ),
        ),
    )

    dumped = image.model_dump()

    assert dumped["docker_auth"]["auth_method"] == "GCP_OIDC"
    assert dumped["docker_auth"]["gcp_oidc_docker_auth"]["service_account"] == (
        "image-pull@example.iam.gserviceaccount.com"
    )


@pytest.mark.parametrize(
    ("auth_method", "expected_field"),
    [
        (truss_config.DockerAuthType.AWS_IAM, "aws_iam_docker_auth"),
        (truss_config.DockerAuthType.AWS_OIDC, "aws_oidc_docker_auth"),
        (truss_config.DockerAuthType.AWS_ASSUME_ROLE, "aws_assume_role_docker_auth"),
        (truss_config.DockerAuthType.GCP_OIDC, "gcp_oidc_docker_auth"),
        (
            truss_config.DockerAuthType.GCP_SERVICE_ACCOUNT_JSON,
            "gcp_service_account_json_docker_auth",
        ),
        (truss_config.DockerAuthType.REGISTRY_SECRET, "registry_secret_docker_auth"),
    ],
)
def test_docker_auth_requires_matching_config(auth_method, expected_field):
    with pytest.raises(ValidationError, match=f"{expected_field} must be provided"):
        DockerAuth(auth_method=auth_method, registry="registry.example.com")


@pytest.mark.parametrize(
    ("auth_config_type", "kwargs"),
    [
        (AWSOIDCDockerAuth, {"role_arn": "", "region": "us-west-2"}),
        (
            AWSOIDCDockerAuth,
            {"role_arn": "arn:aws:iam::123456789012:role/image-pull", "region": ""},
        ),
        (AWSAssumeRoleDockerAuth, {"role_arn": "", "region": "us-west-2"}),
        (
            AWSAssumeRoleDockerAuth,
            {"role_arn": "arn:aws:iam::123456789012:role/image-pull", "region": ""},
        ),
        (
            GCPOIDCDockerAuth,
            {"service_account": "", "workload_identity_provider": "provider"},
        ),
        (
            GCPOIDCDockerAuth,
            {
                "service_account": "image-pull@example.iam.gserviceaccount.com",
                "workload_identity_provider": "",
            },
        ),
    ],
)
def test_docker_auth_config_rejects_empty_required_fields(auth_config_type, kwargs):
    with pytest.raises(
        ValidationError, match="String should have at least 1 character"
    ):
        auth_config_type(**kwargs)


def test_oidc_docker_auth_rejects_conflicting_config():
    with pytest.raises(
        ValidationError, match="gcp_oidc_docker_auth cannot be specified"
    ):
        DockerAuth(
            auth_method=truss_config.DockerAuthType.AWS_OIDC,
            registry="registry.example.com",
            aws_oidc_docker_auth=AWSOIDCDockerAuth(
                role_arn="arn:aws:iam::123456789012:role/training-image-pull",
                region="us-west-2",
            ),
            gcp_oidc_docker_auth=GCPOIDCDockerAuth(
                service_account="image-pull@example.iam.gserviceaccount.com",
                workload_identity_provider=(
                    "projects/123/locations/global/workloadIdentityPools/pool/providers/provider"
                ),
            ),
        )


def test_oidc_docker_auth_rejects_legacy_config():
    with pytest.raises(
        ValidationError, match="registry_secret_docker_auth cannot be specified"
    ):
        DockerAuth(
            auth_method=truss_config.DockerAuthType.AWS_OIDC,
            registry="registry.example.com",
            aws_oidc_docker_auth=AWSOIDCDockerAuth(
                role_arn="arn:aws:iam::123456789012:role/training-image-pull",
                region="us-west-2",
            ),
            registry_secret_docker_auth=RegistrySecretDockerAuth(
                secret_ref=SecretReference(name="registry-secret")
            ),
        )


def test_legacy_docker_auth_rejects_oidc_config():
    with pytest.raises(
        ValidationError, match="aws_oidc_docker_auth cannot be specified"
    ):
        DockerAuth(
            auth_method=truss_config.DockerAuthType.AWS_IAM,
            registry="registry.example.com",
            aws_iam_docker_auth=AWSIAMDockerAuth(
                access_key_secret_ref=SecretReference(name="aws-access-key"),
                secret_access_key_secret_ref=SecretReference(name="aws-secret-key"),
            ),
            aws_oidc_docker_auth=AWSOIDCDockerAuth(
                role_arn="arn:aws:iam::123456789012:role/training-image-pull",
                region="us-west-2",
            ),
        )


def _minimal_job(**kwargs):
    return TrainingJob(
        image=Image(base_image="hello-world"),
        compute=Compute(),
        runtime=Runtime(),
        **kwargs,
    )


class TestTrainingJobWeightsAuthValidation:
    """Training jobs allow the weight auth methods supported by the training API."""

    def test_weights_with_aws_oidc_are_accepted(self):
        job = _minimal_job(
            weights=[
                truss_config.WeightsSource(
                    source="s3://bucket/path",
                    mount_location="/weights",
                    auth=truss_config.WeightsAuth(
                        auth_method=truss_config.WeightsAuthMethod.AWS_OIDC,
                        aws_oidc_role_arn="arn:aws:iam::123:role/foo",
                        aws_oidc_region="us-west-2",
                    ),
                )
            ]
        )
        assert job.model_dump()["weights"][0]["auth"]["auth_method"] == "AWS_OIDC"

    def test_weights_with_gcp_oidc_are_accepted(self):
        job = _minimal_job(
            weights=[
                truss_config.WeightsSource(
                    source="gs://bucket/path",
                    mount_location="/weights",
                    auth=truss_config.WeightsAuth(
                        auth_method=truss_config.WeightsAuthMethod.GCP_OIDC,
                        gcp_oidc_service_account="my-sa@project.iam.gserviceaccount.com",
                        gcp_oidc_workload_id_provider="projects/123/locations/global/workloadIdentityPools/pool/providers/provider",
                    ),
                )
            ]
        )
        assert job.model_dump()["weights"][0]["auth"]["auth_method"] == "GCP_OIDC"

    def test_weights_with_aws_assume_role_are_accepted(self):
        job = _minimal_job(
            weights=[
                truss_config.WeightsSource(
                    source="s3://bucket/path",
                    mount_location="/weights",
                    auth=truss_config.WeightsAuth(
                        auth_method=truss_config.WeightsAuthMethod.AWS_ASSUME_ROLE,
                        aws_assume_role_arn="arn:aws:iam::123:role/foo",
                        aws_assume_role_region="us-west-2",
                    ),
                )
            ]
        )
        dumped_auth = job.model_dump()["weights"][0]["auth"]
        assert dumped_auth["auth_method"] == "AWS_ASSUME_ROLE"
        assert dumped_auth["aws_assume_role_arn"] == "arn:aws:iam::123:role/foo"
        assert dumped_auth["aws_assume_role_region"] == "us-west-2"

    def test_weights_with_custom_secret_auth_accepted(self):
        job = _minimal_job(
            weights=[
                truss_config.WeightsSource(
                    source="s3://bucket/path",
                    mount_location="/weights",
                    auth=truss_config.WeightsAuth(
                        auth_method=truss_config.WeightsAuthMethod.CUSTOM_SECRET,
                        auth_secret_name="my-secret",
                    ),
                )
            ]
        )
        assert len(job.weights) == 1
        assert (
            job.weights[0].auth.auth_method
            == truss_config.WeightsAuthMethod.CUSTOM_SECRET
        )
        assert job.weights[0].auth.auth_secret_name == "my-secret"

    def test_weights_with_top_level_auth_secret_name_accepted(self):
        job = _minimal_job(
            weights=[
                truss_config.WeightsSource(
                    source="s3://bucket/path",
                    mount_location="/weights",
                    auth_secret_name="my-secret",
                )
            ]
        )
        assert len(job.weights) == 1
        assert job.weights[0].auth_secret_name == "my-secret"

    def test_weights_empty_accepted(self):
        job = _minimal_job(weights=[])
        assert job.weights == []

    def test_weights_no_auth_accepted(self):
        job = _minimal_job(
            weights=[
                truss_config.WeightsSource(
                    source="hf://owner/repo", mount_location="/weights"
                )
            ]
        )
        assert len(job.weights) == 1
        assert job.weights[0].auth is None


class TestCheckpointListLoopsCheckpoints:
    """truss-train CheckpointList: loops_checkpoint_ids field, validator, to_truss_config."""

    def test_loops_checkpoint_ids_round_trip_to_truss_config(self):
        ckpt_list = CheckpointList(
            base_model_id="Qwen/Qwen3-8B", loops_checkpoint_ids=["tcp_a", "tcp_b"]
        )
        truss_ckpt_list = ckpt_list.to_truss_config()
        assert truss_ckpt_list.artifact_references == []
        assert truss_ckpt_list.loops_checkpoint_ids == ["tcp_a", "tcp_b"]
        assert truss_ckpt_list.download_folder == ckpt_list.download_folder

    def test_artifact_references_round_trip_to_truss_config(self):
        ckpt_list = CheckpointList(
            base_model_id="Qwen/Qwen3-8B",
            checkpoints=[
                LoRACheckpoint(
                    training_job_id="tj_abc",
                    checkpoint_name="step-1",
                    model_weight_format=ModelWeightsFormat.LORA,
                )
            ],
        )
        truss_ckpt_list = ckpt_list.to_truss_config()
        assert len(truss_ckpt_list.artifact_references) == 1
        assert truss_ckpt_list.artifact_references[0].training_job_id == "tj_abc"
        assert truss_ckpt_list.loops_checkpoint_ids == []

    def test_mixing_checkpoints_and_loops_ids_raises(self):
        with pytest.raises(ValidationError, match="Cannot mix"):
            CheckpointList(
                checkpoints=[
                    LoRACheckpoint(
                        training_job_id="tj_abc",
                        checkpoint_name="step-1",
                        model_weight_format=ModelWeightsFormat.LORA,
                    )
                ],
                loops_checkpoint_ids=["tcp_xyz"],
            )


@pytest.mark.parametrize("persistent_home", [True, False])
def test_cache_config_serializes_persistent_home(persistent_home):
    runtime = Runtime(
        cache_config=CacheConfig(enabled=True, persistent_home=persistent_home)
    )

    assert runtime.model_dump()["cache_config"]["persistent_home"] is persistent_home


@pytest.mark.parametrize("enabled", [True, False])
def test_runtime_oidc_serializes(enabled):
    runtime = Runtime(oidc=RuntimeOIDC(enabled=enabled))

    assert runtime.model_dump()["oidc"] == {"enabled": enabled}


def test_runtime_oidc_defaults_off():
    assert Runtime().model_dump()["oidc"] == {"enabled": False}


@pytest.mark.parametrize("names", [[], ["model_token", "dataset_token"]])
def test_runtime_secrets_serialize(names):
    job = TrainingJob(
        image=Image(base_image="python:3.12"),
        runtime=Runtime(
            runtime_secrets=names,
            environment_variables={"TOKEN": SecretReference(name="model_token")},
        ),
    )

    payload = job.model_dump()
    runtime = payload["runtime"]
    assert runtime["runtime_secrets"] == names
    assert runtime["environment_variables"] == {"TOKEN": {"name": "model_token"}}
    assert TrainingJob.model_validate(payload).runtime.runtime_secrets == names


def test_runtime_secrets_omitted_by_default():
    job = TrainingJob(image=Image(base_image="python:3.12"))
    assert "runtime_secrets" not in job.model_dump()["runtime"]


@pytest.mark.parametrize("invalid", ["token", {"token": "value"}, [{"name": "token"}]])
def test_runtime_secrets_require_names(invalid):
    with pytest.raises(ValidationError, match="runtime_secrets"):
        Runtime(runtime_secrets=invalid)
