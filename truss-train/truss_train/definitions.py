import enum
from abc import ABC
from typing import Annotated, Dict, List, Literal, Optional, Union

import pydantic
from pydantic import ValidationError, model_validator

from truss.base import constants, custom_types, truss_config

DEFAULT_LORA_RANK = 16
DEFAULT_INTERACTIVE_SESSION_TIMEOUT_MINUTES = 8 * 60


class ModelWeightsFormat(str, enum.Enum):
    """Predefined supported model weights formats for deploying model from checkpoints via `truss train deploy_checkpoints`."""

    LORA = "lora"
    FULL = "full"
    WHISPER = "whisper"

    def to_truss_config(self) -> "ModelWeightsFormat":
        return ModelWeightsFormat[self.name]


class SecretReference(custom_types.SafeModelNoExtra):
    name: str


class AvailabilityModel(str, enum.Enum):
    """Capacity guarantee under which a training job is scheduled.

    ``STANDARD`` is capacity that is not preempted (the default). ``SPOT`` is
    interruptible capacity that may be preempted; the user is responsible for
    checkpointing their own progress.
    """

    STANDARD = "standard"
    SPOT = "spot"
    # The old name for STANDARD, kept so existing configs keep working.
    DEDICATED = "standard"

    @classmethod
    def _missing_(cls, value: object) -> Optional["AvailabilityModel"]:
        if value == "dedicated":
            return cls.STANDARD
        return None


class Compute(custom_types.SafeModelNoExtra):
    node_count: int = 1
    cpu_count: int = 1
    memory: str = "2Gi"
    accelerator: Optional[truss_config.AcceleratorSpec] = None
    availability_model: AvailabilityModel = AvailabilityModel.STANDARD
    fabric: Optional[truss_config.FabricRequirement] = None

    @model_validator(mode="after")
    def _validate_fabric(self) -> "Compute":
        if self.fabric is not None and self.fabric.preferences is not None:
            raise ValueError(
                "Training does not support `fabric.preferences`; use `fabric.use_rdma`."
            )
        return self

    def model_dump(self, *args, **kwargs):
        data = super().model_dump(*args, **kwargs)
        if self.accelerator and self.accelerator.accelerator:
            data["accelerator"] = {
                "accelerator": self.accelerator.accelerator.value,
                "count": self.accelerator.count,
            }
        # Sent only for spot: the server defaults to standard, and servers from before
        # the rename reject 'standard'.
        if self.availability_model is AvailabilityModel.SPOT:
            data["availability_model"] = AvailabilityModel.SPOT.value
        else:
            data.pop("availability_model", None)
        if self.fabric is None:
            data.pop("fabric", None)
        return data

    def to_truss_config(self) -> truss_config.Resources:
        if self.accelerator:
            return truss_config.Resources(
                cpu=str(self.cpu_count),
                memory=self.memory,
                accelerator=self.accelerator,
                node_count=self.node_count,
                fabric=self.fabric,
            )
        return truss_config.Resources(
            cpu=str(self.cpu_count),
            memory=self.memory,
            node_count=self.node_count,
            fabric=self.fabric,
        )


class _CheckpointBase(custom_types.SafeModelNoExtra):
    typ: str


class _BasetenLatestCheckpoint(_CheckpointBase):
    job_id: Optional[str] = None
    project_name: Optional[str] = None
    typ: Literal["baseten_latest_checkpoint"] = "baseten_latest_checkpoint"


class _BasetenNamedCheckpoint(_CheckpointBase):
    checkpoint_name: str
    job_id: str
    typ: Literal["baseten_named_checkpoint"] = "baseten_named_checkpoint"


class _LoopsCheckpoint(_CheckpointBase):
    run_id: str
    checkpoint_name: str
    target: Literal["trainer", "sampler"] = "trainer"
    typ: Literal["loops_checkpoint"] = "loops_checkpoint"


class BasetenCheckpoint:
    @staticmethod
    def from_latest_checkpoint(
        project_name: Optional[str] = None, job_id: Optional[str] = None
    ) -> _BasetenLatestCheckpoint:
        if not job_id and not project_name:
            raise ValidationError("job_id or project_name is required")
        return _BasetenLatestCheckpoint(project_name=project_name, job_id=job_id)

    @classmethod
    def from_named_checkpoint(
        cls, checkpoint_name: str, job_id: str
    ) -> _BasetenNamedCheckpoint:
        return _BasetenNamedCheckpoint(checkpoint_name=checkpoint_name, job_id=job_id)


class LoopsCheckpoint:
    @staticmethod
    def from_checkpoint(
        run_id: str,
        checkpoint_name: str,
        target: Literal["trainer", "sampler"] = "trainer",
    ) -> _LoopsCheckpoint:
        """Load a checkpoint from a Loops run. ``target`` selects 'trainer'
        (full training state, the default) or 'sampler' (inference weights)."""
        return _LoopsCheckpoint(
            run_id=run_id, checkpoint_name=checkpoint_name, target=target
        )


class LoadCheckpointConfig(custom_types.SafeModelNoExtra):
    enabled: bool = False
    checkpoints: List[
        Union[_BasetenLatestCheckpoint, _BasetenNamedCheckpoint, _LoopsCheckpoint]
    ] = [_BasetenLatestCheckpoint()]
    download_folder: str = constants.DEFAULT_TRAINING_CHECKPOINT_FOLDER


class CheckpointingConfig(custom_types.SafeModelNoExtra):
    enabled: bool = False
    checkpoint_path: Optional[str] = None
    volume_size_gib: Optional[int] = None


class CacheConfig(custom_types.SafeModelNoExtra):
    enabled: bool = False
    enable_legacy_hf_mount: bool = False
    require_cache_affinity: bool = True
    mount_base_path: str = "/root/.cache"
    persistent_home: bool = False


class RuntimeOIDC(custom_types.SafeModelNoExtra):
    """Mount a Baseten OIDC token at `$B10_OIDC_TOKEN_PATH` in every training container."""

    enabled: bool = False


class InteractiveSessionTrigger(str, enum.Enum):
    ON_STARTUP = "on_startup"
    ON_FAILURE = "on_failure"
    ON_DEMAND = "on_demand"


class InteractiveSessionProvider(str, enum.Enum):
    VS_CODE = "vs_code"
    CURSOR = "cursor"
    SSH = "ssh"


class InteractiveSessionAuthProvider(str, enum.Enum):
    GITHUB = "github"
    MICROSOFT = "microsoft"


class InteractiveSession(custom_types.SafeModelNoExtra):
    trigger: InteractiveSessionTrigger = InteractiveSessionTrigger.ON_DEMAND
    timeout_minutes: int = DEFAULT_INTERACTIVE_SESSION_TIMEOUT_MINUTES
    session_provider: InteractiveSessionProvider = InteractiveSessionProvider.VS_CODE
    auth_provider: InteractiveSessionAuthProvider = (
        InteractiveSessionAuthProvider.MICROSOFT
    )


class Runtime(custom_types.SafeModelNoExtra):
    start_commands: List[str] = []
    environment_variables: Dict[str, Union[str, SecretReference]] = {}
    runtime_secrets: Optional[List[str]] = pydantic.Field(
        default=None,
        description=(
            "Names of the secrets your running training job can read. "
            "Requires server-side support for your organization."
        ),
    )
    enable_cache: Optional[bool] = None
    checkpointing_config: CheckpointingConfig = CheckpointingConfig()
    load_checkpoint_config: Optional[LoadCheckpointConfig] = None
    cache_config: Optional[CacheConfig] = None
    oidc: RuntimeOIDC = RuntimeOIDC()

    @model_validator(mode="before")
    @classmethod
    def validate_cache_config(cls, values):
        enable_cache = values.get("enable_cache")
        cache_config = values.get("cache_config")

        if enable_cache is not None and cache_config is not None:
            raise ValueError(
                "Cannot set both 'enable_cache' and 'cache_config'. "
                "'enable_cache' is deprecated. Prefer migrating to 'cache_config' with "
                "`enabled=True` and `enable_legacy_hf_mount=True`."
            )

        # Migrate enable_cache to cache_config if enable_cache is True
        if enable_cache is not None and cache_config is None:
            values["cache_config"] = CacheConfig(
                enabled=enable_cache, enable_legacy_hf_mount=enable_cache
            )

        values.pop(
            "enable_cache", None
        )  # Remove deprecated field or else it will fail server-side validation

        return values


class AWSIAMDockerAuth(custom_types.SafeModelNoExtra):
    access_key_secret_ref: SecretReference
    secret_access_key_secret_ref: SecretReference


class AWSOIDCDockerAuth(custom_types.SafeModelNoExtra):
    role_arn: Annotated[str, pydantic.StringConstraints(min_length=1)]
    region: Annotated[str, pydantic.StringConstraints(min_length=1)]


class AWSAssumeRoleDockerAuth(custom_types.SafeModelNoExtra):
    role_arn: Annotated[str, pydantic.StringConstraints(min_length=1)]
    region: Annotated[str, pydantic.StringConstraints(min_length=1)]


class GCPOIDCDockerAuth(custom_types.SafeModelNoExtra):
    service_account: Annotated[str, pydantic.StringConstraints(min_length=1)]
    workload_identity_provider: Annotated[str, pydantic.StringConstraints(min_length=1)]


class GCPServiceAccountJSONDockerAuth(custom_types.SafeModelNoExtra):
    service_account_json_secret_ref: SecretReference


class RegistrySecretDockerAuth(custom_types.SafeModelNoExtra):
    secret_ref: SecretReference


class DockerAuth(custom_types.SafeModelNoExtra):
    auth_method: truss_config.DockerAuthType
    registry: str
    aws_iam_docker_auth: Optional[AWSIAMDockerAuth] = None
    aws_oidc_docker_auth: Optional[AWSOIDCDockerAuth] = None
    aws_assume_role_docker_auth: Optional[AWSAssumeRoleDockerAuth] = None
    gcp_oidc_docker_auth: Optional[GCPOIDCDockerAuth] = None
    gcp_service_account_json_docker_auth: Optional[GCPServiceAccountJSONDockerAuth] = (
        None
    )
    registry_secret_docker_auth: Optional[RegistrySecretDockerAuth] = None

    # model validator enforces the relationship between auth discriminator and its extra nested configuration
    @model_validator(mode="after")
    def validate_auth_fields(self) -> "DockerAuth":
        auth_fields = {
            truss_config.DockerAuthType.AWS_IAM: "aws_iam_docker_auth",
            truss_config.DockerAuthType.AWS_OIDC: "aws_oidc_docker_auth",
            truss_config.DockerAuthType.AWS_ASSUME_ROLE: (
                "aws_assume_role_docker_auth"
            ),
            truss_config.DockerAuthType.GCP_OIDC: "gcp_oidc_docker_auth",
            truss_config.DockerAuthType.GCP_SERVICE_ACCOUNT_JSON: (
                "gcp_service_account_json_docker_auth"
            ),
            truss_config.DockerAuthType.REGISTRY_SECRET: (
                "registry_secret_docker_auth"
            ),
        }
        required_field = auth_fields[self.auth_method]

        if getattr(self, required_field) is None:
            raise ValueError(
                f"{required_field} must be provided when auth_method is "
                f"{self.auth_method.value}"
            )

        conflicting_fields = [
            field
            for field in auth_fields.values()
            if field != required_field and getattr(self, field) is not None
        ]
        if conflicting_fields:
            raise ValueError(
                f"{', '.join(conflicting_fields)} cannot be specified when "
                f"auth_method is {self.auth_method.value}"
            )

        return self


class Image(custom_types.SafeModelNoExtra):
    base_image: str
    docker_auth: Optional[DockerAuth] = None


class Workspace(custom_types.SafeModelNoExtra):
    workspace_root: Optional[str] = None
    external_dirs: List[str] = []
    exclude_dirs: List[str] = []
    """Entries directly under workspace_root to leave out of the upload. Files ignored by git or .truss_ignore are always left out."""


class TrainingJob(custom_types.SafeModelNoExtra):
    image: Image
    compute: Compute = Compute()
    runtime: Runtime = Runtime()
    interactive_session: Optional[InteractiveSession] = None
    name: Optional[str] = None
    priority: Optional[int] = None
    workspace: Optional[Workspace] = None
    weights: List[truss_config.WeightsSource] = []
    """MDN weight sources to mount in the training container. Weights are mirrored and cached for fast startup."""
    enable_baseten_workdir: bool = True
    bdn: Optional[truss_config.BDNConfig] = None

    @model_validator(mode="after")
    def _validate_bdn(self) -> "TrainingJob":
        if self.bdn is None:
            return self
        if self.bdn.access or self.bdn.hotload.enabled:
            raise ValueError(
                "BDN access grants and hot-loading are not supported for training jobs"
            )
        paths = [mount.path for mount in self.bdn.mounts]
        for index, path in enumerate(paths):
            for other in paths[:index]:
                if (
                    path == other
                    or path.startswith(other + "/")
                    or other.startswith(path + "/")
                ):
                    raise ValueError("BDN volume mount paths must not overlap")
        return self

    @pydantic.field_serializer("bdn", mode="wrap")
    def _serialize_bdn(self, bdn, handler):
        data = handler(bdn)
        if data is not None:
            data.pop("access", None)
            data.pop("hotload", None)
        return data

    @model_validator(mode="after")
    def _validate_weights_auth_method(self) -> "TrainingJob":
        """Validate that weight authentication is supported for training jobs."""
        supported_auth_methods = {
            truss_config.WeightsAuthMethod.CUSTOM_SECRET,
            truss_config.WeightsAuthMethod.AWS_ASSUME_ROLE,
            truss_config.WeightsAuthMethod.AWS_OIDC,
            truss_config.WeightsAuthMethod.GCP_OIDC,
        }
        for w in self.weights:
            if w.auth is not None:
                if w.auth.auth_method not in supported_auth_methods:
                    supported = ", ".join(
                        sorted(method.value for method in supported_auth_methods)
                    )
                    raise ValueError(
                        f"weight {w.source}: auth_method {w.auth.auth_method.value} is not "
                        f"supported for training jobs. Supported auth methods: {supported}."
                    )
        return self

    def model_dump(self, *args, **kwargs):
        data = super().model_dump(*args, **kwargs)
        data["compute"] = self.compute.model_dump()
        if self.runtime.runtime_secrets is None and "runtime" in data:
            data["runtime"].pop("runtime_secrets", None)
        if self.bdn is None:
            data.pop("bdn", None)
        return data


class TrainingProject(custom_types.SafeModelNoExtra):
    name: str
    # TrainingProject is the wrapper around project config and job config. However, we exclude job
    # in serialization so just TrainingProject metadata is included in API requests.
    job: TrainingJob = pydantic.Field(exclude=True)
    team_name: Optional[str] = None
    project_accelerator: Optional[truss_config.Accelerator] = None


class Checkpoint(custom_types.ConfigModel, ABC):
    training_job_id: str
    checkpoint_name: str
    model_weight_format: ModelWeightsFormat

    def to_truss_config(self) -> truss_config.TrainingArtifactReference:
        return truss_config.TrainingArtifactReference(
            training_job_id=self.training_job_id,
            paths=[f"rank-0/{self.checkpoint_name}/"],
        )


class LoRADetails(custom_types.ConfigModel):
    """Configuration details specific to LoRA (Low-Rank Adaptation) models."""

    rank: int = DEFAULT_LORA_RANK


class FullCheckpoint(Checkpoint):
    model_weight_format: ModelWeightsFormat = ModelWeightsFormat.FULL


class WhisperCheckpoint(Checkpoint):
    model_weight_format: ModelWeightsFormat = ModelWeightsFormat.WHISPER


class LoRACheckpoint(Checkpoint):
    lora_details: LoRADetails = LoRADetails()
    model_weight_format: ModelWeightsFormat = ModelWeightsFormat.LORA


class CheckpointList(custom_types.SafeModelNoExtra):
    download_folder: str = truss_config.DEFAULT_TRAINING_CHECKPOINT_FOLDER
    base_model_id: Optional[str] = None
    checkpoints: List[Checkpoint] = []
    loops_checkpoint_ids: List[str] = []

    @model_validator(mode="after")
    def _no_mixing(self) -> "CheckpointList":
        if self.checkpoints and self.loops_checkpoint_ids:
            raise ValueError(
                "Cannot mix training job checkpoints and loops checkpoints in "
                "the same deploy. Use either checkpoints or "
                "loops_checkpoint_ids, not both."
            )
        return self

    def to_truss_config(self) -> truss_config.CheckpointList:
        artifact_references: List[truss_config.TrainingArtifactReference] = [
            checkpoint.to_truss_config() for checkpoint in self.checkpoints
        ]
        return truss_config.CheckpointList(
            download_folder=self.download_folder,
            artifact_references=artifact_references,
            loops_checkpoint_ids=self.loops_checkpoint_ids,
        )


class DeployCheckpointsRuntime(custom_types.SafeModelNoExtra):
    environment_variables: Dict[str, Union[str, SecretReference]] = {}


class DeployCheckpointsConfig(custom_types.SafeModelNoExtra):
    checkpoint_details: Optional[CheckpointList] = None
    model_name: Optional[str] = None
    runtime: Optional[DeployCheckpointsRuntime] = None
    compute: Optional[Compute] = None
