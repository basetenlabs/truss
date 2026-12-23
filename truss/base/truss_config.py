import enum
import ipaddress
import logging
import math
import os
import pathlib
import re
import sys
import warnings
from functools import cached_property
from typing import (
    Annotated,
    Any,
    ClassVar,
    Literal,
    Mapping,
    MutableMapping,
    Optional,
    Union,
)

import packaging.version
import pydantic
import pydantic_core
import yaml
from pydantic import json_schema
from pydantic_core import core_schema

from truss.base import bei_config, constants, custom_types, trt_llm_config

# PORT: knative reserved
# HOSTNAME: set to the pod name by k8s
K8S_RESERVED_ENVIRONMENT_VARIABLES = {"PORT", "HOSTNAME"}

from truss.base.constants import PYPROJECT_TOML_FILENAME, UV_LOCK_FILENAME
from truss.util.requirements import (
    parse_requirement_string,
    parse_requirements_from_pyproject,
    raise_insufficent_revision,
)
from truss.util.yaml_utils import safe_load_yaml_with_no_duplicates

logger = logging.getLogger(__name__)

TRTLLMConfiguration = trt_llm_config.TRTLLMConfiguration  # Export as alias.
DEFAULT_MODEL_MODULE_DIR = "model"
DEFAULT_BUNDLED_PACKAGES_DIR = "packages"
DEFAULT_DATA_DIRECTORY = "data"
DEFAULT_CPU = "1"
DEFAULT_MEMORY = "2Gi"
DEFAULT_AWS_ACCESS_KEY_SECRET_NAME = "aws_access_key_id"
DEFAULT_AWS_SECRET_ACCESS_KEY_SECRET_NAME = "aws_secret_access_key"

DEFAULT_TRAINING_CHECKPOINT_FOLDER = "/tmp/training_checkpoints"

WEIGHTS_AUTH_SECRET_NAME_PARAM = "auth_secret_name"
DOCKER_AUTH_SECRET_NAME_PARAM = "secret_name"
AWS_OIDC_ROLE_ARN_PARAM = "aws_oidc_role_arn"
AWS_OIDC_REGION_PARAM = "aws_oidc_region"
GCP_OIDC_SERVICE_ACCOUNT_PARAM = "gcp_oidc_service_account"
GCP_OIDC_WORKLOAD_ID_PROVIDER_PARAM = "gcp_oidc_workload_id_provider"
HF_OIDC_RESOURCE_PARAM = "hf_oidc_resource"
AWS_ASSUME_ROLE_ARN_PARAM = "aws_assume_role_arn"
AWS_ASSUME_ROLE_REGION_PARAM = "aws_assume_role_region"


def _is_numeric(number_like: str) -> bool:
    try:
        float(number_like)
        return True
    except ValueError:
        return False


class RequirementsFileType(str, enum.Enum):
    NOT_PROVIDED = "not_provided"
    PIP = "pip"
    PYPROJECT = "pyproject"

    # NB(nikhil): `uv.lock` requires the sibling `pyproject.toml`, so we need to make some assumptions about
    # the location of that file.
    UV_LOCK = "uv_lock"


class Accelerator(str, enum.Enum):
    _B10 = "B10"
    T4 = "T4"
    L4 = "L4"
    A10G = "A10G"
    V100 = "V100"
    A100 = "A100"
    A100_40GB = "A100_40GB"
    H100 = "H100"
    H200 = "H200"
    H100_40GB = "H100_40GB"
    B200 = "B200"
    L40S = "L40S"
    RTX_PRO_6000 = "RTX_PRO_6000"
    RTX_PRO_6000_48GB_GFX = "RTX_PRO_6000_48GB_GFX"
    B300 = "B300"
    GB300 = "GB300"
    TPU_V6E = "TPU_V6E"
    TPU_V7 = "TPU_V7"


class AcceleratorSpec(custom_types.ConfigModel):
    model_config = pydantic.ConfigDict(validate_assignment=True)

    accelerator: Optional[Accelerator] = None
    count: int = pydantic.Field(default=1, ge=0)

    @classmethod
    def _from_string_spec(cls, value: str) -> dict:
        parts = value.strip().split(":")
        if not parts[0]:
            raise ValueError("Accelerator type cannot be empty.")
        try:
            accelerator = Accelerator(parts[0])
        except ValueError:
            available = ", ".join(a.value for a in Accelerator)
            raise ValueError(
                f"Unsupported accelerator type: `{parts[0]}`. Available types: {available}."
            )
        count = 1
        if len(parts) == 2:
            if not parts[1].isdigit() or int(parts[1]) <= 0:
                raise ValueError(
                    f"Invalid count: '{parts[1]}'. Must be positive integer."
                )
            count = int(parts[1])
        return {"accelerator": accelerator, "count": count}

    @pydantic.model_validator(mode="before")
    @classmethod
    def _parse_combined_spec(cls, value: object) -> object:
        if isinstance(value, str):
            return cls._from_string_spec(value)
        if isinstance(value, AcceleratorSpec):
            return value.dict()
        if isinstance(value, dict):
            return value
        if value is None:
            return {}
        raise TypeError(
            f"Expected string, dict, AcceleratorSpec, or None; got {type(value)}"
        )

    @pydantic.model_serializer(mode="plain")
    def _to_string_spec(self) -> Optional[str]:
        if self.accelerator is None or self.count <= 0:
            return None
        if self.count > 1:
            return f"{self.accelerator.value}:{self.count}"
        return self.accelerator.value

    @classmethod
    def __get_pydantic_json_schema__(
        cls,
        core_schema: pydantic_core.CoreSchema,
        handler: pydantic.GetJsonSchemaHandler,
    ) -> json_schema.JsonSchemaValue:
        return {"anyOf": [{"type": "string"}, {"type": "null"}]}


class ModelRepoSourceKind(str, enum.Enum):
    """syned with `pub enum ResolutionType` in truss-transfer"""

    HF = "hf"
    GCS = "gcs"
    S3 = "s3"
    AZURE = "azure"


class ModelRepo(custom_types.ConfigModel):
    repo_id: Annotated[str, pydantic.StringConstraints(min_length=1)]
    revision: str = ""
    allow_patterns: Optional[list[str]] = None
    ignore_patterns: Optional[list[str]] = None
    volume_folder: Optional[
        Annotated[str, pydantic.StringConstraints(min_length=1)]
    ] = None
    use_volume: bool
    kind: ModelRepoSourceKind = ModelRepoSourceKind.HF
    runtime_secret_name: str = "hf_access_token"

    @pydantic.field_validator("revision")
    @classmethod
    def _validate_revision(cls, v: str) -> str:
        if len(v) == 1:
            raise ValueError("revision must be empty or at least 2 characters")
        return v

    @property
    def runtime_path(self) -> pathlib.PurePosixPath:
        assert self.volume_folder is not None
        return constants.MODEL_CACHE_PATH / self.volume_folder

    @pydantic.model_validator(mode="before")
    def _check_v2_requirements(cls, v) -> str:
        use_volume = v.get("use_volume", False)
        if not use_volume:
            return v
        revision = v.get("revision") or ""
        kind = v.get("kind")
        is_hf = kind is None or kind == ModelRepoSourceKind.HF.value
        if is_hf and not revision:
            logger.warning(
                "the key `revision: str` is required for use_volume=True huggingface repos."
            )
            raise_insufficent_revision(v.get("repo_id"), revision)
        if v.get("volume_folder") is None or len(v["volume_folder"]) == 0:
            raise ValueError(
                "the key `volume_folder: str` is required for `use_volume=True` repos."
            )
        return v


class ModelCache(pydantic.RootModel[list[ModelRepo]]):
    @property
    def models(self) -> list[ModelRepo]:
        return self.root

    @property
    def is_v1(self) -> bool:
        self._check_volume_consistent()
        return len(self.models) >= 1 and all(
            model.use_volume is False for model in self.models
        )

    @property
    def is_v2(self) -> bool:
        self._check_volume_consistent()
        return len(self.models) >= 1 and any(model.use_volume for model in self.models)

    def _check_volume_consistent(self):
        """Check if all models have the same volume folder."""
        if len(self.models) == 0:
            return
        if not all(
            model.use_volume == self.models[0].use_volume for model in self.models
        ):
            raise ValueError(
                "All models in the `model_cache` must either use `use_volume=True` or `use_volume=False`."
            )


class ModelRepoCacheInternal(ModelRepo):
    use_volume: bool = False  # override


class CacheInternal(pydantic.RootModel[list[ModelRepoCacheInternal]]):
    @property
    def models(self) -> list[ModelRepoCacheInternal]:
        return self.root


class WeightsAuthMethod(str, enum.Enum):
    """Authentication methods for weights sources."""

    CUSTOM_SECRET = "CUSTOM_SECRET"
    AWS_OIDC = "AWS_OIDC"
    GCP_OIDC = "GCP_OIDC"
    HF_OIDC = "HF_OIDC"
    AWS_ASSUME_ROLE = "AWS_ASSUME_ROLE"


class AuthFieldsMixin(custom_types.ConfigModel):
    """Mixin for common authentication fields used across different auth configurations."""

    aws_oidc_role_arn: Optional[str] = pydantic.Field(
        default=None, description="AWS IAM role ARN for OIDC authentication."
    )
    aws_oidc_region: Optional[str] = pydantic.Field(
        default=None, description="AWS region for OIDC authentication."
    )
    gcp_oidc_service_account: Optional[str] = pydantic.Field(
        default=None, description="GCP service account name for OIDC authentication."
    )
    gcp_oidc_workload_id_provider: Optional[str] = pydantic.Field(
        default=None,
        description="GCP workload identity provider for OIDC authentication.",
    )
    aws_assume_role_arn: Optional[str] = pydantic.Field(
        default=None,
        description="AWS IAM role ARN that Baseten assumes with its own AWS "
        "principal, scoped by the sts:ExternalId Baseten assigns to your "
        "organization.",
    )
    aws_assume_role_region: Optional[str] = pydantic.Field(
        default=None, description="AWS region for AWS AssumeRole authentication."
    )

    def _require_fields(self, auth_method: str, *fields: str) -> None:
        """Validate that all specified fields have non-empty values.

        Args:
            auth_method: The authentication method being validated (for error messages)
            fields: Field names to check for presence

        Raises:
            ValueError: If any required fields are missing or empty
        """
        missing = [f for f in fields if getattr(self, f) in (None, "")]
        if missing:
            raise ValueError(
                f"{', '.join(missing)} must be provided when auth_method is {auth_method}"
            )

    def _forbid_fields(self, auth_method: str, *fields: str) -> None:
        """Validate that all specified fields are empty or None.

        Args:
            auth_method: The authentication method being validated (for error messages)
            fields: Field names to check for absence

        Raises:
            ValueError: If any forbidden fields are present
        """
        present = [f for f in fields if getattr(self, f) not in (None, "")]
        if present:
            raise ValueError(
                f"{', '.join(present)} cannot be specified when auth_method is {auth_method}"
            )

    def _validate_fields(
        self, auth_method: str, required: list[str], forbidden: list[str]
    ) -> None:
        """Validate that required fields are present and forbidden fields are absent.

        Args:
            auth_method: The authentication method being validated (for error messages)
            required: List of field names that must have values
            forbidden: List of field names that must be empty/None
        """
        self._require_fields(auth_method, *required)
        self._forbid_fields(auth_method, *forbidden)


class WeightsAuth(AuthFieldsMixin):
    """Authentication configuration for a weights source.

    This can be used to specify OIDC-based authentication for cloud storage sources,
    or a Baseten secret name for access key authentication.
    """

    auth_method: Annotated[
        WeightsAuthMethod,
        pydantic.Field(
            ...,
            description="Authentication method for downloading weights from the source.",
        ),
    ]
    auth_secret_name: Optional[str] = pydantic.Field(
        default=None,
        description="Baseten secret name containing credentials for accessing the source.",
    )
    hf_oidc_resource: Optional[str] = pydantic.Field(
        default=None,
        description="Hugging Face repository (namespace/name) or username for OIDC token exchange.",
    )

    @pydantic.field_validator("auth_method", mode="before")
    @classmethod
    def _normalize_auth_method(cls, v: Optional[str]) -> Optional[str]:
        return v.upper() if isinstance(v, str) else v

    @pydantic.model_validator(mode="after")
    def _validate_auth_fields(self) -> "WeightsAuth":
        if self.auth_method != WeightsAuthMethod.HF_OIDC:
            self._forbid_fields(self.auth_method.value, HF_OIDC_RESOURCE_PARAM)

        if self.auth_method == WeightsAuthMethod.CUSTOM_SECRET:
            self._validate_fields(
                self.auth_method.value,
                required=[WEIGHTS_AUTH_SECRET_NAME_PARAM],
                forbidden=[
                    AWS_OIDC_ROLE_ARN_PARAM,
                    AWS_OIDC_REGION_PARAM,
                    GCP_OIDC_SERVICE_ACCOUNT_PARAM,
                    GCP_OIDC_WORKLOAD_ID_PROVIDER_PARAM,
                    AWS_ASSUME_ROLE_ARN_PARAM,
                    AWS_ASSUME_ROLE_REGION_PARAM,
                ],
            )
        elif self.auth_method == WeightsAuthMethod.AWS_OIDC:
            self._validate_fields(
                self.auth_method.value,
                required=[AWS_OIDC_ROLE_ARN_PARAM, AWS_OIDC_REGION_PARAM],
                forbidden=[
                    WEIGHTS_AUTH_SECRET_NAME_PARAM,
                    GCP_OIDC_SERVICE_ACCOUNT_PARAM,
                    GCP_OIDC_WORKLOAD_ID_PROVIDER_PARAM,
                    AWS_ASSUME_ROLE_ARN_PARAM,
                    AWS_ASSUME_ROLE_REGION_PARAM,
                ],
            )
        elif self.auth_method == WeightsAuthMethod.GCP_OIDC:
            self._validate_fields(
                self.auth_method.value,
                required=[
                    GCP_OIDC_SERVICE_ACCOUNT_PARAM,
                    GCP_OIDC_WORKLOAD_ID_PROVIDER_PARAM,
                ],
                forbidden=[
                    WEIGHTS_AUTH_SECRET_NAME_PARAM,
                    AWS_OIDC_ROLE_ARN_PARAM,
                    AWS_OIDC_REGION_PARAM,
                    AWS_ASSUME_ROLE_ARN_PARAM,
                    AWS_ASSUME_ROLE_REGION_PARAM,
                ],
            )
        elif self.auth_method == WeightsAuthMethod.AWS_ASSUME_ROLE:
            self._validate_fields(
                self.auth_method.value,
                required=[AWS_ASSUME_ROLE_ARN_PARAM, AWS_ASSUME_ROLE_REGION_PARAM],
                forbidden=[
                    WEIGHTS_AUTH_SECRET_NAME_PARAM,
                    AWS_OIDC_ROLE_ARN_PARAM,
                    AWS_OIDC_REGION_PARAM,
                    GCP_OIDC_SERVICE_ACCOUNT_PARAM,
                    GCP_OIDC_WORKLOAD_ID_PROVIDER_PARAM,
                ],
            )

        elif self.auth_method == WeightsAuthMethod.HF_OIDC:
            self._validate_fields(
                self.auth_method.value,
                required=[HF_OIDC_RESOURCE_PARAM],
                forbidden=[
                    WEIGHTS_AUTH_SECRET_NAME_PARAM,
                    AWS_OIDC_ROLE_ARN_PARAM,
                    AWS_OIDC_REGION_PARAM,
                    GCP_OIDC_SERVICE_ACCOUNT_PARAM,
                    GCP_OIDC_WORKLOAD_ID_PROVIDER_PARAM,
                    AWS_ASSUME_ROLE_ARN_PARAM,
                    AWS_ASSUME_ROLE_REGION_PARAM,
                ],
            )

        return self


# URI prefixes for cloud storage sources
_CLOUD_STORAGE_PREFIXES = frozenset({"s3://", "gs://", "azure://", "r2://", "cw://"})
# HuggingFace prefix
_HF_PREFIX = "hf://"
# HTTPS prefix for direct URL downloads
_HTTPS_PREFIX = "https://"
# NVIDIA NGC private registry prefix
_NGC_PREFIX = "ngc://"
# ngc://org[/team]/model:version, with the version required as in the NGC CLI.
_NGC_SOURCE_RE = re.compile(r"ngc://[^/:@\s]+(/[^/:@\s]+){1,2}:[^/:@\s]+")
# All supported URI schemes (cloud storage + HuggingFace + HTTPS + NGC)
_SUPPORTED_SCHEMES = _CLOUD_STORAGE_PREFIXES | {_HF_PREFIX, _HTTPS_PREFIX, _NGC_PREFIX}


class WeightsSource(custom_types.ConfigModel):
    """Configuration for a weights source in the new weights API.

    Uses a URI-based `source` field with a required scheme prefix:
    - hf:// -> HuggingFace (e.g., "hf://meta-llama/Llama-2-7b" or "hf://meta-llama/Llama-2-7b@main")
    - s3:// -> AWS S3 (e.g., "s3://bucket/path")
    - gs:// -> Google Cloud Storage (e.g., "gs://bucket/path")
    - azure:// -> Azure Blob Storage (e.g., "azure://account/container/path")
    - r2:// -> CloudFlare R2 Storage (e.g., "r2://account_id.bucket/path")
    - cw:// -> CoreWeave AI Object Storage (e.g., "cw://bucket/path")
    - https:// -> Direct URL download (e.g., "https://example.com/model.bin")
    - ngc:// -> NVIDIA NGC private registry (e.g., "ngc://org/team/model:1.0"; team optional, version required)

    For HuggingFace sources, you can specify a revision (branch, tag, or commit SHA)
    using the @{rev} suffix: "hf://owner/repo@revision"

    Authentication can be specified either:
    - Using the `auth` section (required for OIDC and AWS AssumeRole):
        auth:
          auth_method: AWS_OIDC
          aws_oidc_role_arn: <role_arn>
          aws_oidc_region: <region>
      or, for native AWS AssumeRole:
        auth:
          auth_method: AWS_ASSUME_ROLE
          aws_assume_role_arn: <role_arn>
          aws_assume_role_region: <region>
    - Using `auth_secret_name` at the top level (or in the `auth` section)
    """

    source: Annotated[str, pydantic.StringConstraints(min_length=1)] = pydantic.Field(
        ...,
        description="URI with scheme prefix. Use hf://, s3://, gs://, azure://, r2://, cw://, ngc://, or https://. "
        "For HuggingFace, use @revision suffix (e.g., hf://owner/repo@main).",
    )
    mount_location: Annotated[str, pydantic.StringConstraints(min_length=1)] = (
        pydantic.Field(
            ..., description="Absolute path where weights will be mounted at runtime."
        )
    )
    auth: Optional[WeightsAuth] = pydantic.Field(
        default=None,
        description="Authentication configuration for accessing the weights source.",
    )
    auth_secret_name: Optional[str] = pydantic.Field(
        default=None,
        description="Baseten secret name containing credentials. Can also be specified in auth.auth_secret_name.",
    )
    allow_patterns: Optional[list[str]] = pydantic.Field(
        default=None, description="File patterns to include (e.g., ['*.safetensors'])."
    )
    ignore_patterns: Optional[list[str]] = pydantic.Field(
        default=None, description="File patterns to exclude (e.g., ['*.md'])."
    )

    @property
    def is_huggingface(self) -> bool:
        """Check if this source is a HuggingFace repository."""
        return self.source.startswith(_HF_PREFIX)

    @pydantic.field_validator("source")
    @classmethod
    def _validate_source(cls, v: str) -> str:
        supported_schemes_str = ", ".join(sorted(_SUPPORTED_SCHEMES))

        # URI scheme prefix is required
        if "://" not in v:
            raise ValueError(
                f"Source '{v}' is missing a URI scheme. "
                f"Supported schemes: {supported_schemes_str}"
            )

        scheme = v.split("://")[0] + "://"

        # Check for unsupported URI schemes
        if scheme not in _SUPPORTED_SCHEMES:
            raise ValueError(
                f"Unsupported source scheme '{scheme}'. "
                f"Supported schemes: {supported_schemes_str}"
            )

        # Validate URI format for cloud storage
        if scheme in _CLOUD_STORAGE_PREFIXES:
            path_part = v[len(scheme) :]
            if not path_part or path_part.startswith("/"):
                raise ValueError(
                    f"Invalid {scheme[:-3].upper()} URI format: '{v}'. "
                    f"Expected format: {scheme}bucket/path"
                )
            # Reject @ revision syntax for cloud storage (HF-only feature)
            if "@" in path_part:
                raise ValueError(
                    f"The @ revision syntax is only valid for HuggingFace sources (hf://). "
                    f"Source '{v}' uses {scheme[:-3].upper()} which does not support revisions."
                )

        # Validate https:// format
        if scheme == _HTTPS_PREFIX:
            url_part = v[len(_HTTPS_PREFIX) :]
            if not url_part or url_part.startswith("/"):
                raise ValueError(
                    f"Invalid HTTPS URL format: '{v}'. "
                    f"Expected format: https://hostname/path"
                )

        # Validate ngc:// format
        if scheme == _NGC_PREFIX and not _NGC_SOURCE_RE.fullmatch(v):
            raise ValueError(
                f"Invalid NGC URI format: '{v}'. "
                f"Expected format: ngc://org[/team]/model:version"
            )

        # Validate hf:// format
        if scheme == _HF_PREFIX:
            repo_part = v[len(_HF_PREFIX) :]
            if not repo_part or repo_part.startswith("/"):
                raise ValueError(
                    f"Invalid HuggingFace URI format: '{v}'. "
                    f"Expected format: hf://owner/repo"
                )

        return v

    @pydantic.field_validator("mount_location")
    @classmethod
    def _validate_mount_location(cls, v: str) -> str:
        if not v.startswith("/"):
            raise ValueError(
                f"mount_location must be an absolute path (start with /), got: {v}"
            )
        return v

    @pydantic.model_validator(mode="after")
    def _validate_auth_secret_name(self) -> "WeightsSource":
        """Validate that auth_secret_name is not specified in conflicting locations."""
        if self.auth_secret_name and (self.auth and self.auth.auth_secret_name):
            raise ValueError(
                "auth_secret_name cannot be specified both at the top level and in auth section. "
                "Please use only one location."
            )
        if self.auth and self.auth.auth_method == WeightsAuthMethod.HF_OIDC:
            if not self.is_huggingface:
                raise ValueError(
                    "HF_OIDC authentication requires a HuggingFace source (hf://)."
                )
            if self.auth_secret_name:
                raise ValueError(
                    "auth_secret_name cannot be specified when auth_method is HF_OIDC"
                )
        return self


class Weights(pydantic.RootModel[list[WeightsSource]]):
    """List of weights sources for the new weights API."""

    @property
    def sources(self) -> list[WeightsSource]:
        return self.root

    @pydantic.model_validator(mode="after")
    def _validate_unique_mount_locations(self) -> "Weights":
        """Ensure all mount_location values are unique."""
        mount_locations: list[str] = []
        for source in self.root:
            if source.mount_location in mount_locations:
                raise ValueError(
                    f"Duplicate mount_location '{source.mount_location}' - "
                    f"each weights source must have a unique mount path."
                )
            mount_locations.append(source.mount_location)
        return self


_BDN_PREFIX = "bdn:"
_BDN_VOLUME_SOURCE_REGEX = re.compile(
    r"bdn:(?P<namespace>[^/:@\x00]+)/(?P<volume>[^/:@\x00]+)"
    r"(?::(?P<tag>[^/:@\x00]+)|@(?:b3:)?(?P<digest>[0-9a-fA-F]+))?"
)
_MIN_BDN_DIGEST_PREFIX_LENGTH = 12
_MAX_BDN_DIGEST_LENGTH = 64


def _validate_bdn_identifier(kind: str, value: str) -> None:
    if not value:
        raise ValueError(f"BDN {kind} must not be empty")
    if len(value) > 256:
        raise ValueError(f"BDN {kind} must be at most 256 characters")
    if "/" in value or ".." in value or "\0" in value:
        raise ValueError(f"Invalid BDN {kind}: {value!r}")


def _normalize_bdn_mount_path(value: str) -> str:
    if "\0" in value:
        raise ValueError("Volume mount must not contain null bytes")
    mount_path = pathlib.PurePosixPath(value)
    if not mount_path.is_absolute():
        raise ValueError(
            f"Volume mount must be an absolute path (start with /), got: {value}"
        )
    if mount_path == pathlib.PurePosixPath("/"):
        raise ValueError("Volume mount must not be the filesystem root")
    if ".." in mount_path.parts:
        raise ValueError(f"Volume mount must not contain parent traversal: {value}")
    return str(mount_path)


class BDNUpdatePolicy(str, enum.Enum):
    """Whether a BDN mount stays pinned or follows its tag or head."""

    PINNED = "pinned"
    WATCH = "watch"


class BDNVolumeMount(custom_types.ConfigModel):
    """An existing BDN volume mounted into a model container.

    BDN vocabulary, read off a reference like `bdn:weights/llama-8b:prod`:

    - A *namespace* (`weights`) groups volumes within your organization, and is
      the unit that access grants and storage are scoped to. Names are
      lowercase alphanumeric plus hyphens, at least two characters, and may not
      begin with a digit; `namespaces` and `resolve` are reserved.
    - A *volume* (`llama-8b`) is one versioned collection of files. Every
      published version is immutable and identified by its content digest.
    - A *tag* (`prod`) is a mutable, case-sensitive name pointing at one
      version, repointed as newer versions are published. A reference carrying
      neither tag nor digest resolves to the volume's head, its latest version.

    ```
    bdn:
      mounts:
        - source: bdn:weights/llama-8b:prod
          path: /models/llama
    ```
    """

    source: Annotated[str, pydantic.StringConstraints(min_length=1)] = pydantic.Field(
        ...,
        description="BDN volume reference to mount (for example, bdn:weights/llama-8b:prod).",
    )
    path: Annotated[str, pydantic.StringConstraints(min_length=1)] = pydantic.Field(
        ..., description="Absolute path where the volume will be mounted at runtime."
    )
    update_policy: BDNUpdatePolicy = pydantic.Field(
        default=BDNUpdatePolicy.PINNED,
        description="Whether to keep the initially resolved version pinned or watch for updates to the source tag or head. Watching requires a source without a digest.",
    )

    include: list[str] = pydantic.Field(
        default_factory=list,
        description="Relative glob patterns selecting files to mount; empty includes all files.",
    )
    exclude: list[str] = pydantic.Field(
        default_factory=list,
        description="Relative glob patterns excluding files from the mount; exclusions win.",
    )

    @pydantic.field_validator("include", "exclude")
    @classmethod
    def _validate_filter_paths(cls, patterns: list[str]) -> list[str]:
        for pattern in patterns:
            if (
                not pattern
                or pattern != pattern.strip()
                or pattern.startswith("/")
                or "\\" in pattern
                or "\0" in pattern
                or any(
                    part in {"", ".", ".."}
                    for part in pattern.removesuffix("/").split("/")
                )
            ):
                raise ValueError(
                    f"Mount filter {pattern!r} must be a non-empty relative glob "
                    "without dot segments, backslashes, or null bytes"
                )
        return patterns

    @pydantic.field_validator("source")
    @classmethod
    def _validate_source(cls, value: str) -> str:
        if not value.startswith(_BDN_PREFIX):
            raise ValueError(f"Volume source must use the bdn: scheme, got: {value}")

        match = _BDN_VOLUME_SOURCE_REGEX.fullmatch(value)
        if match is None:
            raise ValueError(
                f"Invalid BDN volume source: '{value}'. "
                "Expected format: bdn:namespace/volume[:tag|@digest]"
            )

        _validate_bdn_identifier("namespace", match.group("namespace"))
        _validate_bdn_identifier("volume", match.group("volume"))
        if tag := match.group("tag"):
            _validate_bdn_identifier("tag", tag)
        if digest := match.group("digest"):
            if (
                not _MIN_BDN_DIGEST_PREFIX_LENGTH
                <= len(digest)
                <= _MAX_BDN_DIGEST_LENGTH
            ):
                raise ValueError(
                    "BDN digest must contain between "
                    f"{_MIN_BDN_DIGEST_PREFIX_LENGTH} and "
                    f"{_MAX_BDN_DIGEST_LENGTH} hexadecimal characters"
                )
        return value

    @pydantic.field_validator("path")
    @classmethod
    def _validate_path(cls, value: str) -> str:
        return _normalize_bdn_mount_path(value)

    @pydantic.model_validator(mode="after")
    def _validate_update_policy(self) -> "BDNVolumeMount":
        if self.update_policy == BDNUpdatePolicy.WATCH and "@" in self.source:
            raise ValueError(
                "BDN update_policy 'watch' requires a tag or head source, not a digest"
            )
        return self

    @pydantic.model_serializer(mode="wrap")
    def _serialize_update_policy(self, serializer):
        data = serializer(self)
        # Older deployment APIs reject this field; omission already means pinned.
        if self.update_policy == BDNUpdatePolicy.PINNED:
            data.pop("update_policy", None)
        return data


class BDNAccessGrant(str, enum.Enum):
    """An operation a deployment may perform in a BDN namespace."""

    PULL = "pull"
    PUSH = "push"
    TAG = "tag"
    INSPECT = "inspect"
    DELETE = "delete"


class BDNAccess(custom_types.ConfigModel):
    """Access grants for a BDN namespace."""

    namespace: Annotated[str, pydantic.StringConstraints(min_length=1)] = (
        pydantic.Field(..., description="BDN namespace to grant access to.")
    )
    grants: list[BDNAccessGrant] = pydantic.Field(
        ..., min_length=1, description="Operations granted in this namespace."
    )

    @pydantic.field_validator("namespace")
    @classmethod
    def _validate_namespace(cls, namespace: str) -> str:
        _validate_bdn_identifier("namespace", namespace)
        return namespace

    @pydantic.field_validator("grants")
    @classmethod
    def _validate_unique_grants(
        cls, grants: list[BDNAccessGrant]
    ) -> list[BDNAccessGrant]:
        if len(grants) != len(set(grants)):
            raise ValueError("BDN access grants must be unique within a namespace")
        return grants


class BDNHotload(custom_types.ConfigModel):
    """Configuration for loading BDN data while a deployment is running."""

    enabled: bool = pydantic.Field(
        default=False, description="If true, enables BDN hot-loading."
    )


class BDNConfig(custom_types.ConfigModel):
    """Configuration for BDN mounts, access grants, and hot-loading."""

    mounts: list[BDNVolumeMount] = pydantic.Field(
        default_factory=list,
        description="Existing BDN volumes to mount when the model starts.",
    )
    access: list[BDNAccess] = pydantic.Field(
        default_factory=list,
        description="Namespace-level BDN access grants for the deployment.",
    )
    hotload: BDNHotload = pydantic.Field(
        default_factory=BDNHotload,
        description="Configure loading BDN data while the deployment is running.",
    )

    @pydantic.field_validator("mounts")
    @classmethod
    def _validate_unique_mount_paths(
        cls, mounts: list[BDNVolumeMount]
    ) -> list[BDNVolumeMount]:
        mount_paths: set[str] = set()
        for volume_mount in mounts:
            if volume_mount.path in mount_paths:
                raise ValueError(
                    f"Duplicate volume mount path '{volume_mount.path}' - "
                    "each volume must have a unique mount path."
                )
            mount_paths.add(volume_mount.path)
        return mounts

    @pydantic.field_validator("access")
    @classmethod
    def _validate_unique_access_namespaces(
        cls, access: list[BDNAccess]
    ) -> list[BDNAccess]:
        namespaces = [entry.namespace for entry in access]
        if len(namespaces) != len(set(namespaces)):
            raise ValueError("BDN access namespaces must be unique")
        return access


class AutoscalingMetric(pydantic.BaseModel):
    name: str
    target: float


class AdditionalAutoscalingConfig(pydantic.BaseModel):
    """Additional autoscaling configuration for in-flight token metrics."""

    metrics: list[AutoscalingMetric] = pydantic.Field(
        ..., description="List of metric targets for autoscaling."
    )


class BISLLM(custom_types.ConfigModel):
    """Configuration options for BIS LLM deployments."""

    config: Optional[dict[str, Any]] = pydantic.Field(
        default=None, description="Configuration options for BIS LLM deployments."
    )
    version: str = pydantic.Field(
        default="", description="The version of the BIS LLM deployment stack."
    )
    additional_autoscaling_config: Optional[AdditionalAutoscalingConfig] = (
        pydantic.Field(default=None, description="Additional autoscaling configuration")
    )


class HealthChecks(custom_types.ConfigModel):
    """Custom health check configuration for your deployments."""

    restart_check_delay_seconds: Optional[int] = pydantic.Field(
        default=None,
        description="The delay in seconds before starting restart checks. Defaults to platform-determined value when not set.",
    )
    restart_threshold_seconds: Optional[int] = pydantic.Field(
        default=None,
        description="The time in seconds after which an unhealthy instance is restarted. With trt_llm, defaults to 60 and must be <= 60. Otherwise defaults to platform-determined value when not set.",
    )
    stop_traffic_threshold_seconds: Optional[int] = pydantic.Field(
        default=None,
        description="The time in seconds after which traffic is stopped to an unhealthy instance. With trt_llm, defaults to 30 and must be <= 30. Otherwise defaults to platform-determined value when not set.",
    )
    startup_threshold_seconds: Optional[int] = pydantic.Field(
        default=None,
        description="The time in seconds to wait for a model to start before marking it as unhealthy. Defaults to platform-determined value when not set.",
    )


class MetricsEndpoint(custom_types.ConfigModel):
    """Where Baseten scrapes your model's metrics endpoint for metrics export."""

    # Strict, so a quoted value fails instead of being silently coerced.
    model_config = pydantic.ConfigDict(strict=True)

    port: Optional[int] = pydantic.Field(
        default=None,
        description="The container port that serves metrics. Defaults to the model's serving port.",
    )
    path: Optional[str] = pydantic.Field(
        default=None,
        description="The URL path that serves metrics, starting with '/'. Defaults to '/metrics'.",
    )
    disable_scraping: bool = pydantic.Field(
        default=False,
        description="If true, Baseten doesn't scrape this deployment's metrics endpoint, which turns off metrics export and engine metric graphs for it. For BIS LLM models, only metrics export is turned off.",
    )


class TransportKind(str, enum.Enum):
    HTTP = "http"
    WEBSOCKET = "websocket"
    GRPC = "grpc"


class HTTPOptions(pydantic.BaseModel):
    kind: Literal["http"] = "http"


class WebsocketOptions(pydantic.BaseModel):
    kind: Literal["websocket"] = "websocket"
    ping_interval_seconds: Optional[float] = None
    ping_timeout_seconds: Optional[float] = None


class GRPCOptions(pydantic.BaseModel):
    kind: Literal["grpc"] = "grpc"


Transport = Annotated[
    Union[HTTPOptions, WebsocketOptions, GRPCOptions],
    pydantic.Field(discriminator="kind"),
]


class OIDC(custom_types.ConfigModel):
    """Configuration for runtime-mounting of an OIDC bearer token"""

    # NOTE: This field assumes trinary logic: 'true' -> enabled, 'false' -> disabled, 'None' -> default (operator setting)
    enabled: Optional[bool] = pydantic.Field(
        default=None,
        description="If true, mounts an OIDC bearer token for your model to access at runtime.",
    )


class RemoteSSH(custom_types.ConfigModel):
    """Configuration for SSH access to running model instances."""

    enabled: bool = pydantic.Field(
        default=False,
        description="If true, enables SSH access to running model instances.",
    )


_FQDN_PATTERN = re.compile(
    r"^(?:[a-zA-Z0-9*](?:[a-zA-Z0-9*-]{0,61}[a-zA-Z0-9*])?)"
    r"(?:\.(?:[a-zA-Z0-9*](?:[a-zA-Z0-9*-]{0,61}[a-zA-Z0-9*])?))*$"
)


def _validate_fqdn(value: str) -> str:
    if not value:
        raise ValueError("FQDN entries cannot be empty.")
    if not _FQDN_PATTERN.match(value):
        raise ValueError(f"Invalid FQDN '{value}'.")
    return value


def _validate_ip_or_cidr(value: str) -> str:
    # Bare IP addresses (e.g. "1.2.3.4") are normalized to a /32 CIDR range
    # at deploy time.
    try:
        network = ipaddress.ip_network(value, strict=False)
    except ValueError as e:
        raise ValueError(f"Invalid IP or CIDR '{value}': {e}") from e
    if network.version != 4:
        raise ValueError(f"Invalid IP or CIDR '{value}': IPv6 is not supported.")
    return value


class EgressRestrictions(custom_types.ConfigModel):
    """Egress network restrictions for a model version.

    Setting both ``ip_allow_list`` and ``fqdn_allow_list`` to ``null`` or
    ``[]`` blocks all outbound network egress. Omitting the
    ``egress_restrictions`` block (or setting it to ``null``) preserves the
    default behavior of allowing all egress.
    """

    ip_allow_list: Optional[list[str]] = pydantic.Field(
        default=None,
        description=(
            "Allowed outbound IPv4 addresses or CIDR ranges. Use null or [] "
            "alongside an equally restrictive fqdn_allow_list to block all "
            "egress."
        ),
        examples=[["1.1.1.1", "8.8.8.8/32"]],
    )
    fqdn_allow_list: Optional[list[str]] = pydantic.Field(
        default=None,
        description=(
            "Allowed outbound fully-qualified domain names. Supports "
            "wildcards: '*' may appear anywhere in a label."
        ),
        examples=[["*.baseten.co", "huggingface.co"]],
    )

    @pydantic.field_validator("ip_allow_list")
    @classmethod
    def _validate_ip_allow_list(cls, v: Optional[list[str]]) -> Optional[list[str]]:
        if v is None:
            return v
        return [_validate_ip_or_cidr(entry) for entry in v]

    @pydantic.field_validator("fqdn_allow_list")
    @classmethod
    def _validate_fqdn_allow_list(cls, v: Optional[list[str]]) -> Optional[list[str]]:
        if v is None:
            return v
        return [_validate_fqdn(entry) for entry in v]


class GpuSnapshot(custom_types.ConfigModel):
    enabled: pydantic.StrictBool = False
    disable_restore: pydantic.StrictBool = False


class Runtime(custom_types.ConfigModel):
    """Runtime settings for your model instance."""

    predict_concurrency: int = pydantic.Field(
        default=1,
        description="The number of concurrent requests that can run in your model's predict method. Increase this if your model supports parallelism.",
    )
    streaming_read_timeout: int = pydantic.Field(
        default=60, description="The timeout in seconds for streaming read operations."
    )
    enable_tracing_data: bool = pydantic.Field(
        default=False,
        description="If true, enables trace data export with built-in OTEL instrumentation. May add performance overhead.",
    )
    enable_debug_logs: bool = pydantic.Field(
        default=False,
        description="If true, sets the Truss server log level to DEBUG instead of INFO.",
    )
    transport: Transport = pydantic.Field(
        default_factory=HTTPOptions,
        description="The transport protocol for your model. Supports http (default), websocket, and grpc.",
    )
    is_websocket_endpoint: Optional[bool] = pydantic.Field(
        None,
        description="DEPRECATED. Do not set manually. Automatically inferred from transport.kind == websocket.",
    )
    health_checks: HealthChecks = pydantic.Field(
        default_factory=HealthChecks,
        description="Custom health check configuration for your deployments.",
    )
    gpu_snapshot: Optional[GpuSnapshot] = pydantic.Field(
        default=None, description="GPU snapshot settings for this deployment."
    )

    oidc: OIDC = pydantic.Field(
        default_factory=OIDC,
        description="Configuration for runtime-mounting of an OIDC bearer token.",
    )

    remote_ssh: RemoteSSH = pydantic.Field(
        default_factory=RemoteSSH,
        description="Configuration for SSH access to running model instances.",
    )
    egress_restrictions: Optional[EgressRestrictions] = pydantic.Field(
        default=None,
        description=(
            "Egress network restrictions for the model version. When unset, "
            "all egress is allowed (default)."
        ),
    )
    truss_server_version_override: Optional[str] = pydantic.Field(
        None,
        description="By default, truss servers are built from the same release as the "
        "CLI used to push. This field allows specifying a pinned/specific version instead.",
    )

    config: ClassVar = pydantic.ConfigDict(validate_assignment=True)

    @pydantic.model_validator(mode="before")
    def _check_legacy_workers(cls, values: dict) -> dict:
        if "num_workers" in values and values["num_workers"] != 1:
            raise ValueError(
                "After truss 0.9.49 only 1 worker per server is allowed. "
                "For concurrency utilize asyncio, autoscaling replicas "
                "and as a last resort thread/process pools inside the truss model."
            )
        return values

    @pydantic.model_validator(mode="before")
    def _handle_legacy_input(cls, values: dict) -> dict:
        if values.get("transport") is None and values.get("is_websocket_endpoint"):
            warnings.warn(
                "`is_websocket_endpoint` is deprecated, use `transport.kind == websocket`",
                DeprecationWarning,
            )
            values["transport"] = {"kind": "websocket"}
        return values

    @pydantic.model_validator(mode="after")
    def sync_is_websocket(self) -> "Runtime":
        transport = self.transport
        if self.is_websocket_endpoint and transport.kind != TransportKind.WEBSOCKET:
            transport = WebsocketOptions()

        is_websocket_endpoint = transport.kind == TransportKind.WEBSOCKET

        # Only update if values actually change and bypass validation to avoid inifite
        # recursion.
        if transport != self.transport:
            object.__setattr__(self, "transport", transport)
        if is_websocket_endpoint != self.is_websocket_endpoint:
            object.__setattr__(self, "is_websocket_endpoint", is_websocket_endpoint)

        return self

    @pydantic.field_validator("transport", mode="before")
    def _default_transport_kind(cls, value: Any) -> Any:
        if value == {}:
            return {"kind": "http"}
        return value

    @pydantic.field_validator("truss_server_version_override")
    def _validate_semver(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return value
        try:
            packaging.version.Version(value)
        except packaging.version.InvalidVersion as e:
            raise ValueError(
                f"Invalid version string: `{value}` - must be parsable as semver, e.g. '0.9.0'."
            ) from e
        return value

    @pydantic.model_serializer(mode="wrap")
    def _serialize_transport(self, serializer):
        data = serializer(self)
        data["transport"] = self.transport.model_dump(exclude_defaults=False)
        return data


class ModelServer(str, enum.Enum):
    """To determine the image builder path for trusses built from alternative server backends.
    This enum is also used to gate development deployments to BasetenRemote
    https://github.com/basetenlabs/truss/blob/7505c17a2ddd4a6fa626b9126772999dc8f3fa86/truss/remote/baseten/remote.py#L56-L57"""

    TrussServer = "TrussServer"
    TRT_LLM = "TRT_LLM"


class Build(custom_types.ConfigModel):
    """Build-time configuration, including secret access during Docker builds."""

    model_server: ModelServer = ModelServer.TrussServer
    arguments: dict[str, Any] = pydantic.Field(default_factory=dict)
    secret_to_path_mapping: Mapping[str, str] = pydantic.Field(
        default_factory=dict,
        description="Grants access to secrets during the build. Provide a mapping between a secret and a path on the image.",
    )
    no_cache: bool = False

    _SECRET_NAME_REGEX: ClassVar[re.Pattern] = re.compile(r"^[-._a-zA-Z0-9]+$")
    _MAX_SECRET_NAME_LENGTH: ClassVar[int] = 253

    class Config:
        protected_namespaces = ()  # Silence warnings about fields starting with `model_`.

    @classmethod
    def validate_secret_name(cls, secret_name: str) -> None:
        if not isinstance(secret_name, str) or not secret_name:
            raise ValueError(f"Invalid secret name `{secret_name}`")
        if len(secret_name) > cls._MAX_SECRET_NAME_LENGTH:
            raise ValueError(
                f"Secret name `{secret_name}` must be shorter than {cls._MAX_SECRET_NAME_LENGTH}."
            )
        if secret_name in {".", ".."}:
            raise ValueError(f"Secret name `{secret_name}` cannot be `{secret_name}`.")

        if not cls._SECRET_NAME_REGEX.match(secret_name):
            if not secret_name.startswith(constants.REGISTRY_BUILD_SECRET_PREFIX):
                raise ValueError(
                    f"Secrets used in builds must follow Kubernetes object naming "
                    f"conventions. Name `{secret_name}` is not valid. Please comply "
                    f"with the regex `{cls._SECRET_NAME_REGEX.pattern}` and do not start "
                    f"with `{constants.REGISTRY_BUILD_SECRET_PREFIX}`."
                )

    @pydantic.model_validator(mode="after")
    def _validate_secrets(self) -> "Build":
        for secret_name, path in self.secret_to_path_mapping.items():
            self.validate_secret_name(secret_name)
        return self


class FabricRequirement(custom_types.ConfigModel):
    """Network fabric requirements for a deployment."""

    use_rdma: Optional[bool] = pydantic.Field(
        default=None, description="Whether to use RDMA with any supported fabric."
    )
    preferences: Optional[list[str]] = pydantic.Field(
        default=None,
        description=(
            "Exhaustive list of acceptable network fabrics, in preference order. "
            "An empty list requires no fabric."
        ),
        examples=[["infiniband"]],
    )

    @pydantic.model_serializer(mode="wrap")
    def _serialize(
        self,
        handler: core_schema.SerializerFunctionWrapHandler,
        info: core_schema.SerializationInfo,
    ) -> dict:
        result = handler(self)
        if self.use_rdma is None:
            result.pop("use_rdma", None)
        if self.preferences is None:
            result.pop("preferences", None)
        return result


class Resources(custom_types.ConfigModel):
    """Compute resources that your model needs, including CPU, memory, and GPU resources."""

    cpu: str = pydantic.Field(
        default=DEFAULT_CPU,
        description="CPU resources needed, expressed as either a raw number or millicpus. For example, 500m is half of a CPU core.",
        examples=["1", "500m", "4"],
    )
    memory: str = pydantic.Field(
        default=DEFAULT_MEMORY,
        description="CPU RAM needed, expressed as a number with units. Units include Gi (Gibibytes), G (Gigabytes), Mi (Mebibytes), and M (Megabytes).",
        examples=["2Gi", "512Mi"],
    )
    accelerator: AcceleratorSpec = pydantic.Field(
        default_factory=AcceleratorSpec,
        description="The accelerator type for your instance. To request multiple accelerators, use the ':' operator (e.g. L4:4).",
        examples=["A100", "T4:2", "H100:8"],
    )
    instance_type: Optional[str] = pydantic.Field(
        default=None,
        description="The full SKU name for the instance type. When specified, cpu, memory, and accelerator fields are ignored.",
        examples=["L4:4x16"],
    )
    node_count: Optional[Annotated[int, pydantic.Field(ge=1, strict=True)]] = (
        pydantic.Field(
            default=None, description="Number of nodes for multi-node deployments."
        )
    )
    fabric: Optional[FabricRequirement] = pydantic.Field(
        default=None, description="Network fabric requirements for this deployment."
    )

    _MILLI_CPU_REGEX: ClassVar[re.Pattern] = re.compile(r"^[0-9.]*m$")
    _MEMORY_REGEX: ClassVar[re.Pattern] = re.compile(r"^[0-9.]*([a-zA-Z]+)?$")
    _MEMORY_UNITS: ClassVar[dict[str, int]] = {
        "k": 10**3,
        "M": 10**6,
        "G": 10**9,
        "T": 10**12,
        "P": 10**15,
        "E": 10**18,
        "Ki": 1024,
        "Mi": 1024**2,
        "Gi": 1024**3,
        "Ti": 1024**4,
        "Pi": 1024**5,
        "Ei": 1024**6,
    }

    @pydantic.computed_field(return_type=bool)
    def use_gpu(self) -> bool:
        # The legacy wire flag represents any accelerator, including TPUs.
        return self.accelerator.accelerator is not None

    @property
    def is_tpu(self) -> bool:
        return self.accelerator.accelerator in [Accelerator.TPU_V6E, Accelerator.TPU_V7]

    @property
    def memory_in_bytes(self) -> int:
        if _is_numeric(self.memory):
            return math.ceil(float(self.memory))

        match = self._MEMORY_REGEX.search(self.memory)
        assert match
        unit = match.group(1)
        return math.ceil(float(self.memory.strip(unit)) * self._MEMORY_UNITS[unit])

    @pydantic.model_validator(mode="before")
    @classmethod
    def strip_use_gpu(cls, data: Any) -> Any:
        # We want `use_gpu` to be serialized, but don't allow extra inputs when parsing,
        # so we have to drop it here to allow roundtrips.
        if isinstance(data, dict):
            data = data.copy()
            data.pop("use_gpu", None)
        return data

    @pydantic.field_validator("cpu")
    def _validate_cpu(cls, cpu_spec: str) -> str:
        if _is_numeric(cpu_spec):
            return cpu_spec

        if not cls._MILLI_CPU_REGEX.fullmatch(cpu_spec):
            raise ValueError(f"Invalid cpu specification {cpu_spec}.")
        return cpu_spec

    @pydantic.field_validator("memory")
    def _validate_memory(cls, mem_spec: str) -> str:
        if _is_numeric(mem_spec):
            return mem_spec

        match = cls._MEMORY_REGEX.fullmatch(mem_spec)
        if not match:
            raise ValueError(f"Invalid memory specification {mem_spec}")

        unit = match.group(1)
        if unit not in cls._MEMORY_UNITS:
            raise ValueError(f"Invalid memory unit {unit} in {mem_spec}")

        return mem_spec

    @pydantic.model_serializer(mode="wrap")
    def _serialize(
        self,
        handler: core_schema.SerializerFunctionWrapHandler,
        info: core_schema.SerializationInfo,
    ) -> dict:
        """Custom omission of optional resource fields when unset."""
        result = handler(self)
        if not self.node_count:
            result.pop("node_count", None)
        if not self.instance_type:
            result.pop("instance_type", None)
        if self.fabric is None:
            result.pop("fabric", None)
        return result


class ExternalDataItem(custom_types.ConfigModel):
    """A piece of remote data, to be made available to the Truss at serving time.

    Remote data is downloaded and stored under Truss's data directory. Care should be taken
    to avoid conflicts. This will get precedence if there's overlap.
    """

    url: Annotated[str, pydantic.StringConstraints(min_length=1)] = pydantic.Field(
        ...,
        description="URL to download the data from. Currently only files are allowed.",
    )
    local_data_path: Annotated[str, pydantic.StringConstraints(min_length=1)] = (
        pydantic.Field(
            ...,
            description="Path relative to the data directory where the remote file will be downloaded.",
        )
    )
    backend: str = pydantic.Field(
        default="http_public",
        description="Download backend to use. Defaults to 'http_public'.",
    )
    name: Optional[str] = pydantic.Field(
        default=None,
        description="Optional name for the download. Path relative to data directory.",
    )


class ExternalData(pydantic.RootModel[list[ExternalDataItem]]):
    """[Experimental] External data is data that is not contained in the Truss folder.

    Typically, this will be data stored remotely. This data is guaranteed to be made
    available under the data directory of the truss."""

    @property
    def items(self) -> list[ExternalDataItem]:
        return self.root


class DockerAuthType(str, enum.Enum):
    """This enum will express all the types of registry
    authentication we support."""

    GCP_SERVICE_ACCOUNT_JSON = "GCP_SERVICE_ACCOUNT_JSON"
    AWS_IAM = "AWS_IAM"
    AWS_OIDC = "AWS_OIDC"
    GCP_OIDC = "GCP_OIDC"
    REGISTRY_SECRET = "REGISTRY_SECRET"
    AWS_ASSUME_ROLE = "AWS_ASSUME_ROLE"


class DockerAuthSettings(AuthFieldsMixin):
    """Provides information about how to authenticate to the docker registry containing
    the custom base image."""

    auth_method: DockerAuthType
    registry: Optional[str] = ""
    # Note that the secret_name is only required for GCP_SERVICE_ACCOUNT_JSON.
    secret_name: Optional[str] = None

    # These are only required for AWS_IAM, and only need to be
    # provided in cases where the user wants to use different secret
    # names for the AWS credentials.
    aws_access_key_id_secret_name: str = DEFAULT_AWS_ACCESS_KEY_SECRET_NAME
    aws_secret_access_key_secret_name: str = DEFAULT_AWS_SECRET_ACCESS_KEY_SECRET_NAME

    @pydantic.field_validator("auth_method", mode="before")
    def _normalize_auth_method(cls, v: str) -> str:
        return v.upper() if isinstance(v, str) else v

    @pydantic.model_validator(mode="after")
    def validate_auth_fields(self) -> "DockerAuthSettings":
        if self.auth_method == DockerAuthType.GCP_SERVICE_ACCOUNT_JSON:
            self._validate_fields(
                self.auth_method.value,
                required=[DOCKER_AUTH_SECRET_NAME_PARAM],
                forbidden=[
                    AWS_OIDC_ROLE_ARN_PARAM,
                    AWS_OIDC_REGION_PARAM,
                    GCP_OIDC_SERVICE_ACCOUNT_PARAM,
                    GCP_OIDC_WORKLOAD_ID_PROVIDER_PARAM,
                    AWS_ASSUME_ROLE_ARN_PARAM,
                    AWS_ASSUME_ROLE_REGION_PARAM,
                ],
            )
        elif self.auth_method == DockerAuthType.AWS_OIDC:
            self._validate_fields(
                self.auth_method.value,
                required=[AWS_OIDC_ROLE_ARN_PARAM, AWS_OIDC_REGION_PARAM],
                forbidden=[
                    DOCKER_AUTH_SECRET_NAME_PARAM,
                    GCP_OIDC_SERVICE_ACCOUNT_PARAM,
                    GCP_OIDC_WORKLOAD_ID_PROVIDER_PARAM,
                    AWS_ASSUME_ROLE_ARN_PARAM,
                    AWS_ASSUME_ROLE_REGION_PARAM,
                ],
            )
        elif self.auth_method == DockerAuthType.GCP_OIDC:
            self._validate_fields(
                self.auth_method.value,
                required=[
                    GCP_OIDC_SERVICE_ACCOUNT_PARAM,
                    GCP_OIDC_WORKLOAD_ID_PROVIDER_PARAM,
                ],
                forbidden=[
                    DOCKER_AUTH_SECRET_NAME_PARAM,
                    AWS_OIDC_ROLE_ARN_PARAM,
                    AWS_OIDC_REGION_PARAM,
                    AWS_ASSUME_ROLE_ARN_PARAM,
                    AWS_ASSUME_ROLE_REGION_PARAM,
                ],
            )
        elif self.auth_method == DockerAuthType.AWS_ASSUME_ROLE:
            self._validate_fields(
                self.auth_method.value,
                required=[AWS_ASSUME_ROLE_ARN_PARAM, AWS_ASSUME_ROLE_REGION_PARAM],
                forbidden=[
                    DOCKER_AUTH_SECRET_NAME_PARAM,
                    AWS_OIDC_ROLE_ARN_PARAM,
                    AWS_OIDC_REGION_PARAM,
                    GCP_OIDC_SERVICE_ACCOUNT_PARAM,
                    GCP_OIDC_WORKLOAD_ID_PROVIDER_PARAM,
                ],
            )

        return self


class BaseImage(custom_types.ConfigModel):
    """Use base_image to deploy a custom Docker image."""

    image: str = pydantic.Field(
        default="",
        description="The path to the Docker image.",
        examples=["vllm/vllm-openai:v0.29.0", "nvcr.io/nvidia/nemo:23.03"],
    )
    python_executable_path: str = pydantic.Field(
        default="",
        description="A path to the Python executable on the image. Truss uses `python3` from the image's PATH when this is empty.",
        examples=["/usr/bin/python3"],
    )
    docker_auth: Optional[DockerAuthSettings] = pydantic.Field(
        default=None,
        description="Authentication configuration for a private Docker registry.",
    )

    @pydantic.field_validator("python_executable_path")
    def _validate_path(cls, v: str) -> str:
        if v and not pathlib.PurePosixPath(v).is_absolute():
            raise ValueError(
                f"Invalid relative python executable path {v}. Provide an absolute path"
            )
        return v


class DockerServer(custom_types.ConfigModel):
    """Deploy a custom Docker image that has its own HTTP server, without writing a Model class."""

    start_command: Optional[str] = pydantic.Field(
        default=None,
        description="The command to start the server. Required when no_build is not true.",
    )
    server_port: int = pydantic.Field(
        description="The port where the server runs. Port 8080 is reserved when Truss installs its internal reverse proxy; no_build deployments can use 8080."
    )
    predict_endpoint: Optional[str] = pydantic.Field(
        default=None,
        description="The endpoint for inference requests, mapped to Baseten's /predict route. Required when no_build is not true.",
    )
    readiness_endpoint: str = pydantic.Field(
        description="The endpoint for readiness probes. Determines when the container can accept traffic."
    )
    liveness_endpoint: str = pydantic.Field(
        description="The endpoint for liveness probes. Determines if the container needs to be restarted."
    )
    run_as_user_id: Optional[int] = pydantic.Field(
        default=None,
        description="The Linux UID to run the server process as inside the container. Use this when your base image expects a specific non-root user (for example, NVIDIA NIM containers).",
    )
    no_build: Optional[bool] = pydantic.Field(
        default=None,
        description="Skip the build step and deploy the base image as-is. Baseten copies the image to its container registry without running docker build or modifying the image in any way.",
    )
    no_build_with_start_script: Optional[bool] = pydantic.Field(
        default=None,
        description=(
            "Deploy the base image without a build. start_command runs through a "
            "start script that uses the image's sh. Rejects requirements, "
            "requirements_file, system_packages, and build_commands. Cannot be "
            "set together with no_build."
        ),
    )

    @pydantic.model_validator(mode="before")
    @classmethod
    def _reject_rebuild_free(cls, values: Any) -> Any:
        if isinstance(values, dict) and "rebuild_free" in values:
            raise ValueError(
                "docker_server.rebuild_free was renamed to "
                "docker_server.no_build_with_start_script."
            )
        return values

    @pydantic.field_validator("run_as_user_id")
    @classmethod
    def _validate_run_as_user_id(cls, v: Optional[int]) -> Optional[int]:
        if v == 0 or v == constants.DEFAULT_NON_ROOT_USER_ID:
            raise ValueError(f"run_as_user_id cannot be {v}. Use a different user ID.")
        return v

    @pydantic.model_validator(mode="after")
    def _validate_start_command(self) -> "DockerServer":
        if not self.no_build and self.start_command is None:
            raise ValueError("start_command is required when no_build is not true")
        return self

    @pydantic.model_validator(mode="after")
    def _validate_single_no_build_mode(self) -> "DockerServer":
        if self.no_build and self.no_build_with_start_script:
            raise ValueError(
                "docker_server.no_build and docker_server.no_build_with_start_script "
                "cannot both be true."
            )
        return self

    @pydantic.model_validator(mode="after")
    def _validate_predict_endpoint(self) -> "DockerServer":
        if not self.no_build and self.predict_endpoint is None:
            raise ValueError("predict_endpoint is required when no_build is not true")
        if self.no_build and self.predict_endpoint is not None:
            warnings.warn(
                "docker_server.predict_endpoint has no effect with no_build: true and will be "
                "rejected in a future release. Use model_metadata.native_predict_endpoint for "
                "the dashboard route, or no_build_with_start_script to remap /predict.",
                FutureWarning,
                stacklevel=2,
            )
        return self


class TrainingArtifactReference(custom_types.ConfigModel):
    training_job_id: str = pydantic.Field(
        ..., description="The training job id that the artifact reference belongs to."
    )
    paths: list[str] = pydantic.Field(
        default_factory=list,
        description="The paths of the files to download which can contain * or ?.",
    )


class CheckpointList(custom_types.ConfigModel):
    download_folder: str = pydantic.Field(
        default=DEFAULT_TRAINING_CHECKPOINT_FOLDER,
        description="The folder to download the checkpoints to.",
        examples=["/tmp/training_checkpoints"],
    )
    artifact_references: list[TrainingArtifactReference] = pydantic.Field(
        default_factory=list
    )
    loops_checkpoint_ids: list[str] = pydantic.Field(
        default_factory=list,
        description=(
            "Loops checkpoint IDs to deploy. Mutually exclusive with artifact_references."
        ),
    )

    @pydantic.model_validator(mode="after")
    def _no_mixing(self) -> "CheckpointList":
        if self.artifact_references and self.loops_checkpoint_ids:
            raise ValueError(
                "Cannot mix training job checkpoints and loops checkpoints in "
                "the same deploy. Use either artifact_references / checkpoints "
                "or loops_checkpoint_ids, not both."
            )
        return self


# TODO: remove just use normal python version instead of this.
def to_dotted_python_version(truss_python_version: str) -> str:
    """Converts python version string using in truss config to the conventional dotted form.

    e.g. py39 to 3.9
    """
    return f"{truss_python_version[2]}.{truss_python_version[3:]}"


_DOCKERFILE_LINE_BREAK_RE = re.compile(r"[\n\r]")
_DOCKERFILE_LEADING_FLAG_RE = re.compile(r"^\s*-")
# BuildKit splits RUN flag words per byte with unicode.IsSpace, so the UTF-8 bytes
# 0x85 and 0xA0 also end a flag; only printable ASCII is safe inside a --mount spec.
_DOCKERFILE_MOUNT_OPTION_UNSAFE_RE = re.compile(r'[^\x21-\x7e]|[,"]')


def validate_dockerfile_rendered_fields(config: Mapping[str, Any]) -> None:
    """Raise ValueError if a config value would inject syntax into the generated Dockerfile."""
    line_values: list[tuple[str, Any]] = [
        ("python_version", config.get("python_version")),
        ("data_dir", config.get("data_dir")),
        ("model_module_dir", config.get("model_module_dir")),
        ("bundled_packages_dir", config.get("bundled_packages_dir")),
    ]

    environment_variables = config.get("environment_variables")
    if isinstance(environment_variables, Mapping):
        for key in ("PORT", "HOSTNAME"):
            line_values.append(
                (f"environment_variables.{key}", environment_variables.get(key))
            )

    base_image = config.get("base_image")
    if isinstance(base_image, Mapping):
        line_values.append(("base_image.image", base_image.get("image")))
        python_executable_path = base_image.get("python_executable_path")
        line_values.append(
            ("base_image.python_executable_path", python_executable_path)
        )
        if python_executable_path is not None and _DOCKERFILE_LEADING_FLAG_RE.match(
            str(python_executable_path)
        ):
            raise ValueError(
                "base_image.python_executable_path must not start with '-'."
            )

    # Truss falls back to the deprecated hf_cache key, so both are rendered.
    for cache_key in ("model_cache", "hf_cache"):
        cache_entries = config.get(cache_key)
        if isinstance(cache_entries, list):
            for i, entry in enumerate(cache_entries):
                if isinstance(entry, Mapping):
                    line_values.append(
                        (f"{cache_key}[{i}].repo_id", entry.get("repo_id"))
                    )
                    line_values.append(
                        (f"{cache_key}[{i}].revision", entry.get("revision"))
                    )

    for field, value in line_values:
        if value is not None and _DOCKERFILE_LINE_BREAK_RE.search(str(value)):
            raise ValueError(f"{field} must not contain line breaks.")

    build = config.get("build")
    secret_to_path_mapping = (
        build.get("secret_to_path_mapping") if isinstance(build, Mapping) else None
    )
    if isinstance(secret_to_path_mapping, Mapping):
        for secret_name, path in secret_to_path_mapping.items():
            for value in (secret_name, path):
                if value is not None and _DOCKERFILE_MOUNT_OPTION_UNSAFE_RE.search(
                    str(value)
                ):
                    raise ValueError(
                        f"build.secret_to_path_mapping entry {str(secret_name)!r} must use only "
                        "printable ASCII without spaces, commas or double quotes."
                    )


_PATH_SEPARATOR_RE = re.compile(r"[\\/]")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")


def _is_truss_root(value: str) -> bool:
    """Whether a relative dir path names the truss directory itself, such as ``.`` or ``./``."""
    return bool(value.strip()) and not [
        s for s in _PATH_SEPARATOR_RE.split(value) if s not in ("", ".")
    ]


def _validate_truss_relative_path(
    value: str, field: str, allow_root: bool = False
) -> str:
    """Require a relative path that cannot step out of the directory it is joined to.

    The value must name a subdirectory: not empty and, unless ``allow_root``, not
    the directory itself (``.``). Both separators are checked on every platform. A path rooted with a
    separator, a Windows drive or a UNC prefix counts as absolute. A segment made
    only of dots and spaces is rejected, because Windows trims trailing dots and
    spaces and would treat ``.. `` or ``...`` as ``..``.
    """
    if _CONTROL_CHAR_RE.search(value):
        raise ValueError(f"{field} must not contain control characters.")
    if (
        value.startswith(("/", "\\"))
        or pathlib.PurePosixPath(value).anchor
        or pathlib.PureWindowsPath(value).anchor
    ):
        raise ValueError(
            f"{field} must be a path relative to the truss directory, got {value!r}."
        )
    segments = [s for s in _PATH_SEPARATOR_RE.split(value) if s not in ("", ".")]
    if allow_root and _is_truss_root(value):
        return value
    if not segments or not value.strip():
        raise ValueError(
            f"{field} must name a directory inside the truss, got {value!r}."
        )
    if any(not s.strip(" .") for s in segments):
        raise ValueError(
            f"{field} must not contain `..` segments, got {value!r}. "
            "It has to stay inside the truss directory."
        )
    return value


class TrussConfig(custom_types.ConfigModel):
    """Configuration for a Truss model deployment."""

    model_name: Optional[str] = pydantic.Field(
        default=None,
        description="The name of your model. This is displayed in the model details page in the Baseten UI.",
    )
    model_metadata: dict[str, Any] = pydantic.Field(
        default_factory=dict,
        description="A flexible field for additional metadata. The entire config file is available to your model at runtime.",
        json_schema_extra={
            "properties": {
                "example_model_input": {
                    "description": "Sample input that populates the Baseten playground.",
                    "examples": [{"prompt": "What is the meaning of life?"}],
                }
            }
        },
    )
    description: Optional[str] = pydantic.Field(
        default=None, description="A description of your model."
    )
    examples_filename: str = pydantic.Field(
        default="examples.yaml",
        description="Path to a file containing example model inputs.",
    )

    data_dir: str = pydantic.Field(
        default=DEFAULT_DATA_DIRECTORY,
        description="The folder for data files in your Truss.",
    )
    external_data: Optional[ExternalData] = pydantic.Field(
        default=None,
        description="External data to be downloaded and made available under the data directory at serving time.",
    )
    external_package_dirs: list[str] = pydantic.Field(
        default_factory=list,
        description="Use external_package_dirs to access custom packages located outside your Truss. This lets multiple Trusses share the same package.",
    )

    python_version: str = pydantic.Field(
        default="py313",
        description="The Python version to use.",
        examples=["py313", "py312", "py311", "py310", "py39"],
    )
    base_image: Optional[BaseImage] = pydantic.Field(
        default=None,
        description="Use a custom Docker base image instead of the default Truss image.",
    )
    requirements_file: Optional[str] = pydantic.Field(
        default=None,
        description="Path to a dependency file. Supports requirements.txt, pyproject.toml, and uv.lock. Mutually exclusive with 'requirements'.",
    )
    requirements: list[str] = pydantic.Field(
        default_factory=list,
        description="A list of Python dependencies in pip requirements file format. Mutually exclusive with 'requirements_file'.",
    )
    system_packages: list[str] = pydantic.Field(
        default_factory=list,
        description="System packages that you would typically install using apt on a Debian operating system.",
        examples=[["ffmpeg", "libsm6", "libxext6"]],
    )
    environment_variables: dict[str, str] = pydantic.Field(
        default_factory=dict,
        description="Key-value pairs exposed to the environment that the model executes in. Do not store secret values here.",
    )
    secrets: Union[list[str], MutableMapping[str, Optional[str]]] = pydantic.Field(
        default_factory=dict,
        description="Declare names of secrets your model needs at runtime, such as API keys or access tokens. Store actual values in your organization settings.",
    )
    runtime_secrets: Optional[list[str]] = pydantic.Field(
        default=None,
        description=(
            "Names of the secrets your running model can read. Mutually exclusive with 'secrets'. "
            "Requires server-side support for your organization."
        ),
    )

    resources: Resources = pydantic.Field(
        default_factory=Resources,
        description="Compute resources that your model needs, including CPU, memory, and GPU resources.",
    )
    runtime: Runtime = pydantic.Field(
        default_factory=Runtime, description="Runtime settings for your model instance."
    )
    build: Build = pydantic.Field(
        default_factory=Build,
        description="Build-time configuration, including secret access during Docker builds.",
    )
    build_commands: list[str] = pydantic.Field(
        default_factory=list,
        description="A list of shell commands to run during Docker build. These commands execute after system packages and Python requirements are installed.",
    )
    docker_server: Optional[DockerServer] = pydantic.Field(
        default=None,
        description="Deploy a custom Docker image that has its own HTTP server, without writing a Model class.",
    )
    metrics_endpoint: Optional[MetricsEndpoint] = pydantic.Field(
        default=None,
        description="Configure the metrics endpoint Baseten scrapes for metrics export.",
    )
    model_cache: ModelCache = pydantic.Field(
        default_factory=lambda: ModelCache([]),
        description="Deprecated. Use 'weights' instead. Bundle model weights into your image at build time.",
    )
    weights: Weights = pydantic.Field(
        default_factory=lambda: Weights([]),
        description="Configure Baseten Delivery Network (BDN) for model weight delivery with multi-tier caching.",
    )
    bdn: BDNConfig = pydantic.Field(
        default_factory=BDNConfig,
        description="Configure BDN volume mounts, access grants, and hot-loading.",
    )
    trt_llm: Optional[trt_llm_config.TRTLLMConfiguration] = pydantic.Field(
        default=None,
        description="TensorRT-LLM configuration for optimized LLM inference.",
    )
    bei: Optional[bei_config.BEIConfiguration] = pydantic.Field(
        default=None,
        description="BEIv3 encoder serving without an engine-build job. Hugging Face checkpoints use runtime weights mounts. Requires explicit restart and stop-traffic health thresholds of 1–60 seconds.",
    )

    # deploying from checkpoint
    training_checkpoints: Optional[CheckpointList] = pydantic.Field(
        default=None,
        description="Configuration for deploying from training checkpoints.",
    )

    bis_llm: Optional[BISLLM] = pydantic.Field(
        default=None,
        description="Configuration options for BIS LLM deployments. This field may change in the future.",
    )

    # Internal / Legacy.
    input_type: str = "Any"
    model_framework: str = "custom"
    model_type: str = "Model"
    model_module_dir: str = pydantic.Field(
        default=DEFAULT_MODEL_MODULE_DIR,
        description="The folder containing your model class.",
    )
    model_class_filename: str = "model.py"
    model_class_name: str = pydantic.Field(
        default="Model",
        description="The name of the class that defines your Truss model. This class must implement at least a predict method.",
    )
    bundled_packages_dir: str = pydantic.Field(
        default=DEFAULT_BUNDLED_PACKAGES_DIR,
        description="The folder for custom packages in your Truss.",
    )
    use_local_src: bool = False
    cache_internal: CacheInternal = pydantic.Field(
        default_factory=lambda: CacheInternal([])
    )
    live_reload: bool = pydantic.Field(
        default=False,
        description="If true, changes to your model code are automatically reloaded without restarting the server.",
    )
    apply_library_patches: bool = pydantic.Field(
        default=True,
        description="Whether to apply library patches for improved compatibility.",
    )
    spec_version: str = "2.0"

    class Config:
        protected_namespaces = ()  # Silence warnings about fields starting with `model_`.

    @property
    def canonical_python_version(self) -> str:
        return to_dotted_python_version(self.python_version)

    def secret_defaults(self) -> dict[str, Optional[str]]:
        """Secret names mapped to their config default values, None for list form."""
        secrets = (
            self.runtime_secrets if self.runtime_secrets is not None else self.secrets
        )
        if isinstance(secrets, list):
            return {name: None for name in secrets}
        return dict(secrets)

    def to_dict(self, verbose: bool = True) -> dict:
        # Refresh managed deployment settings after model_copy or nested BEI edits.
        config = (
            type(self).model_validate(self.model_dump(mode="python"))
            if self.bei is not None or _is_managed_bei_server(self.docker_server)
            else self
        )
        config.runtime.sync_is_websocket()  # type: ignore[operator]  # This is callable.
        data = custom_types.ConfigModel.to_dict(config, verbose)
        # Always include.
        data["resources"] = config.resources.to_dict(verbose=True)
        data["python_version"] = config.python_version
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "TrussConfig":
        if "hf_cache" in data:
            logger.warning(
                "Warning: `hf_cache` is deprecated in favor of `model_cache`. "
                "Everything will run as before, but if you are pulling weights from S3 "
                "or GCS, they will be stored at /app/model_cache instead of "
                "/app/hf_cache as before."
            )
        if "hf_cache" in data and "model_cache" not in data:
            data["model_cache"] = data.pop("hf_cache") or []
        env_vars = data.get("environment_variables", {})
        conflicts = K8S_RESERVED_ENVIRONMENT_VARIABLES & env_vars.keys()
        if conflicts:
            logger.warning(
                "Warning: the following environment variables are reserved by the "
                "platform and will be overwritten at runtime: %s",
                ", ".join(sorted(conflicts)),
            )
        data["environment_variables"] = {
            k: str(v).lower() if isinstance(v, bool) else str(v)
            for k, v in env_vars.items()
        }
        return cls.model_validate(data)

    @classmethod
    def from_yaml(cls, path: pathlib.Path) -> "TrussConfig":
        if not os.path.isfile(path):
            # It's common for users to create a .yml instead of a .yaml,
            # so check for that and provide a helpful error message if we find one.
            resolved_path = path.resolve()
            stem = resolved_path.stem
            alternative_path = resolved_path.parent / f"{stem}.yml"
            if os.path.isfile(alternative_path):
                raise ValueError(
                    "No truss configuration file ending in .yaml but found one ending in .yml. Did you mean to rename it?"
                )
            else:
                raise ValueError(f"Expected a truss configuration file at {path}")

        with path.open() as f:
            raw_data = safe_load_yaml_with_no_duplicates(f) or {}
        # TODO(deepakn): Remove this once we have a way to pass no_cache through the context.
        build_section = raw_data.get("build")
        if isinstance(build_section, dict) and build_section.get("no_cache") is True:
            raise ValueError(
                "no_cache cannot be specified in config.yaml. Use the --no-cache CLI flag instead."
            )
        return cls.from_dict(raw_data)

    def write_to_yaml_file(self, path: pathlib.Path, verbose: bool = True):
        with path.open("w") as config_file:
            yaml.safe_dump(self.to_dict(verbose=verbose), config_file)

    def clone(self) -> "TrussConfig":
        return self.from_dict(self.to_dict())

    @cached_property
    def requirements_file_type(self) -> RequirementsFileType:
        return self._detect_requirements_file_type()

    def load_requirements_from_file(self, truss_dir: pathlib.Path) -> list[str]:
        file_type = self.requirements_file_type
        if file_type == RequirementsFileType.NOT_PROVIDED:
            return []

        try:
            if file_type == RequirementsFileType.PIP:
                return self._load_pip_requirements(truss_dir)

            # NB(nikhil): For patching, we resolve from `pyproject.toml` for (1) easier parsing (2) smaller file footprint.
            # If the user specified `uv.lock` as the source of truth, we'll bypass it for the patch process.
            pyproject_path = self._resolve_pyproject_path(truss_dir)
            return parse_requirements_from_pyproject(
                pyproject_path, warn_on_invalid=True
            )
        except Exception as e:
            logger.exception(
                f"failed to read requirements file: {self.requirements_file}"
            )
            raise e

    def _load_pip_requirements(self, truss_dir: pathlib.Path) -> list[str]:
        requirements_path = truss_dir / self.requirements_file  # type: ignore[operator]
        requirements = []
        with open(requirements_path) as f:
            for line in f.readlines():
                parsed_line = parse_requirement_string(line)
                if parsed_line:
                    requirements.append(parsed_line)
        return requirements

    def _resolve_pyproject_path(self, truss_dir: pathlib.Path) -> pathlib.Path:
        if self.requirements_file_type == RequirementsFileType.PYPROJECT:
            return truss_dir / self.requirements_file  # type: ignore[operator]

        return (truss_dir / self.requirements_file).parent / PYPROJECT_TOML_FILENAME  # type: ignore[operator]

    @staticmethod
    def load_requirements_file_from_filepath(yaml_path: pathlib.Path) -> list[str]:
        config = TrussConfig.from_yaml(yaml_path)
        return config.load_requirements_from_file(yaml_path.parent)

    @pydantic.field_validator("data_dir", "model_module_dir", "bundled_packages_dir")
    @classmethod
    def _validate_truss_relative_dir(
        cls, value: str, info: pydantic.ValidationInfo
    ) -> str:
        # These directories are joined to the truss directory, the shadow truss and
        # the build context, and files are written into them. Keep them inside.
        # model_module_dir may be the truss root; _validate_model_module_dir_root
        # limits that to configs that do not load model.py.
        assert info.field_name is not None
        return _validate_truss_relative_path(
            value, info.field_name, allow_root=info.field_name == "model_module_dir"
        )

    @pydantic.model_validator(mode="after")
    def _validate_model_module_dir_root(self) -> "TrussConfig":
        # The image copies model_module_dir to /app/model, but the server looks for
        # model.py under model_module_dir, so with "." it looks for /app/model.py and
        # fails to load. Only configs that never load model.py, a custom docker
        # server or a TRT-LLM model, can use the truss root.
        if (
            _is_truss_root(self.model_module_dir)
            and self.docker_server is None
            and self.trt_llm is None
        ):
            raise ValueError(
                f"model_module_dir {self.model_module_dir!r} is the truss directory, "
                "which works only with `docker_server` or `trt_llm`. Put model.py "
                "in a subdirectory such as `model`."
            )
        return self

    @pydantic.field_validator("python_version")
    def _validate_python_version(cls, v: str) -> str:
        valid = {f"py{x.replace('.', '')}" for x in constants.SUPPORTED_PYTHON_VERSIONS}
        if v not in valid:
            raise ValueError(f"Please ensure that `python_version` is one of {valid}")
        if v == "py39":
            warnings.warn(
                "Python 3.9 is deprecated and will be removed in a future release. "
                "Please upgrade to a newer Python version.",
                FutureWarning,
                stacklevel=2,
            )
        return v

    @pydantic.model_validator(mode="after")
    def _validate_secrets_exclusive(self) -> "TrussConfig":
        if self.secrets and self.runtime_secrets is not None:
            raise ValueError(
                "Please ensure that only one of `secrets` and `runtime_secrets` is specified"
            )
        return self

    @pydantic.model_validator(mode="after")
    def _validate_remote_ssh(self) -> "TrussConfig":
        if (
            self.runtime.remote_ssh.enabled
            and self.docker_server is not None
            and self.docker_server.run_as_user_id is not None
        ):
            raise ValueError(
                "remote_ssh.enabled is not compatible with "
                "docker_server.run_as_user_id. SSH requires the default "
                "'app' user (uid 60000)."
            )
        return self

    @pydantic.model_validator(mode="after")
    def _validate_dockerfile_rendered_fields(self) -> "TrussConfig":
        # Dump so Python-constructed nested models are checked like YAML dicts.
        validate_dockerfile_rendered_fields(self.model_dump())
        return self

    @pydantic.model_validator(mode="after")
    def _validate_config(self) -> "TrussConfig":
        if self.resources.is_tpu:
            if self.trt_llm is not None:
                raise ValueError(
                    "TPU accelerators do not support NVIDIA inference engines (trt_llm)."
                )
            # BEI resolves its own image from the platform
            # (bei_v3_image-{backend}), so it does not need a user base_image.
            if self.bei is None and (not self.base_image or not self.base_image.image):
                raise ValueError(
                    "TPU accelerators require a TPU-compatible custom base_image."
                )
            fabric = self.resources.fabric
            if (self.resources.node_count or 1) > 1 or (
                fabric is not None and (fabric.use_rdma or fabric.preferences)
            ):
                logger.warning(
                    "TPU deployments with multiple nodes or fabric requirements may not "
                    "be supported. Support is validated server side during deployment."
                )
        if self.requirements and self.requirements_file:
            raise ValueError(
                "Please ensure that only one of `requirements` and `requirements_file` is specified"
            )
        if self.model_cache.models and self.weights.sources:
            raise ValueError(
                "Please ensure that only one of `model_cache` and `weights` is specified"
            )
        return self

    @pydantic.model_validator(mode="after")
    def _validate_docker_server_install_fields(self) -> "TrussConfig":
        server = self.docker_server
        if server is None or server.no_build_with_start_script is not True:
            return self
        if self.base_image is None or not self.base_image.image:
            raise ValueError(
                "docker_server.no_build_with_start_script requires base_image."
            )
        rejected: list[str] = []
        if self.requirements:
            rejected.append("requirements")
        if self.requirements_file:
            rejected.append("requirements_file")
        if self.system_packages:
            rejected.append("system_packages")
        if self.build_commands:
            rejected.append("build_commands")
        if rejected:
            names = ", ".join(rejected)
            raise ValueError(
                f"docker_server does not install {names}. "
                "This applies when docker_server.no_build_with_start_script is set. "
                "Include them in the base image."
            )
        return self

    @pydantic.field_validator("cache_internal", mode="before")
    def _default_cache_internal_if_none(cls, v: Any) -> CacheInternal:
        return CacheInternal([]) if v is None else v

    @pydantic.model_validator(mode="after")
    def _validate_bei(self) -> "TrussConfig":
        managed = _is_managed_bei_server(self.docker_server)
        if self.bei is None:
            if managed:
                object.__setattr__(self, "docker_server", None)
                object.__setattr__(
                    self,
                    "environment_variables",
                    {
                        key: value
                        for key, value in self.environment_variables.items()
                        if (key, value)
                        not in (
                            ("BEI_PORT", "8080"),
                            ("BEI_HOSTNAME", "0.0.0.0"),
                            ("BEI_MAX_BATCH_REQUESTS", "32"),
                        )
                    },
                )
            return self
        if (
            self.trt_llm is not None
            or self.bis_llm is not None
            or self.live_reload
            or self.runtime.transport.kind != TransportKind.HTTP
        ):
            raise ValueError(
                "bei requires HTTP and cannot be combined with another engine or live_reload."
            )
        if self.docker_server is not None and not managed:
            raise ValueError(
                "bei manages docker_server; remove custom docker_server settings."
            )
        fields = (
            "requirements",
            "requirements_file",
            "system_packages",
            "build_commands",
            "external_data",
            "external_package_dirs",
            "use_local_src",
        )
        if any(getattr(self, name) for name in fields) or self.model_cache.models:
            raise ValueError(
                "bei uses no_build; include dependencies and files in the prebuilt image or runtime weights mounts."
            )
        if (self.resources.node_count or 1) > 1:
            raise ValueError("BEI currently supports single-node deployments.")
        for field in ("restart_threshold_seconds", "stop_traffic_threshold_seconds"):
            threshold = getattr(self.runtime.health_checks, field)
            if threshold is None or not 1 <= threshold <= 60:
                raise ValueError(
                    f"bei requires runtime.health_checks.{field} explicitly set to 1–60 seconds. "
                    "Use startup_threshold_seconds for a longer startup grace period."
                )
        environment = dict(self.environment_variables)
        for key, value in {"BEI_PORT": "8080", "BEI_HOSTNAME": "0.0.0.0"}.items():
            if key in environment and environment[key] != value:
                raise ValueError(f"bei manages {key}.")
            environment[key] = value
        if self.bei.backend == "tpu":
            environment.setdefault("BEI_MAX_BATCH_REQUESTS", "32")
        use_hf_secret = constants.HF_ACCESS_TOKEN_KEY in self.secret_defaults()
        weights, model_paths = _bei_weights(self.bei, self.weights, use_hf_secret)
        # Materialize before the platform selects no-build, without recursively
        # invoking assignment validation for these derived fields.
        object.__setattr__(
            self, "docker_server", bei_docker_server(self.bei, model_paths)
        )
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "environment_variables", environment)
        self.__pydantic_fields_set__.update(
            {"docker_server", "environment_variables", "weights"}
        )
        return self

    @pydantic.model_validator(mode="after")
    def _validate_trt_llm_resources(self) -> "TrussConfig":
        return trt_llm_config.trt_llm_validation(self)

    @pydantic.model_validator(mode="after")
    def _validate_trt_llm_health_checks(self) -> "TrussConfig":
        if self.trt_llm is None:
            return self

        health_checks = self.runtime.health_checks
        for field, limit in (
            ("stop_traffic_threshold_seconds", 30),
            ("restart_threshold_seconds", 60),
        ):
            threshold = getattr(health_checks, field)
            if threshold is None:
                setattr(health_checks, field, limit)
            elif threshold > limit:
                raise ValueError(
                    f"runtime.health_checks.{field} must be <= {limit} seconds "
                    "when trt_llm is configured."
                )
        return self

    @pydantic.field_serializer("trt_llm")
    def _serialize_trt_llm(
        self,
        trt_llm: Optional[trt_llm_config.TRTLLMConfiguration],
        info: core_schema.FieldSerializationInfo,
    ) -> Optional[dict[str, Any]]:
        if not trt_llm:
            return None
        exclude_unset = bool(info.context and "verbose" in info.context)
        return trt_llm.model_dump(exclude_unset=exclude_unset)

    def _detect_requirements_file_type(self) -> RequirementsFileType:
        if not self.requirements_file:
            return RequirementsFileType.NOT_PROVIDED

        basename = pathlib.Path(self.requirements_file).name
        if basename == UV_LOCK_FILENAME:
            return RequirementsFileType.UV_LOCK
        elif basename == PYPROJECT_TOML_FILENAME:
            return RequirementsFileType.PYPROJECT
        return RequirementsFileType.PIP


def _is_managed_bei_server(server: Optional[DockerServer]) -> bool:
    return bool(
        server
        and server.start_command
        and server.start_command.startswith(bei_config.NATIVE_COMMAND_PREFIX)
    )


def _bei_weights(
    bei: bei_config.BEIConfiguration, weights: Weights, use_hf_secret: bool
) -> tuple[Weights, list[str]]:
    sources = list(weights.sources)
    by_checkpoint = {}
    for existing in sources:
        if existing.is_huggingface:
            repo, _, revision = existing.source[len(_HF_PREFIX) :].partition("@")
            by_checkpoint[(repo.lower(), revision or "main")] = existing
    model_paths = []
    for model in bei.configuration:
        if model.checkpoint.startswith("/"):
            model_paths.append(model.checkpoint)
            continue
        revision = model.revision or "main"
        key = (model.checkpoint.lower(), revision)
        source = by_checkpoint.get(key)
        if source is None:
            index = 0
            while any(s.mount_location == f"/models/bei-{index}" for s in sources):
                index += 1
            source = WeightsSource(
                source=f"hf://{model.checkpoint}@{revision}",
                mount_location=f"/models/bei-{index}",
                ignore_patterns=["*.bin", "onnx/**"],
                auth_secret_name=constants.HF_ACCESS_TOKEN_KEY
                if use_hf_secret
                else None,
            )
            sources.append(source)
            by_checkpoint[key] = source
        model_paths.append(source.mount_location)
    return Weights(sources), model_paths


def bei_docker_server(
    bei: bei_config.BEIConfiguration, model_paths: list[str]
) -> DockerServer:
    return DockerServer(
        start_command=bei.start_command(model_paths),
        no_build=True,
        server_port=8080,
        readiness_endpoint="/health",
        liveness_endpoint="/health",
    )


def _map_to_supported_python_version(python_version: str) -> str:
    """Map python version to truss supported python version.

    Currently, it maps any versions greater than max supported version to max.

    Args:
        python_version: in the form py[major_version][minor_version] e.g. py39,
          py310.
    """
    python_major_version = int(python_version[2:3])
    python_minor_version = int(python_version[3:])

    max_minor = packaging.version.parse(constants.SUPPORTED_PYTHON_VERSIONS[-1]).minor
    min_minor = packaging.version.parse(constants.SUPPORTED_PYTHON_VERSIONS[0]).minor

    if python_major_version != 3:
        raise NotImplementedError("Only python version 3 is supported")

    if python_minor_version > max_minor:
        logger.info(
            f"Mapping python version {python_major_version}.{python_minor_version}"
            f" to {constants.SUPPORTED_PYTHON_VERSIONS[-1]}, the highest version that Truss currently supports."
        )
        return f"py{constants.SUPPORTED_PYTHON_VERSIONS[-1].replace('.', '')}"

    if python_minor_version < min_minor:
        raise ValueError(
            f"Mapping python version {python_major_version}.{python_minor_version}"
            f" to {constants.SUPPORTED_PYTHON_VERSIONS[0]}, the lowest version that Truss currently supports."
        )

    return python_version


def map_local_to_supported_python_version() -> str:
    return _map_to_supported_python_version(
        f"py{sys.version_info.major}{sys.version_info.minor}"
    )
