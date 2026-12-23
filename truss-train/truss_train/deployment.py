import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

import pathspec

from truss.base import truss_config
from truss.base.custom_types import SafeModel
from truss.cli.utils.output import console
from truss.remote.baseten import custom_types as b10_types
from truss.remote.baseten.api import BasetenApi
from truss.remote.baseten.core import archive_dir
from truss.remote.baseten.remote import BasetenRemote
from truss.remote.baseten.utils import transfer
from truss.util.path import load_trussignore_patterns_from_truss_dir, walk_filtered
from truss_train.definitions import (
    DEFAULT_INTERACTIVE_SESSION_TIMEOUT_MINUTES,
    AvailabilityModel,
    InteractiveSession,
    InteractiveSessionTrigger,
    TrainingJob,
    TrainingProject,
    Workspace,
)

logger = logging.getLogger(__name__)

# 5GB max archive size
MAX_ARCHIVE_SIZE_BYTES = 5 * 1024 * 1024 * 1024


def _resolve_path(path_str: str, base_dir: Path) -> Path:
    """Resolve a path, handling both absolute and relative paths."""
    path = Path(path_str)
    if path.is_absolute():
        return path.resolve()
    return (base_dir / path).resolve()


def _validate_workspace_root(workspace_root: Path, source_dir: Path) -> None:
    """Validate that source_dir is inside workspace_root."""
    try:
        source_dir.resolve().relative_to(workspace_root.resolve())
    except ValueError:
        raise ValueError(
            f"source_dir ({source_dir}) must be inside workspace_root ({workspace_root})"
        )


def _resolve_exclude_dirs(
    exclude_dirs: List[str], config_dir: Path, workspace_root: Path
) -> set:
    """
    Resolve exclude_dirs paths and validate they are direct children of workspace_root.

    Paths are resolved relative to config_dir (same as workspace_root and external_dirs).

    Returns a set of directory names to exclude at the workspace root level.
    """
    exclude_names: set = set()

    for exclude_dir in exclude_dirs:
        resolved = _resolve_path(exclude_dir, config_dir)

        # Check that it's a direct child of workspace_root
        try:
            relative = resolved.relative_to(workspace_root)
            # Should be a single component (direct child)
            if len(relative.parts) != 1:
                raise ValueError(
                    f"exclude_dir '{exclude_dir}' resolves to '{resolved}' which is not "
                    f"a direct child of workspace_root '{workspace_root}'. "
                    f"Only top-level directories can be excluded."
                )
            exclude_names.add(relative.parts[0])
        except ValueError as e:
            if "not a direct child" in str(e):
                raise
            raise ValueError(
                f"exclude_dir '{exclude_dir}' resolves to '{resolved}' which is not "
                f"inside workspace_root '{workspace_root}'."
            )

    return exclude_names


def _validate_external_dirs(
    external_dirs: List[Path], workspace_root: Path, exclude_names: set
) -> List[Path]:
    """
    Validate external_dirs and filter out any inside workspace_root.

    Returns filtered list of external_dirs that are valid.
    Warns (but continues) if an external_dir is inside workspace_root.
    Raises ValueError for name collisions with workspace_root contents.
    """
    workspace_top_level = {
        p.name for p in workspace_root.iterdir() if p.name not in exclude_names
    }
    seen_names: set[str] = set(workspace_top_level)
    valid_dirs: List[Path] = []

    for ext_dir in external_dirs:
        try:
            ext_dir.resolve().relative_to(workspace_root.resolve())
            console.print(
                f"Warning: external_dir '{ext_dir}' is inside workspace_root. "
                f"It should be outside workspace_root or removed from external_dirs. "
                f"Skipping.",
                style="yellow",
            )
            continue
        except ValueError:
            pass

        if ext_dir.name in seen_names:
            raise ValueError(
                f"Name collision: '{ext_dir.name}' conflicts with an existing "
                f"directory or file. Each external_dir must have a unique name."
            )
        seen_names.add(ext_dir.name)
        valid_dirs.append(ext_dir)

    return valid_dirs


def _anchored_pattern(relative_path: str) -> str:
    return "/" + re.sub(r"([\\*?\[])", r"\\\1", relative_path)


def _git_ignored_patterns(root: Path) -> List[str]:
    """Patterns for paths under root that git ignores; empty if root is not in a git repo."""
    try:
        result = subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "ls-files",
                "--others",
                "--ignored",
                "--exclude-standard",
                "--directory",
                "-z",
            ],
            capture_output=True,
            check=False,
        )
    except FileNotFoundError:
        return []
    if result.returncode != 0:
        return []
    return [
        _anchored_pattern(path) for path in result.stdout.decode().split("\0") if path
    ]


def _upload_ignore_patterns(root: Path, exclude_names: set) -> List[str]:
    # Same .truss_ignore rules archive_dir applies later, plus git ignores and exclude_dirs.
    return (
        load_trussignore_patterns_from_truss_dir(root)
        + _git_ignored_patterns(root)
        + [_anchored_pattern(name) for name in exclude_names]
    )


def _top_level_sizes(root: Path, ignore_patterns: List[str]) -> Dict[str, int]:
    """Bytes under each top-level entry of root, skipping ignored paths and symlinks."""
    sizes: Dict[str, int] = {}
    for dirpath, _dirs, filenames in walk_filtered(root, ignore_patterns):
        rel_root = Path(dirpath).relative_to(root)
        for filename in filenames:
            file_path = Path(dirpath) / filename
            if file_path.is_symlink():
                continue
            top_level_name = (rel_root / filename).parts[0]
            sizes[top_level_name] = (
                sizes.get(top_level_name, 0) + file_path.stat().st_size
            )
    return sizes


def _copy_tree_filtered(src: Path, dest: Path, ignore_patterns: List[str]) -> None:
    spec = pathspec.PathSpec.from_lines(
        pathspec.patterns.GitWildMatchPattern, ignore_patterns
    )

    def ignore(directory: str, contents: List[str]) -> List[str]:
        rel_dir = Path(os.path.relpath(directory, src))
        ignored = []
        for name in contents:
            rel_path = (rel_dir / name).as_posix()
            if spec.match_file(rel_path) or (
                os.path.isdir(os.path.join(directory, name))
                and spec.match_file(rel_path + "/")
            ):
                ignored.append(name)
        return ignored

    shutil.copytree(src, dest, ignore=ignore)


def _format_gb(size_bytes: int) -> str:
    return f"{size_bytes / (1024 * 1024 * 1024):.2f}GB"


def _gather_training_dir(
    source_dir: Path, workspace: Optional[Workspace]
) -> Optional[Path]:
    """
    Gather workspace and external directories into a temporary directory for archiving.

    Returns None if no workspace is specified.
    Otherwise, returns path to the gathered directory.
    """
    if not workspace:
        return None

    config_dir = source_dir.resolve()
    workspace_root = workspace.workspace_root
    external_dirs = workspace.external_dirs
    exclude_dirs = workspace.exclude_dirs

    if not workspace_root and not external_dirs and not exclude_dirs:
        return None

    if workspace_root:
        resolved_workspace_root = _resolve_path(workspace_root, config_dir)
        _validate_workspace_root(resolved_workspace_root, source_dir)
    else:
        resolved_workspace_root = config_dir

    console.print(f"Using workspace root: {resolved_workspace_root}")

    # Resolve exclude_dirs paths to names
    exclude_names = _resolve_exclude_dirs(
        exclude_dirs, config_dir, resolved_workspace_root
    )

    resolved_external_dirs = [_resolve_path(d, config_dir) for d in external_dirs]

    if resolved_external_dirs:
        resolved_external_dirs = _validate_external_dirs(
            resolved_external_dirs, resolved_workspace_root, exclude_names
        )

    for ext_dir in resolved_external_dirs:
        if not ext_dir.exists():
            raise ValueError(f"external_dir does not exist: {ext_dir}")
        if not ext_dir.is_dir():
            raise ValueError(f"external_dir is not a directory: {ext_dir}")

    workspace_ignore_patterns = _upload_ignore_patterns(
        resolved_workspace_root, exclude_names
    )
    external_ignore_patterns = {
        ext_dir: _upload_ignore_patterns(ext_dir, set())
        for ext_dir in resolved_external_dirs
    }

    # Early size check before copying/archiving
    sizes = _top_level_sizes(resolved_workspace_root, workspace_ignore_patterns)
    for ext_dir, patterns in external_ignore_patterns.items():
        sizes[ext_dir.name] = sum(_top_level_sizes(ext_dir, patterns).values())
    total_size = sum(sizes.values())

    if total_size > MAX_ARCHIVE_SIZE_BYTES:
        largest = sorted(sizes.items(), key=lambda item: item[1], reverse=True)[:5]
        breakdown = "\n".join(f"  {name}: {_format_gb(size)}" for name, size in largest)
        raise ValueError(
            f"Workspace size ({_format_gb(total_size)}) exceeds maximum allowed size (5GB). "
            f"Files ignored by git or .truss_ignore are already skipped. "
            f"Largest entries:\n{breakdown}\n"
            f"Add large entries to 'exclude_dirs' (it only matches entries directly "
            f"under workspace_root), or contact Baseten support for assistance."
        )

    temp_dir = Path(tempfile.mkdtemp(prefix="truss_train_"))
    gathered_dir = temp_dir / "gathered"

    _copy_tree_filtered(
        resolved_workspace_root, gathered_dir, workspace_ignore_patterns
    )
    for ext_dir, patterns in external_ignore_patterns.items():
        _copy_tree_filtered(ext_dir, gathered_dir / ext_dir.name, patterns)

    return gathered_dir


class S3Artifact(SafeModel):
    s3_bucket: str
    s3_key: str


# Performs validation/transformation of fields that we don't want to expose
# to the end user via the TrainingJob SDK.
class PreparedTrainingJob(TrainingJob):
    runtime_artifacts: List[S3Artifact] = []
    truss_user_env: Optional[b10_types.TrussUserEnv] = None

    def model_dump(self, *args, **kwargs):
        data = super().model_dump(*args, **kwargs)

        # NB(nikhil): nest our processed artifacts back under runtime
        data["runtime"]["artifacts"] = data.pop("runtime_artifacts")
        return data


def prepare_push(
    api: BasetenApi,
    source_dir: Path,
    training_job: TrainingJob,
    truss_user_env: Optional[b10_types.TrussUserEnv] = None,
):
    gather_start = time.time()
    gathered_dir = _gather_training_dir(
        source_dir=source_dir, workspace=training_job.workspace
    )
    dir_to_archive = gathered_dir if gathered_dir else source_dir
    gather_elapsed = time.time() - gather_start
    logger.debug(f"Gather took {gather_elapsed:.2f}s")

    archive_start = time.time()
    archive = archive_dir(dir_to_archive)
    archive_size = Path(archive.name).stat().st_size
    archive_elapsed = time.time() - archive_start
    logger.debug(
        f"Archive took {archive_elapsed:.2f}s ({archive_size / 1024 / 1024:.2f}MB)"
    )

    if archive_size > MAX_ARCHIVE_SIZE_BYTES:
        size_gb = archive_size / (1024 * 1024 * 1024)
        raise ValueError(
            f"Archive size ({size_gb:.2f}GB) exceeds maximum allowed size (5GB). "
            f"Please reduce the size of your workspace by using 'exclude_dirs' to "
            f"exclude large files/directories, or contact Baseten support for assistance."
        )

    credentials = api.get_blob_credentials(b10_types.BlobType.TRAIN)

    upload_start = time.time()
    transfer.multipart_upload_boto3(
        archive.name,
        credentials["s3_bucket"],
        credentials["s3_key"],
        credentials["creds"],
    )
    upload_elapsed = time.time() - upload_start
    logger.debug(f"Upload took {upload_elapsed:.2f}s")
    return PreparedTrainingJob(
        image=training_job.image,
        runtime=training_job.runtime,
        compute=training_job.compute,
        name=training_job.name,
        priority=training_job.priority,
        interactive_session=training_job.interactive_session,
        workspace=training_job.workspace,
        weights=training_job.weights,
        bdn=training_job.bdn,
        enable_baseten_workdir=training_job.enable_baseten_workdir,
        runtime_artifacts=[
            S3Artifact(s3_key=credentials["s3_key"], s3_bucket=credentials["s3_bucket"])
        ],
        truss_user_env=truss_user_env,
    )


def _upsert_project_and_create_job(
    remote_provider: BasetenRemote,
    training_project: TrainingProject,
    source_dir: Path,
    team_id: Optional[str] = None,
) -> dict:
    project_resp = remote_provider.upsert_training_project(
        training_project=training_project, team_id=team_id
    )

    truss_user_env = b10_types.TrussUserEnv.collect_with_git_info(source_dir)

    prepared_job = prepare_push(
        remote_provider.api,
        source_dir,
        training_project.job,
        truss_user_env=truss_user_env,
    )

    job_resp = remote_provider.api.create_training_job(
        project_id=project_resp["id"], job=prepared_job
    )
    return job_resp


def _apply_cli_overrides(
    training_project: TrainingProject,
    interactive_trigger: Optional[str] = None,
    interactive_timeout_minutes: Optional[int] = None,
    accelerator: Optional[str] = None,
    node_count: Optional[int] = None,
    entrypoint: Optional[str] = None,
    priority: Optional[int] = None,
    spot: bool = False,
    rdma: bool = False,
    runtime_oidc: bool = False,
) -> None:
    """Apply CLI flag overrides to the training project configuration."""
    if interactive_trigger is not None or interactive_timeout_minutes is not None:
        if training_project.job.interactive_session is None:
            training_project.job.interactive_session = InteractiveSession()

        if interactive_trigger is not None:
            trigger_enum = InteractiveSessionTrigger(interactive_trigger.lower())
            existing_trigger = training_project.job.interactive_session.trigger
            if existing_trigger != InteractiveSessionTrigger.ON_DEMAND:
                console.print(
                    f"[bold yellow]⚠ Warning:[/bold yellow] interactive trigger '{existing_trigger.value}' provided in config file will be ignored. Using '{interactive_trigger}' provided via --interactive flag."
                )
            training_project.job.interactive_session.trigger = trigger_enum

        if interactive_timeout_minutes is not None:
            existing_timeout = training_project.job.interactive_session.timeout_minutes
            if existing_timeout != DEFAULT_INTERACTIVE_SESSION_TIMEOUT_MINUTES:
                console.print(
                    f"[bold yellow]⚠ Warning:[/bold yellow] interactive timeout '{existing_timeout}' minutes provided in config file will be ignored. Using '{interactive_timeout_minutes}' minutes provided via --interactive-timeout-minutes flag."
                )
            training_project.job.interactive_session.timeout_minutes = (
                interactive_timeout_minutes
            )

    if accelerator is not None:
        existing_accelerator = training_project.job.compute.accelerator
        if existing_accelerator is not None:
            console.print(
                f"[bold yellow]⚠ Warning:[/bold yellow] accelerator '{existing_accelerator}' provided in config file will be ignored. Using '{accelerator}' provided via --accelerator flag."
            )
        training_project.job.compute.accelerator = (
            truss_config.AcceleratorSpec.model_validate(accelerator)
        )

    if node_count is not None:
        existing_node_count = training_project.job.compute.node_count
        if existing_node_count != 1:
            console.print(
                f"[bold yellow]⚠ Warning:[/bold yellow] node_count '{existing_node_count}' provided in config file will be ignored. Using '{node_count}' provided via --node-count flag."
            )
        training_project.job.compute.node_count = node_count

    if entrypoint is not None:
        existing_start_commands = training_project.job.runtime.start_commands
        if existing_start_commands:
            console.print(
                f"[bold yellow]⚠ Warning:[/bold yellow] start_commands {existing_start_commands} provided in config file will be ignored. Using '{entrypoint}' provided via --entrypoint flag."
            )
        training_project.job.runtime.start_commands = [entrypoint]

    if priority is not None:
        existing_priority = training_project.job.priority
        if existing_priority is not None:
            console.print(
                f"[bold yellow]⚠ Warning:[/bold yellow] priority '{existing_priority}' provided in config file will be ignored. Using '{priority}' provided via --priority flag."
            )
        training_project.job.priority = priority

    if spot:
        # The flag always wins. We don't warn when overriding a config value because
        # the default (standard) is indistinguishable from an explicit standard, so a
        # warning would fire on the common path (no availability_model set in config).
        training_project.job.compute.availability_model = AvailabilityModel.SPOT

    if rdma:
        training_project.job.compute.fabric = truss_config.FabricRequirement(
            use_rdma=True
        )

    if runtime_oidc:
        # No warning: an explicit `enabled: false` in the config is indistinguishable from the default.
        training_project.job.runtime.oidc.enabled = True


def create_training_job(
    remote_provider: BasetenRemote,
    config: Path,
    training_project: TrainingProject,
    job_name_from_cli: Optional[str] = None,
    team_name: Optional[str] = None,
    team_id: Optional[str] = None,
    interactive_trigger: Optional[str] = None,
    interactive_timeout_minutes: Optional[int] = None,
    accelerator: Optional[str] = None,
    node_count: Optional[int] = None,
    entrypoint: Optional[str] = None,
    priority: Optional[int] = None,
    spot: bool = False,
    rdma: bool = False,
    runtime_oidc: bool = False,
) -> dict:
    if job_name_from_cli:
        if training_project.job.name:
            console.print(
                f"Warning: name '{training_project.job.name}' provided in config file "
                f"will be ignored. Using job name '{job_name_from_cli}' provided via "
                f"--job-name flag.",
                style="yellow",
            )
        training_project.job.name = job_name_from_cli
    if team_name:
        training_project.team_name = team_name

    _apply_cli_overrides(
        training_project,
        interactive_trigger=interactive_trigger,
        interactive_timeout_minutes=interactive_timeout_minutes,
        accelerator=accelerator,
        node_count=node_count,
        entrypoint=entrypoint,
        priority=priority,
        spot=spot,
        rdma=rdma,
        runtime_oidc=runtime_oidc,
    )

    source_dir = config.absolute().parent
    job_resp = _upsert_project_and_create_job(
        remote_provider=remote_provider,
        training_project=training_project,
        source_dir=source_dir,
        team_id=team_id,
    )
    job_resp["job_object"] = training_project.job
    return job_resp
