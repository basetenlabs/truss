import os
import random
import shutil
import string
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Set, Union

import pathspec

# .truss_ignore is a fixed file in the Truss library that is used to specify files
# that should be ignored when copying a directory tree such as .git directory.
TRUSS_IGNORE_FILENAME = ".truss_ignore"
FIXED_TRUSS_IGNORE_PATH = Path(__file__).parent / TRUSS_IGNORE_FILENAME


def copy_tree_path(src: Path, dest: Path, ignore_patterns: List[str] = []) -> None:
    """Copy a directory tree, ignoring files specified in .truss_ignore."""
    patterns = load_trussignore_patterns()
    patterns.extend(ignore_patterns)

    if not dest.exists():
        dest.mkdir(parents=True)

    for dirpath, dirs, filenames in walk_filtered(src, patterns):
        rel_root = Path(dirpath).relative_to(src)
        for d in dirs:
            (dest / rel_root / d).mkdir(exist_ok=True)
        for filename in filenames:
            src_file = Path(dirpath) / filename
            # for symlinks, .exists() checks whether the target file exists.
            if src_file.is_symlink() and not src_file.exists():
                rel_file = rel_root / filename
                print(
                    f"WARNING: Skipping '{rel_file}': broken symlink. "
                    f"Consider adding it to .trussignore.",
                    file=sys.stderr,
                )
                continue
            shutil.copy2(str(src_file), str(dest / rel_root / filename))


def copy_file_path(src: Path, dest: Path) -> str:
    return shutil.copy2(str(src), str(dest))


def copy_tree_or_file(src: Path, dest: Path) -> str:
    if src.is_file():
        return copy_file_path(src, dest)

    return copy_tree_path(src, dest)  # type: ignore


def remove_tree_path(target: Path) -> None:
    return shutil.rmtree(str(target))


def get_max_modified_time_of_dir(path: Path) -> float:
    max_modified_time = os.path.getmtime(path)
    for root, dirs, files in os.walk(path):
        if os.path.islink(root):
            raise ValueError(f"Symlinks not allowed in Truss: {root}")
        files = [f for f in files if not f.startswith(".")]
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        max_modified_time = max(max_modified_time, os.path.getmtime(root))
        for file in files:
            file_path = os.path.join(root, file)
            try:
                modified_time = os.path.getmtime(file_path)
            except (FileNotFoundError, NotADirectoryError):
                if os.path.islink(file_path):
                    # Build context copying also skips dangling symlinks.
                    continue
                raise
            max_modified_time = max(max_modified_time, modified_time)
    return max_modified_time


@contextmanager
def given_or_temporary_dir(given_dir: Optional[Path] = None):
    if given_dir is not None:
        yield given_dir
    else:
        with tempfile.TemporaryDirectory() as temp_dir:
            yield Path(temp_dir)


def build_truss_target_directory(stub: str) -> Path:
    """Builds a directory under ~/.truss/models for the purpose of creating a Truss at."""
    rand_suffix = "".join(random.choices(string.ascii_uppercase + string.digits, k=6))
    target_directory_path = Path(
        Path.home(), ".truss", "models", f"{stub}-{rand_suffix}"
    )
    target_directory_path.mkdir(parents=True)
    return target_directory_path


def load_trussignore_patterns_from_truss_dir(truss_dir: Path) -> List[str]:
    truss_ignore_file = truss_dir / TRUSS_IGNORE_FILENAME
    if truss_ignore_file.exists():
        return load_trussignore_patterns(truss_ignore_file)
    # default to the truss-defined ignore patterns
    return load_trussignore_patterns()


def load_trussignore_patterns(
    truss_ignore_file: Path = FIXED_TRUSS_IGNORE_PATH,
) -> List[str]:
    """Load patterns from a .truss_ignore file"""
    patterns = []

    with truss_ignore_file.open() as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()
        if line and not line.startswith("#"):
            patterns.append(line)

    return patterns


def is_ignored(
    path: Path, patterns: List[str], base_dir: Optional[Path] = None
) -> bool:
    """
    Determines if a specified path (or any of its parent directories) should be ignored
    based on a list of ignore patterns, analogous to how .gitignore works in Git. The
    function evaluates not only the path itself but all its parent directories up to
    the base directory. Hence, if a file resides within a directory to be ignored, it
    will be ignored as well. We provide the 'base_dir' argument to allow the caller to
    specify the base directory against which the relative 'path' is resolved. This
    prevents false positives where the absolute path before the base directory matches
    one of the ignore patterns.

    Args:
        path (Path): The path to the file or directory being checked. This can be absolute
            or relative. If 'base_dir' is provided, 'path' is considered relative to 'base_dir'.
        patterns (List[str]): A list of ignore patterns. Each pattern is a string that can contain
            wildcard characters. For instance, '*.py' would match all Python files, while 'test/'
            would match a directory named 'test'. A pattern ending with a slash (/) will only match directories.
        base_dir (Optional[Path]): If specified, it's used as the base directory against which
            the relative 'path' is resolved. If None, the 'path' is treated as either an absolute path
            or relative to the current working directory.

    Returns:
        bool: True if the path matches any of the ignore patterns (i.e., should be ignored),
            and False otherwise.
    """
    ignore_spec = pathspec.PathSpec.from_lines(
        pathspec.patterns.GitWildMatchPattern, patterns
    )

    if base_dir:
        path = path.relative_to(base_dir)

    return ignore_spec.match_file(path)


def walk_filtered(
    root: Path, ignore_patterns: Optional[List[str]] = None
) -> Iterator[tuple]:
    """Like os.walk, but prunes ignored directories and filters ignored files.

    Yields (dirpath, dirs, filenames) tuples where dirs and filenames have already
    been filtered. Pruning ignored directories prevents descending into them,
    which is dramatically faster than walking everything and filtering afterwards.
    """
    patterns = ignore_patterns or []
    spec = pathspec.PathSpec.from_lines(pathspec.patterns.GitWildMatchPattern, patterns)
    for dirpath, dirs, filenames in os.walk(root, followlinks=False):
        rel_root = Path(dirpath).relative_to(root)
        dirs[:] = sorted(
            d
            for d in dirs
            if not spec.match_file((rel_root / d).as_posix())
            and not spec.match_file((rel_root / d).as_posix() + "/")
        )
        filtered = [
            f for f in filenames if not spec.match_file((rel_root / f).as_posix())
        ]
        yield dirpath, dirs, filtered


def collect_files(
    root: Path, ignore_patterns: Optional[List[str]] = None
) -> List[Path]:
    """Walk a directory tree and collect files, pruning ignored directories during traversal.

    Unlike rglob-based approaches, this skips ignored directories entirely rather than
    walking into them and filtering after the fact.
    """
    files: List[Path] = []
    for dirpath, _dirs, filenames in walk_filtered(root, ignore_patterns):
        for filename in filenames:
            files.append(Path(dirpath) / filename)
    return files


def get_ignored_relative_paths(
    root_relative_paths: Iterable[Union[str, os.PathLike]],
    ignore_patterns: Optional[List[str]] = None,
) -> Iterator[Union[str, os.PathLike]]:
    """Given an iterable of relative paths, returns an iterator of the relative paths that match ignore_patterns."""
    if ignore_patterns is None:
        return iter([])

    ignore_spec = pathspec.PathSpec.from_lines(
        pathspec.patterns.GitWildMatchPattern, ignore_patterns
    )
    return ignore_spec.match_files(root_relative_paths)


def get_unignored_relative_paths_from_root(
    root: Path, ignore_patterns: Optional[List[str]] = None
) -> Set[Path]:
    """Return relative paths while pruning ignored directories during traversal."""
    paths: Set[Path] = set()
    for dirpath, dirs, filenames in walk_filtered(root, ignore_patterns):
        relative_root = Path(dirpath).relative_to(root)
        paths.update(relative_root / dirname for dirname in dirs)
        paths.update(relative_root / filename for filename in filenames)
    return paths
