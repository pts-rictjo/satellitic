"""Helpers for running validation scripts against a chosen satellitic tree."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def default_satellitic_dir(script_file: str | Path) -> Path:
    """Return the source checkout containing ``examples/validation``."""
    return Path(script_file).resolve().parents[2]


def activate_satellitic_dir(directory: str | Path) -> Path:
    """Prepend a source/install location to ``sys.path`` and return its root.

    Accepted locations are a source checkout (with ``src/satellitic``), a
    flat source tree (with ``satellitic``), a site-packages directory, or the
    ``satellitic`` package directory itself.
    """
    root = Path(directory).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"satellitic directory does not exist: {root}")
    candidates: list[tuple[Path, Path]] = []
    if (root / "src" / "satellitic" / "__init__.py").is_file():
        candidates.append((root / "src", root))
    if (root / "satellitic" / "__init__.py").is_file():
        candidates.append((root, root))
    if root.name == "satellitic" and (root / "__init__.py").is_file():
        candidates.append((root.parent, root.parent))
    if root.name == "src" and (root / "satellitic" / "__init__.py").is_file():
        candidates.append((root, root.parent))
    if not candidates:
        raise ValueError(
            f"{root} is not a satellitic source root, package directory, or site-packages directory"
        )
    import_path, source_root = candidates[0]
    path_string = str(import_path)
    while path_string in sys.path:
        sys.path.remove(path_string)
    sys.path.insert(0, path_string)
    return source_root


def selected_satellitic_dir(argument: str | None, script_file: str | Path) -> Path:
    """Resolve CLI value, SATELLITIC_DIR, or the script's source checkout."""
    value = argument or os.environ.get("SATELLITIC_DIR")
    return Path(value).expanduser().resolve() if value else default_satellitic_dir(script_file)
