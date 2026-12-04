"""Capture the revision and source changes that actually underlie a robust run."""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

from config import Config

_SOURCE_SCOPE = (
    "main.py", "config.py", "pyproject.toml", "requirements.txt", "controller",
    "connectivity_estimation", "simulation", "models", "utils", "diagnostics", "configs",
)


def _git(root: Path, *args: str) -> bytes | None:
    result = subprocess.run(("git", *args), cwd=root, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    return result.stdout if result.returncode == 0 else None


def git_provenance(root: Path) -> dict:
    head = _git(root, "rev-parse", "HEAD")
    dirty = _git(root, "status", "--porcelain=v1", "-z", "--untracked-files=normal")
    diff = _git(root, "diff", "--binary", "--no-ext-diff", "HEAD", "--", *_SOURCE_SCOPE)
    if diff is None and dirty is not None and head is None:
        staged = _git(root, "diff", "--binary", "--cached", "--", *_SOURCE_SCOPE)
        unstaged = _git(root, "diff", "--binary", "--", *_SOURCE_SCOPE)
        diff = staged + unstaged if staged is not None and unstaged is not None else None
    others = _git(root, "ls-files", "--others", "--exclude-standard", "-z", "--", *_SOURCE_SCOPE)
    untracked = {}
    if others is not None:
        for item in sorted(filter(None, others.split(b"\0"))):
            name = item.decode("utf-8", errors="surrogateescape")
            path = root / name
            if path.is_file() and path.suffix in {".py", ".toml", ".txt", ".yaml", ".yml"}:
                untracked[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    digest = None
    if diff is not None and others is not None:
        payload = json.dumps(untracked, sort_keys=True).encode()
        digest = hashlib.sha256(diff + b"\0" + payload).hexdigest()
    return {
        "head": head.decode().strip() if head else None,
        "dirty": bool(dirty) if dirty is not None else None,
        "change_digest_sha256": digest,
        "source_scope": _SOURCE_SCOPE,
        "untracked_source_files": untracked,
    }


def run_provenance(config: Config, path: Path | str, *, root: Path) -> dict:
    source = Path(path)
    effective = asdict(config)
    # This recorder path is assigned on each load and has no effect on execution.
    effective["agents"].pop("initialization_log_path", None)
    normalized = json.dumps(effective, sort_keys=True, separators=(",", ":")).encode()
    return {
        "git": git_provenance(root),
        "configuration_path": str(path),
        "configuration_file_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "effective_configuration_sha256": hashlib.sha256(normalized).hexdigest(),
        "effective_configuration": effective,
    }
