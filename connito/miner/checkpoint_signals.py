"""Filesystem signals between ``miner_io`` (scheduler) and ``train`` (GPU worker)."""

from __future__ import annotations

from pathlib import Path

PRE_COMMIT_CHECKPOINT_REQUEST = ".pre_commit_checkpoint_request"


def pre_commit_checkpoint_request_path(checkpoint_dir: str | Path) -> Path:
    return Path(checkpoint_dir) / PRE_COMMIT_CHECKPOINT_REQUEST
