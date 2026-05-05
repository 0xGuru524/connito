"""Cheap detection of new checkpoints on disk without listing every checkpoint dir."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from connito.shared.checkpoints import ModelCheckpoint, select_best_checkpoint


def _dir_mtime(path: Path | None) -> float | None:
    if path is None:
        return None
    try:
        if not path.exists():
            return None
        return float(path.stat().st_mtime)
    except OSError:
        return None


def poll_best_checkpoint_if_dirs_changed(
    *,
    primary_dir: Path,
    secondary_dir: Path | None,
    resume: bool,
    state: dict[str, Any],
    primary_mtime_only: bool,
) -> tuple[bool, ModelCheckpoint | None]:
    """Maybe run ``select_best_checkpoint`` based on directory mtimes.

    When ``primary_mtime_only`` is True, only ``primary_dir`` (validator
    checkpoint tree) gates the scan so miner interval saves under
    ``secondary_dir`` do not force a full directory listing every poll.

    Returns ``(scanned, newest)`` where ``scanned`` is False when the gate
    skipped listing (``newest`` is always ``None`` in that case). When
    ``scanned`` is True, ``newest`` is the return value of
    ``select_best_checkpoint`` (possibly ``None`` if no checkpoints exist).
    """
    pm = _dir_mtime(primary_dir)
    sm = None if primary_mtime_only else _dir_mtime(secondary_dir)

    if state.get("_baseline"):
        if pm == state.get("pm") and sm == state.get("sm"):
            return False, None

    newest = select_best_checkpoint(
        primary_dir=primary_dir,
        secondary_dir=secondary_dir,
        resume=resume,
    )
    state["_baseline"] = True
    state["pm"] = pm
    state["sm"] = sm
    return True, newest


def invalidate_validator_checkpoint_poll_state(state: dict[str, Any]) -> None:
    """Force the next poll to scan (e.g. after a successful in-process reload)."""
    state.pop("_baseline", None)
    state.pop("pm", None)
    state.pop("sm", None)
