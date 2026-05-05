"""Miner-side global_ver window helpers (matches chain filtering in ``filter_checkpoints``)."""

from __future__ import annotations

from pathlib import Path

from connito.shared.app_logging import structlog
from connito.shared.checkpoints import select_best_checkpoint
from connito.shared.config import MinerConfig
from connito.shared.cycle import get_allowed_version_range
from connito.shared.helper import parse_dynamic_filename

logger = structlog.get_logger(__name__)


def clamp_global_ver_for_commit(
    global_ver: int | None,
    min_allowed: int | None,
    max_allowed: int | None,
) -> int:
    """Clamp ``global_ver`` into ``[min_allowed, max_allowed]`` when bounds are known."""
    if min_allowed is None and max_allowed is None:
        return int(global_ver) if global_ver is not None else 0
    gv = int(global_ver) if global_ver is not None else int(max_allowed or min_allowed or 0)
    if min_allowed is not None:
        gv = max(gv, int(min_allowed))
    if max_allowed is not None:
        gv = min(gv, int(max_allowed))
    return gv


def global_ver_in_allowed_range(
    global_ver: int | None,
    min_allowed: int | None,
    max_allowed: int | None,
) -> bool:
    if global_ver is None:
        return False
    gv = int(global_ver)
    if min_allowed is not None and gv < int(min_allowed):
        return False
    if max_allowed is not None and gv > int(max_allowed):
        return False
    return True


def relabel_checkpoint_dir_global_ver(path: Path, new_global_ver: int) -> Path:
    """Rename a ``globalver_X_inneropt_Y`` checkpoint directory to use ``new_global_ver``."""
    path = Path(path)
    name = path.name
    meta = parse_dynamic_filename(name)
    if "inneropt" not in meta or "globalver" not in meta:
        raise ValueError(f"not a standard miner checkpoint dir: {path}")
    inner = int(meta["inneropt"])
    parent = path.parent
    new_path = parent / f"globalver_{new_global_ver}_inneropt_{inner}"
    if new_path == path:
        return path
    if new_path.exists():
        logger.warning(
            "relabel_checkpoint_dir_global_ver: target already exists; skipping",
            src=str(path),
            dst=str(new_path),
        )
        return path
    path.rename(new_path)
    logger.info("relabelled checkpoint dir global_ver", old=name, new=new_path.name)
    return new_path


def relabel_miner_latest_checkpoint_if_out_of_range(config: MinerConfig) -> None:
    """
    If the best local miner checkpoint's ``global_ver`` is outside the API window,
    rename that directory so commits pass ``filter_checkpoints`` version gates.

    Only the checkpoint selected by ``select_best_checkpoint`` is updated to avoid
    collisions when multiple dirs share the same ``inneropt``.
    """
    try:
        if not getattr(config.ckpt, "auto_relabel_global_ver_to_allowed_range", True):
            return
        root = config.ckpt.checkpoint_path
        if root is None or not Path(root).is_dir():
            return
        min_v, max_v = get_allowed_version_range(config)
        if min_v is None and max_v is None:
            return
        latest = select_best_checkpoint(primary_dir=root, secondary_dir=None, resume=config.ckpt.resume_from_ckpt)
        if latest is None or latest.path is None or latest.global_ver is None:
            return
        if global_ver_in_allowed_range(latest.global_ver, min_v, max_v):
            return
        new_gv = clamp_global_ver_for_commit(latest.global_ver, min_v, max_v)
        relabel_checkpoint_dir_global_ver(Path(latest.path), new_gv)
    except Exception as e:
        logger.warning("relabel_miner_latest_checkpoint_if_out_of_range failed", error=str(e), exc_info=True)
