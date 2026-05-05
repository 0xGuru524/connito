"""
Miner-side submission pre-check (reference: ``validate_miner_submission`` in
``connito.validator.evaluator``). Validator code is not imported here.

Implements the same steps as the validator helper: copy chain checkpoint
metadata, set ``path`` to the on-disk artifact, ``ChainCheckpoint.validate()``,
then map ``signature_verified`` / ``hash_verified`` / ``expert_group_verified``
to ``signature`` / ``hash`` / ``expert_group_or_nan`` / ``unknown``.
"""

from __future__ import annotations

from pathlib import Path

from connito.shared.app_logging import structlog
from connito.shared.checkpoints import ChainCheckpoint
from connito.shared.expert_manager import ExpertAssignments

logger = structlog.get_logger(__name__)


def validate_chain_checkpoint_at_path(
    *,
    chain_checkpoint: ChainCheckpoint,
    submission_path: str | Path,
    expert_group_assignment: ExpertAssignments | None,
) -> str | None:
    """
    Run ``ChainCheckpoint.validate`` against ``submission_path`` using metadata
    from ``chain_checkpoint`` (hash, signature, expert_group, hotkey, flags).

    Returns:
        ``None`` on success; otherwise one of
        ``signature | hash | expert_group_or_nan | unknown`` — same contract as
        ``validate_miner_submission`` in ``connito.validator.evaluator``.

    Notes:
        Uses ``model_copy(deep=True)`` so callers' checkpoint objects (e.g. on
        ``Round``) are not mutated.
    """
    ckpt = chain_checkpoint.model_copy(deep=True)
    ckpt.path = Path(submission_path)

    try:
        ok = ckpt.validate(expert_group_assignment=expert_group_assignment)
    except Exception as e:
        logger.warning(
            "validate_chain_checkpoint_at_path: validate() raised",
            error=str(e),
            exc_info=True,
        )
        return "unknown"

    if ok:
        return None

    if not getattr(ckpt, "signature_verified", False):
        return "signature"
    if not getattr(ckpt, "hash_verified", False):
        return "hash"
    if not getattr(ckpt, "expert_group_verified", False):
        return "expert_group_or_nan"
    return "unknown"
