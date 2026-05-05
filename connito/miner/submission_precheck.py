"""Miner pre-check aligned with validator ``validate_miner_submission`` (evaluator is reference only)."""

from __future__ import annotations

from pathlib import Path

import bittensor

from connito.shared.checkpoints import ChainCheckpoint, ModelCheckpoint
from connito.shared.expert_manager import ExpertAssignments
from connito.shared.submission_validate import validate_chain_checkpoint_at_path


def precheck_miner_checkpoint_validator_parity(
    *,
    checkpoint_dir: Path,
    wallet: bittensor.Wallet,
    expert_group: int,
    expert_group_assignment: ExpertAssignments | None,
) -> tuple[bool, str | None]:
    """
    Same validation contract as the validator's pre-eval check (see
    ``validate_miner_submission`` in ``connito.validator.evaluator``): build
    chain-equivalent metadata (hash + signed hash + hotkey + expert_group),
    then ``ChainCheckpoint.validate`` via ``validate_chain_checkpoint_at_path``
    (reason strings: ``signature``, ``hash``, ``expert_group_or_nan``, ``unknown``).

    The validator passes a single downloaded ``.pt``; miners pass the checkpoint
    **directory** that contains ``model_expgroup_*.pt``. Both resolve through
    ``compile_full_state_dict_from_path``.
    """
    checkpoint_dir = Path(checkpoint_dir)
    mp = ModelCheckpoint(
        path=checkpoint_dir,
        expert_group=expert_group,
        hotkey=wallet.hotkey.ss58_address,
    )
    mp.hash_model()
    signed = mp.sign_hash(wallet=wallet)
    cc = ChainCheckpoint(
        path=checkpoint_dir,
        model_hash=mp.model_hash,
        signed_model_hash=signed,
        expert_group=expert_group,
        hotkey=wallet.hotkey.ss58_address,
        signature_required=True,
        hash_required=True,
        expert_group_check_required=True,
    )
    reason = validate_chain_checkpoint_at_path(
        chain_checkpoint=cc,
        submission_path=checkpoint_dir,
        expert_group_assignment=expert_group_assignment,
    )
    return (reason is None, reason)
