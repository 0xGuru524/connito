"""
Offline validator-parity check for a miner checkpoint directory.

Same contract as ``precheck_miner_checkpoint_validator_parity`` (used in train
save and model_io commit). Exit code 0 = pass, 1 = fail.

Example::

    python -m connito.miner.precheck_checkpoint \\
        --config checkpoints/miner/connito_key/connito_hotkey/legend2/config.yaml \\
        --checkpoint-dir checkpoints/miner/connito_key/connito_hotkey/legend2/globalver_42_inneropt_10

Imports are deferred until after CLI parsing so third-party ``argparse`` patches
do not swallow this module's flags.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config",
        required=True,
        type=Path,
        help="Miner YAML (same as train/model_io --path)",
    )
    p.add_argument(
        "--checkpoint-dir",
        required=True,
        type=Path,
        help="Saved checkpoint directory (globalver_*_inneropt_* …)",
    )
    p.add_argument(
        "--auto-update-config",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Same as train --auto-update-config when loading YAML",
    )
    args = p.parse_args(argv)

    from connito.miner.submission_precheck import precheck_miner_checkpoint_validator_parity
    from connito.shared.app_logging import configure_logging, structlog
    from connito.shared.chain import setup_chain_worker
    from connito.shared.config import MinerConfig
    from connito.shared.expert_manager import ExpertManager

    configure_logging()
    logger = structlog.get_logger(__name__)

    cfg_path = args.config.expanduser().resolve()
    ckpt_dir = args.checkpoint_dir.expanduser().resolve()
    if not cfg_path.is_file():
        logger.error("config not found", path=str(cfg_path))
        return 1
    if not ckpt_dir.is_dir():
        logger.error("checkpoint directory not found", path=str(ckpt_dir))
        return 1

    config = MinerConfig.from_path(cfg_path, auto_update_config=args.auto_update_config)
    wallet, _, _ = setup_chain_worker(config)
    expert_manager = ExpertManager(config)

    ok, reason = precheck_miner_checkpoint_validator_parity(
        checkpoint_dir=ckpt_dir,
        wallet=wallet,
        expert_group=config.task.exp.group_id,
        expert_group_assignment=expert_manager.expert_group_assignment,
    )
    if ok:
        logger.info("precheck OK", checkpoint_dir=str(ckpt_dir))
        return 0
    logger.error("precheck failed", reason=reason, checkpoint_dir=str(ckpt_dir))
    return 1


if __name__ == "__main__":
    sys.exit(main())
