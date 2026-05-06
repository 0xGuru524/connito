import json
import os
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from queue import Queue
from threading import Lock, Thread

from dotenv import load_dotenv

load_dotenv()

# Hugging Face tqdm writes to the same stream as structlog; multi-GB shards look
# "stuck" at ~100% for a long time and drown real miner_io messages. Override with
# HF_HUB_DISABLE_PROGRESS_BARS=0 if you want a TTY progress bar.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import bittensor

from connito.shared.app_logging import configure_logging, structlog
from connito.shared.chain import (
    CHAIN_COMMIT_MAX_HF_REPO_ID_CHARS,
    MinerChainCommit,
    SignedModelHashChainCommit,
    commit_status,
)
from connito.shared.checkpoints import (
    ModelCheckpoint,
    select_best_checkpoint,
)
from connito.shared.expert_manager import ExpertManager
from connito.shared.config import MinerConfig, parse_args
from connito.shared.chain import setup_chain_worker
from connito.shared.cycle import PhaseResponse, check_phase_expired, get_phase_from_api, wait_till
from connito.shared.hf_distribute import (
    get_hf_upload_readiness,
    resolve_hf_repo_ids,
    upload_checkpoint_to_hf,
)
from connito.shared.miner_version_gate import relabel_miner_latest_checkpoint_if_out_of_range
from connito.shared.model import fetch_model_from_chain_validator
from connito.miner.checkpoint_signals import pre_commit_checkpoint_request_path
from connito.sn_owner.cycle import PhaseNames

# Short SHA prefix written to the chain. Matches the validator convention so
# HF short-SHA resolution behaves the same on both sides.
HF_CHAIN_REVISION_LENGTH = 7

configure_logging()
logger = structlog.get_logger(__name__)


# --- Job definitions ---


class JobType(Enum):
    DOWNLOAD = auto()
    COMMIT = auto()


@dataclass
class Job:
    job_type: JobType
    payload: dict | None = None
    phase_response: PhaseResponse | None = None


@dataclass
class SharedState:
    current_model_version: int | None = None
    current_model_hash: str | None = None
    latest_checkpoint_path: str | None = None
    lock: Lock = field(default_factory=Lock, repr=False)


class FileNotReadyError(RuntimeError):
    pass


def _write_pre_commit_checkpoint_request(config: MinerConfig) -> None:
    """Signal ``train`` to flush a checkpoint (``pre_commit_checkpoint_blocks_before`` > 0)."""
    ckpt_dir = config.ckpt.checkpoint_path
    if ckpt_dir is None:
        logger.warning("pre_commit checkpoint request skipped — ckpt.checkpoint_path is None")
        return
    path = pre_commit_checkpoint_request_path(ckpt_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(int(time.time())), encoding="utf-8")
    logger.info("pre_commit checkpoint request written", path=str(path))


def _miner_io_heartbeat_loop(config: MinerConfig) -> None:
    interval = float(getattr(config.miner_io, "heartbeat_interval_sec", 0.0) or 0.0)
    if interval <= 0:
        return
    base = Path(config.ckpt.checkpoint_path) if config.ckpt.checkpoint_path else Path(config.run.root_path)
    base.mkdir(parents=True, exist_ok=True)
    stamp = base / "miner_io_heartbeat.json"
    while True:
        time.sleep(interval)
        payload = {"ts": time.time(), "pid": os.getpid(), "component": "miner_io"}
        try:
            stamp.write_text(json.dumps(payload), encoding="utf-8")
        except OSError as oe:
            logger.warning("miner_io heartbeat file write failed", error=str(oe), path=str(stamp))
        logger.info("miner_io heartbeat", **payload)


def _miner_io_cycle_phase_index(phase_name: str) -> int | None:
    """Index into the subnet cycle order (must match ``PhaseManager.init_phases``)."""
    order = (
        PhaseNames.distribute,
        PhaseNames.train,
        PhaseNames.miner_commit_1,
        PhaseNames.miner_commit_2,
        PhaseNames.submission,
        PhaseNames.validate,
        PhaseNames.merge,
        PhaseNames.validator_commit_1,
        PhaseNames.validator_commit_2,
    )
    try:
        return order.index(phase_name)
    except ValueError:
        return None


# --- Scheduler service ---
def scheduler_service(
    config,
    download_queue: Queue,
    commit_queue: Queue,
    poll_fallback_block: int = 3,
):
    """
    Periodically checks whether to start download/commit phases and enqueues jobs.

    On restart, reads the current phase from the owner API. If already in
    Distribute or MinerCommit1, enqueues immediately with the current
    ``PhaseResponse`` instead of sleeping until the next occurrence.

    If the cycle is already past Distribute (e.g. Train), we still enqueue a
    DOWNLOAD job so a cold start can pull the validator base model from HF;
    ``download_worker`` + ``fetch_model_from_chain_validator`` no-op quickly
    when the local tree is already up to date.
    """
    dist_i = _miner_io_cycle_phase_index(PhaseNames.distribute)
    mc1_i = _miner_io_cycle_phase_index(PhaseNames.miner_commit_1)
    assert dist_i is not None and mc1_i is not None

    while True:
        try:
            # --------- DOWNLOAD SCHEDULING ---------
            pr = get_phase_from_api(config)
            cur = _miner_io_cycle_phase_index(pr.phase_name) if pr is not None else None
            download_resolved = False

            if pr is not None and cur is not None:
                if cur == dist_i:
                    logger.info(
                        "miner_io scheduler: already in Distribute — enqueue download now",
                        phase_name=pr.phase_name,
                        block=pr.block,
                    )
                    download_queue.put(Job(job_type=JobType.DOWNLOAD, phase_response=pr))
                    download_resolved = True
                elif dist_i < cur:
                    # Train / commits / merge / validator commits: still run the download
                    # path so a fresh miner (or empty validator_checkpoint dir) can sync
                    # without waiting a full cycle for Distribute again. When already
                    # current, fetch_model_from_chain_validator returns None and the worker
                    # raises FileNotReadyError (logged, no HF traffic beyond chain read).
                    logger.info(
                        "miner_io scheduler: past Distribute for this cycle — enqueue download (bootstrap / resync)",
                        phase_name=pr.phase_name,
                        block=pr.block,
                    )
                    download_queue.put(Job(job_type=JobType.DOWNLOAD, phase_response=pr))
                    download_resolved = True

            if not download_resolved:
                phase_response = wait_till(
                    config, phase_name=PhaseNames.distribute, poll_fallback_block=poll_fallback_block
                )
                download_queue.put(Job(job_type=JobType.DOWNLOAD, phase_response=phase_response))

            # --------- COMMIT SCHEDULING ---------
            pr_c = get_phase_from_api(config)
            cur_c = _miner_io_cycle_phase_index(pr_c.phase_name) if pr_c is not None else None
            flush_n = int(getattr(config.ckpt, "pre_commit_checkpoint_blocks_before", 0) or 0)

            if pr_c is not None and cur_c == mc1_i:
                logger.info(
                    "miner_io scheduler: already in MinerCommit1 — enqueue commit now",
                    phase_name=pr_c.phase_name,
                    block=pr_c.block,
                )
                commit_queue.put(Job(job_type=JobType.COMMIT, phase_response=pr_c))
            else:
                if flush_n > 0:
                    wait_till(
                        config,
                        phase_name=PhaseNames.miner_commit_1,
                        poll_fallback_block=poll_fallback_block,
                        block_offset=-flush_n,
                    )
                    _write_pre_commit_checkpoint_request(config)
                phase_response = wait_till(
                    config, phase_name=PhaseNames.miner_commit_1, poll_fallback_block=poll_fallback_block
                )
                commit_queue.put(
                    Job(
                        job_type=JobType.COMMIT,
                        phase_response=phase_response,
                    )
                )

            # One (download, commit) pair per miner-commit window: without this, the
            # main thread immediately re-loops while still in MinerCommit1, floods
            # queues + cycle API (429), and overlaps chain RPCs with workers.
            wait_till(
                config,
                PhaseNames.miner_commit_2,
                poll_fallback_block=poll_fallback_block,
            )
        except Exception as e:
            logger.error(
                "scheduler_service: transient error; backing off and retrying",
                error=str(e),
                exc_info=True,
            )
            time.sleep(float(getattr(config.miner_io, "scheduler_error_backoff_sec", 30.0) or 30.0))


# --- Workers ---
def download_worker(
    config,
    wallet,
    expert_manager,
    download_queue: Queue,
    current_model_meta,
    current_model_hash,
    shared_state: SharedState,
    subtensor=None,
):
    """
    Consumes DOWNLOAD jobs and runs the download phase logic.
    """
    if subtensor is None:
        subtensor = bittensor.Subtensor(config.chain.network)
    while True:
        job = download_queue.get()
        if job is None:  # poison pill — clean shutdown
            download_queue.task_done()
            logger.info(f"<{PhaseNames.distribute}> shutdown signal received.")
            return
        try:
            # Read current version/hash snapshot
            current_model_meta = select_best_checkpoint(
                primary_dir=config.ckpt.validator_checkpoint_path,
                secondary_dir=config.ckpt.checkpoint_path,
                resume=config.ckpt.resume_from_ckpt,
            )

            if current_model_meta is not None:
                current_model_meta.model_hash = current_model_hash

            chain_checkpoint = fetch_model_from_chain_validator(
                current_model_meta,
                config,
                subtensor,
                wallet,
                expert_group_ids=[config.task.exp.group_id],
                expert_group_assignment = expert_manager.expert_group_assignment
            )

            if (
                chain_checkpoint is None
                or chain_checkpoint.global_ver is None
                or chain_checkpoint.model_hash is None
            ):
                raise FileNotReadyError(f"No required download job: {chain_checkpoint}")

            logger.info(f"<{PhaseNames.distribute}> downloaded model metadata from chain: {chain_checkpoint}.")

            # Update shared state with new version/hash
            current_model_meta = select_best_checkpoint(
                primary_dir=config.ckpt.validator_checkpoint_path,
                secondary_dir=config.ckpt.checkpoint_path,
                resume=config.ckpt.resume_from_ckpt,
            )

            with shared_state.lock:
                if current_model_meta is not None:
                    shared_state.current_model_version = current_model_meta.global_ver
                    shared_state.current_model_hash = current_model_meta.model_hash or current_model_hash

        except FileNotReadyError as e:
            logger.info(f"<{PhaseNames.distribute}>: {e}")
            try:
                relabel_miner_latest_checkpoint_if_out_of_range(config)
            except Exception as re:
                logger.warning(
                    "global_ver relabel after download skip failed",
                    error=str(re),
                    exc_info=True,
                )

        except Exception as e:
            logger.error(f"<{PhaseNames.distribute}> Error while handling job", error=str(e), exc_info=True)

        finally:
            if job.phase_response is not None:
                check_phase_expired(subtensor, job.phase_response)
            download_queue.task_done()
            logger.info(f"<{PhaseNames.distribute}> task completed.")


def _prepare_checkpoint_for_commit(
    config,
    wallet,
    shared_state: SharedState,
    expert_manager: ExpertManager | None = None,
) -> ModelCheckpoint:
    """Pick the latest local checkpoint, sign it, and publish the path to
    shared state.
    """
    relabel_miner_latest_checkpoint_if_out_of_range(config)

    latest_checkpoint = select_best_checkpoint(
        primary_dir=config.ckpt.checkpoint_path, resume=config.ckpt.resume_from_ckpt
    )
    if latest_checkpoint is None or latest_checkpoint.path is None:
        raise FileNotReadyError("Not checkpoint found, skip commit.")

    if expert_manager is not None and getattr(config.ckpt, "validator_parity_precheck", True):
        from connito.miner.submission_precheck import precheck_miner_checkpoint_validator_parity

        ok, reason = precheck_miner_checkpoint_validator_parity(
            checkpoint_dir=Path(latest_checkpoint.path),
            wallet=wallet,
            expert_group=config.task.exp.group_id,
            expert_group_assignment=expert_manager.expert_group_assignment,
        )
        if not ok:
            raise FileNotReadyError(f"validator parity precheck failed: {reason}")

    latest_checkpoint.expert_group = config.task.exp.group_id
    latest_checkpoint.sign_hash(wallet=wallet)

    with shared_state.lock:
        shared_state.latest_checkpoint_path = latest_checkpoint.path

    return latest_checkpoint


def _commit_signed_model_hash(
    config,
    wallet,
    subtensor,
    latest_checkpoint: ModelCheckpoint,
) -> None:
    logger.info(
        f"<{PhaseNames.miner_commit_1}> committing",
        model_version=latest_checkpoint.global_ver,
        hash=latest_checkpoint.model_hash,
        path=latest_checkpoint.path,
    )
    commit_status(
        config,
        wallet,
        subtensor,
        SignedModelHashChainCommit(
            signed_model_hash=latest_checkpoint.signed_model_hash,
        ),
    )


def _upload_checkpoint_to_hf_safe(
    config,
    latest_checkpoint: ModelCheckpoint,
) -> tuple[str | None, str | None]:
    """Resolve the miner's HF repo and upload the checkpoint directory.

    Returns ``(chain_repo_id, revision)`` — both ``None`` if the HF transport
    isn't configured or the upload fails. HF is the only submission path:
    a failure here means the miner will be missing for this round.
    """
    try:
        hf_upload_repo_id, hf_chain_repo_id = resolve_hf_repo_ids(
            config.hf,
            max_chain_repo_chars=CHAIN_COMMIT_MAX_HF_REPO_ID_CHARS,
        )
    except Exception as e:
        logger.error(
            f"<{PhaseNames.miner_commit_1}> HF repo id resolution failed; miner will be missing for this round",
            error=str(e),
            exc_info=True,
        )
        return None, None

    hf_ready, hf_reason = get_hf_upload_readiness(
        repo_id=hf_upload_repo_id,
        token_env_var=config.hf.token_env_var,
    )
    if not (hf_ready and latest_checkpoint.path is not None):
        logger.error(
            f"<{PhaseNames.miner_commit_1}> HF upload unavailable; miner will be missing for this round",
            reason=hf_reason,
            upload_checkpoint_repo=hf_upload_repo_id,
            has_ckpt_path=latest_checkpoint.path is not None,
        )
        return None, None

    try:
        hf_revision = upload_checkpoint_to_hf(
            ckpt_dir=latest_checkpoint.path,
            repo_id=hf_upload_repo_id,
            token_env_var=config.hf.token_env_var,
            commit_message=(
                f"miner submission global_ver={latest_checkpoint.global_ver} "
                f"expert_group={config.task.exp.group_id}"
            ),
            # Validators only fetch model_expgroup_{group_id}.pt from miner
            # submissions, so skip model_shared.pt to keep uploads small.
            allow_patterns=[f"model_expgroup_{config.task.exp.group_id}.pt"],
        )
    except Exception as e:
        logger.error(
            f"<{PhaseNames.miner_commit_1}> HF upload failed; miner will be missing for this round",
            upload_checkpoint_repo=hf_upload_repo_id,
            error=str(e),
            exc_info=True,
        )
        return None, None

    return hf_chain_repo_id, hf_revision


def _commit_model_hash(
    config,
    wallet,
    subtensor,
    latest_checkpoint: ModelCheckpoint,
    hf_chain_repo_id: str | None,
    hf_revision: str | None,
) -> None:
    """Emit the miner_commit_2 payload. Omits block and inner_opt so the
    serialized JSON stays within the 128-byte chain budget shared with the
    validator commit.
    """
    short_revision = hf_revision[:HF_CHAIN_REVISION_LENGTH] if hf_revision else None
    logger.info(
        f"<{PhaseNames.miner_commit_2}> committing",
        model_version=latest_checkpoint.global_ver,
        hash=latest_checkpoint.model_hash,
        path=latest_checkpoint.path,
        hf_repo_id=hf_chain_repo_id if hf_revision else None,
        hf_revision=short_revision,
    )
    commit_status(
        config,
        wallet,
        subtensor,
        MinerChainCommit(
            expert_group=config.task.exp.group_id,
            model_hash=latest_checkpoint.model_hash,
            global_ver=latest_checkpoint.global_ver,
            hf_repo_id=hf_chain_repo_id if hf_revision else None,
            hf_revision=short_revision,
        ),
    )


def commit_worker(
    config,
    commit_queue: Queue,
    wallet,
    shared_state: SharedState,
    expert_manager: ExpertManager,
    subtensor=None,
):
    """Consume COMMIT jobs. For each cycle: sign+publish the checkpoint hash
    (miner_commit_1), upload to HF, then commit the hash+HF coords
    (miner_commit_2). Each step lives in its own helper for readability.
    """
    if subtensor is None:
        subtensor = bittensor.Subtensor(config.chain.network)
    while True:
        job = commit_queue.get()
        if job is None:  # poison pill — clean shutdown
            commit_queue.task_done()
            logger.info(f"<{PhaseNames.miner_commit_1}> shutdown signal received.")
            return
        try:
            latest_checkpoint = _prepare_checkpoint_for_commit(
                config, wallet, shared_state, expert_manager=expert_manager
            )
            _commit_signed_model_hash(config, wallet, subtensor, latest_checkpoint)
            check_phase_expired(subtensor, job.phase_response)

            # HF upload runs between the two commits so the revision is known
            # by the time we write miner_commit_2. Failure returns (None, None)
            # and the chain commit goes out without r/rv — the miner is then
            # missing for this round and gets the zero-score penalty.
            hf_chain_repo_id, hf_revision = _upload_checkpoint_to_hf_safe(config, latest_checkpoint)

            phase_response = wait_till(config, PhaseNames.miner_commit_2)
            _commit_model_hash(
                config, wallet, subtensor, latest_checkpoint,
                hf_chain_repo_id, hf_revision,
            )
            check_phase_expired(subtensor, phase_response)

        except FileNotReadyError as e:
            logger.warning(f"<{PhaseNames.miner_commit_1}> File not ready error: {e}")

        except Exception as e:
            logger.error(f"<{PhaseNames.miner_commit_1}> Error while handling job", error=str(e), exc_info=True)

        finally:
            commit_queue.task_done()


# --- Wiring it all together ---
def run_system(config, wallet, expert_manager, current_model_version: int = 0, current_model_hash: str = "xxx", subtensor=None):
    if subtensor is None:
        subtensor = bittensor.Subtensor(config.chain.network)
    # Bittensor's sync Substrate client is not thread-safe across one Subtensor:
    # parallel ``recv`` causes ConcurrencyError. Download and commit run in
    # parallel threads — dedicate a second connection to commits. Scheduler
    # uses HTTP only (get_phase / wait_till).
    subtensor_download = subtensor
    subtensor_commit = bittensor.Subtensor(config.chain.network)

    download_queue = Queue()
    commit_queue = Queue()
    shared_state = SharedState(current_model_version, current_model_hash)

    # Non-daemon threads so they can be joined cleanly on shutdown.
    download_thread = Thread(
        target=download_worker,
        args=(
            config,
            wallet,
            expert_manager,
            download_queue,
            current_model_version,
            current_model_hash,
            shared_state,
            subtensor_download,
        ),
        daemon=False,
    )
    commit_thread = Thread(
        target=commit_worker,
        args=(config, commit_queue, wallet, shared_state, expert_manager, subtensor_commit),
        daemon=False,
    )

    download_thread.start()
    commit_thread.start()

    hb_interval = float(getattr(config.miner_io, "heartbeat_interval_sec", 0.0) or 0.0)
    if hb_interval > 0:
        Thread(target=_miner_io_heartbeat_loop, args=(config,), name="miner_io_heartbeat", daemon=True).start()

    try:
        # Scheduler runs in the foreground; blocks until interrupted or it errors.
        scheduler_service(
            config=config,
            download_queue=download_queue,
            commit_queue=commit_queue,
        )
    finally:
        # Send poison pills so each worker loop exits cleanly.
        download_queue.put(None)
        commit_queue.put(None)

        _JOIN_TIMEOUT_S = 30
        download_thread.join(timeout=_JOIN_TIMEOUT_S)
        commit_thread.join(timeout=_JOIN_TIMEOUT_S)

        logger.info("run_system: all worker threads have exited.")


if __name__ == "__main__":
    args = parse_args()

    if args.debug:
        import logging
        logging.getLogger().setLevel(logging.DEBUG)
        logger.debug("Verbose debug logging enabled!")

    if args.path:
        config = MinerConfig.from_path(args.path, auto_update_config=args.auto_update_config)
    else:
        config = MinerConfig()

    config.write()

    wallet, subtensor, _lite_subtensor = setup_chain_worker(config)

    expert_manager = ExpertManager(config)

    run_system(config, wallet, expert_manager, subtensor=subtensor)
