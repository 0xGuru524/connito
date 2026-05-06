from __future__ import annotations

import datetime
from typing import Any
import gc
import math
import os
from pathlib import Path
import shutil
from dotenv import load_dotenv

load_dotenv()

import time

import bittensor
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.utils import clip_grad_norm_
from torchdata.stateful_dataloader import StatefulDataLoader
from transformers import (
    PreTrainedTokenizerBase,
    get_cosine_schedule_with_warmup,
)

from connito.miner.checkpoint_signals import pre_commit_checkpoint_request_path
from connito.miner.validator_checkpoint_poll import (
    invalidate_validator_checkpoint_poll_state,
    poll_best_checkpoint_if_dirs_changed,
)
from connito.miner.submission_precheck import precheck_miner_checkpoint_validator_parity
from connito.miner.train_helper import free_cuda_models, get_status
from connito.shared.app_logging import configure_logging, structlog
from connito.shared.chain import setup_chain_worker
from connito.shared.cycle import (
    get_allowed_version_range,
    get_phase_from_api,
    wait_till,
    PhaseNames,
    PhaseResponse,
)
from connito.shared.checkpoint_helper import (
    load_checkpoint,
    save_checkpoint,
)
from connito.shared.checkpoints import (
    ModelCheckpoint,
    delete_old_checkpoints,
    select_best_checkpoint,
)
from connito.shared.config import MinerConfig, parse_args
from connito.shared.dataloader import get_dataloader
from connito.shared.evaluate import evaluate_model
from connito.shared.expert_manager import ExpertManager
from connito.shared.helper import get_model_hash, get_nested_attr, sum_model_gradients
from connito.shared.metrics import MetricLogger
from connito.shared.miner_version_gate import clamp_global_ver_for_commit
from connito.shared.model import freeze_parameters, load_model
from connito.shared.modeling.mycelia import get_base_tokenizer

configure_logging()
logger = structlog.get_logger(__name__)


def _configure_autograd_anomaly(config: MinerConfig) -> None:
    env_on = os.environ.get("CONNITO_AUTOGRAD_DETECT_ANOMALY", "").strip().lower() in ("1", "true", "yes")
    cfg_on = bool(
        getattr(config, "train_perf", None) and config.train_perf.autograd_detect_anomaly
    )
    if env_on or cfg_on:
        torch.autograd.set_detect_anomaly(True)
        logger.warning("torch.autograd anomaly detection enabled", env=env_on, config=cfg_on)


def _maybe_aggressive_memory_cleanup(device: torch.device, config: MinerConfig) -> None:
    perf = getattr(config, "train_perf", None)
    if perf is None or not perf.aggressive_cuda_memory_cleanup:
        return
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _apply_cuda_perf_heuristics(device: torch.device, config: MinerConfig) -> None:
    if device.type != "cuda":
        return
    perf = getattr(config, "train_perf", None)
    if perf is None or perf.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if perf is None or perf.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True
    prec = "high" if perf is None else getattr(perf, "matmul_precision", "high")
    try:
        torch.set_float32_matmul_precision(prec)
    except Exception:
        pass
    if perf is None or getattr(perf, "prefer_flash_sdp", True):
        try:
            if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "enable_flash_sdp"):
                torch.backends.cuda.enable_flash_sdp(True)
                torch.backends.cuda.enable_mem_efficient_sdp(True)
                torch.backends.cuda.enable_math_sdp(True)
        except Exception:
            pass


def _train_used_torch_compile(config: MinerConfig) -> bool:
    perf = getattr(config, "train_perf", None)
    return bool(perf and getattr(perf, "torch_compile", False))


def _train_perf_attr(config: MinerConfig, name: str, default):
    perf = getattr(config, "train_perf", None)
    if perf is None:
        return default
    return getattr(perf, name, default)


def _train_perf_float(config: MinerConfig, name: str, default: float) -> float:
    perf = getattr(config, "train_perf", None)
    if perf is None:
        return default
    try:
        return float(getattr(perf, name, default))
    except (TypeError, ValueError):
        return default


def _training_state_log_cadence(config: MinerConfig) -> str:
    perf = getattr(config, "train_perf", None)
    if perf is None:
        return "default"
    v = getattr(perf, "training_state_log_cadence", "default")
    s = str(v or "default").strip().lower()
    if s in ("default", "every_inner_step", "checkpoint_interval"):
        return s
    return "default"


def _sleep_post_distribute_recovery(config: MinerConfig) -> None:
    sec = _train_perf_float(config, "post_distribute_recovery_sleep_sec", 15.0)
    if sec > 0:
        time.sleep(sec)


def save_miner_training_checkpoint(
    *,
    reason: str,
    config: MinerConfig,
    rank: int,
    wallet: bittensor.Wallet,
    model: torch.nn.Module,
    inner_optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    inner_scaler: torch.amp.GradScaler,
    train_dataloader: StatefulDataLoader,
    expert_manager: ExpertManager,
    loss_batch: torch.Tensor,
    inner_opt_step: int,
    current_model_meta: ModelCheckpoint | None,
    path_suffix: str = "",
) -> bool:
    """Persist miner checkpoint + optional parity precheck + top-k cleanup. Returns save success."""
    logger.info("(4) Saving checkpoint", reason=reason, inner_opt_step=inner_opt_step)

    min_v, max_v = get_allowed_version_range(config)
    base_ver = current_model_meta.global_ver if current_model_meta else None
    current_ver = clamp_global_ver_for_commit(base_ver, min_v, max_v)

    ckpt_path = os.path.join(
        config.ckpt.checkpoint_path,
        f"globalver_{current_ver}_inneropt_{inner_opt_step}{path_suffix}",
    )

    save_retries = max(1, int(get_nested_attr(config, "ckpt.checkpoint_save_retries", 2)))
    backoff_base = _train_perf_float(config, "checkpoint_save_retry_backoff_sec", 5.0)
    backoff_max = _train_perf_float(config, "checkpoint_save_retry_backoff_max_sec", 30.0)
    save_ok = False
    last_save_err: BaseException | None = None
    for s_attempt in range(1, save_retries + 1):
        try:
            save_checkpoint(
                checkpoint_path=ckpt_path,
                model=model,
                inner_optimizer=inner_optimizer,
                scheduler=scheduler,
                loss=loss_batch.item(),
                inner_scaler=inner_scaler,
                data_loader=train_dataloader,
                save_global_state=rank == 0,
                rank=rank,
                save_model_by_expert_group=True,
                expert_manager=expert_manager,
                strict_sharding=get_nested_attr(config, "ckpt.strict_sharding", False),
                active_expert_group_id=config.task.exp.group_id,
            )
            save_ok = True
            break
        except Exception as se:
            last_save_err = se
            logger.warning(
                "checkpoint save failed; will retry if attempts remain",
                attempt=s_attempt,
                max_attempts=save_retries,
                error=str(se),
                exc_info=True,
            )
            if s_attempt < save_retries and backoff_base > 0:
                time.sleep(min(backoff_base * s_attempt, backoff_max))

    if not save_ok:
        logger.error(
            "checkpoint save abandoned after retries; continuing training",
            error=str(last_save_err) if last_save_err else None,
        )
    elif (
        rank == 0
        and getattr(config.ckpt, "validator_parity_precheck", True)
        and config.ckpt.checkpoint_path is not None
    ):
        logger.info(
            "validator parity precheck starting (loads full weights; often minutes on large MoE)",
            checkpoint_dir=ckpt_path,
        )
        try:
            ok, pre_reason = precheck_miner_checkpoint_validator_parity(
                checkpoint_dir=Path(ckpt_path),
                wallet=wallet,
                expert_group=config.task.exp.group_id,
                expert_group_assignment=expert_manager.expert_group_assignment,
            )
        except Exception as pe:
            ok, pre_reason = False, f"precheck raised: {pe}"
            logger.error("validator parity precheck crashed", error=str(pe), exc_info=True)
        if ok:
            logger.info("validator parity precheck passed", checkpoint_dir=ckpt_path)
        if not ok:
            shutil.rmtree(ckpt_path, ignore_errors=True)
            if get_nested_attr(config, "ckpt.continue_on_parity_precheck_failure", True):
                logger.error(
                    "checkpoint failed validator parity precheck; discarded, continuing training",
                    reason=pre_reason,
                )
            else:
                raise RuntimeError(f"checkpoint failed validator parity precheck: {pre_reason}")

    if save_ok and config.ckpt.checkpoint_topk is not None:
        ckpt_deleted = delete_old_checkpoints(config.ckpt.checkpoint_path, config.ckpt.checkpoint_topk)
        if ckpt_deleted:
            logger.info(f"Deleted old checkpoints: {ckpt_deleted}")

    if save_ok:
        logger.info(
            "checkpoint pipeline finished; training loop continues",
            inner_opt_step=inner_opt_step,
            reason=reason,
        )

    logger.debug("checkpoint save path finished", save_ok=save_ok)
    return save_ok


def _is_cuda_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda out of memory" in msg


def _maybe_torch_compile(model: torch.nn.Module, config: MinerConfig) -> torch.nn.Module:
    perf = getattr(config, "train_perf", None)
    if perf is None or not getattr(perf, "torch_compile", False):
        return model
    mode = getattr(perf, "torch_compile_mode", "default")
    dynamic = getattr(perf, "torch_compile_dynamic", True)
    try:
        out = torch.compile(model, mode=mode, dynamic=dynamic)  # type: ignore[assignment]
        logger.info("torch.compile enabled", mode=mode, dynamic=dynamic)
        return out
    except Exception as e:
        logger.warning("torch.compile failed; continuing eager", error=str(e))
        return model


def _perf_interval(config: MinerConfig, attr: str, default: int) -> int:
    perf = getattr(config, "train_perf", None)
    if perf is None:
        return default
    return int(getattr(perf, attr, default))


def _should_log_at_inner_step(inner_opt_step: int, interval: int) -> bool:
    if interval <= 0:
        return False
    return inner_opt_step % interval == 0


def _is_streaming_timeout_error(error: Exception) -> bool:
    error_msg = str(error).lower()
    timeout_markers = (
        "readtimeout",
        "httpcore.readtimeout",
        "the read operation timed out",
        "caught readtimeout in dataloader worker process",
        "dataloader worker process",
        "hfhubhttperror",
        "server error",
        "503",
        "connectionerror",
    )
    return any(marker in error_msg for marker in timeout_markers)


# this is for local DP only
def init_process(local_rank: int, config: MinerConfig, world_size: int, fn: callable, backend: str = "nccl") -> None:
    """
    Initializes the process for distributed training.

    Args:
        rank (int): The rank of the process.
        world_size (int): The total number of processes.
        fn (callable): The function to run for the process.
        backend (str): The backend to use for distributed training.

    Returns:
        None
    """
    if local_rank == 0:
        print(config)

    if world_size > 1:
        os.environ["MASTER_ADDR"] = config.local_par.ip_address
        os.environ["MASTER_PORT"] = str(config.local_par.port)

        dist.init_process_group(
            backend,
            rank=local_rank,
            world_size=world_size,
            timeout=datetime.timedelta(seconds=3600),
            device_id=(
                torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
                if local_rank < world_size
                else None
            ),
        )

    fn(local_rank, world_size, config)


def setup_training(
    config,
    rank: int,
    device: torch.device,
    tokenizer: PreTrainedTokenizerBase,
    subtensor: bittensor.Subtensor,
    wallet: bittensor.Wallet,
    current_model_meta: ModelCheckpoint,
) -> tuple[
    torch.nn.Module,  # model
    torch.optim.Optimizer,  # inner_optimizer
    torch.amp.GradScaler,  # inner_scaler
    torch.optim.lr_scheduler.LRScheduler,  # scheduler
    "ExpertManager",  # em
    StatefulDataLoader,  # train_dataloader
    StatefulDataLoader,  # eval_dataloader (HF validation split; does not share train iterator)
    dict,  # current model version
]:
    """
    Build model(s), experts layout, optimizers, scheduler, scaler, and optionally resume from a checkpoint.

    Args:
        config: Training/config object with attributes used here (e.g., lr, outer_lr, warmup_steps, etc.).
        rank (int): Process rank.
        device (str | torch.device): Device for the local model (e.g., "cuda:0").

    Returns:
        model (nn.Module): Local (possibly partial) MoE model placed on `device`.
        global_model (nn.Module): Deep-copied global model on CPU, kept in sync with `model`.
        inner_optimizer (Optimizer): Optimizer for `model`.
        outer_optimizer (Optimizer): Optimizer for `global_model`.
        scaler (torch.cuda.amp.GradScaler): GradScaler (enabled iff `config.model.precision == "fp16-mixed"`).
        scheduler (LRScheduler): LR scheduler attached to `inner_optimizer`.
        start_step (int): Step to resume from (0 if starting fresh).
        expert_groups (Sequence[Sequence[int]]): Grouping returned by `create_expert_groups`; typically a list
            (or other sequence) of groups where each group lists the ranks/experts belonging to it.
        group_ids (int): This rank’s group id from `create_expert_groups`.
        expert_manager (ExpertManager): The instantiated ExpertManager for this model/rank.

    Notes:
        - Param group layouts are taken from the *target* optimizers created here.
        - If `resume_from_ckpt` is set and a checkpoint is found, model/opt/scheduler/scaler states are restored
          before syncing `global_model` from `model`.
    """
    logger.info("(0) Setup training")

    # === model & Experts manager ===
    logger.debug("init - model and expert manager")
    expert_manager = ExpertManager(config)
    model, model_checkpoint = load_model(rank, config, expert_manager, subtensor, wallet, partial=True)
    model = model.to(device)
    model = freeze_parameters(
        model=model,
        expert_manager=expert_manager,
        expert_group_id=config.task.exp.group_id,
        upcast_trainable=True,
    )

    non_finite_param_names = []
    with torch.no_grad():
        for name, param in model.named_parameters():
            if not torch.isfinite(param).all():
                non_finite_param_names.append(name)
                if len(non_finite_param_names) >= 10:
                    break
    if non_finite_param_names:
        logger.error(
            "Model contains non-finite parameters after setup",
            sample_param_names=non_finite_param_names,
            count=len(non_finite_param_names),
        )
        raise FloatingPointError("Model contains non-finite parameters after setup")

    # === optimizers ===
    logger.debug("init - optimizer")
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    logger.info(f"trainable params: {len(trainable_params)} / total: {sum(1 for _ in model.parameters())}")
    if len(trainable_params) == 0:
        sample_names = [name for name, _ in list(model.named_parameters())[:8]]
        logger.warning(
            "No trainable parameters found; check expert_group_id and get_layer_expert_id() matching.",
            expert_group_id=config.task.exp.group_id,
            sample_param_names=sample_names,
        )
    try:
        inner_optimizer = torch.optim.AdamW(
            trainable_params,
            lr=config.opt.lr,
            weight_decay=0.1,
            betas=(0.9, 0.95),
            fused=device.type == "cuda",
        )
    except TypeError:
        inner_optimizer = torch.optim.AdamW(
            trainable_params, lr=config.opt.lr, weight_decay=0.1, betas=(0.9, 0.95)
        )

    # === scheduler === (for inner optimizer)
    logger.debug("init - scheduler")
    scheduler = get_cosine_schedule_with_warmup(
        inner_optimizer,
        num_warmup_steps=config.sched.warmup_steps,
        num_training_steps=config.sched.total_steps,
    )

    # === scaler ===
    logger.debug("init - inner scaler")
    precision = get_nested_attr(config, "model.precision", "fp16-mixed")
    if precision == "bf16-mixed" and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        logger.warning("BF16 not supported on this device; falling back to fp16-mixed")
        precision = "fp16-mixed"
    scaler_enabled = precision == "fp16-mixed" and device.type == "cuda"
    inner_scaler = torch.amp.GradScaler(
        "cuda",
        enabled=scaler_enabled,
    )
    logger.info("inner scaler configured", enabled=scaler_enabled, precision=precision, device=device.type)

    # === dataloader ===
    logger.debug("init - train dataloader")
    train_dataloader = get_dataloader(
        config, rank=rank, world_size=config.task.exp.data.world_size, tokenizer=tokenizer
    )
    logger.debug("init - eval dataloader (validation split / separate stream)")
    eval_dataloader = get_dataloader(
        config,
        rank=rank,
        world_size=config.task.exp.data.world_size,
        tokenizer=tokenizer,
        train=False,
    )

    # === load checkpoint (if any) ===
    logger.debug("init - load checkpoint")
    latest_checkpoint: ModelCheckpoint | None = None
    resume = bool(get_nested_attr(config, "ckpt.resume_from_ckpt", False))
    if resume and config.ckpt.checkpoint_path is not None:
        latest_checkpoint = select_best_checkpoint(
            config.ckpt.checkpoint_path, resume=resume
        )

    if (
        resume
        and latest_checkpoint is not None
        and latest_checkpoint.path is not None
    ):
        _ = load_checkpoint(
            str(latest_checkpoint.path),
            config,
            rank,
            device,
            model=model,
            inner_optimizer=inner_optimizer,
            scheduler=scheduler,
            inner_scaler=inner_scaler,
            data_loader=train_dataloader,
            expert_groups=[config.task.exp.group_id],
        )

    logger.info("setup_training: success!")
    model = _maybe_torch_compile(model, config)
    return (
        model,
        inner_optimizer,
        inner_scaler,
        scheduler,
        expert_manager,
        train_dataloader,
        eval_dataloader,
        model_checkpoint,
    )


from connito.shared.telemetry import TelemetryManager, SystemStatePoller
from connito.sn_owner.cycle import PhaseManager

def train_worker(rank: int, world_size: int, config: MinerConfig) -> None:
    """
    The worker function for training in a distributed setting.

    Args:
        rank (int): The rank of the process.
        world_size (int): The total number of processes.
        config (Config): The configuration object for the training.

    Returns:
        None
    """
    # Start the integrated Prometheus telemetry server
    telemetry_port = 8100 + rank
    TelemetryManager().start_server(port=telemetry_port)

    eval_rref = None
    if rank == 0:
        config.write()

    # === set logging ===
    metric_logger = MetricLogger(config, rank)
    _configure_autograd_anomaly(config)

    # === set up chain worker ===
    # subtensor is the archive connection (needed for historical chain-commit
    # queries during load_model). lite_subtensor is unused here for now — miner
    # call sites can migrate onto it in a follow-up without breaking this one.
    wallet, subtensor, _lite_subtensor = setup_chain_worker(config)

    # Start telemetry sidecar poller
    poller = SystemStatePoller(
        subtensor=subtensor, 
        phase_manager=PhaseManager(config, subtensor),
        interval_sec=12.0
    )
    poller.start()

    # === mis ===
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    _apply_cuda_perf_heuristics(device, config)
    tokenizer = get_base_tokenizer(config)
    data_pin_memory = bool(getattr(config.task.exp.data, "pin_memory", True))

    # === set up training ===
    (
        model,
        inner_optimizer,
        inner_scaler,
        scheduler,
        expert_manager,
        train_dataloader,
        eval_dataloader,
        current_model_meta,
    ) = setup_training(config, rank, device, tokenizer, subtensor, wallet, current_model_meta=None)

    _ckpt_poll_state: dict[str, Any] = {}

    # === training ===
    precision = get_nested_attr(config, "model.precision", "fp16-mixed")
    if precision == "bf16-mixed" and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        logger.warning("BF16 not supported on this device; falling back to fp16-mixed")
        precision = "fp16-mixed"
    amp_enabled = precision in ("fp16-mixed", "bf16-mixed")
    autocast_dtype = torch.float16 if precision == "fp16-mixed" else torch.bfloat16
    logger.info(
        "miner training precision",
        model_precision=config.model.precision,
        effective_precision=precision,
        autocast_dtype=str(autocast_dtype),
        grad_scaler_enabled=inner_scaler.is_enabled(),
    )
    autocast_device = "cuda" if device.type == "cuda" else "cpu"
    loss_batch = torch.tensor(0, dtype=torch.float32, device=device)
    aux_loss_batch = torch.tensor(0, dtype=torch.float32, device=device)
    training_time = 0
    total_training_time = 0
    training_start_time = None
    consecutive_non_finite_batches = 0
    max_consecutive_non_finite_batches = int(
        get_nested_attr(config, "train.max_consecutive_non_finite_batches", 50)
    )

    # Latest local validation (so status-interval logs can show val without re-running eval).
    last_val_loss: float | None = None
    last_val_aux_loss: float | None = None
    last_val_inner_opt_step: int | None = None
    last_batch_train_loss: float | None = None
    last_batch_aux_loss: float | None = None
    last_grad_norm: float | None = None
    # Lowest val_loss within the current subnet cycle (owner API ``cycle_index``).
    _val_min_cycle_index: int | None = None
    val_loss_best_in_cycle: float | None = None
    val_loss_best_in_cycle_inner_opt: int | None = None
    _phase_cache_pr: PhaseResponse | None = None
    _phase_cache_mono: float = 0.0
    _status_metrics_cache_step: int | None = None
    _status_metrics_cache: dict[str, Any] | None = None

    def _include_expert_param_sum(inner_step: int) -> bool:
        iv = _perf_interval(config, "status_expert_param_sum_interval", 1)
        if iv <= 0:
            return False
        return (inner_step % iv) == 0

    def _miner_status_metrics() -> dict[str, Any]:
        nonlocal _status_metrics_cache_step, _status_metrics_cache
        if _status_metrics_cache_step == inner_opt_step and _status_metrics_cache is not None:
            return _status_metrics_cache
        m = get_status(
            config=config,
            model=model,
            step=step,
            inner_opt_step=inner_opt_step,
            training_time=training_time,
            total_training_time=total_training_time,
            inner_optimizer=inner_optimizer,
            loss_batch=loss_batch,
            aux_loss_batch=aux_loss_batch,
            grad_norm=last_grad_norm,
            include_expert_param_sum=_include_expert_param_sum(inner_opt_step),
        )
        _status_metrics_cache_step = inner_opt_step
        _status_metrics_cache = m
        return m

    inner_optimizer.zero_grad()
    try:
        start_inner_opt = current_model_meta.inner_opt if current_model_meta is not None else 0
        
        for step, batch in enumerate(
            iterable=train_dataloader,
            # start=max(0, current_model_meta.inner_opt) * config.local_par.gradient_accumulation_steps,
            start=max(0, start_inner_opt) * config.local_par.gradient_accumulation_steps,
        ):
            # for each step, we run 1 backward
            # for each inner_opt_step, we run local optimization; gradient_accumulation_steps = 1 real step
            # for each global_opt_interval number of inner_opt_step, we synchronise weight from different ddp worker, and then run global optimization

            inner_opt_step = step // config.local_par.gradient_accumulation_steps
            is_inner_optimizer_step = (step + 1) % config.local_par.gradient_accumulation_steps == 0
            
            # is_start_step = step == current_model_meta.inner_opt * config.local_par.gradient_accumulation_steps
            # current_model_meta.inner_opt = inner_opt_step
            
            if current_model_meta:
                is_start_step = step == current_model_meta.inner_opt * config.local_par.gradient_accumulation_steps
                current_model_meta.inner_opt = inner_opt_step
            else:
        	    is_start_step = False # Default for new runs

            # === Training and inner optimization ===
            if (
                not is_start_step
            ):  # skip training when it is the start step, so that we can benchamrk the original model first
                model.train()
                if training_start_time is None:
                    training_start_time = time.time()
                batch_device = {}
                non_blocking = data_pin_memory and device.type == "cuda"
                for key in batch.keys():
                    batch_device[key] = batch[key].to(device, non_blocking=non_blocking)
                labels = batch_device.get("labels")
                if labels is not None:
                    valid_labels = labels.ne(-100)
                    num_valid = int(valid_labels.sum().item())
                    if num_valid == 0:
                        logger.warning("Skipping batch with no valid labels", step=step)
                        continue

                accum = config.local_par.gradient_accumulation_steps
                router_aux_coef = float(get_nested_attr(config, "moe.router_aux_loss_coef", 1.0))

                with torch.amp.autocast(autocast_device, enabled=amp_enabled, dtype=autocast_dtype):
                    outputs = model(**batch_device)

                    loss = outputs.loss / accum
                    aux_raw = getattr(outputs, "aux_loss", None)
                    if aux_raw is not None and router_aux_coef != 0.0:
                        aux_scaled = (router_aux_coef * aux_raw) / accum
                    else:
                        aux_scaled = torch.zeros((), dtype=loss.dtype, device=loss.device)

                total_loss = loss + aux_scaled

                if not torch.isfinite(total_loss):
                    consecutive_non_finite_batches += 1
                    logits = outputs.logits
                    logits_finite = torch.isfinite(logits)
                    logits_finite_ratio = float(logits_finite.float().mean().item())
                    logits_min = float(logits.min().item())
                    logits_max = float(logits.max().item())
                    label_min = None
                    label_max = None
                    if labels is not None and num_valid > 0:
                        label_min = int(labels[valid_labels].min().item())
                        label_max = int(labels[valid_labels].max().item())
                    logger.warning(
                        "Non-finite loss detected, skipping batch",
                        loss=float(outputs.loss.item()) if outputs.loss.numel() == 1 else None,
                        aux_loss=(
                            float(aux_raw.item())
                            if (aux_raw is not None and torch.is_tensor(aux_raw) and aux_raw.numel() == 1)
                            else None
                        ),
                        logits_min=logits_min,
                        logits_max=logits_max,
                        logits_finite_ratio=logits_finite_ratio,
                        label_min=label_min,
                        label_max=label_max,
                        num_valid_labels=num_valid if labels is not None else None,
                        precision=precision,
                        step=step,
                        consecutive_non_finite_batches=consecutive_non_finite_batches,
                        max_consecutive_non_finite_batches=max_consecutive_non_finite_batches,
                    )
                    if consecutive_non_finite_batches >= max_consecutive_non_finite_batches:
                        raise FloatingPointError(
                            "Non-finite loss persisted for "
                            f"{consecutive_non_finite_batches} consecutive batches"
                        )
                    del total_loss, loss, aux_scaled, batch_device, outputs
                    _maybe_aggressive_memory_cleanup(device, config)
                    continue
                consecutive_non_finite_batches = 0
                last_batch_train_loss = float(outputs.loss.item())
                if aux_raw is not None and torch.is_tensor(aux_raw) and aux_raw.numel() == 1:
                    last_batch_aux_loss = float(aux_raw.item())
                else:
                    last_batch_aux_loss = None
                if _should_log_at_inner_step(
                    inner_opt_step, _perf_interval(config, "inner_step_log_interval", 100)
                ):
                    log_payload = {"loss": outputs.loss.item(), "inner_opt_step": inner_opt_step}
                    if aux_raw is not None and torch.is_tensor(aux_raw) and aux_raw.numel() == 1:
                        log_payload["aux_loss"] = float(aux_raw.item())
                    logger.info("batch loss", **log_payload)

                loss_batch += loss.item()
                aux_loss_batch += float(aux_scaled.item())

                inner_scaler.scale(total_loss).backward()

                # === free intermediate tensors ===
                del total_loss, loss, aux_scaled, batch_device, outputs
                _maybe_aggressive_memory_cleanup(device, config)

            # === inner optimizer ===
            if not is_start_step and is_inner_optimizer_step:
                log_optimizer = _should_log_at_inner_step(
                    inner_opt_step, _perf_interval(config, "optimizer_log_interval", 25)
                )
                if log_optimizer:
                    logger.info(
                        "(1) Start epoch training",
                        step=step,
                        inner_opt_step=inner_opt_step,
                        is_inner_optimizer_step=is_inner_optimizer_step,
                        gradient_accumulation_steps=config.local_par.gradient_accumulation_steps,
                        current_model_meta=current_model_meta,
                    )
                mh_interval = _perf_interval(config, "model_hash_log_interval", 0)
                old_model_hash = (
                    get_model_hash(model.state_dict(), hex=True)
                    if mh_interval > 0 and inner_opt_step % mh_interval == 0
                    else None
                )

                non_finite_grad_params = []
                for n, p in model.named_parameters():
                    if p.grad is None:
                        continue
                    if not torch.isfinite(p.grad).all():
                        non_finite_grad_params.append(n)
                        p.grad = None
                        continue
                    # dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                    p.grad.div_(world_size)

                if non_finite_grad_params:
                    logger.warning(
                        "Non-finite gradients detected; dropping affected gradients",
                        count=len(non_finite_grad_params),
                        sample_param_names=non_finite_grad_params[:5],
                    )

                inner_scaler.unscale_(optimizer=inner_optimizer)

                grad_params = [p for p in model.parameters() if p.grad is not None]
                if len(grad_params) == 0:
                    logger.warning("No finite gradients available; skipping optimizer step", step=step)
                    inner_optimizer.zero_grad()
                    inner_scaler.update()
                    continue

                grad_norm = clip_grad_norm_(grad_params, 1.0, error_if_nonfinite=False)
                grad_norm_value = float(grad_norm.item()) if torch.is_tensor(grad_norm) else float(grad_norm)
                if not math.isfinite(grad_norm_value):
                    logger.warning("Non-finite grad norm detected; skipping optimizer step", step=step)
                    inner_optimizer.zero_grad()
                    inner_scaler.update()
                    continue

                last_grad_norm = grad_norm_value

                scale_before = inner_scaler.get_scale() if inner_scaler.is_enabled() else None
                scale_after = None
                if inner_scaler.is_enabled():
                    inner_scaler.step(inner_optimizer)
                    inner_scaler.update()
                    scale_after = inner_scaler.get_scale()
                    # GradScaler skip is indicated by a scale drop after update.
                    step_skipped = scale_after < scale_before
                else:
                    inner_optimizer.step()
                    step_skipped = False

                if log_optimizer:
                    log_grad: dict[str, Any] = {
                        "grad_norm": grad_norm,
                        "scale_before": scale_before,
                        "scale_after": scale_after,
                        "skipped": step_skipped,
                    }
                    if _train_perf_attr(config, "optimizer_log_include_grad_sum", False):
                        log_grad["grad_sum"] = sum_model_gradients(model)
                    logger.info("GradScaler for optimizer step", **log_grad)

                if log_optimizer and inner_scaler.is_enabled():
                    logger.info("Scaler updated", scale_after=scale_after)

                if step_skipped:
                    logger.warning("GradScaler skipped optimizer step due to non-finite gradients", step=step)

                if not step_skipped:
                    scheduler.step()
                    if log_optimizer:
                        logger.info("scheduler step", lr=inner_optimizer.param_groups[0]["lr"])
                else:
                    logger.warning("Skipping scheduler step because optimizer step was skipped", step=step)

                inner_optimizer.zero_grad()

                non_finite_params = []
                for name, param in model.named_parameters():
                    if not param.requires_grad:
                        continue
                    if not torch.isfinite(param).all():
                        non_finite_params.append(name)
                        if len(non_finite_params) >= 5:
                            break
                if non_finite_params:
                    logger.error(
                        "Non-finite trainable parameters detected after optimizer step",
                        sample_param_names=non_finite_params,
                        step=step,
                    )
                    raise FloatingPointError("Non-finite trainable parameters detected after optimizer step")

                training_time = time.time() - training_start_time
                total_training_time += training_time
                training_start_time = None

                # === optional memory cleanup (legacy: enable train_perf.aggressive_cuda_memory_cleanup) ===
                _maybe_aggressive_memory_cleanup(device, config)

                if old_model_hash is not None:
                    new_model_hash = get_model_hash(model.state_dict(), hex=True)
                    logger.info("Updated model", old_model_hash=old_model_hash, new_model_hash=new_model_hash)

                # === pre-commit flush (miner_io signals N blocks before MinerCommit1) ===
                if config.ckpt.checkpoint_path is not None:
                    sig_path = pre_commit_checkpoint_request_path(config.ckpt.checkpoint_path)
                    if sig_path.exists():
                        logger.info(
                            "pre_commit checkpoint flush — saving before miner commit window",
                            inner_opt_step=inner_opt_step,
                        )
                        flush_ok = save_miner_training_checkpoint(
                            reason="pre_commit_flush",
                            config=config,
                            rank=rank,
                            wallet=wallet,
                            model=model,
                            inner_optimizer=inner_optimizer,
                            scheduler=scheduler,
                            inner_scaler=inner_scaler,
                            train_dataloader=train_dataloader,
                            expert_manager=expert_manager,
                            loss_batch=loss_batch,
                            inner_opt_step=inner_opt_step,
                            current_model_meta=current_model_meta,
                        )
                        if world_size > 1 and dist.is_initialized():
                            dist.barrier()
                        if rank == 0 and flush_ok:
                            try:
                                sig_path.unlink(missing_ok=True)
                            except OSError:
                                pass

            _cadence = _training_state_log_cadence(config)
            _run_eval_metric = is_inner_optimizer_step and inner_opt_step % config.log.metric_interval == 0
            _ck_iv = config.ckpt.checkpoint_interval
            _run_eval_ckpt = (
                is_inner_optimizer_step
                and _cadence == "checkpoint_interval"
                and _ck_iv is not None
                and inner_opt_step % _ck_iv == 0
                and (not _run_eval_metric)
            )
            should_run_eval = _run_eval_metric or _run_eval_ckpt

            if (
                is_inner_optimizer_step
                and rank == 0
                and not is_start_step
                and _cadence != "default"
            ):
                _emit_training_state = _cadence == "every_inner_step" or (
                    _cadence == "checkpoint_interval"
                    and _ck_iv is not None
                    and inner_opt_step % _ck_iv == 0
                )
                if _emit_training_state:
                    train_lm_state = float((loss_batch - aux_loss_batch).item())
                    logger.info(
                        "training state",
                        inner_opt_step=inner_opt_step,
                        train_loss_window=train_lm_state,
                        batch_loss=last_batch_train_loss,
                        batch_aux_loss=last_batch_aux_loss,
                        val_loss=last_val_loss,
                        val_inner_opt_step=last_val_inner_opt_step,
                        grad_norm=last_grad_norm,
                    )

            # === Log metric (throttle: legacy stride vs status_log_interval) ===
            _legacy_status = max(round(config.local_par.global_opt_interval * 0.02), 1)
            _status_stride = max(_legacy_status, _perf_interval(config, "status_log_interval", 200))
            if is_inner_optimizer_step and inner_opt_step % _status_stride == 0:
                logger.info("(2) Logging step", loss_batch=loss_batch, aux_loss_batch=aux_loss_batch)
                metrics = _miner_status_metrics()
                if last_val_loss is not None:
                    metrics = metrics | {
                        "val_loss": last_val_loss,
                        "val_aux_loss": last_val_aux_loss if last_val_aux_loss is not None else 0.0,
                        "val_inner_opt_step": last_val_inner_opt_step,
                    }
                if _val_min_cycle_index is not None and val_loss_best_in_cycle is not None:
                    metrics = metrics | {
                        "subnet_cycle_index": _val_min_cycle_index,
                        "val_loss_best_in_cycle": val_loss_best_in_cycle,
                        "val_loss_best_in_cycle_inner_opt": val_loss_best_in_cycle_inner_opt,
                    }
                metric_logger.log(metrics, print_log=False)

            # === local validation and log metric ===
            if should_run_eval:
                logger.info("(3) Local evaluation")

                try:
                    _ev_cap = max(1, _perf_interval(config, "local_eval_max_batches", 32))
                    val_metric = evaluate_model(
                        step=inner_opt_step,
                        model=model,
                        eval_dataloader=eval_dataloader,
                        device=device,
                        max_eval_batches=_ev_cap,
                        rank=rank,
                        model_precision=precision,
                    )
                    last_val_loss = float(val_metric["val_loss"])
                    last_val_aux_loss = float(val_metric.get("val_aux_loss", 0.0))
                    last_val_inner_opt_step = int(inner_opt_step)
                    train_lm = float((loss_batch - aux_loss_batch).item())
                    logger.info(
                        "local validation complete",
                        inner_opt_step=inner_opt_step,
                        val_loss=last_val_loss,
                        val_aux_loss=last_val_aux_loss,
                        train_loss_window=train_lm,
                    )

                    pr_eval: PhaseResponse | None = None
                    if _train_perf_attr(config, "track_val_loss_best_per_subnet_cycle", True):
                        ttl = _train_perf_float(config, "owner_phase_poll_min_interval_sec", 0.0)
                        if ttl <= 0.0:
                            pr_eval = get_phase_from_api(config)
                        else:
                            now_m = time.monotonic()
                            stale = _phase_cache_pr is None or (now_m - _phase_cache_mono) >= ttl
                            if stale:
                                fresh = get_phase_from_api(config)
                                _phase_cache_mono = now_m
                                if fresh is not None:
                                    _phase_cache_pr = fresh
                            pr_eval = _phase_cache_pr
                    if pr_eval is not None:
                        ci = int(pr_eval.cycle_index)
                        if _val_min_cycle_index is None:
                            _val_min_cycle_index = ci
                            val_loss_best_in_cycle = last_val_loss
                            val_loss_best_in_cycle_inner_opt = inner_opt_step
                            logger.info(
                                "subnet cycle val_loss tracking started",
                                subnet_cycle_index=_val_min_cycle_index,
                                val_loss_best_in_cycle=val_loss_best_in_cycle,
                                at_inner_opt=val_loss_best_in_cycle_inner_opt,
                            )
                        elif ci != _val_min_cycle_index:
                            logger.info(
                                "subnet cycle val_loss minimum (finished cycle)",
                                finished_cycle_index=_val_min_cycle_index,
                                val_loss_min=val_loss_best_in_cycle,
                                at_inner_opt=val_loss_best_in_cycle_inner_opt,
                            )
                            _val_min_cycle_index = ci
                            val_loss_best_in_cycle = last_val_loss
                            val_loss_best_in_cycle_inner_opt = inner_opt_step
                        elif val_loss_best_in_cycle is None or last_val_loss < val_loss_best_in_cycle:
                            val_loss_best_in_cycle = last_val_loss
                            val_loss_best_in_cycle_inner_opt = inner_opt_step
                            logger.info(
                                "val_loss improved (best in subnet cycle)",
                                subnet_cycle_index=_val_min_cycle_index,
                                val_loss_best_in_cycle=val_loss_best_in_cycle,
                                at_inner_opt=val_loss_best_in_cycle_inner_opt,
                            )

                except (FileNotFoundError, ConnectionError, TimeoutError, RuntimeError) as e:
                    error_msg = str(e).lower()
                    
                    # Make sure a RuntimeError is actually an HTTP/Network error before sleeping
                    is_network_error = (
                        _is_streaming_timeout_error(e)
                        or not isinstance(e, RuntimeError)
                        or "50" in error_msg
                    )
                    
                    if is_network_error:
                        logger.error(f"Dataloader network streaming error: {e}. Skipping remaining steps until next distribution phase.", exc_info=True)
                        logger.info("Sleeping until PhaseNames.distribute starts...")
                        wait_till(config, phase_name=PhaseNames.distribute)
                    
                        _net_sleep = _train_perf_float(config, "dataloader_network_extra_sleep_sec", 15.0)
                        if _net_sleep > 0:
                            time.sleep(_net_sleep)
                    
                        # Rebuild ONLY the dataloader to recover the network stream
                        logger.info("Rebuilding dataloader after network timeout...")
                        train_dataloader = get_dataloader(
                            config, rank=rank, world_size=config.task.exp.data.world_size, tokenizer=tokenizer
                        )
                        eval_dataloader = get_dataloader(
                            config,
                            rank=rank,
                            world_size=config.task.exp.data.world_size,
                            tokenizer=tokenizer,
                            train=False,
                        )
                        break
                    else:
                        # If it's a CUDA Out of Memory or shape mismatch, crash normally
                        raise
                except Exception as e:
                    if "server error" in str(e).lower() or "503" in str(e).lower():
                        logger.error(f"Dataloader HF server streaming error: {e}. Skipping remaining steps until next distribution phase.", exc_info=True)
                        logger.info("Sleeping until PhaseNames.distribute starts...")
                        wait_till(config, phase_name=PhaseNames.distribute)
                    
                        _net_sleep = _train_perf_float(config, "dataloader_network_extra_sleep_sec", 15.0)
                        if _net_sleep > 0:
                            time.sleep(_net_sleep)
                    
                        # Rebuild ONLY the dataloader to recover the network stream
                        logger.info("Rebuilding dataloader after network timeout...")
                        train_dataloader = get_dataloader(
                            config, rank=rank, world_size=config.task.exp.data.world_size, tokenizer=tokenizer
                        )
                        eval_dataloader = get_dataloader(
                            config,
                            rank=rank,
                            world_size=config.task.exp.data.world_size,
                            tokenizer=tokenizer,
                            train=False,
                        )
                        break
                    raise
                
                metrics = _miner_status_metrics() | val_metric
                if _val_min_cycle_index is not None and val_loss_best_in_cycle is not None:
                    metrics = metrics | {
                        "subnet_cycle_index": _val_min_cycle_index,
                        "val_loss_best_in_cycle": val_loss_best_in_cycle,
                        "val_loss_best_in_cycle_inner_opt": val_loss_best_in_cycle_inner_opt,
                    }

                metric_logger.log(metrics)

                logger.debug("metric_interval eval + CSV log finished", inner_opt_step=inner_opt_step)
                # dist.barrier(device_ids=[rank])

            # === save checkpoint ===
            if (
                is_inner_optimizer_step
                and config.ckpt.checkpoint_interval is not None
                and inner_opt_step % config.ckpt.checkpoint_interval == 0
            ):
                save_miner_training_checkpoint(
                    reason="interval",
                    config=config,
                    rank=rank,
                    wallet=wallet,
                    model=model,
                    inner_optimizer=inner_optimizer,
                    scheduler=scheduler,
                    inner_scaler=inner_scaler,
                    train_dataloader=train_dataloader,
                    expert_manager=expert_manager,
                    loss_batch=loss_batch,
                    inner_opt_step=inner_opt_step,
                    current_model_meta=current_model_meta,
                )
                # dist.barrier(device_ids=[rank])

            # === reload model (poll validator checkpoint infrequently — was every step) ===
            if is_inner_optimizer_step:
                poll_iv = max(1, _perf_interval(config, "checkpoint_poll_interval", 4))
                if inner_opt_step % poll_iv == 0:
                    logger.debug("(5) validator checkpoint poll", inner_opt_step=inner_opt_step)

                    scanned, newest_checkpoint = poll_best_checkpoint_if_dirs_changed(
                        primary_dir=config.ckpt.validator_checkpoint_path,
                        secondary_dir=config.ckpt.checkpoint_path,
                        resume=config.ckpt.resume_from_ckpt,
                        state=_ckpt_poll_state,
                        primary_mtime_only=_train_perf_attr(
                            config, "validator_checkpoint_poll_primary_mtime_only", True
                        ),
                    )
                    if not scanned:
                        pass
                    elif current_model_meta is None or (
                        newest_checkpoint is not None and newest_checkpoint > current_model_meta
                    ):
                        logger.info(
                            "Should reload model",
                            newest_checkpoint=newest_checkpoint,
                            current_model_meta=current_model_meta,
                        )
                        invalidate_validator_checkpoint_poll_state(_ckpt_poll_state)
                        free_cuda_models(
                            models=[model],
                            optimizers=[inner_optimizer],
                            devices=[device],
                            reset_dynamo=_train_used_torch_compile(config),
                        )
                        model = None
                        inner_optimizer = None
                        gc.collect()
                        if device.type == "cuda" and torch.cuda.is_available():
                            with torch.cuda.device(device):
                                torch.cuda.empty_cache()
                                torch.cuda.synchronize()
                        logger.info(
                            "restarting model",
                            current_model_meta=current_model_meta,
                            largest_avail_model=newest_checkpoint,
                        )
                        reload_attempts = max(1, int(_train_perf_attr(config, "reload_model_max_attempts", 5)))
                        reload_sleep = float(_train_perf_attr(config, "reload_model_retry_sleep_sec", 15.0))
                        reload_ok = False
                        last_reload_exc: BaseException | None = None
                        for r_attempt in range(1, reload_attempts + 1):
                            try:
                                (
                                    model,
                                    inner_optimizer,
                                    inner_scaler,
                                    scheduler,
                                    expert_manager,
                                    train_dataloader,
                                    eval_dataloader,
                                    current_model_meta,
                                ) = setup_training(
                                    config, rank, device, tokenizer, subtensor, wallet, current_model_meta
                                )
                                reload_ok = True
                                break
                            except Exception as re:
                                last_reload_exc = re
                                logger.error(
                                    "setup_training after validator reload failed",
                                    attempt=r_attempt,
                                    max_attempts=reload_attempts,
                                    error=str(re),
                                    exc_info=True,
                                )
                                gc.collect()
                                if device.type == "cuda" and torch.cuda.is_available():
                                    torch.cuda.empty_cache()
                                if r_attempt < reload_attempts:
                                    time.sleep(reload_sleep)
                        if not reload_ok:
                            logger.error(
                                "validator checkpoint reload exhausted attempts",
                                error=str(last_reload_exc) if last_reload_exc else None,
                            )
                            if _train_perf_attr(config, "restart_worker_after_reload_failure", True):
                                poller.stop()
                                metric_logger.close()
                                try:
                                    free_cuda_models(
                                        models=[eval_rref],
                                        devices=[device],
                                        reset_dynamo=_train_used_torch_compile(config),
                                    )
                                except Exception:
                                    pass
                                gc.collect()
                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()
                                wait_till(config, phase_name=PhaseNames.distribute)
                                _rec = _train_perf_float(config, "post_distribute_recovery_sleep_sec", 15.0)
                                if _rec > 0:
                                    time.sleep(_rec)
                                return train_worker(rank, world_size, config)
                            if last_reload_exc is not None:
                                raise last_reload_exc
                            raise RuntimeError("validator checkpoint reload failed")
                        inner_optimizer.zero_grad()
                    else:
                        logger.debug(
                            "No need to reload model",
                            newest_checkpoint=newest_checkpoint,
                            current_model_meta=current_model_meta,
                        )

            # === Clean up (end of inner-opt / grad-accum window) ===
            if is_inner_optimizer_step:
                loss_batch = torch.tensor(0, dtype=torch.float32, device=device)
                aux_loss_batch = torch.tensor(0, dtype=torch.float32, device=device)
                _maybe_aggressive_memory_cleanup(device, config)
                logger.debug(
                    "(6) clean up end of accum window",
                    micro_step=step,
                    inner_opt_step=inner_opt_step,
                )

        logger.info("used up train dataloader, rebuilding for next epoch")
        dl_retries = max(1, int(_train_perf_attr(config, "train_dataloader_rebuild_retries", 5)))
        dl_sleep = float(_train_perf_attr(config, "train_dataloader_rebuild_sleep_sec", 10.0))
        dl_ok = False
        last_dl_err: BaseException | None = None
        for d_attempt in range(1, dl_retries + 1):
            try:
                train_dataloader = get_dataloader(
                    config, rank=rank, world_size=config.task.exp.data.world_size, tokenizer=tokenizer
                )
                eval_dataloader = get_dataloader(
                    config,
                    rank=rank,
                    world_size=config.task.exp.data.world_size,
                    tokenizer=tokenizer,
                    train=False,
                )
                dl_ok = True
                break
            except Exception as de:
                last_dl_err = de
                logger.warning(
                    "train dataloader rebuild failed",
                    attempt=d_attempt,
                    max_attempts=dl_retries,
                    error=str(de),
                    exc_info=True,
                )
                if d_attempt < dl_retries:
                    time.sleep(dl_sleep)
        if not dl_ok:
            logger.error(
                "train dataloader rebuild exhausted; restarting worker",
                error=str(last_dl_err) if last_dl_err else None,
            )
            poller.stop()
            metric_logger.close()
            try:
                free_cuda_models(
                    models=[model, eval_rref],
                    optimizers=[inner_optimizer],
                    devices=[device],
                    reset_dynamo=_train_used_torch_compile(config),
                )
            except Exception:
                pass
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            wait_till(config, phase_name=PhaseNames.distribute)
            _sleep_post_distribute_recovery(config)
            return train_worker(rank, world_size, config)

    except KeyboardInterrupt:
        logger.warning("KeyboardInterrupt received, shutting down miner loop")
        poller.stop()
        metric_logger.close()
        free_cuda_models([model, eval_rref])
        torch.cuda.empty_cache()
        raise
    except Exception as e:
        if isinstance(e, FloatingPointError) and "non-finite loss persisted" in str(e).lower():
            logger.error(
                "Consecutive non-finite losses exceeded threshold. "
                "Waiting for distribute phase and restarting miner loop.",
                error=str(e),
                threshold=max_consecutive_non_finite_batches,
                exc_info=True,
            )
            poller.stop()
            metric_logger.close()
            free_cuda_models([model, eval_rref])
            torch.cuda.empty_cache()
            gc.collect()
            wait_till(config, phase_name=PhaseNames.distribute)
            _sleep_post_distribute_recovery(config)
            return train_worker(rank, world_size, config)

        if _is_streaming_timeout_error(e):
            logger.error(
                "Dataloader network streaming error during batch fetch. "
                "Waiting for distribute phase and restarting miner loop.",
                error=str(e),
                exc_info=True,
            )
            poller.stop()
            metric_logger.close()
            free_cuda_models([model, eval_rref])
            torch.cuda.empty_cache()
            gc.collect()
            wait_till(config, phase_name=PhaseNames.distribute)
            _sleep_post_distribute_recovery(config)
            return train_worker(rank, world_size, config)

        if _is_cuda_oom_error(e) and _train_perf_attr(config, "recover_cuda_oom_with_worker_restart", True):
            logger.error(
                "CUDA out-of-memory in training loop; clearing cache and restarting worker",
                exc_info=True,
            )
            poller.stop()
            metric_logger.close()
            try:
                free_cuda_models(
                    models=[model, eval_rref],
                    optimizers=[inner_optimizer],
                    devices=[device],
                    reset_dynamo=_train_used_torch_compile(config),
                )
            except Exception:
                pass
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            wait_till(config, phase_name=PhaseNames.distribute)
            _sleep_post_distribute_recovery(config)
            return train_worker(rank, world_size, config)

        if _train_perf_attr(config, "restart_worker_on_unhandled_training_error", True) and not isinstance(
            e, FloatingPointError
        ):
            logger.error(
                "Unhandled error in training loop; restarting worker after distribute wait",
                error=str(e),
                exc_info=True,
            )
            poller.stop()
            metric_logger.close()
            try:
                free_cuda_models(
                    models=[model, eval_rref],
                    optimizers=[inner_optimizer],
                    devices=[device],
                    reset_dynamo=_train_used_torch_compile(config),
                )
            except Exception:
                pass
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            wait_till(config, phase_name=PhaseNames.distribute)
            _sleep_post_distribute_recovery(config)
            return train_worker(rank, world_size, config)

        logger.error("Quit training", exc_info=True)
        poller.stop()
        # dist.destroy_process_group()
        torch.cuda.synchronize()
        metric_logger.close()

        if rank == 0:
            torch.save(model.state_dict(), "mycelia_final.pt")


def run_distributed_training() -> None:
    """
    Runs the distributed training process.

    Returns:
        None
    """
    args = parse_args()

    if args.debug:
        import logging
        logging.getLogger().setLevel(logging.DEBUG)
        logger.debug("Verbose debug logging enabled!")

    if args.path:
        config = MinerConfig.from_path(args.path, auto_update_config=args.auto_update_config)
    else:
        config = MinerConfig()

    if config.local_par.world_size > 1:
        mp.spawn(
            init_process,
            args=(config, config.local_par.world_size, train_worker),
            nprocs=config.local_par.world_size,
        )
    else:
        init_process(0, config, config.local_par.world_size, train_worker)


if __name__ == "__main__":
    run_distributed_training()
