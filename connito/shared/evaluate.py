from __future__ import annotations

from contextlib import nullcontext

import torch

# Eval uses a different KV-cache / attention path than training; Dynamo on a
# compiled model would otherwise hit recompile_limit (see torch._dynamo warnings).
try:
    _dynamo_eval_ctx = torch._dynamo.disable
except AttributeError:  # very old torch
    def _dynamo_eval_ctx():  # type: ignore[misc]
        return nullcontext()
from torch import nn
from tqdm import tqdm

from connito.shared.app_logging import structlog

logger = structlog.getLogger(__name__)

tqdm(disable=True, total=0)


def evaluate_model(
    step: int,
    model: nn.Module,
    eval_dataloader,
    device: torch.device,
    max_eval_batches: int | None = 50,
    rank: int | None = None,
    model_precision: str | None = None,
) -> dict[str, float]:
    """
    Run a lightweight eval pass and return scalar metrics.

    Parameters
    ----------
    step : int
        Training step for logging context.
    model : nn.Module
        Fully-assembled model placed on the correct device.
    eval_dataloader :
        Iterable of evaluation batches (dicts of Tensors).
    device : torch.device
        Device to run evaluation on.
    max_eval_batches : Optional[int]
        Optional cap on the number of batches to evaluate.
    model_precision : Optional[str]
        ``model.precision`` from config (``fp16-mixed``, ``bf16-mixed``, etc.).
        When set, eval autocast matches training. When ``None`` (validator /
        legacy), uses BF16 on CUDA if supported else FP16.

    Returns
    -------
    Dict[str, float]
        e.g., {"val_loss": 2.345}
    """
    model.to(device)
    model.eval()
    loss_sum: float = 0.0
    aux_loss_sum: float = 0.0
    non_blocking = device.type == "cuda"
    batch_step = -1
    with torch.inference_mode(), _dynamo_eval_ctx():
        for batch_step, batch in enumerate(iterable=eval_dataloader):
            device_batch = {}
            for key in batch.keys():
                device_batch[key] = batch[key].to(device, non_blocking=non_blocking)

            if device_batch.get("attention_mask") is None and "input_ids" in device_batch:
                device_batch["attention_mask"] = torch.ones_like(device_batch["input_ids"])

            autocast_device = "cuda" if device.type == "cuda" else "cpu"
            use_amp: bool
            eval_dtype: torch.dtype
            if model_precision is None:
                use_amp = device.type == "cuda"
                eval_dtype = (
                    torch.bfloat16
                    if use_amp and torch.cuda.is_bf16_supported()
                    else torch.float16
                )
            elif model_precision == "bf16-mixed":
                use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
                eval_dtype = torch.bfloat16 if use_amp else torch.float16
            elif model_precision == "fp16-mixed":
                use_amp = device.type == "cuda"
                eval_dtype = torch.float16
            else:
                use_amp = False
                eval_dtype = torch.float32

            amp_ctx = (
                torch.amp.autocast(autocast_device, dtype=eval_dtype)
                if use_amp
                else nullcontext()
            )
            with amp_ctx:
                outputs = model(**device_batch)

                if not torch.isnan(outputs.loss):
                    loss_sum += float(outputs.loss.item())

                aux_loss_sum += (
                    float(outputs.aux_loss.item())
                    if hasattr(outputs, "aux_loss") and outputs.aux_loss is not None
                    else 0
                )

            del device_batch, outputs

            if max_eval_batches is not None and batch_step >= max_eval_batches:
                break

        logger.debug(
            "eval loss",
            loss_sum=round(loss_sum, 4),
            aux_loss_sum=round(aux_loss_sum, 4),
            batches=batch_step,
            step=step,
        )
    
    # Avoid zero division if dataloader was empty (batch_step stays -1)
    total_batches = max(1, batch_step + 1)
    return {"val_loss": (loss_sum - aux_loss_sum) / total_batches, "val_aux_loss": aux_loss_sum / total_batches}
