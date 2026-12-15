"""Fine-tuning loop for a sequence classifier (M3: claim-only transformer).

Plain PyTorch rather than ``transformers.Trainer`` so that the loop does not change with library
versions. ``torch`` is imported inside the functions: the rest of the package works without it.
"""

from __future__ import annotations

import copy
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from vi_fakeguard.metrics import macro_f1

LABELS = (0, 1, 2)


@dataclass(frozen=True)
class FinetuneConfig:
    epochs: int = 4
    lr: float = 2e-5
    batch_size: int = 32
    max_length: int = 128
    warmup_share: float = 0.1
    weight_decay: float = 0.01
    seed: int = 42
    # M3.1 Amendment 1: deterministic GPU kernels so that a re-run gives identical predictions.
    deterministic: bool = False


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed every generator; with ``deterministic``, also force deterministic kernels.

    Deterministic cuBLAS needs ``CUBLAS_WORKSPACE_CONFIG`` set before CUDA starts (the runner
    sets it).
    """
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    # M3.1 Amendment 2: an op without a deterministic kernel now stops the run instead of warning.
    torch.use_deterministic_algorithms(deterministic)


def seeded_model(make_model: Callable, cfg: FinetuneConfig):
    """Seed every generator, then build the model.

    The classification head of a pretrained encoder is initialised at random when the model is
    built, so the seed must be set before that, not only before training (M3.1 Amendment 3).
    """
    set_seed(cfg.seed, cfg.deterministic)
    return make_model()


def encode(tokenizer: Callable, inputs: Sequence, cfg: FinetuneConfig):
    """Tokenise a batch of claims, or of (claim, evidence) pairs.

    For pairs only the evidence is truncated, so the claim is always read in full (M4).
    """
    if inputs and isinstance(inputs[0], tuple):
        first, second = zip(*inputs, strict=True)
        return tokenizer(
            list(first),
            list(second),
            truncation="only_second",
            max_length=cfg.max_length,
            padding=True,
            return_tensors="pt",
        )
    return tokenizer(
        list(inputs),
        truncation=True,
        max_length=cfg.max_length,
        padding=True,
        return_tensors="pt",
    )


def _batches(n: int, size: int, order: Sequence[int] | None = None):
    order = list(order) if order is not None else list(range(n))
    for start in range(0, n, size):
        yield order[start : start + size]


def predict(
    model, tokenizer: Callable, texts: Sequence[str], cfg: FinetuneConfig, device
) -> list[int]:
    import torch

    model.eval()
    out: list[int] = []
    with torch.no_grad():
        for idx in _batches(len(texts), cfg.batch_size * 2):
            enc = encode(tokenizer, [texts[i] for i in idx], cfg).to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(**enc).logits
            out.extend(int(y) for y in logits.argmax(dim=-1).tolist())
    return out


def finetune(
    model,
    tokenizer: Callable,
    train: tuple[Sequence[str], Sequence[int]],
    dev: tuple[Sequence[str], Sequence[int]],
    cfg: FinetuneConfig,
    device,
) -> tuple[object, list[dict], list[int]]:
    """Train for ``cfg.epochs``; keep the weights of the epoch with the best dev macro-F1.

    Returns (model with the best weights loaded, per-epoch history, dev predictions of that epoch).
    A tie keeps the earlier epoch.
    """
    import torch
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import LambdaLR

    texts, labels = train
    set_seed(cfg.seed, cfg.deterministic)
    model.to(device)
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    groups = [
        {
            "params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)],
            "weight_decay": cfg.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if n.endswith(no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = AdamW(groups, lr=cfg.lr)
    steps = cfg.epochs * -(-len(texts) // cfg.batch_size)
    warmup = max(1, int(cfg.warmup_share * steps))
    scheduler = LambdaLR(
        optimizer,
        lambda s: (s + 1) / warmup if s < warmup else max(0.0, (steps - s) / (steps - warmup)),
    )
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    rng = random.Random(cfg.seed)
    best, history = None, []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        order = list(range(len(texts)))
        rng.shuffle(order)
        total = 0.0
        for idx in _batches(len(texts), cfg.batch_size, order):
            enc = encode(tokenizer, [texts[i] for i in idx], cfg).to(device)
            target = torch.tensor([labels[i] for i in idx], device=device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = torch.nn.functional.cross_entropy(model(**enc).logits, target)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += float(loss.detach()) * len(idx)
        dev_pred = predict(model, tokenizer, dev[0], cfg, device)
        score = macro_f1(dev[1], dev_pred, LABELS)
        history.append({"epoch": epoch, "train_loss": total / len(texts), "dev_macro_f1": score})
        if best is None or score > best[0]:
            best = (score, epoch, copy.deepcopy(model.state_dict()), dev_pred)
    model.load_state_dict(best[2])
    for row in history:
        row["selected"] = row["epoch"] == best[1]
    return model, history, best[3]
