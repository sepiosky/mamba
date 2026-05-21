"""Shared helpers for the experiment scripts.

Each experiment writes results/<name>/{log.txt, history.csv, metrics.json,
summary.md, figures/}.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"


def experiment_dir(name: str) -> Path:
    d = RESULTS_DIR / name
    (d / "figures").mkdir(parents=True, exist_ok=True)
    return d


def setup_logger(name: str, d: Path) -> logging.Logger:
    """Logger that mirrors stdout to results/<name>/log.txt."""
    log = logging.getLogger(name)
    for h in list(log.handlers):
        log.removeHandler(h)
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname).1s | %(message)s",
                            datefmt="%H:%M:%S")

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.addHandler(ch)

    fh = logging.FileHandler(d / "log.txt", mode="w")
    fh.setFormatter(fmt)
    log.addHandler(fh)
    log.propagate = False
    return log


def save_metrics(d: Path, metrics: dict[str, Any]) -> None:
    with open(d / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)


def save_summary(d: Path, title: str, lines: list[str]) -> None:
    with open(d / "summary.md", "w") as f:
        f.write(f"# {title}\n\n")
        for line in lines:
            f.write(line + "\n")


class HistoryWriter:
    """Append-only CSV writer used to record per-step / per-eval rows."""

    def __init__(self, path: Path, columns: Iterable[str]):
        self.path = path
        self.columns = list(columns)
        with open(self.path, "w", newline="") as f:
            csv.writer(f).writerow(self.columns)
        self.rows: list[dict[str, Any]] = []

    def write(self, **row: Any) -> None:
        self.rows.append(row)
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow([row.get(c, "") for c in self.columns])

    def column(self, name: str) -> list:
        return [r.get(name) for r in self.rows if name in r]


def plot_curve(d: Path, name: str, xs, ys, *,
               xlabel: str = "step", ylabel: str = "value",
               title: str | None = None, log_x: bool = False, log_y: bool = False,
               marker: str = "o") -> Path:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(xs, ys, marker=marker)
    if log_x: ax.set_xscale("log")
    if log_y: ax.set_yscale("log")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    if title: ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = d / "figures" / f"{name}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def plot_lines(d: Path, name: str, series: dict[str, tuple], *,
               xlabel: str = "x", ylabel: str = "y",
               title: str | None = None, log_x: bool = False, log_y: bool = False) -> Path:
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, (xs, ys) in series.items():
        ax.plot(xs, ys, marker="o", label=label)
    if log_x: ax.set_xscale("log")
    if log_y: ax.set_yscale("log")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    if title: ax.set_title(title)
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = d / "figures" / f"{name}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def plot_bars(d: Path, name: str, labels: list[str], values: list[float], *,
              ylabel: str = "value", title: str | None = None) -> Path:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, values)
    ax.set_ylabel(ylabel)
    if title: ax.set_title(title)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    out = d / "figures" / f"{name}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


@contextmanager
def section(log: logging.Logger, name: str):
    t0 = time.time()
    log.info("=" * 60)
    log.info(name)
    log.info("=" * 60)
    yield
    log.info(f"({name} done in {time.time() - t0:.1f}s)")


# Training utilities. Kept here so each experiment script imports from one place.

def build_optimizer(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float,
    no_wd_keys: tuple[str, ...] = ("A_log", "dt_proj.bias", "D"),
) -> torch.optim.AdamW:
    """AdamW with weight decay skipped on the named parameters and on 1-D tensors."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in no_wd_keys) or p.ndim < 2:
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )


def cosine_warmup_lr(step: int, total: int, base_lr: float, warmup_frac: float) -> float:
    """Linear warmup for warmup_frac of total steps, then cosine decay to ~0."""
    warmup = max(1, int(total * warmup_frac))
    if step < warmup:
        return base_lr * step / warmup
    t = (step - warmup) / max(1, total - warmup)
    return 0.5 * base_lr * (1.0 + math.cos(math.pi * min(t, 1.0)))


def train_loop(
    *, cfg: dict, model, data_iter, loss_fn, eval_fn,
    log: logging.Logger, hist: HistoryWriter,
):
    """Training loop with cosine warmup, grad clip, optional grad accumulation,
    bf16 autocast on CUDA, and structured logging.

    cfg keys:
        total_steps, lr, weight_decay, warmup_frac, grad_clip, log_every,
        eval_every, precision, and optionally grad_accum_steps (default 1)
        and no_wd_keys.

    loss_fn(model, batch) -> scalar tensor
    eval_fn(model) -> dict[str, float]
    """
    opt = build_optimizer(
        model, cfg["lr"], cfg["weight_decay"],
        no_wd_keys=tuple(cfg.get("no_wd_keys", ("A_log", "dt_proj.bias", "D"))),
    )
    total = cfg["total_steps"]
    use_amp = cfg.get("precision", "bf16") == "bf16" and torch.cuda.is_available()
    grad_clip = cfg.get("grad_clip", 1.0)
    grad_accum = max(1, int(cfg.get("grad_accum_steps", 1)))

    last_metrics: dict[str, float] = {}
    model.train()
    t0 = time.time()
    for step in range(total):
        for g in opt.param_groups:
            g["lr"] = cosine_warmup_lr(step, total, cfg["lr"], cfg["warmup_frac"])

        opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        for _ in range(grad_accum):
            batch = next(data_iter)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = loss_fn(model, batch)
            (loss / grad_accum).backward()
            total_loss += loss.item() / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()

        if step % cfg["log_every"] == 0:
            ips = (step + 1) / max(time.time() - t0, 1e-9)
            lr = opt.param_groups[0]["lr"]
            log.info(f"step {step:6d}/{total}  loss={total_loss:.4f}  "
                     f"lr={lr:.2e}  {ips:.2f} it/s")
            hist.write(phase="train", step=step, train_loss=total_loss, lr=lr)

        if (step + 1) % cfg["eval_every"] == 0:
            last_metrics = eval_fn(model)
            log.info("  eval@" + str(step + 1) + ": " +
                     "  ".join(f"{k}={v:.4f}" for k, v in last_metrics.items()))
            hist.write(phase="eval", step=step + 1, **last_metrics)

    if not last_metrics:
        last_metrics = eval_fn(model)
        hist.write(phase="eval", step=total, **last_metrics)
    log.info("FINAL: " + "  ".join(f"{k}={v:.4f}" for k, v in last_metrics.items()))
    return last_metrics
