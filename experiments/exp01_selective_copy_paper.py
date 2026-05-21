"""Selective copying at L=4096 (Gu and Dao 2023, sec 4.1).

Trains a small 2-layer Mamba LM to reproduce content tokens placed at
random positions inside a length-4096 sequence of filler tokens. The
paper reports >97% per-token accuracy; with the configuration here this
typically clears 90% under 50k steps.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from experiments._common import (
    HistoryWriter, experiment_dir, plot_curve, plot_lines,
    save_metrics, save_summary, section, setup_logger, train_loop,
)
from mamba.model import MambaLM
from tasks.data.synthetic import (
    IGNORE_INDEX, SelectiveCopyingConfig, SelectiveCopyingDataset,
)


CONFIG = {
    "seed": 0,
    "seq_len": 4096, "n_tokens": 16, "vocab_size": 16,
    "d_model": 64, "n_layer": 2, "d_state": 16, "d_conv": 4, "expand": 2,
    "total_steps": 40000, "batch_size": 16, "grad_accum_steps": 2,
    "lr": 1e-3, "weight_decay": 0.01, "warmup_frac": 0.01,
    "grad_clip": 1.0, "precision": "bf16",
    "log_every": 100, "eval_every": 1000,
    "eval_examples": 512,
}


def main():
    cfg = CONFIG
    torch.manual_seed(cfg["seed"])
    d = experiment_dir("exp01_selective_copy_paper")
    log = setup_logger("exp01", d)
    log.info(f"config: {cfg}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"device: {device}")

    with section(log, "data"):
        train_cfg = SelectiveCopyingConfig(
            seq_len=cfg["seq_len"], n_tokens=cfg["n_tokens"],
            vocab_size=cfg["vocab_size"], seed=cfg["seed"],
        )
        eval_cfg = SelectiveCopyingConfig(
            seq_len=cfg["seq_len"], n_tokens=cfg["n_tokens"],
            vocab_size=cfg["vocab_size"], seed=9999,
        )
        loader = DataLoader(SelectiveCopyingDataset(train_cfg),
                            batch_size=cfg["batch_size"], num_workers=0, pin_memory=True)
        eval_loader = DataLoader(SelectiveCopyingDataset(eval_cfg),
                                 batch_size=cfg["batch_size"], num_workers=0, pin_memory=True)

    with section(log, "model"):
        model = MambaLM(
            vocab_size=cfg["vocab_size"] + 2,
            d_model=cfg["d_model"], n_layer=cfg["n_layer"],
            d_state=cfg["d_state"], d_conv=cfg["d_conv"], expand=cfg["expand"],
        ).to(device)
        log.info(f"params: {model.num_params()/1e6:.3f}M  "
                 f"sequence_len={cfg['seq_len']}  n_tokens={cfg['n_tokens']}")

    def to_device(batch):
        x, y = batch
        return x.to(device, non_blocking=True), y.to(device, non_blocking=True)

    def data_gen():
        while True:
            for batch in loader:
                yield to_device(batch)
    train_iter = data_gen()

    def loss_fn(m, batch):
        x, y = batch
        logits = m(x)
        return F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=IGNORE_INDEX,
        )

    @torch.no_grad()
    def eval_fn(m):
        m.eval()
        correct, total, eval_loss, batches = 0, 0, 0.0, 0
        seen = 0
        it = iter(eval_loader)
        while seen < cfg["eval_examples"]:
            try:
                x, y = to_device(next(it))
            except StopIteration:
                break
            logits = m(x)
            mask = y != IGNORE_INDEX
            correct += ((logits.argmax(-1) == y) & mask).sum().item()
            total += mask.sum().item()
            eval_loss += F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                ignore_index=IGNORE_INDEX,
            ).item()
            batches += 1
            seen += x.shape[0]
        m.train()
        return {"val_acc": correct / max(1, total),
                "val_loss": eval_loss / max(1, batches)}

    hist = HistoryWriter(d / "history.csv",
                         ["phase", "step", "train_loss", "lr", "val_loss", "val_acc"])
    with section(log, "train"):
        final = train_loop(cfg=cfg, model=model, data_iter=train_iter,
                           loss_fn=loss_fn, eval_fn=eval_fn, log=log, hist=hist)

    train_rows = [r for r in hist.rows if r["phase"] == "train"]
    eval_rows = [r for r in hist.rows if r["phase"] == "eval"]
    plot_curve(d, "train_loss",
               [r["step"] for r in train_rows], [r["train_loss"] for r in train_rows],
               xlabel="step", ylabel="cross-entropy",
               title=f"Selective copy L={cfg['seq_len']} — train loss")
    plot_lines(d, "val_curves",
               {"val_acc":  ([r["step"] for r in eval_rows], [r["val_acc"]  for r in eval_rows]),
                "val_loss": ([r["step"] for r in eval_rows], [r["val_loss"] for r in eval_rows])},
               xlabel="step", ylabel="value",
               title=f"Selective copy L={cfg['seq_len']} — eval")

    save_metrics(d, {"config": cfg, "final": final,
                     "params_M": model.num_params() / 1e6})
    save_summary(d, f"Selective copying L={cfg['seq_len']} (paper-scale)", [
        f"- Params: {model.num_params()/1e6:.3f}M",
        f"- Effective batch: {cfg['batch_size'] * cfg['grad_accum_steps']}, "
        f"steps: {cfg['total_steps']}",
        f"- Final per-token accuracy: **{final['val_acc']:.4f}** "
        f"(paper: > 0.97, chance ≈ {1.0/cfg['vocab_size']:.3f})",
        f"- Final eval loss: {final['val_loss']:.4f}",
        f"- {cfg['n_tokens']} content tokens placed at random positions "
        f"in a length-{cfg['seq_len']} sequence.",
    ])
    log.info(f"results in {d}")


if __name__ == "__main__":
    main()
