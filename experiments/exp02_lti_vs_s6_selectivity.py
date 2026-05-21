"""Selectivity ablation on selective copying.

Trains two variants of the same model on selective copying at L=1024:
an LTI SSM (B, C, delta are static parameters) and the standard S6
(input-dependent B, C, delta). The LTI variant cannot filter filler
tokens and stays near chance; S6 solves the task.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from experiments._common import (
    HistoryWriter, experiment_dir, plot_bars, plot_lines,
    save_metrics, save_summary, section, setup_logger, train_loop,
)
from mamba.model import MambaLM
from tasks.data.synthetic import (
    IGNORE_INDEX, SelectiveCopyingConfig, SelectiveCopyingDataset,
)


CONFIG = {
    "seed": 0,
    "seq_len": 1024, "n_tokens": 16, "vocab_size": 16,
    "d_model": 64, "n_layer": 2, "d_state": 16, "d_conv": 4, "expand": 2,
    "total_steps": 10000, "batch_size": 32, "grad_accum_steps": 1,
    "lr": 1e-3, "weight_decay": 0.01, "warmup_frac": 0.01,
    "grad_clip": 1.0, "precision": "bf16",
    "log_every": 100, "eval_every": 500,
    "eval_examples": 384,
}


def _train_variant(name: str, lti: bool, cfg, log, d, device) -> tuple[dict, HistoryWriter]:
    torch.manual_seed(cfg["seed"])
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

    model = MambaLM(
        vocab_size=cfg["vocab_size"] + 2,
        d_model=cfg["d_model"], n_layer=cfg["n_layer"],
        d_state=cfg["d_state"], d_conv=cfg["d_conv"], expand=cfg["expand"],
        lti=lti,
    ).to(device)
    log.info(f"  variant={name}  lti={lti}  params={model.num_params()/1e6:.3f}M")

    def to_device(batch):
        x, y = batch
        return x.to(device, non_blocking=True), y.to(device, non_blocking=True)

    def data_gen():
        while True:
            for b in loader:
                yield to_device(b)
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
        correct, total = 0, 0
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
            seen += x.shape[0]
        m.train()
        return {"val_acc": correct / max(1, total)}

    hist = HistoryWriter(d / f"history_{name}.csv",
                         ["phase", "step", "train_loss", "lr", "val_acc"])
    final = train_loop(cfg=cfg, model=model, data_iter=train_iter,
                       loss_fn=loss_fn, eval_fn=eval_fn, log=log, hist=hist)
    del model
    torch.cuda.empty_cache()
    return final, hist


def main():
    cfg = CONFIG
    d = experiment_dir("exp02_lti_vs_s6_selectivity")
    log = setup_logger("exp02", d)
    log.info(f"config: {cfg}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"device: {device}")

    results: dict[str, dict] = {}
    histories: dict[str, HistoryWriter] = {}
    for name, lti in [("lti", True), ("s6", False)]:
        with section(log, f"variant: {name}"):
            final, hist = _train_variant(name, lti, cfg, log, d, device)
            results[name] = final
            histories[name] = hist

    series = {}
    for name, hist in histories.items():
        rows = [r for r in hist.rows if r["phase"] == "eval"]
        series[name] = ([r["step"] for r in rows], [r["val_acc"] for r in rows])
    plot_lines(d, "val_acc_over_training", series,
               xlabel="step", ylabel="copy accuracy",
               title=f"Selective copy L={cfg['seq_len']} — LTI vs S6")
    plot_bars(d, "final_accuracy",
              ["LTI (no selectivity)", "Selective (S6)"],
              [results["lti"]["val_acc"], results["s6"]["val_acc"]],
              ylabel="final per-token accuracy",
              title=f"Selective copy L={cfg['seq_len']} — final accuracy")

    save_metrics(d, {"config": cfg, "results": results})
    save_summary(d, "Selectivity ablation: LTI vs S6", [
        f"- Task: selective copying at L={cfg['seq_len']}.",
        f"- LTI (no input-dependent B/C/Δ):  **{results['lti']['val_acc']:.4f}**",
        f"- S6 (Mamba):                       **{results['s6']['val_acc']:.4f}**",
        f"- Chance: {1.0/cfg['vocab_size']:.3f}",
        "",
        "Interpretation: LTI applies the same discretization to every position",
        "and therefore cannot selectively integrate content tokens vs filler.",
        "S6's input-dependent (B, C, Δ) is exactly what makes the task tractable —",
        "this is the paper's core motivation for selectivity.",
    ])
    log.info(f"results in {d}")


if __name__ == "__main__":
    main()
