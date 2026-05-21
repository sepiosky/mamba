"""Induction-heads length extrapolation (Gu and Dao 2023, sec 4.2).

Trains at L=256, evaluates at L in {256, 1k, 4k, 16k, 64k, 256k}.
Mamba's recurrent state is bounded, so accuracy holds far past the
training length.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from experiments._common import (
    HistoryWriter, experiment_dir, plot_bars, plot_curve, plot_lines,
    save_metrics, save_summary, section, setup_logger, train_loop,
)
from mamba.model import MambaLM
from tasks.data.synthetic import (
    InductionHeadsConfig, InductionHeadsDataset, build_induction_heads_sequence,
)


CONFIG = {
    "seed": 0,
    "train_seq_len": 256, "vocab_size": 16,
    "d_model": 64, "n_layer": 2, "d_state": 16, "d_conv": 4, "expand": 2,
    "total_steps": 10000, "batch_size": 64,
    "lr": 3e-3, "weight_decay": 0.01, "warmup_frac": 0.02,
    "grad_clip": 1.0, "precision": "bf16",
    "log_every": 100, "eval_every": 500,
    "eval_lengths": [256, 1024, 4096, 16384, 65536, 262144],
    "eval_examples_per_length": 128,
    "eval_batch_long": 4,        # smaller batches for very long sequences
}


def main():
    cfg = CONFIG
    torch.manual_seed(cfg["seed"])
    d = experiment_dir("exp03_induction_heads_extrap")
    log = setup_logger("exp03", d)
    log.info(f"config: {cfg}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"device: {device}")

    data_cfg = InductionHeadsConfig(
        seq_len=cfg["train_seq_len"], vocab_size=cfg["vocab_size"], seed=cfg["seed"],
    )
    loader = DataLoader(InductionHeadsDataset(data_cfg),
                        batch_size=cfg["batch_size"], num_workers=0, pin_memory=True)

    with section(log, "model"):
        model = MambaLM(
            vocab_size=cfg["vocab_size"] + 1,
            d_model=cfg["d_model"], n_layer=cfg["n_layer"],
            d_state=cfg["d_state"], d_conv=cfg["d_conv"], expand=cfg["expand"],
        ).to(device)
        log.info(f"params: {model.num_params()/1e6:.3f}M  "
                 f"train_L={cfg['train_seq_len']}")

    def data_gen():
        while True:
            for s, t in loader:
                yield s.to(device, non_blocking=True), t.to(device, non_blocking=True)
    train_iter = data_gen()

    def loss_fn(m, batch):
        s, t = batch
        return F.cross_entropy(m(s)[:, -1, :], t)

    @torch.no_grad()
    def _eval_at_length(m, L: int, n: int, batch: int):
        gen = torch.Generator().manual_seed(9999 + L)
        correct, total = 0, 0
        while total < n:
            b = min(batch, n - total)
            seqs, tgts = [], []
            for _ in range(b):
                s, t = build_induction_heads_sequence(L, cfg["vocab_size"], gen)
                seqs.append(s); tgts.append(t)
            x = torch.stack(seqs).to(device); y = torch.stack(tgts).to(device)
            preds = m(x)[:, -1, :].argmax(-1)
            correct += (preds == y).sum().item()
            total += b
        return correct / max(1, total)

    def eval_fn(m):
        m.eval()
        results = {}
        for L in cfg["eval_lengths"]:
            # Reduce batch for the very long evaluations to stay within VRAM.
            b = cfg["batch_size"] if L <= 4096 else cfg["eval_batch_long"]
            acc = _eval_at_length(m, L, cfg["eval_examples_per_length"], b)
            results[f"acc_L{L}"] = acc
        m.train()
        return results

    hist_cols = ["phase", "step", "train_loss", "lr"] + \
                [f"acc_L{L}" for L in cfg["eval_lengths"]]
    hist = HistoryWriter(d / "history.csv", hist_cols)

    with section(log, "train"):
        final = train_loop(cfg=cfg, model=model, data_iter=train_iter,
                           loss_fn=loss_fn, eval_fn=eval_fn, log=log, hist=hist)

    train_rows = [r for r in hist.rows if r["phase"] == "train"]
    eval_rows = [r for r in hist.rows if r["phase"] == "eval"]
    plot_curve(d, "train_loss",
               [r["step"] for r in train_rows], [r["train_loss"] for r in train_rows],
               xlabel="step", ylabel="loss", title="Induction heads — train loss")

    plot_lines(d, "acc_over_training",
               {f"L={L}": ([r["step"] for r in eval_rows],
                           [r.get(f"acc_L{L}", 0.0) for r in eval_rows])
                for L in cfg["eval_lengths"]},
               xlabel="train step", ylabel="accuracy",
               title="Induction heads — accuracy at each eval length, by train step")

    finals = [final[f"acc_L{L}"] for L in cfg["eval_lengths"]]
    plot_curve(d, "extrapolation",
               cfg["eval_lengths"], finals,
               xlabel="evaluation sequence length", ylabel="accuracy",
               title=f"Length extrapolation (trained at L={cfg['train_seq_len']})",
               log_x=True)
    plot_bars(d, "extrapolation_bar",
              [str(L) for L in cfg["eval_lengths"]], finals,
              ylabel="accuracy", title="Final accuracy by eval length")

    save_metrics(d, {"config": cfg, "final": final, "params_M": model.num_params() / 1e6})

    extrapolation_factor = cfg["eval_lengths"][-1] / cfg["train_seq_len"]
    save_summary(d, "Induction heads — length extrapolation (paper §4.2)", [
        f"- Params: {model.num_params()/1e6:.3f}M",
        f"- Trained at L = {cfg['train_seq_len']}; "
        f"evaluated at L ∈ {cfg['eval_lengths']}",
        f"- Longest eval is {extrapolation_factor:.0f}× the training length.",
        "- Final accuracy by length:",
        *[f"  - L={L:>6}: **{final[f'acc_L{L}']:.4f}**" for L in cfg["eval_lengths"]],
    ])
    log.info(f"results in {d}")


if __name__ == "__main__":
    main()
