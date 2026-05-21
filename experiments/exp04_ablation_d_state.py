"""Recurrent state width ablation.

Sweeps d_state in {4, 8, 16, 32, 64} on induction heads. The paper's
default is 16; this measures the sensitivity of the task to that choice.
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
    InductionHeadsConfig, InductionHeadsDataset, build_induction_heads_sequence,
)


CONFIG = {
    "seed": 0,
    "seq_len": 256, "vocab_size": 16,
    "d_model": 64, "n_layer": 2, "d_conv": 4, "expand": 2,
    "d_state_values": [4, 8, 16, 32, 64],
    "total_steps": 4000, "batch_size": 64,
    "lr": 3e-3, "weight_decay": 0.01, "warmup_frac": 0.02,
    "grad_clip": 1.0, "precision": "bf16",
    "log_every": 100, "eval_every": 500,
    "eval_examples": 384,
}


def _train_for_state(d_state, cfg, log, d_root, device):
    torch.manual_seed(cfg["seed"])
    data_cfg = InductionHeadsConfig(
        seq_len=cfg["seq_len"], vocab_size=cfg["vocab_size"], seed=cfg["seed"],
    )
    loader = DataLoader(InductionHeadsDataset(data_cfg),
                        batch_size=cfg["batch_size"], num_workers=0, pin_memory=True)

    model = MambaLM(
        vocab_size=cfg["vocab_size"] + 1,
        d_model=cfg["d_model"], n_layer=cfg["n_layer"],
        d_state=d_state, d_conv=cfg["d_conv"], expand=cfg["expand"],
    ).to(device)
    log.info(f"  d_state={d_state}  params={model.num_params()/1e6:.3f}M")

    def data_gen():
        while True:
            for s, t in loader:
                yield s.to(device, non_blocking=True), t.to(device, non_blocking=True)
    train_iter = data_gen()

    def loss_fn(m, batch):
        s, t = batch
        return F.cross_entropy(m(s)[:, -1, :], t)

    @torch.no_grad()
    def eval_fn(m):
        m.eval()
        gen = torch.Generator().manual_seed(9999)
        correct, total = 0, 0
        seen = 0
        while seen < cfg["eval_examples"]:
            b = min(cfg["batch_size"], cfg["eval_examples"] - seen)
            seqs, tgts = [], []
            for _ in range(b):
                ss, tt = build_induction_heads_sequence(cfg["seq_len"], cfg["vocab_size"], gen)
                seqs.append(ss); tgts.append(tt)
            x = torch.stack(seqs).to(device); y = torch.stack(tgts).to(device)
            preds = m(x)[:, -1, :].argmax(-1)
            correct += (preds == y).sum().item()
            total += b; seen += b
        m.train()
        return {"val_acc": correct / max(1, total)}

    hist = HistoryWriter(d_root / f"history_d_state_{d_state}.csv",
                         ["phase", "step", "train_loss", "lr", "val_acc"])
    final = train_loop(cfg=cfg, model=model, data_iter=train_iter,
                       loss_fn=loss_fn, eval_fn=eval_fn, log=log, hist=hist)
    n_params = model.num_params()
    del model
    torch.cuda.empty_cache()
    return final, hist, n_params


def main():
    cfg = CONFIG
    d = experiment_dir("exp04_ablation_d_state")
    log = setup_logger("exp04", d)
    log.info(f"config: {cfg}")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    results: dict[int, dict] = {}
    histories: dict[int, HistoryWriter] = {}
    for n in cfg["d_state_values"]:
        with section(log, f"d_state = {n}"):
            final, hist, n_params = _train_for_state(n, cfg, log, d, device)
            results[n] = {"val_acc": final["val_acc"], "params": n_params}
            histories[n] = hist

    series = {}
    for n, hist in histories.items():
        rows = [r for r in hist.rows if r["phase"] == "eval"]
        series[f"d_state={n}"] = ([r["step"] for r in rows], [r["val_acc"] for r in rows])
    plot_lines(d, "val_acc_over_training", series,
               xlabel="step", ylabel="accuracy",
               title="Induction heads — accuracy vs d_state")
    plot_bars(d, "final_acc_bar",
              [str(n) for n in cfg["d_state_values"]],
              [results[n]["val_acc"] for n in cfg["d_state_values"]],
              ylabel="final accuracy", title="Final accuracy vs d_state")

    save_metrics(d, {"config": cfg, "results": results})
    save_summary(d, "Ablation: recurrent state width d_state", [
        f"- Task: induction heads, L={cfg['seq_len']}.",
        "- Final accuracy by d_state:",
        *[f"  - d_state={n:>3}: **{results[n]['val_acc']:.4f}** "
          f"({results[n]['params']/1e3:.1f}k params)"
          for n in cfg["d_state_values"]],
        "",
        "Paper claim: a small d_state (≈16) is enough — the state is compressed",
        "but expressive enough for in-context lookup. We expect saturation near",
        "N = 16 and only mild improvements beyond.",
    ])
    log.info(f"results in {d}")


if __name__ == "__main__":
    main()
