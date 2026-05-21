"""Mamba LM on WikiText-103.

Trains a ~30M parameter Mamba LM from scratch on WikiText-103 (~103M
training tokens) at context length 1024 with the GPT-2 BPE tokenizer.
"""

from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from experiments._common import (
    HistoryWriter, build_optimizer, cosine_warmup_lr, experiment_dir,
    plot_curve, plot_lines, save_metrics, save_summary, section, setup_logger,
)
from mamba.model import MambaLM
from tasks.data.text import StreamingTextDataset, TextDataConfig


CONFIG = {
    "dataset_name": "Salesforce/wikitext",
    "dataset_config": "wikitext-103-raw-v1",
    "tokenizer_name": "gpt2",
    "vocab_size": 50257,
    "context_len": 1024,
    "d_model": 384, "n_layer": 12, "d_state": 16, "d_conv": 4, "expand": 2,
    "total_steps": 8000,
    "batch_size": 8, "grad_accum_steps": 2,    # effective batch 16
    "lr": 6e-4, "weight_decay": 0.1, "warmup_frac": 0.02,
    "grad_clip": 1.0, "precision": "bf16",
    "log_every": 50, "eval_every": 500,
    "n_val_batches": 50,
    "num_workers": 0,
}


def _make_loader(cfg, split, seed):
    return DataLoader(
        StreamingTextDataset(TextDataConfig(
            dataset_name=cfg["dataset_name"],
            dataset_config=cfg["dataset_config"],
            split=split,
            tokenizer_name=cfg["tokenizer_name"],
            context_len=cfg["context_len"],
            seed=seed, streaming=True,
        )),
        batch_size=cfg["batch_size"], num_workers=cfg["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )


def main():
    cfg = CONFIG
    d = experiment_dir("exp08_lm_mamba_wikitext103")
    log = setup_logger("exp08", d)
    log.info(f"config: {cfg}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"device: {device}")

    with section(log, "data"):
        train_loader = _make_loader(cfg, split="train", seed=0)
        val_loader = _make_loader(cfg, split="validation", seed=1)

    with section(log, "model"):
        model = MambaLM(
            vocab_size=cfg["vocab_size"], d_model=cfg["d_model"],
            n_layer=cfg["n_layer"], d_state=cfg["d_state"],
            d_conv=cfg["d_conv"], expand=cfg["expand"],
        ).to(device)
        log.info(f"params: {model.num_params()/1e6:.2f}M  "
                 f"effective batch: {cfg['batch_size']*cfg['grad_accum_steps']}  "
                 f"tokens/step: {cfg['batch_size']*cfg['grad_accum_steps']*cfg['context_len']}")

    opt = build_optimizer(model, cfg["lr"], cfg["weight_decay"])
    use_amp = cfg["precision"] == "bf16" and torch.cuda.is_available()
    grad_accum = cfg["grad_accum_steps"]

    hist = HistoryWriter(d / "history.csv",
                         ["phase", "step", "train_loss", "lr", "val_loss", "val_ppl"])

    train_iter = iter(train_loader)

    @torch.no_grad()
    def evaluate():
        model.eval()
        total_loss = 0.0
        total_tokens = 0
        it = iter(val_loader)
        for _ in range(cfg["n_val_batches"]):
            try:
                inp, tgt = next(it)
            except StopIteration:
                break
            inp, tgt = inp.to(device), tgt.to(device)
            logits = model(inp)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="sum",
            )
            total_loss += loss.item()
            total_tokens += tgt.numel()
        model.train()
        avg = total_loss / max(1, total_tokens)
        return avg, math.exp(min(avg, 20.0))

    total_tokens = 0
    with section(log, "train"):
        t0 = time.time()
        for step in range(cfg["total_steps"]):
            for g in opt.param_groups:
                g["lr"] = cosine_warmup_lr(step, cfg["total_steps"],
                                           cfg["lr"], cfg["warmup_frac"])
            opt.zero_grad(set_to_none=True)
            loss_acc = 0.0
            for _ in range(grad_accum):
                try:
                    inp, tgt = next(train_iter)
                except StopIteration:
                    train_iter = iter(train_loader)
                    inp, tgt = next(train_iter)
                inp, tgt = inp.to(device, non_blocking=True), tgt.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    logits = model(inp)
                    loss = F.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1),
                    )
                (loss / grad_accum).backward()
                loss_acc += loss.item() / grad_accum
                total_tokens += inp.numel()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()

            if step % cfg["log_every"] == 0:
                ips = (step + 1) / max(time.time() - t0, 1e-9)
                tok_s = total_tokens / max(time.time() - t0, 1e-9)
                lr = opt.param_groups[0]["lr"]
                log.info(f"step {step:5d}/{cfg['total_steps']}  loss={loss_acc:.4f}  "
                         f"lr={lr:.2e}  {ips:.2f} it/s  {tok_s:.0f} tok/s")
                hist.write(phase="train", step=step, train_loss=loss_acc, lr=lr)

            if (step + 1) % cfg["eval_every"] == 0:
                vl, vp = evaluate()
                log.info(f"  eval@{step+1}: val_loss={vl:.4f}  val_ppl={vp:.2f}")
                hist.write(phase="eval", step=step + 1, val_loss=vl, val_ppl=vp)

        vl, vp = evaluate()
        log.info(f"FINAL: val_loss={vl:.4f}  val_ppl={vp:.2f}  "
                 f"total tokens seen: {total_tokens/1e6:.1f}M")
        hist.write(phase="eval", step=cfg["total_steps"], val_loss=vl, val_ppl=vp)

    train_rows = [r for r in hist.rows if r["phase"] == "train"]
    eval_rows = [r for r in hist.rows if r["phase"] == "eval"]
    plot_curve(d, "train_loss",
               [r["step"] for r in train_rows], [r["train_loss"] for r in train_rows],
               xlabel="step", ylabel="train loss",
               title="WikiText-103 — Mamba LM train loss")
    plot_lines(d, "val_curves",
               {"val_loss": ([r["step"] for r in eval_rows],
                             [r["val_loss"] for r in eval_rows]),
                "val_ppl":  ([r["step"] for r in eval_rows],
                             [r["val_ppl"] for r in eval_rows])},
               xlabel="step", ylabel="value",
               title="WikiText-103 — validation",
               log_y=True)

    save_metrics(d, {"config": cfg, "final_val_loss": vl, "final_val_ppl": vp,
                     "total_tokens_M": total_tokens / 1e6,
                     "params_M": model.num_params() / 1e6})
    save_summary(d, "WikiText-103 LM (Mamba, paper-style training)", [
        f"- Params: {model.num_params()/1e6:.2f}M",
        f"- Context length: {cfg['context_len']}, "
        f"effective batch: {cfg['batch_size']*cfg['grad_accum_steps']}",
        f"- Tokens seen: ~{total_tokens/1e6:.1f}M",
        f"- Final val loss: **{vl:.4f}**  (perplexity ≈ **{vp:.2f}**)",
        "",
        "Reference points: random model on a 50 K vocab has loss ≈ log(50257) ≈ 10.8",
        "(perplexity ~ 50 000). Small published LMs on WikiText-103 typically reach",
        "20-40 ppl with much more training.",
    ])
    log.info(f"results in {d}")


if __name__ == "__main__":
    main()
