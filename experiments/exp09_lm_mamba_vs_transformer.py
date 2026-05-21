"""Param-matched LM head-to-head on WikiText-103.

Trains a Mamba LM and a decoder-only Transformer LM with roughly matched
parameter counts on the same data for the same number of steps. The
Transformer uses a smaller LR than Mamba in our small-scale runs.
"""

from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from experiments._common import (
    HistoryWriter, build_optimizer, cosine_warmup_lr, experiment_dir,
    plot_lines, save_metrics, save_summary, section, setup_logger,
)
from mamba.model import MambaLM
from tasks.baselines import TransformerLM
from tasks.data.text import StreamingTextDataset, TextDataConfig


CONFIG = {
    "dataset_name": "Salesforce/wikitext",
    "dataset_config": "wikitext-103-raw-v1",
    "tokenizer_name": "gpt2",
    "vocab_size": 50257,
    "context_len": 1024,
    # Roughly param-matched. Transformer has more params per layer
    # because of the MLP, so it gets fewer layers.
    "mamba":       {"d_model": 320, "n_layer": 12, "d_state": 16, "lr": 6e-4},
    "transformer": {"d_model": 320, "n_layer": 6,  "n_head": 8,   "lr": 3e-4},
    "total_steps": 6000,
    "batch_size": 8, "grad_accum_steps": 2,    # effective 16
    "weight_decay": 0.1, "warmup_frac": 0.02,
    "grad_clip": 1.0, "precision": "bf16",
    "log_every": 50, "eval_every": 500,
    "n_val_batches": 40,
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


def _train_one(name, model, model_lr, cfg, log, hist, device):
    train_loader = _make_loader(cfg, split="train", seed=0)
    val_loader = _make_loader(cfg, split="validation", seed=1)

    opt = build_optimizer(model, model_lr, cfg["weight_decay"])
    use_amp = cfg["precision"] == "bf16" and torch.cuda.is_available()
    grad_accum = cfg["grad_accum_steps"]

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

    t0 = time.time()
    for step in range(cfg["total_steps"]):
        for g in opt.param_groups:
            g["lr"] = cosine_warmup_lr(step, cfg["total_steps"],
                                       model_lr, cfg["warmup_frac"])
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
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()

        if step % cfg["log_every"] == 0:
            ips = (step + 1) / max(time.time() - t0, 1e-9)
            lr = opt.param_groups[0]["lr"]
            log.info(f"  [{name}] step {step:5d}/{cfg['total_steps']}  "
                     f"loss={loss_acc:.4f}  lr={lr:.2e}  {ips:.2f} it/s")
            hist.write(phase="train", step=step, train_loss=loss_acc, lr=lr)

        if (step + 1) % cfg["eval_every"] == 0:
            vl, vp = evaluate()
            log.info(f"  [{name}] eval@{step+1}: val_loss={vl:.4f}  val_ppl={vp:.2f}")
            hist.write(phase="eval", step=step + 1, val_loss=vl, val_ppl=vp)

    vl, vp = evaluate()
    hist.write(phase="eval", step=cfg["total_steps"], val_loss=vl, val_ppl=vp)
    return {"val_loss": vl, "val_ppl": vp}


def main():
    cfg = CONFIG
    d = experiment_dir("exp09_lm_mamba_vs_transformer")
    log = setup_logger("exp09", d)
    log.info(f"config: {cfg}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"device: {device}")

    histories: dict[str, HistoryWriter] = {}
    results: dict[str, dict] = {}

    for variant, builder, model_cfg in [
        ("mamba", lambda mc: MambaLM(vocab_size=cfg["vocab_size"], d_model=mc["d_model"],
                                     n_layer=mc["n_layer"], d_state=mc["d_state"]), cfg["mamba"]),
        ("transformer", lambda mc: TransformerLM(vocab_size=cfg["vocab_size"], d_model=mc["d_model"],
                                                  n_layer=mc["n_layer"], n_head=mc["n_head"]), cfg["transformer"]),
    ]:
        with section(log, f"train {variant}"):
            torch.manual_seed(0)
            model = builder(model_cfg).to(device)
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            log.info(f"params: {n_params/1e6:.2f}M  lr={model_cfg['lr']}")
            hist = HistoryWriter(d / f"history_{variant}.csv",
                                 ["phase", "step", "train_loss", "lr", "val_loss", "val_ppl"])
            histories[variant] = hist
            r = _train_one(variant, model, model_cfg["lr"], cfg, log, hist, device)
            results[variant] = {**r, "params": n_params}
            del model
            torch.cuda.empty_cache()

    train_series, val_series, ppl_series = {}, {}, {}
    for variant, hist in histories.items():
        train_rows = [r for r in hist.rows if r["phase"] == "train"]
        eval_rows = [r for r in hist.rows if r["phase"] == "eval"]
        train_series[variant] = ([r["step"] for r in train_rows],
                                 [r["train_loss"] for r in train_rows])
        val_series[variant] = ([r["step"] for r in eval_rows],
                               [r["val_loss"] for r in eval_rows])
        ppl_series[variant] = ([r["step"] for r in eval_rows],
                               [r["val_ppl"] for r in eval_rows])
    plot_lines(d, "train_loss", train_series, xlabel="step", ylabel="train loss",
               title="WikiText-103: Mamba vs Transformer — train loss")
    plot_lines(d, "val_loss", val_series, xlabel="step", ylabel="val loss",
               title="WikiText-103: Mamba vs Transformer — val loss")
    plot_lines(d, "val_ppl", ppl_series, xlabel="step", ylabel="val perplexity",
               title="WikiText-103: Mamba vs Transformer — val perplexity",
               log_y=True)

    save_metrics(d, {"config": cfg, "results": results})
    save_summary(d, "WikiText-103 head-to-head: Mamba vs Transformer", [
        f"- Mamba: {results['mamba']['params']/1e6:.2f}M params, "
        f"d_model={cfg['mamba']['d_model']}, n_layer={cfg['mamba']['n_layer']}, "
        f"d_state={cfg['mamba']['d_state']}.",
        f"- Transformer: {results['transformer']['params']/1e6:.2f}M params, "
        f"d_model={cfg['transformer']['d_model']}, "
        f"n_layer={cfg['transformer']['n_layer']}, "
        f"n_head={cfg['transformer']['n_head']}.",
        f"- Both trained for {cfg['total_steps']} steps with effective batch "
        f"{cfg['batch_size']*cfg['grad_accum_steps']} at L={cfg['context_len']}.",
        "",
        f"- Mamba final val loss:        **{results['mamba']['val_loss']:.4f}** "
        f"(ppl {results['mamba']['val_ppl']:.2f}).",
        f"- Transformer final val loss:  **{results['transformer']['val_loss']:.4f}** "
        f"(ppl {results['transformer']['val_ppl']:.2f}).",
        "",
        "Numbers won't match the paper at this scale, but the curves let you",
        "compare the two architectures' learning dynamics head-to-head.",
    ])
    log.info(f"results in {d}")


if __name__ == "__main__":
    main()
