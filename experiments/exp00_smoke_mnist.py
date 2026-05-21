"""Sequential MNIST smoke test.

A small MambaClassifier on MNIST flattened to a length-784 sequence of
pixel values. Used to confirm the data / model / train / eval pipeline
runs end to end. Reaches ~95% validation accuracy in a couple of epochs.
"""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from experiments._common import (
    HistoryWriter, build_optimizer, cosine_warmup_lr, experiment_dir,
    plot_curve, plot_lines, save_metrics, save_summary, section, setup_logger,
)
from mamba.classifier import MambaClassifier


CONFIG = {
    "seed": 0,
    "data_dir": "data/mnist",
    "d_model": 64, "n_layer": 2, "d_state": 16, "d_conv": 4, "expand": 2,
    "epochs": 2, "batch_size": 128, "lr": 3e-3, "weight_decay": 0.05,
    "warmup_frac": 0.05, "grad_clip": 1.0, "precision": "bf16",
    "num_workers": 2, "log_every": 100,
}


def _load_mnist(data_dir: str, train: bool):
    from torchvision import datasets, transforms

    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    return datasets.MNIST(data_dir, train=train, download=True, transform=tfm)


class _SequenceMNIST(Dataset):
    """Returns (sequence, label) where `sequence` is (784, 1) in row-major order."""

    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        img, label = self.base[i]
        return img.view(-1).unsqueeze(-1), label


def main():
    cfg = CONFIG
    torch.manual_seed(cfg["seed"])
    d = experiment_dir("exp00_smoke_mnist")
    log = setup_logger("exp00", d)
    log.info(f"config: {cfg}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"device: {device}")

    with section(log, "data"):
        train_ds = _SequenceMNIST(_load_mnist(cfg["data_dir"], train=True))
        val_ds = _SequenceMNIST(_load_mnist(cfg["data_dir"], train=False))
        train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                                  num_workers=cfg["num_workers"], pin_memory=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False,
                                num_workers=cfg["num_workers"], pin_memory=True)
        log.info(f"train={len(train_ds)} val={len(val_ds)}")

    with section(log, "model"):
        model = MambaClassifier(
            input_dim=1, d_model=cfg["d_model"], n_layer=cfg["n_layer"],
            n_classes=10, d_state=cfg["d_state"], d_conv=cfg["d_conv"], expand=cfg["expand"],
        ).to(device)
        log.info(f"params: {model.num_params()/1e6:.3f}M")

    opt = build_optimizer(model, cfg["lr"], cfg["weight_decay"])
    total_steps = cfg["epochs"] * len(train_loader)
    use_amp = cfg["precision"] == "bf16" and torch.cuda.is_available()
    hist = HistoryWriter(d / "history.csv",
                         ["phase", "step", "epoch", "train_loss", "lr", "val_loss", "val_acc"])

    def evaluate():
        model.eval()
        n, c, total_loss = 0, 0, 0.0
        with torch.no_grad():
            for seq, y in val_loader:
                seq, y = seq.to(device), y.to(device)
                logits = model(seq)
                total_loss += F.cross_entropy(logits, y, reduction="sum").item()
                c += (logits.argmax(-1) == y).sum().item()
                n += y.numel()
        model.train()
        return total_loss / n, c / n

    with section(log, "train"):
        step = 0
        t0 = time.time()
        for epoch in range(cfg["epochs"]):
            for seq, y in train_loader:
                seq, y = seq.to(device, non_blocking=True), y.to(device, non_blocking=True)
                for g in opt.param_groups:
                    g["lr"] = cosine_warmup_lr(step, total_steps, cfg["lr"], cfg["warmup_frac"])
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    loss = F.cross_entropy(model(seq), y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
                opt.step()

                if step % cfg["log_every"] == 0:
                    log.info(f"e{epoch} s{step:6d}/{total_steps}  loss={loss.item():.4f}  "
                             f"lr={opt.param_groups[0]['lr']:.2e}  "
                             f"{(step+1)/(time.time()-t0):.1f} it/s")
                    hist.write(phase="train", step=step, epoch=epoch,
                               train_loss=loss.item(), lr=opt.param_groups[0]["lr"])
                step += 1

            vl, va = evaluate()
            log.info(f"epoch {epoch} eval: val_loss={vl:.4f}  val_acc={va:.4f}")
            hist.write(phase="eval", step=step, epoch=epoch, val_loss=vl, val_acc=va)

    final_loss, final_acc = evaluate()
    log.info(f"FINAL: val_loss={final_loss:.4f}  val_acc={final_acc:.4f}")

    train_rows = [r for r in hist.rows if r["phase"] == "train"]
    eval_rows = [r for r in hist.rows if r["phase"] == "eval"]
    plot_curve(d, "train_loss",
               [r["step"] for r in train_rows], [r["train_loss"] for r in train_rows],
               xlabel="step", ylabel="train loss", title="Sequential MNIST train loss")
    plot_lines(d, "val_curves",
               {"val_loss": ([r["step"] for r in eval_rows], [r["val_loss"] for r in eval_rows]),
                "val_acc":  ([r["step"] for r in eval_rows], [r["val_acc"]  for r in eval_rows])},
               xlabel="step", ylabel="value", title="Sequential MNIST validation")

    save_metrics(d, {"config": cfg, "final_val_loss": final_loss, "final_val_acc": final_acc,
                     "params_M": model.num_params() / 1e6})
    save_summary(d, "Sequential MNIST", [
        f"- Params: {model.num_params()/1e6:.3f}M",
        f"- Sequence length: 784 (28x28 row-major pixels)",
        f"- Final validation accuracy: **{final_acc:.4f}**",
        f"- Final validation loss: {final_loss:.4f}",
    ])
    log.info(f"results in {d}")


if __name__ == "__main__":
    main()
