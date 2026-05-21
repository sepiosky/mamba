"""Peak inference memory: Mamba vs Transformer.

Decodes a single sequence to length L from zero state and records the
peak GPU memory. The SSM state is constant-size in L; the Transformer
KV cache grows linearly.
"""

from __future__ import annotations

import torch

from experiments._common import (
    HistoryWriter, experiment_dir, plot_lines,
    save_metrics, save_summary, section, setup_logger,
)
from mamba.model import MambaLM
from tasks.baselines import TransformerLM


CONFIG = {
    "vocab_size": 1024,
    "d_model": 256,
    "n_layer": 6,
    "n_head": 8,
    "d_state": 16,
    "L_list": [512, 2048, 8192, 32768, 131072],
}


def _peak_mem_decode(model, L, device, dtype):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    zero = torch.zeros(1, dtype=torch.long, device=device)
    states = model.allocate_inference_cache(1, device=device, dtype=dtype)
    with torch.no_grad():
        for _ in range(L):
            _, states = model.step(zero, states)
    return torch.cuda.max_memory_allocated() / (1024 ** 2)


def main():
    cfg = CONFIG
    d = experiment_dir("exp07_bench_inference_memory")
    log = setup_logger("exp07", d)
    log.info(f"config: {cfg}")
    if not torch.cuda.is_available():
        log.error("CUDA unavailable — skipping.")
        return
    log.info(f"device: {torch.cuda.get_device_name(0)}")

    device = "cuda"
    dtype = torch.float32
    hist = HistoryWriter(d / "history.csv",
                         ["L", "mamba_mb", "transformer_mb", "ratio"])

    with section(log, "memory"):
        for L in cfg["L_list"]:
            log.info(f"  L={L}")
            mamba = MambaLM(vocab_size=cfg["vocab_size"], d_model=cfg["d_model"],
                            n_layer=cfg["n_layer"], d_state=cfg["d_state"]).to(device).eval()
            tx = TransformerLM(vocab_size=cfg["vocab_size"], d_model=cfg["d_model"],
                               n_layer=cfg["n_layer"], n_head=cfg["n_head"]).to(device).eval()
            m_mb = _peak_mem_decode(mamba, L, device, dtype)
            log.info(f"    Mamba peak: {m_mb:.1f} MB")
            t_mb = _peak_mem_decode(tx, L, device, dtype)
            log.info(f"    Tx peak:    {t_mb:.1f} MB")
            ratio = t_mb / max(m_mb, 1e-6)
            hist.write(L=L, mamba_mb=m_mb, transformer_mb=t_mb, ratio=ratio)
            del mamba, tx

    Ls = [r["L"] for r in hist.rows]
    plot_lines(d, "memory_vs_L",
               {"Mamba (MB)":       (Ls, [r["mamba_mb"]       for r in hist.rows]),
                "Transformer (MB)": (Ls, [r["transformer_mb"] for r in hist.rows])},
               xlabel="context length L", ylabel="peak GPU memory (MB)",
               title="Inference memory vs context length",
               log_x=True, log_y=True)
    plot_lines(d, "memory_ratio_vs_L",
               {"Transformer / Mamba": (Ls, [r["ratio"] for r in hist.rows])},
               xlabel="context length L", ylabel="memory ratio",
               title="Transformer / Mamba peak memory ratio", log_x=True)

    save_metrics(d, {"config": cfg, "rows": hist.rows})
    save_summary(d, "Inference memory: Mamba vs Transformer (paper §4.5)", [
        f"- Mamba: {cfg['n_layer']} layers × d_model={cfg['d_model']}, "
        f"d_state={cfg['d_state']}.",
        f"- Transformer: {cfg['n_layer']} layers × d_model={cfg['d_model']}, "
        f"n_head={cfg['n_head']}.",
        "- Peak GPU memory during decoding to L:",
        *[f"  - L={r['L']:>6}: Mamba={r['mamba_mb']:.1f} MB, "
          f"Tx={r['transformer_mb']:.1f} MB, ratio={r['ratio']:.2f}x"
          for r in hist.rows],
        "",
        "Mamba's recurrent state is independent of L, so its memory is flat as",
        "the context grows. The Transformer's KV cache grows linearly with L.",
    ])
    log.info(f"results in {d}")


if __name__ == "__main__":
    main()
