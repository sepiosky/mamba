"""Generation throughput: Mamba step vs Transformer step.

Measures per-token decode latency after L tokens of context for the two
architectures. Mamba's step is O(1) in L; Transformer attention reads
its KV cache so its step grows with L.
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
    "L_list": [128, 512, 2048, 8192, 32768],
    "warmup": 5, "iters": 20,
}


def _cuda_time(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters / 1000.0


def _warm_to_length(model, length, device, dtype, log):
    states = model.allocate_inference_cache(1, device=device, dtype=dtype)
    if length == 0:
        return states
    zero = torch.zeros(1, dtype=torch.long, device=device)
    log_step = max(1, length // 10)
    for i in range(length):
        _, states = model.step(zero, states)
        if (i + 1) % log_step == 0:
            log.info(f"    warmed {i+1}/{length}")
    return states


def main():
    cfg = CONFIG
    d = experiment_dir("exp06_bench_inference_throughput")
    log = setup_logger("exp06", d)
    log.info(f"config: {cfg}")
    if not torch.cuda.is_available():
        log.error("CUDA unavailable — skipping.")
        return
    log.info(f"device: {torch.cuda.get_device_name(0)}")

    device = "cuda"
    dtype = torch.float32
    mamba = MambaLM(vocab_size=cfg["vocab_size"], d_model=cfg["d_model"],
                    n_layer=cfg["n_layer"], d_state=cfg["d_state"]).to(device).eval()
    tx = TransformerLM(vocab_size=cfg["vocab_size"], d_model=cfg["d_model"],
                       n_layer=cfg["n_layer"], n_head=cfg["n_head"]).to(device).eval()
    log.info(f"Mamba params: {mamba.num_params()/1e6:.2f}M  "
             f"Transformer params: {tx.num_params()/1e6:.2f}M")

    hist = HistoryWriter(d / "history.csv",
                         ["L", "mamba_us", "transformer_us", "speedup"])

    with section(log, "throughput"):
        with torch.no_grad():
            zero = torch.zeros(1, dtype=torch.long, device=device)
            for L in cfg["L_list"]:
                log.info(f"  L={L}: warming caches")
                m_state = _warm_to_length(mamba, L, device, dtype, log)
                t_state = _warm_to_length(tx, L, device, dtype, log)

                def mamba_step(): _, _ = mamba.step(zero, m_state)
                def tx_step():    _, _ = tx.step(zero, t_state)

                m_us = 1e6 * _cuda_time(mamba_step, cfg["warmup"], cfg["iters"])
                t_us = 1e6 * _cuda_time(tx_step,    cfg["warmup"], cfg["iters"])
                speedup = t_us / max(m_us, 1e-9)
                log.info(f"  L={L:>6}  Mamba={m_us:7.1f}us  Tx={t_us:7.1f}us  "
                         f"speedup={speedup:.2f}x")
                hist.write(L=L, mamba_us=m_us, transformer_us=t_us, speedup=speedup)

    Ls = [r["L"] for r in hist.rows]
    plot_lines(d, "step_latency_vs_L",
               {"Mamba step (us)":       (Ls, [r["mamba_us"]       for r in hist.rows]),
                "Transformer step (us)": (Ls, [r["transformer_us"] for r in hist.rows])},
               xlabel="context length L", ylabel="per-token latency (us)",
               title="Decoding latency vs context length",
               log_x=True, log_y=True)
    plot_lines(d, "mamba_speedup_vs_L",
               {"Mamba / Transformer": (Ls, [r["speedup"] for r in hist.rows])},
               xlabel="context length L", ylabel="speedup (×)",
               title="Mamba throughput speedup over Transformer", log_x=True)

    save_metrics(d, {"config": cfg, "rows": hist.rows,
                     "mamba_params": mamba.num_params(),
                     "transformer_params": tx.num_params()})
    save_summary(d, "Generation throughput: Mamba vs Transformer (paper §4.5)", [
        f"- Mamba: {mamba.num_params()/1e6:.2f}M params, d_model={cfg['d_model']}, "
        f"n_layer={cfg['n_layer']}, d_state={cfg['d_state']}",
        f"- Transformer: {tx.num_params()/1e6:.2f}M params, same d_model/n_layer, "
        f"n_head={cfg['n_head']}",
        "- Per-token decoding latency by context length:",
        *[f"  - L={r['L']:>6}: Mamba={r['mamba_us']:.1f}us, Tx={r['transformer_us']:.1f}us, "
          f"speedup={r['speedup']:.2f}x"
          for r in hist.rows],
    ])
    log.info(f"results in {d}")


if __name__ == "__main__":
    main()
