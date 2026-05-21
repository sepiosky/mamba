"""Scan kernel forward-latency benchmark.

Compares sequential_scan, parallel_scan_pytorch, and the fused Triton
kernel across sequence lengths from 256 to 16384. The sequential oracle
is skipped past L=2048 (it is too slow to be useful).
"""

from __future__ import annotations

import torch

from experiments._common import (
    HistoryWriter, experiment_dir, plot_lines,
    save_metrics, save_summary, section, setup_logger,
)
from mamba.scan import parallel_scan_pytorch, sequential_scan


CONFIG = {
    "B": 4, "D": 512, "N": 16,
    "L_list": [256, 512, 1024, 2048, 4096, 8192, 16384],
    "warmup": 3, "iters": 5,
    "skip_sequential_above": 2048,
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


def main():
    cfg = CONFIG
    d = experiment_dir("exp05_bench_scan_kernels")
    log = setup_logger("exp05", d)
    log.info(f"config: {cfg}")
    if not torch.cuda.is_available():
        log.error("CUDA unavailable — skipping.")
        return
    log.info(f"device: {torch.cuda.get_device_name(0)}")

    try:
        from mamba.scan_triton import triton_available, triton_selective_scan
        has_triton = triton_available()
    except ImportError:
        has_triton = False
    log.info(f"triton: {'available' if has_triton else 'NOT available'}")

    hist = HistoryWriter(d / "history.csv",
                         ["L", "sequential_ms", "parallel_pytorch_ms", "triton_ms",
                          "triton_speedup_vs_parallel"])

    with section(log, "benchmark"):
        device = "cuda"
        B, D, N = cfg["B"], cfg["D"], cfg["N"]
        for L in cfg["L_list"]:
            x = torch.randn(B, L, D, device=device)
            A = torch.rand(B, L, D, N, device=device) * 0.9 + 0.05
            Bb = torch.randn(B, L, D, N, device=device) * 0.1
            C = torch.randn(B, L, N, device=device) * 0.1

            seq_ms = float("nan")
            if L <= cfg["skip_sequential_above"]:
                seq_ms = 1000.0 * _cuda_time(
                    lambda: sequential_scan(x, A, Bb, C), warmup=1, iters=2,
                )

            par_ms = 1000.0 * _cuda_time(
                lambda: parallel_scan_pytorch(x, A, Bb, C),
                warmup=cfg["warmup"], iters=cfg["iters"],
            )

            tri_ms = float("nan")
            if has_triton:
                tri_ms = 1000.0 * _cuda_time(
                    lambda: triton_selective_scan(x, A, Bb, C),
                    warmup=cfg["warmup"], iters=cfg["iters"],
                )

            speedup = (par_ms / tri_ms) if (tri_ms == tri_ms and tri_ms > 0) else float("nan")
            log.info(f"  L={L:>5}  seq={seq_ms:8.3f}ms  par={par_ms:8.3f}ms  "
                     f"triton={tri_ms:8.3f}ms  triton speedup vs parallel: {speedup:.2f}x")
            hist.write(L=L, sequential_ms=seq_ms,
                       parallel_pytorch_ms=par_ms, triton_ms=tri_ms,
                       triton_speedup_vs_parallel=speedup)

    Ls = [r["L"] for r in hist.rows]
    series = {
        "sequential":       (Ls, [r["sequential_ms"] for r in hist.rows]),
        "parallel-pytorch": (Ls, [r["parallel_pytorch_ms"] for r in hist.rows]),
    }
    if has_triton:
        series["triton (fused)"] = (Ls, [r["triton_ms"] for r in hist.rows])

    cleaned = {}
    for k, (xs, ys) in series.items():
        pairs = [(x, y) for x, y in zip(xs, ys) if y == y]
        if pairs:
            cleaned[k] = ([p[0] for p in pairs], [p[1] for p in pairs])
    plot_lines(d, "scan_latency_vs_L", cleaned,
               xlabel="sequence length L", ylabel="latency (ms)",
               title=f"Scan-kernel forward latency  (B={cfg['B']}, D={cfg['D']}, N={cfg['N']})",
               log_x=True, log_y=True)

    speedups = [r["triton_speedup_vs_parallel"] for r in hist.rows
                if r["triton_speedup_vs_parallel"] == r["triton_speedup_vs_parallel"]]
    plot_lines(d, "triton_speedup_vs_L",
               {"speedup": (Ls[:len(speedups)], speedups)},
               xlabel="sequence length L", ylabel="triton / parallel-pytorch speedup",
               title="Triton kernel speedup over pure-PyTorch parallel scan",
               log_x=True)

    save_metrics(d, {"config": cfg, "rows": hist.rows, "triton_available": has_triton})

    if has_triton:
        last = hist.rows[-1]
        save_summary(d, "Scan-kernel benchmark", [
            f"- Shapes: B={cfg['B']}, D={cfg['D']}, N={cfg['N']}.",
            f"- Sequence lengths: {cfg['L_list']}.",
            f"- At L={last['L']}: triton **{last['triton_ms']:.2f}ms** vs "
            f"parallel-PyTorch {last['parallel_pytorch_ms']:.2f}ms → "
            f"**{last['triton_speedup_vs_parallel']:.2f}x** speedup.",
        ])
    else:
        save_summary(d, "Scan-kernel benchmark", [
            "- Triton kernel not available; only sequential and parallel-PyTorch rows recorded.",
        ])
    log.info(f"results in {d}")


if __name__ == "__main__":
    main()
