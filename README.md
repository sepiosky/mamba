# Mamba, reimplemented

A from-scratch PyTorch implementation of **Mamba** (Gu and Dao, 2023,
[arXiv:2312.00752](https://arxiv.org/abs/2312.00752)), built up
component by component with tests and a set of experiments that
reproduce the paper's core claims at single-GPU scale.

The goal is a clean, readable codebase, not a competitive kernel: the
selective scan has a sequential reference, a parallel pure-PyTorch
implementation, and a fused Triton forward kernel. We do **not** depend
on the `mamba-ssm` package.


## What is here

```
mamba/             # the model package
  ssm.py             # LTI reference SSM (correctness oracle)
  hippo.py           # diagonal HiPPO-LegS init
  discretize.py      # ZOH with the phi-stability fix
  scan.py            # sequential + Hillis-Steele parallel scans
  scan_triton.py     # fused forward Triton kernel
  selective_ssm.py   # S6: input-dependent B, C, delta
  block.py           # MambaBlock, MambaResidualBlock, RMSNorm
  model.py           # MambaLM (autoregressive)
  classifier.py      # MambaClassifier (sequence -> label)

tasks/             # supporting datasets and baselines
  baselines.py       # decoder-only Transformer (with KV-cache step)
  data/synthetic.py  # selective copying + induction heads datasets
  data/text.py       # streaming HF text dataset, packed contexts

experiments/       # the experimental runs (one script per experiment)
  _common.py         # logger, plot helpers, AdamW + cosine LR, train loop
  exp00..exp09       # see "Experiments" below

scripts/
  run_all_experiments.sh  # sequential runner
  run_parallel.sh         # two-pane parallel runner (needs >=40 GB GPU)
  build_index.py          # regenerate results/INDEX.md

tests/             # pytest, mirrors mamba/
docs/              # architecture spec and condensed paper notes
```


## Implementation highlights

- **Two equivalent SSM forwards (`mamba/ssm.py`).** The LTI reference has
  a recurrent forward and an FFT-based convolutional forward. The unit
  test checks they agree on random inputs to ~1e-5 — that's the sanity
  check that ZOH and the kernel `K[d, t] = sum_n C_n * A_bar[d,n]^t * B_bar[d,n]`
  are mutually consistent.

- **Numerically safe `phi(z) = (exp(z) - 1) / z` (`mamba/discretize.py`).**
  Uses `torch.expm1` in the bulk regime and a 3-term Taylor expansion
  below `|z| = 1e-4`, with the dropped branch guarded so autograd
  doesn't see `0/0`.

- **Two correctness-equivalent scans (`mamba/scan.py`).**
  - `sequential_scan` is a Python loop, used as the oracle.
  - `parallel_scan_pytorch` is a Hillis-Steele scan; chosen over Blelloch
    because in pure PyTorch both compile to the same broadcast ops and
    Hillis-Steele is half the code.

- **Triton fused forward kernel (`mamba/scan_triton.py`).**
  Each program handles one `(batch, channel-block)` tile and walks the
  time axis sequentially with the state in registers. Avoids
  materializing the full `(B, L, D, N)` h-trajectory. The autograd
  wrapper has a pure-PyTorch backward (re-runs the parallel scan under
  autograd), which is correct but doesn't speed training up over the
  PyTorch path.

- **Stateful inference (`MambaBlock.step`, `MambaLM.step`).** The block
  and the LM both expose a one-token step that maintains an SSM state
  `(B, d_inner, N)` and a depthwise-conv state `(B, d_inner, d_conv - 1)`.
  Step-by-step decoding matches `forward()` on the same prefix to
  ~1e-4 (see `tests/test_stateful_step.py`).

- **Selectivity switch (`SelectiveSSM(..., lti=True)`).** Replaces the
  `x_proj` and `dt_proj` modules with static parameters for B, C, delta,
  collapsing S6 back to an LTI SSM. Used in the selectivity ablation.

Architecture conventions (parameter shapes, init scheme, recipe values)
are documented in [`docs/architecture.md`](docs/architecture.md);
[`docs/paper-notes.md`](docs/paper-notes.md) is a one-page cheatsheet.


## Experiments

Ten scripts under `experiments/`. Each one writes its own results to
`results/<name>/`:

- `log.txt` — full run log mirrored from stdout
- `history.csv` — per-step training rows and per-eval rows
- `metrics.json` — final numbers and the config used
- `summary.md` — human-readable headline
- `figures/*.png` — matplotlib plots

A top-level `results/INDEX.md` is regenerated after each experiment.

| # | Script | What it shows | Approx. time |
|---|---|---|---|
| 00 | `exp00_smoke_mnist` | Sequential MNIST sanity run (~95% val acc) | ~5 min |
| 01 | `exp01_selective_copy_paper` | Selective copying at L=4096 (paper sec 4.1) | ~60-90 min |
| 02 | `exp02_lti_vs_s6_selectivity` | LTI baseline vs S6 on selective copying | ~30 min |
| 03 | `exp03_induction_heads_extrap` | Train at L=256, eval out to L=256k (paper sec 4.2) | ~30 min |
| 04 | `exp04_ablation_d_state` | State width sweep `d_state in {4, 8, 16, 32, 64}` | ~25 min |
| 05 | `exp05_bench_scan_kernels` | Forward latency: sequential vs pure-PyTorch vs Triton | ~5 min |
| 06 | `exp06_bench_inference_throughput` | Mamba step vs Transformer step, up to L=32k | ~15 min |
| 07 | `exp07_bench_inference_memory` | Peak inference memory up to L=128k (paper sec 4.5) | ~20 min |
| 08 | `exp08_lm_mamba_wikitext103` | ~30M Mamba LM on WikiText-103 from scratch | ~60-90 min |
| 09 | `exp09_lm_mamba_vs_transformer` | Param-matched Mamba vs Transformer LM | ~75-100 min |

Times estimated on an RTX 6000 Ada (48 GB).


## Reproducing the results

### Setup

```bash
pip install -e ".[triton]"
pip install -e ".[dev]"
```

Required: Python 3.11+, PyTorch 2.2+, a CUDA-capable GPU for everything
beyond exp00. The benchmarks need >=8 GB; the WikiText-103 LM runs are
sized for ~12-18 GB; everything fits comfortably on 40 GB.

### Run the unit tests

```bash
pytest -q
```

24 tests cover: numerical agreement between SSM forwards, ZOH stability,
parallel/sequential scan agreement (values and gradients), the Triton
kernel against the PyTorch scan, stateful step matching the full
forward, and shape/loss checks on the full LM.

### Run a single experiment

```bash
PYTHONPATH=. python -m experiments.exp01_selective_copy_paper
```

### Run everything

Sequential, in one tmux pane (~6 hours):

```bash
tmux new -s mamba
bash scripts/run_all_experiments.sh
```

Subset by prefix:

```bash
bash scripts/run_all_experiments.sh exp00 exp05   # smoke + scan benchmark
bash scripts/run_all_experiments.sh --quick       # smoke + all benchmarks
```

Parallel (recommended for >=40 GB GPUs, ~4.5 hours):

```bash
bash scripts/run_parallel.sh
```

The parallel runner schedules three groups:

- **Group A** (heavy training, ~3.5-4.5 h): `exp01`, `exp08`, `exp09`
- **Group B** (light training, ~1.5 h): `exp00`, `exp02`, `exp03`, `exp04`
- **Group D** (benchmarks, ~40 min): `exp05`, `exp06`, `exp07`

Groups A and B run concurrently in the background. After both finish,
group D runs alone — the inference benchmarks measure timing and peak
memory, so they need an otherwise-idle GPU for clean numbers.

Live monitoring (from another tmux pane):

```bash
tail -f results/_parallel_logs/groupA.log
tail -f results/_parallel_logs/groupB.log
watch -n 5 nvidia-smi
watch -n 10 'cat results/INDEX.md | head -40'
```


## What is *not* reimplemented

- **A fused Triton backward kernel.** The autograd path uses the
  pure-PyTorch parallel scan, which is correct but doesn't capture the
  paper's training-speed advantage at long context.
- **The paper's full Pile-scale recipe.** The LM experiments here train
  on WikiText-103 to keep each run inside a 1-2 hour budget; the
  architecture and tokenizer are the same.


## Tweaking the scale

Each experiment exposes a top-level `CONFIG` dict. The LM experiments
in particular are sized conservatively; on 80 GB GPUs you can push:

- `exp08_lm_mamba_wikitext103.py`:
  `d_model = 512`, `n_layer = 16`, `total_steps = 12000` (~75 M params)
- `exp09_lm_mamba_vs_transformer.py`: same shape for both architectures.

VRAM and wallclock roughly double.


## License

MIT. Reimplementation of the publicly described architecture; no code
was copied from the `mamba-ssm` package.
