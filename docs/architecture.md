# Architecture

Component-by-component reference for the reimplementation. The notation
matches the original paper (Gu and Dao, 2023, arXiv:2312.00752).

## Notation

| Symbol      | Meaning                                                  |
|-------------|----------------------------------------------------------|
| `B`         | batch size                                               |
| `L`         | sequence length                                          |
| `D`         | model dimension (embedding width)                        |
| `N`         | state dimension (`d_state`), typically 16 or 64          |
| `E`         | expansion factor in the block, default 2                 |
| `d_inner`   | `E * D`, the width inside the block                      |
| `d_conv`    | depthwise conv kernel width, default 4                   |
| `dt_rank`   | low-rank dim for Δ projection, default `ceil(D / 16)`    |

## Component spec

### `SSM` (LTI, reference only)

```python
class SSM(nn.Module):
    def __init__(self, d_model: int, d_state: int): ...
    def forward_recurrent(self, x: Tensor) -> Tensor: ...     # (B, L, D)
    def forward_convolutional(self, x: Tensor) -> Tensor: ... # (B, L, D)
```

Used purely as a correctness oracle for the discretization and
the LTI-mode scan.

### `hippo_diag(n)` → `Tensor` of shape `(n,)`

Diagonal HiPPO-LegS init, used to initialize the `A` parameter of
the selective SSM. Negative real numbers.

### `zoh(A, B, delta)` → `(A_bar, B_bar)`

Zero-Order Hold discretization. For diagonal A:

```
A_bar = exp(delta * A)                       shape: (..., N)
B_bar = (delta * A)^-1 * (A_bar - 1) * B = delta * phi(delta * A) * B
        where phi(z) = (exp(z) - 1) / z
```

**Numerical safety**: evaluate `phi` via `torch.expm1(z) / z` with
a Taylor fallback (`1 + z/2 + z^2/6 + ...`) when `|z| < 1e-4`.

### `selective_scan(x, A_bar, B_bar, C)` → `y`

The core kernel.

- `x`:     `(B, L, D)` input to the SSM
- `A_bar`: `(B, L, D, N)` per-token discretized A
- `B_bar`: `(B, L, D, N)` per-token discretized B
- `C`:     `(B, L, N)` per-token output projection
- returns `y`: `(B, L, D)`

Implementations:
1. `sequential_scan` — Python loop, slow but obviously correct.
2. `parallel_scan_pytorch` — work-efficient Blelloch scan in pure
   PyTorch (uses `torch.compile`).
3. `parallel_scan_triton` — fused Triton kernel (Phase 6).

### `SelectiveSSM` (the S6 block, paper §3.2 Algorithm 2)

```python
class SelectiveSSM(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16,
                 dt_rank: int | None = None,
                 dt_min: float = 1e-3, dt_max: float = 1e-1): ...
    def forward(self, x: Tensor) -> Tensor: ...  # (B, L, D) -> (B, L, D)
```

Internal parameters:
- `A_log: nn.Parameter` shape `(D, N)` — diagonal A (parameterized
  as `A = -exp(A_log)` for stability); initialized from HiPPO.
- `x_proj: nn.Linear(D, dt_rank + 2*N)` — produces (Δ_lr, B, C) jointly
- `dt_proj: nn.Linear(dt_rank, D)` — projects low-rank Δ back to width D
- `D: nn.Parameter` shape `(D,)` — skip-connection weight (paper's `D`
  term, not the model dimension)

Forward:
1. Project `x` to `(dt_lr, B, C)` along the last dim.
2. `delta = softplus(dt_proj(dt_lr) + bias)` — `bias` initialized so
   Δ starts uniformly in `[dt_min, dt_max]`.
3. Discretize: `A_bar = exp(delta[..., None] * (-exp(A_log)))`
   and `B_bar = delta[..., None] * B[..., None, :]`.
4. `y = selective_scan(x, A_bar, B_bar, C)`.
5. Return `y + x * self.D`.

### `MambaBlock` (paper §3.4, Figure 3)

```python
class MambaBlock(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16,
                 d_conv: int = 4, expand: int = 2,
                 dt_rank: int | None = None): ...
    def forward(self, x: Tensor) -> Tensor: ...  # (B, L, D) -> (B, L, D)
```

Forward:
1. `xz = in_proj(x)` → shape `(B, L, 2 * d_inner)`; split into `(x, z)`.
2. `x = silu(conv1d(x))` — depthwise causal conv1d, kernel `d_conv`.
3. `y = selective_ssm(x)`.
4. `y = y * silu(z)`.
5. `out = out_proj(y)`.

The block is wrapped by `MambaResidualBlock` outside, which adds:
- RMSNorm before the block (pre-norm convention).
- Residual connection.

### `MambaLM` (full language model)

```python
class MambaLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_layer: int,
                 d_state: int = 16, d_conv: int = 4, expand: int = 2,
                 tie_embeddings: bool = True): ...
    def forward(self, input_ids: Tensor) -> Tensor: ...   # logits (B, L, V)
    def generate(self, prompt_ids: Tensor, max_new: int) -> Tensor: ...
```

Standard transformer-style wrapper: embedding → N residual blocks →
final RMSNorm → LM head (tied to embedding by default).

## Recipe values from the paper

| Model    | d_model | n_layer | d_state | Params (approx) |
|----------|--------:|--------:|--------:|----------------:|
| 125M     |     768 |      24 |      16 |            125M |
| 350M     |    1024 |      48 |      16 |            350M |
| 790M     |    1536 |      48 |      16 |            790M |
| 1.3B     |    2048 |      48 |      16 |           1.3B  |

Tokenizer: GPT-NeoX-20B BPE (50,277 tokens), matching the Pythia recipe
used in the paper for fair comparison.

## Initialization scheme

- `A_log`: `log(-hippo_diag(d_state))` broadcast to `(d_inner, d_state)`.
- `dt_proj.bias`: set so `softplus(bias)` is uniform on `[dt_min, dt_max]`
  per channel — i.e. `bias = inv_softplus(uniform(dt_min, dt_max))`.
- `dt_proj.weight`: small uniform init (paper uses `dt_scale * (1/sqrt(dt_rank))`).
- `in_proj`, `out_proj`, `x_proj`: standard Linear init (default).
- `D`: ones.
