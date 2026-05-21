# Paper Notes

Equations and hyperparameters condensed from Gu and Dao (2023). Useful
as a quick reference alongside the implementation.

## The two key equations (discrete, time-varying)

```
h_t = A_bar_t * h_{t-1} + B_bar_t * x_t
y_t = C_t * h_t
```

In Mamba: `B_t`, `C_t`, `Δ_t` are functions of `x_t`. `A` is static.

## ZOH discretization (diagonal A)

```
A_bar = exp(Δ * A)
B_bar = Δ * phi(Δ * A) * B,   phi(z) = (exp(z) - 1) / z
```

## Selective scan as a prefix scan

Pair `(a, b) := (A_bar_t, B_bar_t * x_t)`. Operator:
```
(a1, b1) ⊕ (a2, b2) = (a2 * a1, a2 * b1 + b2)
```
Associative. Prefix-scan over `t` gives `h_t` in the second component.
Parallel reduction: O(log L) depth, O(L) work.

## Mamba block (paper Figure 3)

```
x → in_proj (→ 2 * d_inner) → split (branch, gate)
    branch → conv1d → silu → selective_ssm → gate via silu(z) → out_proj
```
Wrap with pre-norm (RMSNorm) and residual outside.

## Key hyperparameters

- `d_state` (N): 16 by default (small! the state is meant to be compressed)
- `expand` (E): 2 (so the inside of the block is 2*d_model wide)
- `d_conv`: 4 (depthwise conv kernel)
- `dt_rank`: ceil(d_model / 16)
- `dt_min, dt_max`: 1e-3, 1e-1 — bias init range for Δ

## Synthetic tasks

**Selective copying** (paper §4.1):
- Alphabet of 16 symbols + 1 special filler symbol.
- Sequence: ~16 content tokens, rest filler, all permuted randomly.
- After a separator token, model must reproduce content tokens in order.
- Sequence length: 4096 (paper).
- Mamba: >97%. LTI SSMs: near-chance.

**Induction heads** (paper §4.2):
- A vocabulary of K tokens + 2 special tokens (induction trigger + EOS).
- Random sequence with one inserted (trigger, target) pair.
- Same trigger appears again later; model must predict the same target.
- Train at L=256, test at L up to 10^6.
- Mamba: extrapolates ~4000x training length. Transformer: fails past training length.

## Language modeling

- Dataset: The Pile (paper). For our reproduction, use a smaller subset.
- Tokenizer: GPT-NeoX-20B BPE (vocab 50,277).
- Context: 2048.
- Compared against: Pythia (a Transformer), RWKV, Hyena. Mamba matches
  or exceeds Pythia at every size 125M..1.3B.

## Performance (for sanity-checking your benchmarks)

- ~5x faster generation throughput than same-size Transformer.
- Beyond ~2K context, fused scan kernel beats FlashAttention-2.
- Inference memory: bounded (no KV cache).

## Common gotchas

1. **Δ parameterization**: must use `softplus(bias + Linear(x))` not raw
   Linear. Initial bias matters — too small and Δ stays at 0, killing
   gradients to B and the state.
2. **A stability**: parameterize as `A = -exp(A_log)` to enforce
   negative real part throughout training.
3. **phi near zero**: catastrophic cancellation if you write
   `(exp(z) - 1) / z` naively. Use `torch.expm1`. Use a Taylor
   expansion for |z| < ~1e-4.
4. **Conv1d is depthwise**: `groups=d_inner`. Causal: left-pad by
   `d_conv - 1` before applying.
5. **RMSNorm vs LayerNorm**: the paper uses RMSNorm (no centering).
