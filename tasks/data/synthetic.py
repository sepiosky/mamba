"""On-the-fly synthetic datasets: selective copying and induction heads."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.utils.data import IterableDataset


# Cross-entropy ignore_index — masks out positions we don't want to score.
IGNORE_INDEX = -100


# ---------------------------------------------------------------------------
# Selective copying
# ---------------------------------------------------------------------------


@dataclass
class SelectiveCopyingConfig:
    seq_len: int = 4096
    n_tokens: int = 16            # number of content tokens to copy
    vocab_size: int = 16          # alphabet size (content tokens only)
    # The full vocab also includes a BLANK token (id 0) and a SEPARATOR (id 1).
    seed: int | None = None


class SelectiveCopyingDataset(IterableDataset):
    """Selective copying task (paper §4.1).

    Each example, length `seq_len + n_tokens`:

        [grid of length seq_len, mostly BLANK with n_tokens content
         tokens at random positions]  +  [SEPARATOR]  +
        [content_1 ... content_{n-1}]

    where targets are content_1..content_n shifted by one. The model
    must reproduce the content tokens (in their original positional
    order) after the separator. Loss is computed only on the final
    n_tokens positions; everywhere else target = IGNORE_INDEX.

    Total vocabulary size: 2 + vocab_size  (BLANK, SEP, then content).
    """

    BLANK = 0
    SEPARATOR = 1
    # Content tokens are ids 2 .. (2 + vocab_size - 1).

    def __init__(self, cfg: SelectiveCopyingConfig):
        self.cfg = cfg
        self.full_vocab_size = cfg.vocab_size + 2

    def __iter__(self):
        # Per-worker seed so DataLoader workers don't produce duplicates.
        worker = torch.utils.data.get_worker_info()
        base = 0 if self.cfg.seed is None else self.cfg.seed
        seed = base + (worker.id if worker is not None else 0)
        # Use a CPU generator regardless of where the model lives.
        gen = torch.Generator().manual_seed(seed)

        cfg = self.cfg
        while True:
            # Content tokens, sampled with replacement from the content vocab.
            content = torch.randint(
                2, 2 + cfg.vocab_size, (cfg.n_tokens,), generator=gen
            )
            # n_tokens distinct positions in [0, seq_len), then sorted so that
            # "copy in order" means left-to-right.
            positions = torch.randperm(cfg.seq_len, generator=gen)[: cfg.n_tokens]
            positions, _ = positions.sort()

            grid = torch.full((cfg.seq_len,), self.BLANK, dtype=torch.long)
            grid[positions] = content

            sep = torch.tensor([self.SEPARATOR], dtype=torch.long)
            full = torch.cat([grid, sep, content])           # length seq_len + 1 + n_tokens

            input_ids = full[:-1].clone()                     # length seq_len + n_tokens
            target_ids = full[1:].clone()
            # Only score predictions for the n_tokens positions after the SEP.
            target_ids[: cfg.seq_len] = IGNORE_INDEX

            yield input_ids, target_ids


# ---------------------------------------------------------------------------
# Induction heads
# ---------------------------------------------------------------------------


@dataclass
class InductionHeadsConfig:
    seq_len: int = 256
    vocab_size: int = 16          # content vocabulary (excluding trigger)
    seed: int | None = None


class InductionHeadsDataset(IterableDataset):
    """Induction heads task (paper §4.2).

    Sequence layout (length seq_len):

        [N filler tokens] [TRIGGER] [target] [N filler tokens] [TRIGGER]

    with N = (seq_len - 3) // 2. Fillers are drawn from the content
    vocab (ids 0..vocab_size-1) so the only TRIGGERs (id = vocab_size)
    are the two we insert. The model must predict `target` from the
    prefix ending in the second trigger.

    Yields (input_ids, target_scalar). The training loop computes loss
    on the *next-token* prediction from the final position only.

    Total vocabulary size: vocab_size + 1  (content + TRIGGER).
    """

    def __init__(self, cfg: InductionHeadsConfig):
        self.cfg = cfg
        self.trigger = cfg.vocab_size                          # id of TRIGGER
        self.full_vocab_size = cfg.vocab_size + 1
        if cfg.seq_len < 5:
            raise ValueError("seq_len must be >= 5 for an induction-heads example")
        self.n_per_side = (cfg.seq_len - 3) // 2
        # The format is exactly N + 1 + 1 + N + 1 = 2N + 3. If seq_len has the
        # wrong parity we round down — the resulting length is seq_len or
        # seq_len-1 depending on parity.
        self.effective_len = 2 * self.n_per_side + 3

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        base = 0 if self.cfg.seed is None else self.cfg.seed
        seed = base + (worker.id if worker is not None else 0)
        gen = torch.Generator().manual_seed(seed)

        cfg = self.cfg
        N = self.n_per_side
        while True:
            target = torch.randint(0, cfg.vocab_size, (1,), generator=gen)
            fillers = torch.randint(0, cfg.vocab_size, (2 * N,), generator=gen)
            trig = torch.tensor([self.trigger], dtype=torch.long)

            seq = torch.cat([fillers[:N], trig, target, fillers[N:], trig])
            yield seq, target.squeeze(0)


def build_induction_heads_sequence(
    seq_len: int, vocab_size: int, generator: torch.Generator | None = None
) -> tuple[Tensor, Tensor]:
    """One-shot variant for evaluation at arbitrary lengths.

    Mirrors InductionHeadsDataset's example layout but takes seq_len directly
    so we can sweep evaluation lengths without rebuilding a dataset.
    """
    if seq_len < 5:
        raise ValueError("seq_len must be >= 5")
    trigger = vocab_size
    N = (seq_len - 3) // 2

    target = torch.randint(0, vocab_size, (1,), generator=generator)
    fillers = torch.randint(0, vocab_size, (2 * N,), generator=generator)
    trig = torch.tensor([trigger], dtype=torch.long)

    seq = torch.cat([fillers[:N], trig, target, fillers[N:], trig])
    return seq, target.squeeze(0)
