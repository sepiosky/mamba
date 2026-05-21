"""HuggingFace-backed streaming text dataset, packed into fixed-length contexts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import IterableDataset


@dataclass
class TextDataConfig:
    dataset_name: str = "openwebtext"             # HF dataset id
    dataset_config: str | None = None              # e.g. "wikitext-2-raw-v1"
    split: str = "train"
    text_column: str = "text"
    tokenizer_name: str = "EleutherAI/gpt-neox-20b"
    context_len: int = 2048
    cache_dir: Path | None = None
    seed: int = 0
    # Streaming yields docs one at a time; we tokenize and pack on the fly.
    streaming: bool = True


class StreamingTextDataset(IterableDataset):
    """Streaming + packed token sequences.

    Loads the dataset in streaming mode, tokenizes documents on the fly,
    and packs token streams into fixed-length contexts of length
    `context_len + 1`. Yields (input_ids, target_ids) where
    target = input shifted by one (both have length `context_len`).

    Across documents we insert the tokenizer's EOS token as a separator.
    """

    def __init__(self, cfg: TextDataConfig):
        from datasets import load_dataset
        from transformers import AutoTokenizer

        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer_name)
        # Some HF tokenizers don't ship with an explicit eos; fall back to id 0.
        self.eos_id = self.tokenizer.eos_token_id
        if self.eos_id is None:
            self.eos_id = 0

        self.dataset = load_dataset(
            cfg.dataset_name,
            cfg.dataset_config,
            split=cfg.split,
            streaming=cfg.streaming,
            cache_dir=str(cfg.cache_dir) if cfg.cache_dir is not None else None,
        )
        # Map streaming datasets are per-worker by default; just shuffle a buffer
        # if streaming, otherwise let DataLoader handle order.
        if cfg.streaming:
            self.dataset = self.dataset.shuffle(seed=cfg.seed, buffer_size=10_000)

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        n_workers = worker.num_workers if worker is not None else 1
        wid = worker.id if worker is not None else 0

        chunk_len = self.cfg.context_len + 1
        buf: list[int] = []
        for i, ex in enumerate(self.dataset):
            # Shard across workers by document index.
            if i % n_workers != wid:
                continue
            text = ex.get(self.cfg.text_column, "")
            if not text:
                continue
            ids = self.tokenizer.encode(text)
            buf.extend(ids)
            buf.append(self.eos_id)
            # Emit as many full chunks as we have.
            while len(buf) >= chunk_len:
                chunk = torch.tensor(buf[:chunk_len], dtype=torch.long)
                buf = buf[chunk_len:]
                yield chunk[:-1], chunk[1:]
