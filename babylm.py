"""
BabyLM 2026 Strict-Small (10M words), the same data and protocol as the GDN-Bit runs in SSM_IMC_NATURE.

The pretokenized splits come from that repo (`scripts/prepare_babylm.py`, BabyLM 2026 baseline tokenizer,
16,384 tokens, BOS = 1, no EOS): `data/babylm2026/{train,dev,test}.bin` (little-endian uint16) plus
`manifest.json` with token and word counts. Link them once:

    ln -s ~/Projects/SSM_IMC_NATURE/data/babylm/tok16384-babylm2026 data/babylm2026

Training follows the challenge budget (at most 10 epochs = 100M words seen). `EpochStream` cuts the train
stream into non-overlapping windows, reshuffles them every epoch and starts every window with BOS. Words seen
are tokens seen x (train words / train tokens). `eval_nll` scores consecutive BOS-prefixed windows of 512.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DATA_DIR = "data/babylm2026"
MAX_EPOCHS = 10
EVAL_SEQ_LEN = 512


def load_manifest(data_dir=DATA_DIR):
    return json.loads((Path(data_dir) / "manifest.json").read_text())


def load_split(data_dir, split):
    return np.memmap(Path(data_dir) / f"{split}.bin", dtype="<u2", mode="r")


class EpochStream:
    """Shuffled non-overlapping windows, one pass per epoch; rows are BOS + seq_len tokens."""

    def __init__(self, data_dir=DATA_DIR, split="train", seed=1337, seq_len=512, bos_id=1):
        self.tokens = load_split(data_dir, split)
        self.seq_len, self.bos_id, self.seed = seq_len, bos_id, seed
        self.windows = len(self.tokens) // seq_len
        self.epoch, self.cursor = 0, 0
        self._order = self._permutation(0)

    def _permutation(self, epoch):
        return np.random.default_rng([self.seed, epoch]).permutation(self.windows)

    def steps_per_epoch(self, batch_size):
        return self.windows // batch_size

    def batch(self, size, device):
        """(size, seq_len + 1) int64; a batch never straddles an epoch boundary."""
        if self.cursor + size > self.windows:
            self.epoch += 1
            self.cursor = 0
            self._order = self._permutation(self.epoch)
        idx = self._order[self.cursor:self.cursor + size]
        self.cursor += size
        rows = np.empty((size, self.seq_len + 1), dtype=np.int64)
        rows[:, 0] = self.bos_id
        for r, w in enumerate(idx):
            rows[r, 1:] = self.tokens[w * self.seq_len:(w + 1) * self.seq_len]
        return torch.from_numpy(rows).to(device, non_blocking=True)


def eval_windows(data_dir, split, seq_len=EVAL_SEQ_LEN, max_windows=None, bos_id=1):
    """The windows eval_nll scores: all of them, or max_windows spread evenly over the split."""
    tokens = load_split(data_dir, split)
    n = len(tokens) // seq_len
    windows = np.arange(n)
    if max_windows and max_windows < n:
        windows = np.linspace(0, n - 1, max_windows).round().astype(np.int64)
    rows = np.empty((len(windows), seq_len + 1), dtype=np.int64)
    rows[:, 0] = bos_id
    for r, i in enumerate(windows):
        rows[r, 1:] = tokens[i * seq_len:(i + 1) * seq_len]
    return torch.from_numpy(rows)


@torch.no_grad()
def eval_nll(logits_fn, data_dir, split="dev", device="cuda", batch_size=32, max_windows=None, bos_id=1):
    """NLL per token; logits_fn(tokens) -> (B, T, V) logits."""
    rows = eval_windows(data_dir, split, max_windows=max_windows, bos_id=bos_id)
    total, count = 0.0, 0
    for start in range(0, len(rows), batch_size):
        a = rows[start:start + batch_size].to(device)
        logits = logits_fn(a[:, :-1].contiguous()).float()
        total += F.cross_entropy(logits.reshape(-1, logits.size(-1)), a[:, 1:].reshape(-1), reduction="sum").item()
        count += a[:, 1:].numel()
    return total / count, count
