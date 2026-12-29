"""Memory-mapped PyTorch causal language modeling dataset backed by binary token shards."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class BinaryTokenDataset(Dataset):
    """Slices contiguous `(x, y)` token windows from a `.bin` uint16/uint32 shard."""

    def __init__(
        self,
        bin_path: str | Path,
        seq_len: int,
        dtype: str = "uint16",
        stride: int | None = None,
    ) -> None:
        self.bin_path = Path(bin_path)
        if not self.bin_path.exists():
            raise FileNotFoundError(f"Token shard not found: {self.bin_path}")
        self.seq_len = int(seq_len)
        self.stride = int(stride) if stride is not None else self.seq_len
        self.np_dtype = np.uint16 if dtype == "uint16" else np.uint32
        self._data = np.memmap(str(self.bin_path), dtype=self.np_dtype, mode="r")
        if len(self._data) <= self.seq_len:
            raise ValueError(
                f"Token shard {self.bin_path} has only {len(self._data)} tokens; "
                f"must exceed seq_len={self.seq_len}"
            )
        self._num_samples = 1 + (len(self._data) - self.seq_len - 1) // self.stride

    @property
    def total_tokens(self) -> int:
        return int(len(self._data))

    def __len__(self) -> int:
        return self._num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.stride
        chunk = np.asarray(self._data[start : start + self.seq_len + 1], dtype=np.int64)
        x = torch.from_numpy(chunk[:-1].copy())
        y = torch.from_numpy(chunk[1:].copy())
        return x, y
