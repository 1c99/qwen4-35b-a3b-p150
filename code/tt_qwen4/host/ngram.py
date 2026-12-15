"""Host side of the Qwen4 per-layer n-gram embedding (PLE): hashed n-gram ids and their table rows.

The hash follows transformers' Qwen4MoeTextNGramEmbedding (Apache-2.0): each token is mixed with the previous
ngram_size - 1 tokens of its segment (a segment restarts after every EOS), multiplied by per-position odd
constants, XOR-combined, and reduced modulo one prime per head. The 160M-row bf16 table (41 GB) never goes to the
device; only the 16 rows a token hashes to are gathered from the memory-mapped checkpoint shards.
"""

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

_MASK64 = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15
_M1 = 0xBF58476D1CE4E5B9
_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(v):
    v = (v + _GAMMA) & _MASK64
    v = ((v ^ (v >> 30)) * _M1) & _MASK64
    v = ((v ^ (v >> 27)) * _M2) & _MASK64
    return (v ^ (v >> 31)) & _MASK64


def layer_multipliers(vocab_size, ngram_size, ple_layer_index, seed):
    half = max(1, (((1 << 63) - 1) // max(vocab_size, 1)) // 2)
    base = seed + _PRIME_1 * ple_layer_index
    return [2 * (_splitmix64((base + _GAMMA * (i + 1)) & _MASK64) % half) + 1 for i in range(ngram_size)]


def _is_prime(v):
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    return all(v % d for d in range(3, math.isqrt(v) + 1, 2))


def _nth_prime_after(start, count):
    p = start
    for _ in range(count):
        p += 1
        while not _is_prime(p):
            p += 1
    return p


@dataclass(frozen=True)
class NgramSpec:
    vocab_size: int
    ngram_size: int
    heads_per_ngram: int
    vocab_base: int
    seed: int
    eos: int
    ple_layer_index: int
    head_dim: int

    @classmethod
    def from_text_config(cls, tc, ple_layer_index=0):
        eos = tc["eos_token_id"][0] if isinstance(tc["eos_token_id"], list) else tc["eos_token_id"]
        heads = (tc["ngram_size"] - 1) * tc["heads_per_ngram"]
        return cls(tc["vocab_size"], tc["ngram_size"], tc["heads_per_ngram"], tc["ngram_vocab_size_base"],
                   tc.get("seed", 1234), eos, ple_layer_index, (tc.get("ple_embed_dim") or tc["hidden_size"]) // heads)

    @property
    def num_heads(self):
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def context(self):
        return self.ngram_size - 1


class NgramHasher:
    def __init__(self, spec: NgramSpec):
        self.spec = spec
        self.mult = torch.tensor(layer_multipliers(spec.vocab_size, spec.ngram_size, spec.ple_layer_index, spec.seed))
        sizes, offsets, total = [], [], 0
        for h in range(spec.num_heads):
            size = _nth_prime_after(spec.vocab_base - 1, spec.ple_layer_index * spec.num_heads + h + 1)
            sizes.append(size)
            offsets.append(total)
            total += size
        self.sizes = torch.tensor(sizes)
        self.offsets = torch.tensor(offsets)
        self.total_rows = total

    def _shift(self, hist, shift):
        """hist [L] -> token `shift` places back within its EOS-delimited segment, else EOS."""
        if shift == 0:
            return hist
        L = hist.shape[0]
        pos = torch.arange(L)
        eos_pos = torch.where(hist == self.spec.eos, pos, -1)
        prev = torch.cat([torch.tensor([-1]), torch.cummax(eos_pos, 0).values[:-1]])
        in_seg = pos - (prev + 1)
        src = pos - shift
        shifted = hist[src.clamp_min(0)]
        return torch.where((in_seg >= shift) & (src >= 0), shifted, torch.full_like(hist, self.spec.eos))

    def ids(self, tokens, context=None):
        """Row ids [S, num_heads] of `tokens` [S], given the `context` tokens before them (EOS-padded at start)."""
        tokens = torch.as_tensor(tokens, dtype=torch.long).reshape(-1)
        if context is None:
            context = [self.spec.eos] * self.spec.context
        hist = torch.cat([torch.as_tensor(context, dtype=torch.long).reshape(-1), tokens])
        shifted = [self._shift(hist, s) for s in range(self.spec.ngram_size)]
        blocks = []
        for n in range(2, self.spec.ngram_size + 1):
            lo = (n - 2) * self.spec.heads_per_ngram
            mixed = shifted[0] * self.mult[0]
            for p in range(1, n):
                mixed = torch.bitwise_xor(mixed, shifted[p] * self.mult[p])
            hs = slice(lo, lo + self.spec.heads_per_ngram)
            blocks.append(torch.remainder(mixed.unsqueeze(-1), self.sizes[hs]) + self.offsets[hs])
        return torch.cat(blocks, -1)[-tokens.shape[0]:]

    def next_context(self, context, tokens):
        hist = list(context) + [int(t) for t in torch.as_tensor(tokens).reshape(-1)]
        return hist[-self.spec.context:]


class NgramTable:
    """Row gather over the checkpoint's `ngram_embedding.shard_<k>.weight` tensors, memory-mapped, no copy."""

    def __init__(self, weights_dir: Path, layer: int, prefix="model.language_model.layers"):
        weights_dir = Path(weights_dir)
        index = json.loads((weights_dir / "model.safetensors.index.json").read_text())["weight_map"]
        stem = f"{prefix}.{layer}.ple.ple_embedding.ngram_embedding.shard_"
        names = sorted((k for k in index if k.startswith(stem)), key=lambda k: int(k[len(stem):].split(".")[0]))
        self.shards = []
        for name in names:
            self.shards.append(_mmap_tensor(weights_dir / index[name], name))
        self.rows_per_shard = self.shards[0].shape[0]
        self.dim = self.shards[0].shape[1]

    def gather(self, ids):
        """ids [...] -> float32 [..., dim]."""
        flat = torch.as_tensor(ids).reshape(-1).numpy()
        shard, local = np.divmod(flat, self.rows_per_shard)
        out = np.empty((flat.shape[0], self.dim), dtype=np.uint16)
        for s in np.unique(shard):
            sel = shard == s
            out[sel] = self.shards[int(s)][local[sel]]
        bf16 = torch.from_numpy(out.astype(np.int32) << 16).view(torch.float32)
        return bf16.reshape(*torch.as_tensor(ids).shape, self.dim)


def _mmap_tensor(path: Path, name: str):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    meta = header[name]
    assert meta["dtype"] == "BF16", meta
    start, end = meta["data_offsets"]
    rows, cols = meta["shape"]
    return np.memmap(path, dtype=np.uint16, mode="r", offset=8 + n + start, shape=(rows, cols))


class PleInput:
    """Per-request PLE input stream: token ids in, concatenated n-gram embeddings [S, heads * head_dim] out."""

    def __init__(self, hasher: NgramHasher, table: NgramTable):
        self.hasher, self.table = hasher, table
        self.context = [hasher.spec.eos] * hasher.spec.context

    def reset(self):
        self.context = [self.hasher.spec.eos] * self.hasher.spec.context

    def __call__(self, tokens):
        ids = self.hasher.ids(tokens, self.context)
        self.context = self.hasher.next_context(self.context, tokens)
        return self.table.gather(ids).flatten(-2)
