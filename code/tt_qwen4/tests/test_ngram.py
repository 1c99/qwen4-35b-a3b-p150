import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tt_qwen4.host.ngram import NgramHasher, NgramSpec, NgramTable, _nth_prime_after, layer_multipliers

EVIDENCE = Path(__file__).resolve().parents[3] / "packaging" / "evidence"
EOS = 248044


@pytest.fixture(scope="module")
def hasher():
    tc = json.loads((EVIDENCE / "config.json").read_text())["text_config"]
    return NgramHasher(NgramSpec.from_text_config(tc))


def test_heads_and_table_size_match_the_checkpoint(hasher):
    assert hasher.spec.num_heads == 16 and hasher.spec.head_dim == 128
    padded = -(-hasher.total_rows // 512) * 512
    assert padded == 128 * 1_250_028


def test_multipliers_are_odd_and_primes_ascend(hasher):
    assert all(m % 2 == 1 for m in layer_multipliers(248320, 3, 0, 1234))
    assert _nth_prime_after(10, 1) == 11 and _nth_prime_after(10, 2) == 13
    assert torch.all(hasher.sizes[1:] > hasher.sizes[:-1])


def test_incremental_hashing_equals_whole_prefix(hasher):
    toks = [9707, 11, 1879, EOS, 785, 3974, 13, 42, 42]
    whole = hasher.ids(toks)
    ctx, parts = None, []
    for t in toks:
        parts.append(hasher.ids([t], ctx))
        ctx = hasher.next_context(ctx or [EOS, EOS], [t])
    assert torch.equal(torch.cat(parts), whole)


def test_segment_restarts_after_eos(hasher):
    a = hasher.ids([5, 6, EOS, 7, 8])
    b = hasher.ids([7, 8])
    assert torch.equal(a[-2:], b)
    assert not torch.equal(hasher.ids([1, 2, 7, 8])[-2:], b)


def test_ids_fall_in_their_head_range(hasher):
    ids = hasher.ids(list(range(100, 200)))
    assert torch.all(ids >= hasher.offsets) and torch.all(ids < hasher.offsets + hasher.sizes)


def _write_shard(path, names, rows, cols, fill):
    header, blobs, off = {}, [], 0
    for i, name in enumerate(names):
        arr = (np.arange(rows * cols, dtype=np.uint32).reshape(rows, cols) + fill(i)).astype(np.uint16)
        header[name] = {"dtype": "BF16", "shape": [rows, cols], "data_offsets": [off, off + arr.nbytes]}
        blobs.append(arr.tobytes())
        off += arr.nbytes
    h = json.dumps(header).encode()
    path.write_bytes(len(h).to_bytes(8, "little") + h + b"".join(blobs))


def test_table_gather_reads_the_right_shard_rows(tmp_path):
    stem = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
    names = [f"{stem}{k}.weight" for k in (0, 1, 2, 10)]
    _write_shard(tmp_path / "a.safetensors", names[:2], 4, 3, lambda i: 1000 * i)
    _write_shard(tmp_path / "b.safetensors", names[2:], 4, 3, lambda i: 1000 * (i + 2))
    index = {"weight_map": {n: ("a" if i < 2 else "b") + ".safetensors" for i, n in enumerate(names)}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    table = NgramTable(tmp_path, 1)
    raw = table.gather(torch.tensor([[0, 5], [15, 9]])).view(torch.int32) >> 16
    # shard order is numeric (10 after 2): row 15 is shard_10 row 3, row 9 is shard_2 row 1
    assert raw.tolist() == [[[0, 1, 2], [1003, 1004, 1005]], [[3009, 3010, 3011], [2003, 2004, 2005]]]
