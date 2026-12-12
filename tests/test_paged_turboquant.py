"""Tests for the paged + TurboQuant store"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kvcompress.paged import PagedKVStore
from kvcompress.paged_turboquant import PagedTurboQuantStore
from kvcompress.turboquant import TurboQuantMSE

LAYERS, HEADS, DIM = 2, 2, 64


def make(skip=(), bits=4, num_blocks=8):
    tq = TurboQuantMSE(DIM, bits)
    return tq, PagedTurboQuantStore(tq, LAYERS, num_blocks, 16, HEADS, DIM, skip_layers=skip)


def append(store, seq_id, n, offset=5.0):
    slots = store.reserve(seq_id, n)
    written = []
    for layer in range(LAYERS):
        k, v = torch.randn(1, HEADS, n, DIM) + offset, torch.randn(1, HEADS, n, DIM)
        store.write(slots, layer, k, v, seq_id=seq_id)
        written.append((k, v))
    return written


def joined(chunks, layer, which):
    return torch.cat([chunk[layer][which] for chunk in chunks], dim=2)


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def test_matches_unpaged_turboquant():
    torch.manual_seed(0)
    for bits in (4, 3):
        tq, store = make(bits=bits)
        store.add_sequence("a")
        chunks = [append(store, "a", 20)] + [append(store, "a", 1) for _ in range(5)]
        for layer in range(LAYERS):
            mean = chunks[0][layer][0].mean(dim=2, keepdim=True).half().float()
            expected_k = tq.roundtrip(joined(chunks, layer, 0) - mean) + mean
            expected_v = tq.roundtrip(joined(chunks, layer, 1))
            got_k, got_v = store.read("a", layer)
            assert rel(got_k, expected_k) < 1e-2 and rel(got_v, expected_v) < 1e-2
        print(f"  {bits}-bit: paged + TurboQuant matches plain TurboQuant (difference {rel(got_k, expected_k):.5f})")


def test_skipped_layer_is_float16_exact():
    _, store = make(skip=(0,))
    store.add_sequence("a")
    chunks = [append(store, "a", 20)]
    assert torch.equal(store.read("a", 0)[0], joined(chunks, 0, 0).half().float())
    print("  protected layer 0 stored as float16 and read back exactly")


def test_fork_and_copy_on_write_with_compressed_blocks():
    torch.manual_seed(1)
    _, store = make()
    store.add_sequence("parent")
    append(store, "parent", 20)
    before = [store.read("parent", layer) for layer in range(LAYERS)]
    store.fork("parent", "child")
    append(store, "child", 1)
    for layer in range(LAYERS):
        assert torch.equal(store.read("parent", layer)[0], before[layer][0])
        child_prefix = store.read("child", layer)[0][:, :, :20]
        max_diff = (child_prefix - before[layer][0]).abs().max().item()
        assert torch.allclose(child_prefix, before[layer][0], atol=1e-5), f"shared part differs by {max_diff}"
    assert store.tables["child"][0] == store.tables["parent"][0]
    store.free_sequence("parent")
    store.free_sequence("child")
    assert store.stats()["blocks_free"] == 8 and not store.key_means
    print("  fork shares compressed blocks and centering means; copy-on-write keeps the parent intact; no leaks")


def test_bytes_per_block():
    fp16 = PagedKVStore(LAYERS, 1, 16, HEADS, DIM, dtype=torch.float16).bytes_per_block()
    _, store = make()
    ratio = fp16 / store.bytes_per_block()
    print(f"  bytes per block: float16 {fp16:,} vs 4-bit TurboQuant {store.bytes_per_block():,} ({ratio:.2f}x smaller)")
    assert ratio > 3.5

def test_compressed_write_requires_seq_id():
    store = PagedTurboQuantStore(TurboQuantMSE(8, 4), 2, 4, 4, 1, 8)
    store.add_sequence("a")
    slots = store.reserve("a", 2)
    k = torch.randn(1, 1, 2, 8)
    try:
        store.write(slots, 1, k, k)
    except ValueError:
        print("  compressed write without seq_id: refused")
        return
    raise AssertionError("expected ValueError when seq_id is missing")

if __name__ == "__main__":
    test_matches_unpaged_turboquant()
    test_skipped_layer_is_float16_exact()
    test_fork_and_copy_on_write_with_compressed_blocks()
    test_bytes_per_block()
    test_compressed_write_requires_seq_id()
    print("All tests passed")