"""Tests for PackedKVStore. Run: python tests/test_packed_store.py"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kvcompress.packed_store import PackedKVStore
from kvcompress.turboquant import TurboQuantMSE


def test_matches_fake_compression():
    """Real storage must give the same result as the fake compress->decompress we measured accuracy with."""
    torch.manual_seed(0)
    tq = TurboQuantMSE(64, bits=3)
    store = PackedKVStore(tq, center_keys=True)
    keys, values = torch.randn(1, 2, 100, 64) + 5.0, torch.randn(1, 2, 100, 64)
    store.append(5, keys, values)
    got_k, got_v = store.get(5)

    mean = keys.mean(dim=-2, keepdim=True).half().float()
    expected_k = tq.roundtrip(keys - mean) + mean
    expected_v = tq.roundtrip(values)
    rel = lambda a, b: ((a - b).norm() / b.norm()).item()
    print(f"  difference from fake compression: keys {rel(got_k, expected_k):.5f}, values {rel(got_v, expected_v):.5f}")
    assert rel(got_k, expected_k) < 1e-2 and rel(got_v, expected_v) < 1e-2   # only float16 norm rounding


def test_appending_tokens_one_by_one():
    tq = TurboQuantMSE(64, bits=4)
    store = PackedKVStore(tq)
    store.append(1, torch.randn(1, 2, 50, 64), torch.randn(1, 2, 50, 64))       # the prompt
    for _ in range(5):                                                         # 5 generated tokens
        store.append(1, torch.randn(1, 2, 1, 64), torch.randn(1, 2, 1, 64))
    k, v = store.get(1)
    assert k.shape == (1, 2, 55, 64) and v.shape == (1, 2, 55, 64)
    print("  prompt + 5 single tokens stored and read back with the right shape")


def test_skipped_layer_is_exact():
    tq = TurboQuantMSE(64, bits=2)
    store = PackedKVStore(tq, skip_layers={0})
    keys = torch.randn(1, 2, 30, 64)
    store.append(0, keys, keys)
    k, _ = store.get(0)
    assert torch.allclose(k, keys.half().float())
    print("  skipped layer stored uncompressed (float16) and read back exactly")


def test_memory_is_really_smaller():
    tq = TurboQuantMSE(64, bits=3)
    store = PackedKVStore(tq)
    store.append(3, torch.randn(1, 2, 1024, 64), torch.randn(1, 2, 1024, 64))
    ratio = store.fp16_nbytes() / store.nbytes()
    print(f"  3-bit: {store.nbytes():,} B stored vs {store.fp16_nbytes():,} B float16 ({ratio:.2f}x smaller)")
    assert ratio > 4.5      # 16 / (3 bits + 16/64 bits for the norm) ~= 4.9


if __name__ == "__main__":
    test_matches_fake_compression()
    test_appending_tokens_one_by_one()
    test_skipped_layer_is_exact()
    test_memory_is_really_smaller()
    print("All tests passed")