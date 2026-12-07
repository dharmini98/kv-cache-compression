"""Tests for bit packing. Run: python tests/test_bitpack.py"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kvcompress.bitpack import pack, packed_size, unpack


def test_roundtrip_all_bit_widths():
    torch.manual_seed(0)
    for bits in range(1, 9):
        for shape in [(1,), (7,), (13, 5), (1, 2, 91, 64)]:        # includes sizes not divisible by 8
            codes = torch.randint(0, 2**bits, shape, dtype=torch.uint8)
            packed = pack(codes, bits)
            assert packed.dtype == torch.uint8
            assert packed.numel() == packed_size(codes.numel(), bits)
            assert torch.equal(unpack(packed, bits, shape), codes), f"mismatch at {bits} bits, {shape}"
    print("  round-trip exact for 1-8 bits and odd shapes")


def test_known_bit_layout():
    # codes 1, 2, 3 at 2 bits -> bits (lowest first) 10 01 11 -> one byte 0b00111001 = 57
    packed = pack(torch.tensor([1, 2, 3], dtype=torch.uint8), bits=2)
    assert packed.tolist() == [57]
    print("  bit layout matches a hand-worked example")


def test_rejects_codes_that_do_not_fit():
    try:
        pack(torch.tensor([8], dtype=torch.uint8), bits=3)        # 8 needs 4 bits
    except ValueError:
        print("  oversized code correctly rejected")
        return
    raise AssertionError("expected ValueError")


def test_memory_on_kv_shaped_codes():
    shape = (1, 2, 1024, 64)                                       # one layer's keys, 1,024 tokens
    codes = torch.randint(0, 8, shape, dtype=torch.uint8)
    packed = pack(codes, bits=3)
    fp16_bytes = codes.numel() * 2
    print(f"  1,024 tokens of one layer's keys: fp16 {fp16_bytes:,} B | uint8 codes "
          f"{codes.numel():,} B | packed 3-bit {packed.numel():,} B "
          f"({fp16_bytes / packed.numel():.2f}x smaller than fp16)")
    assert packed.numel() == codes.numel() * 3 // 8

def test_fast_path_matches_general_path():
    """The fast path must produce byte-for-byte the same result as the general path."""
    import time
    torch.manual_seed(0)
    for bits in (1, 2, 4, 8):
        codes = torch.randint(0, 2**bits, (1, 2, 333, 64), dtype=torch.uint8)
        assert torch.equal(pack(codes, bits), pack(codes, bits, fast=False)), f"{bits}-bit bytes differ"
    print("  fast path gives identical bytes to the general path (1, 2, 4, 8 bits)")

    shape = (1, 2, 4096, 64)                     # one layer's keys for 4,096 tokens
    packed = pack(torch.randint(0, 16, shape, dtype=torch.uint8), 4)
    timings = {}
    for fast in (False, True):
        unpack(packed, 4, shape, fast=fast)      # warm-up
        start = time.perf_counter()
        for _ in range(10):
            unpack(packed, 4, shape, fast=fast)
        timings[fast] = (time.perf_counter() - start) / 10 * 1000
    print(f"  4-bit unpack, 4,096 tokens: general {timings[False]:.2f} ms, fast {timings[True]:.2f} ms "
          f"({timings[False] / timings[True]:.0f}x faster)")

if __name__ == "__main__":
    test_roundtrip_all_bit_widths()
    test_known_bit_layout()
    test_rejects_codes_that_do_not_fit()
    test_memory_on_kv_shaped_codes()
    test_fast_path_matches_general_path()
    print("All tests passed")