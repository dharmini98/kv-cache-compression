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


if __name__ == "__main__":
    test_roundtrip_all_bit_widths()
    test_known_bit_layout()
    test_rejects_codes_that_do_not_fit()
    test_memory_on_kv_shaped_codes()
    print("All tests passed")