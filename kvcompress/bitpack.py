"""Bit packing: store b-bit integer codes back-to-back instead of one code per byte.

A 3-bit code stored in a uint8 wastes 5 of its 8 bits. Packing writes all codes as one
continuous stream of bits, so n codes of b bits take ceil(n * b / 8) bytes.

Vectorized (no Python loops over codes):
  pack:   codes -> each code split into its b bits -> one flat bit stream -> groups of 8 -> bytes
  unpack: bytes -> each byte split into 8 bits -> flat bit stream -> groups of b -> codes
Time O(n * b); the intermediate bit stream temporarily uses more memory than the result.
"""
import math

import torch


def packed_size(num_codes: int, bits: int) -> int:
    """Bytes needed to store num_codes codes of `bits` bits each."""
    return (num_codes * bits + 7) // 8


def pack(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack integer codes in [0, 2**bits) into a 1-D uint8 tensor."""
    if not 1 <= bits <= 8:
        raise ValueError("bits must be between 1 and 8")
    flat = codes.reshape(-1).to(torch.int32)
    if flat.numel() and int(flat.max()) >= 2**bits:
        raise ValueError(f"a code does not fit in {bits} bits")

    shifts = torch.arange(bits, dtype=torch.int32, device=flat.device)
    bit_stream = ((flat[:, None] >> shifts) & 1).reshape(-1)       # lowest bit first
    padding = (-bit_stream.numel()) % 8                              # fill up the last byte
    if padding:
        bit_stream = torch.cat([bit_stream, bit_stream.new_zeros(padding)])

    byte_weights = 1 << torch.arange(8, dtype=torch.int32, device=flat.device)  # 1, 2, 4, ..., 128
    return (bit_stream.reshape(-1, 8) * byte_weights).sum(dim=1).to(torch.uint8)


def unpack(packed: torch.Tensor, bits: int, shape) -> torch.Tensor:
    """Reverse of pack(): return uint8 codes with the given shape."""
    num_codes = math.prod(shape)
    shifts8 = torch.arange(8, dtype=torch.int32, device=packed.device)
    bit_stream = ((packed.to(torch.int32)[:, None] >> shifts8) & 1).reshape(-1)
    bit_stream = bit_stream[: num_codes * bits]                      # drop the padding

    code_weights = 1 << torch.arange(bits, dtype=torch.int32, device=packed.device)
    codes = (bit_stream.reshape(num_codes, bits) * code_weights).sum(dim=1)
    return codes.to(torch.uint8).reshape(shape)