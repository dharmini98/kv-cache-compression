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



def _pack_aligned(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Fast path for 1, 2, 4 or 8 bits: codes never straddle a byte, so we work on bytes directly.

    Each byte holds 8 // bits codes; code j goes into bits [j*bits, (j+1)*bits) (lowest first,
    the same layout as the general path).
    """
    per_byte = 8 // bits
    padding = (-codes.numel()) % per_byte
    if padding:
        codes = torch.cat([codes, codes.new_zeros(padding)])
    groups = codes.view(-1, per_byte)                   # one row per output byte
    packed = groups[:, 0].clone()
    for j in range(1, per_byte):                        # at most 8 steps, each over all bytes at once
        packed |= groups[:, j] << (bits * j)
    return packed


def _unpack_aligned(packed: torch.Tensor, bits: int, num_codes: int) -> torch.Tensor:
    """Reverse of _pack_aligned. For 4 bits: low code = byte & 0xF, high code = byte >> 4."""
    per_byte = 8 // bits
    mask = (1 << bits) - 1
    parts = [(packed >> (bits * j)) & mask for j in range(per_byte)]
    return torch.stack(parts, dim=1).reshape(-1)[:num_codes]

def pack(codes: torch.Tensor, bits: int, fast: bool = True) -> torch.Tensor:
    """Pack integer codes in [0, 2**bits) into a 1-D uint8 tensor."""
    if not 1 <= bits <= 8:
        raise ValueError("bits must be between 1 and 8")
    flat = codes.reshape(-1).to(torch.int32)
    if flat.numel() and int(flat.max()) >= 2**bits:
        raise ValueError(f"a code does not fit in {bits} bits")
    if fast and 8 % bits == 0:          # 1, 2, 4, 8 bits: use the byte-aligned fast path
        return _pack_aligned(flat.to(torch.uint8), bits)

    shifts = torch.arange(bits, dtype=torch.int32, device=flat.device)
    bit_stream = ((flat[:, None] >> shifts) & 1).reshape(-1)       # lowest bit first
    padding = (-bit_stream.numel()) % 8                              # fill up the last byte
    if padding:
        bit_stream = torch.cat([bit_stream, bit_stream.new_zeros(padding)])

    byte_weights = 1 << torch.arange(8, dtype=torch.int32, device=flat.device)  # 1, 2, 4, ..., 128
    return (bit_stream.reshape(-1, 8) * byte_weights).sum(dim=1).to(torch.uint8)

def unpack(packed: torch.Tensor, bits: int, shape, fast: bool = True) -> torch.Tensor:
    """Reverse of pack(): return uint8 codes with the given shape."""
    num_codes = math.prod(shape)
    if fast and 8 % bits == 0:
        return _unpack_aligned(packed, bits, num_codes).reshape(shape)
    shifts8 = torch.arange(8, dtype=torch.int32, device=packed.device)
    bit_stream = ((packed.to(torch.int32)[:, None] >> shifts8) & 1).reshape(-1)
    bit_stream = bit_stream[: num_codes * bits]                      # drop the padding

    code_weights = 1 << torch.arange(bits, dtype=torch.int32, device=packed.device)
    codes = (bit_stream.reshape(num_codes, bits) * code_weights).sum(dim=1)
    return codes.to(torch.uint8).reshape(shape)