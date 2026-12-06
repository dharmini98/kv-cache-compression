"""Check the PyTorch TurboQuant against the numbers in the paper. Run: python tests/test_turboquant.py"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # so `kvcompress` can be imported
from kvcompress.turboquant import TurboQuantMSE

HEAD_DIM = 64   # Qwen2.5-0.5B's head dimension
# Paper's distortion for unit vectors (rounded; the exact 3-bit optimum is ~0.034)
PAPER = {1: 0.36, 2: 0.117, 3: 0.03, 4: 0.009}


def test_distortion_matches_paper():
    torch.manual_seed(0)
    x = torch.randn(20_000, HEAD_DIM)
    x = x / x.norm(dim=-1, keepdim=True)                 # unit vectors, as in the paper
    for bits, expected in PAPER.items():
        tq = TurboQuantMSE(HEAD_DIM, bits)
        error = ((tq.roundtrip(x) - x) ** 2).sum(-1).mean().item()
        print(f"  {bits}-bit: distortion {error:.4f}   (paper ~{expected})")
        assert abs(error - expected) / expected < 0.15, f"{bits}-bit distortion off: {error}"


def test_works_on_kv_cache_shapes():
    keys = torch.randn(1, 2, 91, HEAD_DIM)                 # (batch, kv_heads, tokens, head_dim)
    tq = TurboQuantMSE(HEAD_DIM, bits=3)
    codes, norms = tq.compress(keys)
    assert codes.shape == keys.shape and codes.dtype == torch.uint8
    assert int(codes.max()) < 2**3
    out = tq.roundtrip(keys)
    assert out.shape == keys.shape and out.dtype == keys.dtype
    rel_error = ((out - keys).norm() / keys.norm()).item()
    print(f"  3-bit relative error on a KV-shaped tensor: {rel_error:.3f}")
    assert rel_error < 0.25


if __name__ == "__main__":
    print("Distortion vs paper:")
    test_distortion_matches_paper()
    print("KV cache shapes:")
    test_works_on_kv_cache_shapes()
    print("All tests passed")