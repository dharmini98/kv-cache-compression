"""TurboQuant (Zandieh et al., Google Research, ICLR 2026): MSE version, in PyTorch.

How it compresses one key/value vector:
  1. store its length (norm) and scale it to length 1
  2. multiply by a fixed random rotation. After this, every coordinate follows the same
     known bell-shaped distribution, whatever the input looked like
  3. round each coordinate to the nearest of 2**bits levels, from a table that is
     optimal for that distribution (Lloyd-Max). Stored as a small integer code
Decompressing reverses the steps: look up the levels, rotate back, multiply by the norm.
"""
import torch


def lloyd_max_levels(head_dim: int, bits: int, iters: int = 300, grid_size: int = 100_001) -> torch.Tensor:
    """Optimal rounding levels for one coordinate of a randomly rotated unit vector.

    That coordinate has density f(x) proportional to (1 - x^2)^((d - 3) / 2) on [-1, 1].
    Lloyd-Max alternates two steps until stable:
      - each boundary sits halfway between two neighbouring levels
      - each level moves to the average of the values that round to it
    """
    x = torch.linspace(-1, 1, grid_size, dtype=torch.float64)[1:-1]
    density = (1 - x**2) ** ((head_dim - 3) / 2)
    density = density / density.sum()
    num_levels = 2**bits

    # start each level at an evenly spaced quantile of the distribution
    cdf = torch.cumsum(density, 0)
    targets = (torch.arange(num_levels, dtype=torch.float64) + 0.5) / num_levels
    levels = x[torch.searchsorted(cdf, targets).clamp(max=len(x) - 1)]

    for _ in range(iters):
        boundaries = (levels[1:] + levels[:-1]) / 2
        cell = torch.bucketize(x, boundaries)                    # which level each x rounds to
        weight = torch.zeros(num_levels, dtype=torch.float64).index_add_(0, cell, density)
        total = torch.zeros(num_levels, dtype=torch.float64).index_add_(0, cell, density * x)
        levels = torch.where(weight > 0, total / weight.clamp_min(1e-300), levels)
    return levels.float()


def random_rotation(dim: int, seed: int = 0) -> torch.Tensor:
    """A random orthogonal (rotation) matrix, the same every time for a given seed."""
    generator = torch.Generator().manual_seed(seed)
    a = torch.randn(dim, dim, generator=generator, dtype=torch.float64)
    q, r = torch.linalg.qr(a)
    q = q * torch.sign(torch.diagonal(r))   # makes the rotation uniformly random
    return q.float()


class TurboQuantMSE:
    """Compress vectors of size head_dim to `bits` bits per number (plus one norm per vector)."""

    def __init__(self, head_dim: int, bits: int, seed: int = 0):
        self.head_dim = head_dim
        self.bits = bits
        self.rotation = random_rotation(head_dim, seed)        # (d, d)
        self.levels = lloyd_max_levels(head_dim, bits)          # (2**bits,)
        self.boundaries = (self.levels[1:] + self.levels[:-1]) / 2

    @property
    def bits_per_number(self) -> float:
        """Code bits plus the 16-bit norm shared by each vector."""
        return self.bits + 16 / self.head_dim

    def compress(self, x: torch.Tensor):
        """x: (..., head_dim) -> (codes as uint8, norms as float32)."""
        x = x.float()                                           # do the maths in 32-bit
        norms = x.norm(dim=-1, keepdim=True)
        unit = x / norms.clamp_min(1e-12)
        rotated = unit @ self.rotation.to(x.device).T
        codes = torch.bucketize(rotated, self.boundaries.to(x.device)).to(torch.uint8)
        return codes, norms

    def decompress(self, codes: torch.Tensor, norms: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
        rotated = self.levels.to(codes.device)[codes.long()]
        unit = rotated @ self.rotation.to(codes.device)
        return (unit * norms).to(dtype)

    def roundtrip(self, x: torch.Tensor) -> torch.Tensor:
        """Compress then decompress: the 'fake quantization' used to measure accuracy."""
        codes, norms = self.compress(x)
        return self.decompress(codes, norms, dtype=x.dtype)