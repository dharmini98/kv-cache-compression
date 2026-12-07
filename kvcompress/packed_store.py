"""A KV store that really keeps TurboQuant-compressed keys and values in memory.

TurboQuantCache does "fake" compression (compress, then immediately decompress) to measure
accuracy. This store keeps the compressed form instead: bit-packed codes + one 16-bit norm per
vector, so memory is really saved and can be measured with nbytes().

Data structure: for each layer, an append-only list of blocks (one per append call: the prompt,
then one per generated token). Appending is O(1); reading a layer decodes every block and joins
them, which is O(tokens) per read.
"""
import math
from dataclasses import dataclass, field

import torch

from .bitpack import pack, unpack
from .turboquant import TurboQuantMSE


@dataclass
class CompressedBlock:
    """Vectors stored as bit-packed TurboQuant codes plus one float16 norm per vector."""
    packed: torch.Tensor    # uint8, bit-packed codes
    norms: torch.Tensor     # float16, one per vector
    shape: tuple            # original shape, e.g. (batch, kv_heads, tokens, head_dim)

    def decode(self, compressor: TurboQuantMSE) -> torch.Tensor:
        codes = unpack(self.packed, compressor.bits, self.shape)
        return compressor.decompress(codes, self.norms.float())

    def nbytes(self) -> int:
        return self.packed.numel() * self.packed.element_size() + self.norms.numel() * self.norms.element_size()

    def fp16_nbytes(self) -> int:
        return math.prod(self.shape) * 2


@dataclass
class RawBlock:
    """Vectors stored uncompressed as float16 (used for protected layers)."""
    data: torch.Tensor

    def decode(self, compressor: TurboQuantMSE) -> torch.Tensor:
        return self.data.float()

    def nbytes(self) -> int:
        return self.data.numel() * self.data.element_size()

    def fp16_nbytes(self) -> int:
        return self.data.numel() * 2


@dataclass
class LayerStore:
    """Everything stored for one layer."""
    key_blocks: list = field(default_factory=list)
    value_blocks: list = field(default_factory=list)
    key_mean: torch.Tensor = None      # float16 "platform" for centering, set on first append


class PackedKVStore:
    """Stores keys/values per layer in compressed form and measures the real memory used."""

    def __init__(self, compressor: TurboQuantMSE, center_keys: bool = True, skip_layers=()):
        self.compressor = compressor
        self.center_keys = center_keys
        self.skip_layers = set(skip_layers)     # layers kept uncompressed (e.g. Qwen's layer 0)
        self._layers = {}                       # layer_idx -> LayerStore

    def _encode(self, x: torch.Tensor) -> CompressedBlock:
        codes, norms = self.compressor.compress(x)
        return CompressedBlock(pack(codes, self.compressor.bits), norms.to(torch.float16), tuple(codes.shape))

    def append(self, layer_idx: int, keys: torch.Tensor, values: torch.Tensor) -> None:
        """Add new keys/values (shape: batch, kv_heads, tokens, head_dim) to a layer. O(1) bookkeeping."""
        layer = self._layers.setdefault(layer_idx, LayerStore())
        if layer_idx in self.skip_layers:
            layer.key_blocks.append(RawBlock(keys.to(torch.float16)))
            layer.value_blocks.append(RawBlock(values.to(torch.float16)))
            return
        keys = keys.float()
        if self.center_keys:
            if layer.key_mean is None:
                layer.key_mean = keys.mean(dim=-2, keepdim=True).to(torch.float16)
            keys = keys - layer.key_mean.float()
        layer.key_blocks.append(self._encode(keys))
        layer.value_blocks.append(self._encode(values))

    def get(self, layer_idx: int):
        """Decode and return all stored keys and values for a layer. O(tokens) work."""
        layer = self._layers[layer_idx]
        keys = torch.cat([b.decode(self.compressor) for b in layer.key_blocks], dim=-2)
        values = torch.cat([b.decode(self.compressor) for b in layer.value_blocks], dim=-2)
        if layer.key_mean is not None:
            keys = keys + layer.key_mean.float()
        return keys, values

    def nbytes(self) -> int:
        """Real bytes held: packed codes, norms, raw layers and key means."""
        total = 0
        for layer in self._layers.values():
            total += sum(b.nbytes() for b in layer.key_blocks + layer.value_blocks)
            if layer.key_mean is not None:
                total += layer.key_mean.numel() * layer.key_mean.element_size()
        return total

    def fp16_nbytes(self) -> int:
        """What the same keys/values would take stored normally in float16."""
        return sum(b.fp16_nbytes() for layer in self._layers.values()
                   for b in layer.key_blocks + layer.value_blocks)