"""Paged KV store whose blocks hold bit-packed TurboQuant codes instead of full-precision numbers."""
import torch

from .bitpack import pack, unpack
from .paged import PagedKVStore
from .turboquant import TurboQuantMSE


class PagedTurboQuantStore(PagedKVStore):

    def __init__(self, compressor: TurboQuantMSE, num_layers: int, num_blocks: int, block_size: int,
                 kv_heads: int, head_dim: int, skip_layers=(0,), raw_dtype=torch.float16):
        if head_dim * compressor.bits % 8:
            raise ValueError("head_dim * bits must be a multiple of 8")
        self.compressor = compressor
        self.skip_layers = sorted(skip_layers)
        self.raw_dtype = raw_dtype
        self.key_means = {}
        super().__init__(num_layers, num_blocks, block_size, kv_heads, head_dim)

    def _make_pools(self, num_layers, num_blocks, block_size, kv_heads, head_dim, dtype):
        compressed = [layer for layer in range(num_layers) if layer not in self.skip_layers]
        self._where = {layer: ("raw", i) for i, layer in enumerate(self.skip_layers)}
        self._where.update({layer: ("tq", i) for i, layer in enumerate(compressed)})
        self.head_dim = head_dim
        raw = (len(self.skip_layers), num_blocks, kv_heads, block_size, head_dim)
        codes = (len(compressed), num_blocks, kv_heads, block_size, head_dim * self.compressor.bits // 8)
        norms = (len(compressed), num_blocks, kv_heads, block_size)
        self.raw_keys, self.raw_values = (torch.zeros(raw, dtype=self.raw_dtype) for _ in range(2))
        self.code_keys, self.code_values = (torch.zeros(codes, dtype=torch.uint8) for _ in range(2))
        self.norm_keys, self.norm_values = (torch.zeros(norms, dtype=torch.float16) for _ in range(2))

    def _pools(self):
        return [self.raw_keys, self.raw_values, self.code_keys, self.code_values,
                self.norm_keys, self.norm_values]

    def _on_fork(self, parent_id, child_id):
        # shared blocks were centered with the parent's mean, so the child must use the same one
        for (seq, layer), mean in list(self.key_means.items()):
            if seq == parent_id:
                self.key_means[(child_id, layer)] = mean

    def _on_free(self, seq_id):
        for key in [k for k in self.key_means if k[0] == seq_id]:
            del self.key_means[key]

    def _encode(self, x, code_pool, norm_pool, blocks, offsets):
        n, heads, _ = x.shape
        codes, norms = self.compressor.compress(x)
        code_pool[blocks, :, offsets] = pack(codes, self.compressor.bits).reshape(n, heads, -1)
        norm_pool[blocks, :, offsets] = norms[..., 0].to(torch.float16)

    def _decode(self, code_pool, norm_pool, table, n):
        packed = self._gather(code_pool, table, n)
        norms = self._gather(norm_pool, table, n)
        codes = unpack(packed.reshape(-1), self.compressor.bits, (packed.shape[0], n, self.head_dim))
        return self.compressor.decompress(codes, norms.float().unsqueeze(-1))

    def write(self, slots, layer_idx, keys, values, seq_id=None):
        blocks = torch.tensor([b for b, _ in slots])
        offsets = torch.tensor([o for _, o in slots])
        k, v = keys[0].permute(1, 0, 2).float(), values[0].permute(1, 0, 2).float()
        kind, i = self._where[layer_idx]
        if kind == "raw":
            self.raw_keys[i][blocks, :, offsets] = k.to(self.raw_dtype)
            self.raw_values[i][blocks, :, offsets] = v.to(self.raw_dtype)
            return
        if seq_id is None:
            raise ValueError("seq_id is required for compressed layers")
        if (seq_id, layer_idx) not in self.key_means:
            self.key_means[(seq_id, layer_idx)] = k.mean(dim=0).to(torch.float16)
        mean = self.key_means[(seq_id, layer_idx)].float()
        self._encode(k - mean, self.code_keys[i], self.norm_keys[i], blocks, offsets)
        self._encode(v, self.code_values[i], self.norm_values[i], blocks, offsets)

    def read(self, seq_id, layer_idx):
        table, n = torch.tensor(self.tables[seq_id]), self.lengths[seq_id]
        kind, i = self._where[layer_idx]
        if kind == "raw":
            return (self._gather(self.raw_keys[i], table, n).float().unsqueeze(0),
                    self._gather(self.raw_values[i], table, n).float().unsqueeze(0))
        mean = self.key_means[(seq_id, layer_idx)].float().unsqueeze(1)
        keys = self._decode(self.code_keys[i], self.norm_keys[i], table, n) + mean
        values = self._decode(self.code_values[i], self.norm_values[i], table, n)
        return keys.unsqueeze(0), values.unsqueeze(0)