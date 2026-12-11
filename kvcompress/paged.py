"""Paged KV cache: fixed-size blocks in a shared pool with per-sequence block tables."""
import torch


class BlockAllocator:
    """Free list of physical block ids plus a reference count per block."""

    def __init__(self, num_blocks: int):
        self.num_blocks = num_blocks
        self._free = list(range(num_blocks - 1, -1, -1))
        self.ref_counts = [0] * num_blocks

    @property
    def num_free(self) -> int:
        return len(self._free)

    def allocate(self) -> int:
        if not self._free:
            raise MemoryError("out of KV cache blocks")
        block = self._free.pop()
        self.ref_counts[block] = 1
        return block

    def share(self, block: int) -> None:
        self.ref_counts[block] += 1

    def release(self, block: int) -> None:
        self.ref_counts[block] -= 1
        if self.ref_counts[block] == 0:
            self._free.append(block)


class PagedKVStore:
    """One pre-allocated pool of KV blocks shared by many sequences (requests)."""

    def __init__(self, num_layers: int, num_blocks: int, block_size: int, kv_heads: int,
                 head_dim: int, dtype=torch.float32):
        self.block_size = block_size
        self.allocator = BlockAllocator(num_blocks)
        self._make_pools(num_layers, num_blocks, block_size, kv_heads, head_dim, dtype)
        self.tables = {}
        self.lengths = {}

    def _make_pools(self, num_layers, num_blocks, block_size, kv_heads, head_dim, dtype):
        shape = (num_layers, num_blocks, kv_heads, block_size, head_dim)
        self.keys = torch.zeros(shape, dtype=dtype)
        self.values = torch.zeros(shape, dtype=dtype)

    def _pools(self):
        return [self.keys, self.values]

    def _on_fork(self, parent_id, child_id) -> None:
        pass

    def _on_free(self, seq_id) -> None:
        pass

    def add_sequence(self, seq_id) -> None:
        if seq_id in self.tables:
            raise ValueError(f"sequence {seq_id!r} already exists")
        self.tables[seq_id] = []
        self.lengths[seq_id] = 0

    def fork(self, parent_id, child_id) -> None:
        """New sequence sharing all of the parent's blocks (prefix sharing, no copying)."""
        if child_id in self.tables:
            raise ValueError(f"sequence {child_id!r} already exists")
        for block in self.tables[parent_id]:
            self.allocator.share(block)
        self.tables[child_id] = list(self.tables[parent_id])
        self.lengths[child_id] = self.lengths[parent_id]
        self._on_fork(parent_id, child_id)

    def free_sequence(self, seq_id) -> None:
        for block in self.tables.pop(seq_id):
            self.allocator.release(block)
        del self.lengths[seq_id]
        self._on_free(seq_id)

    def _last_block_shared(self, seq_id) -> bool:
        table, length = self.tables[seq_id], self.lengths[seq_id]
        return bool(length % self.block_size) and self.allocator.ref_counts[table[-1]] > 1

    def blocks_for_tokens(self, num_tokens: int) -> int:
        return -(-num_tokens // self.block_size)

    def blocks_needed(self, seq_id, num_tokens: int) -> int:
        """Free blocks reserve(seq_id, num_tokens) would take, without changing any state."""
        grow = self.blocks_for_tokens(self.lengths[seq_id] + num_tokens) - len(self.tables[seq_id])
        return grow + self._last_block_shared(seq_id)

    def reserve(self, seq_id, num_tokens: int):
        """Make room for num_tokens new tokens and return their (block, offset) slots."""
        if self.blocks_needed(seq_id, num_tokens) > self.allocator.num_free:
            raise MemoryError("out of KV cache blocks")  # checked before changing any state
        table, start = self.tables[seq_id], self.lengths[seq_id]
        if self._last_block_shared(seq_id):
            table[-1] = self._copy_on_write(table[-1])
        slots = []
        for pos in range(start, start + num_tokens):
            if pos % self.block_size == 0:
                table.append(self.allocator.allocate())
            slots.append((table[pos // self.block_size], pos % self.block_size))
        self.lengths[seq_id] = start + num_tokens
        return slots

    def _copy_on_write(self, block: int) -> int:
        new_block = self.allocator.allocate()
        for pool in self._pools():
            pool[:, new_block] = pool[:, block]
        self.allocator.release(block)
        return new_block

    def write(self, slots, layer_idx: int, keys: torch.Tensor, values: torch.Tensor, seq_id=None) -> None:
        """keys/values: (1, kv_heads, num_tokens, head_dim), one per slot."""
        blocks = torch.tensor([b for b, _ in slots])
        offsets = torch.tensor([o for _, o in slots])
        self.keys[layer_idx][blocks, :, offsets] = keys[0].permute(1, 0, 2).to(self.keys.dtype)
        self.values[layer_idx][blocks, :, offsets] = values[0].permute(1, 0, 2).to(self.values.dtype)

    def _gather(self, pool: torch.Tensor, table: torch.Tensor, n: int) -> torch.Tensor:
        """Lay a sequence's blocks end to end: (kv_heads, n, ...)."""
        blocks = pool[table]
        heads = blocks.shape[1]
        order = (1, 0, *range(2, blocks.dim()))
        return blocks.permute(*order).reshape(heads, -1, *blocks.shape[3:])[:, :n]

    def read(self, seq_id, layer_idx: int):
        """Gather a sequence's blocks in order: (1, kv_heads, length, head_dim)."""
        table, n = torch.tensor(self.tables[seq_id]), self.lengths[seq_id]
        return (self._gather(self.keys[layer_idx], table, n).unsqueeze(0),
                self._gather(self.values[layer_idx], table, n).unsqueeze(0))

    def bytes_per_block(self) -> int:
        return sum(pool[:, 0].numel() * pool.element_size() for pool in self._pools())

    def stats(self) -> dict:
        used = self.allocator.num_blocks - self.allocator.num_free
        return {"blocks_used": used, "blocks_free": self.allocator.num_free,
                "slots_used": used * self.block_size, "logical_tokens": sum(self.lengths.values())}