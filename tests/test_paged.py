"""Tests for the paged KV store"""
import sys
from pathlib import Path
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kvcompress.paged import BlockAllocator, PagedKVStore

LAYERS, HEADS, DIM = 2, 2, 4


def make_store(num_blocks=8, block_size=16):
    return PagedKVStore(LAYERS, num_blocks, block_size, HEADS, DIM)


def append(store, seq_id, n):
    """Append n random tokens to every layer; return what was written per layer."""
    slots = store.reserve(seq_id, n)
    written = []
    for layer in range(LAYERS):
        k, v = torch.randn(1, HEADS, n, DIM), torch.randn(1, HEADS, n, DIM)
        store.write(slots, layer, k, v)
        written.append((k, v))
    return written


def joined(chunks, layer, which):
    return torch.cat([chunk[layer][which] for chunk in chunks], dim=2)


def test_allocator_free_list_and_ref_counts():
    alloc = BlockAllocator(3)
    blocks = [alloc.allocate() for _ in range(3)]
    try:
        alloc.allocate()
        raise AssertionError("expected MemoryError")
    except MemoryError:
        pass
    alloc.share(blocks[0])
    alloc.release(blocks[0])
    assert alloc.num_free == 0
    alloc.release(blocks[0])
    assert alloc.num_free == 1
    print("  allocator: hands out blocks, refuses when full, frees only at ref count 0")


def test_append_and_read_across_blocks():
    store = make_store()
    store.add_sequence("a")
    chunks = [append(store, "a", 20)] + [append(store, "a", 1) for _ in range(17)]
    for layer in range(LAYERS):
        k, v = store.read("a", layer)
        assert torch.equal(k, joined(chunks, layer, 0)) and torch.equal(v, joined(chunks, layer, 1))
    assert store.stats()["blocks_used"] == 3
    print(f"  37 tokens stored in 3 blocks {store.tables['a']} and read back exactly")


def test_fork_shares_blocks_and_copy_on_write():
    store = make_store()
    store.add_sequence("parent")
    prompt = append(store, "parent", 20)
    store.fork("parent", "child")
    assert store.stats()["blocks_used"] == 2
    new = append(store, "child", 1)
    p, c = store.tables["parent"], store.tables["child"]
    assert c[0] == p[0] and c[1] != p[1]
    assert store.stats()["blocks_used"] == 3
    for layer in range(LAYERS):
        assert torch.equal(store.read("parent", layer)[0], joined([prompt], layer, 0))
        assert torch.equal(store.read("child", layer)[0], joined([prompt, new], layer, 0))
    print(f"  fork shared blocks {p}; copy-on-write gave the child {c}; parent unchanged")


def test_free_returns_every_block():
    store = make_store()
    store.add_sequence("parent")
    append(store, "parent", 20)
    store.fork("parent", "child")
    append(store, "child", 5)
    store.free_sequence("parent")
    store.free_sequence("child")
    assert store.stats()["blocks_free"] == 8 and all(c == 0 for c in store.allocator.ref_counts)
    print("  after freeing all sequences: every block back on the free list, no leaks")


def test_out_of_memory_changes_nothing():
    store = make_store(num_blocks=2)
    store.add_sequence("a")
    try:
        store.reserve("a", 40)
        raise AssertionError("expected MemoryError")
    except MemoryError:
        pass
    assert store.lengths["a"] == 0 and store.stats()["blocks_free"] == 2
    print("  request too big: refused before changing any state")


def test_many_conversations_interleaved():
    store = make_store(num_blocks=12, block_size=4)
    written = {name: [] for name in "ABC"}
    for name in "ABC":
        store.add_sequence(name)
    for step in range(6):                             # A, B and C take turns adding tokens
        for name, n in zip("ABC", (3, 2, 1)):
            written[name].append(append(store, name, n))
    print(f"  interleaved tables: A {store.tables['A']}, B {store.tables['B']}, C {store.tables['C']}")
    for name in "ABC":
        for layer in range(LAYERS):
            assert torch.equal(store.read(name, layer)[0], joined(written[name], layer, 0)), name

    freed = set(store.tables["B"])
    store.free_sequence("B")                          # B finishes in the middle
    store.add_sequence("D")
    written["D"] = [append(store, "D", 10)]           # D needs 3 blocks
    assert set(store.tables["D"]) <= freed            # reuses B's freed gaps
    for name in "ACD":
        for layer in range(LAYERS):
            assert torch.equal(store.read(name, layer)[0], joined(written[name], layer, 0)), name
    print(f"  B freed {sorted(freed)}; new conversation D reused {store.tables['D']}; A and C untouched")

def test_blocks_needed_matches_reserve():
    store = PagedKVStore(1, 8, 4, 1, 2)
    store.add_sequence("a")
    for n in (3, 1, 5, 4):
        expected = store.blocks_needed("a", n)
        before = store.allocator.num_free
        store.reserve("a", n)
        assert before - store.allocator.num_free == expected
    print("  blocks_needed: predicted exactly what reserve took for 3, 1, 5, 4 tokens")


def test_blocks_needed_counts_copy_on_write():
    store = PagedKVStore(1, 8, 4, 1, 2)
    store.add_sequence("p")
    store.reserve("p", 6)
    store.fork("p", "c")
    assert store.blocks_needed("c", 1) == 1
    before = store.allocator.num_free
    store.reserve("c", 1)
    assert before - store.allocator.num_free == 1
    print("  blocks_needed: counts the extra block copy-on-write needs after a fork")

def test_blocks_needed_does_not_change_state():
    store = PagedKVStore(1, 2, 4, 1, 2)
    store.add_sequence("a")
    assert store.blocks_needed("a", 100) == 25
    assert store.allocator.num_free == 2
    assert store.tables["a"] == [] and store.lengths["a"] == 0
    print("  blocks_needed: answers without changing any state")

if __name__ == "__main__":
    test_allocator_free_list_and_ref_counts()
    test_append_and_read_across_blocks()
    test_fork_shares_blocks_and_copy_on_write()
    test_free_returns_every_block()
    test_out_of_memory_changes_nothing()
    test_many_conversations_interleaved()
    test_blocks_needed_matches_reserve()
    test_blocks_needed_counts_copy_on_write()
    test_blocks_needed_does_not_change_state()
    print("All tests passed")