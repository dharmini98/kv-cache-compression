"""Tests for the eviction store"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kvcompress.eviction import EvictingKVStore, H2OPolicy, StreamingLLMPolicy


def test_streamingllm_keeps_sinks_and_recent():
    store = EvictingKVStore(StreamingLLMPolicy(num_sinks=2), budget=8)
    keys = torch.randn(1, 2, 20, 4)
    store.append(0, keys, keys, start_position=0)
    store.evict(0)
    kept = store.positions(0)[0, 0].tolist()
    assert kept == [0, 1, 14, 15, 16, 17, 18, 19], kept
    print(f"  StreamingLLM kept positions {kept}")


def test_h2o_keeps_heavy_hitters_per_head():
    store = EvictingKVStore(H2OPolicy(recent_ratio=0.5), budget=6)
    keys = torch.randn(1, 2, 20, 4)
    store.append(0, keys, keys, start_position=0)
    attention = torch.zeros(1, 2, 1, 20)
    attention[0, 0, 0, [3, 7, 9]] = 1.0
    attention[0, 1, 0, [1, 5, 11]] = 1.0
    store.add_attention(0, attention)
    store.evict(0)
    head0, head1 = store.positions(0)[0, 0].tolist(), store.positions(0)[0, 1].tolist()
    assert head0 == [3, 7, 9, 17, 18, 19], head0
    assert head1 == [1, 5, 11, 17, 18, 19], head1
    assert torch.equal(store.get(0)[0][0, 0], keys[0, 0, [3, 7, 9, 17, 18, 19]])
    print(f"  H2O head 0 kept {head0}, head 1 kept {head1}")


def test_grouped_query_heads_are_summed():
    store = EvictingKVStore(H2OPolicy(), budget=100)
    keys = torch.randn(1, 2, 10, 4)
    store.append(0, keys, keys, start_position=0)
    store.add_attention(0, torch.ones(1, 4, 3, 10))
    assert torch.equal(store._layers[0].scores, torch.full((1, 2, 10), 6.0))
    print("  grouped query heads summed correctly")


def test_memory_stays_bounded_while_streaming():
    torch.manual_seed(0)
    budget = 16
    store = EvictingKVStore(H2OPolicy(), budget=budget)
    store.append(0, torch.randn(1, 2, budget, 64), torch.randn(1, 2, budget, 64), start_position=0)
    first_bytes = store.kv_nbytes()
    for step in range(100):
        position = budget + step
        store.append(0, torch.randn(1, 2, 1, 64), torch.randn(1, 2, 1, 64), start_position=position)
        store.add_attention(0, torch.softmax(torch.randn(1, 2, 1, store.seq_length(0)), dim=-1))
        store.evict(0)
        kept = store.positions(0)[0, 0]
        assert store.seq_length(0) == budget
        assert torch.all(kept[1:] > kept[:-1])
        assert kept[-1].item() == position
    assert store.kv_nbytes() == first_bytes
    overhead = 100 * store.metadata_nbytes() / store.kv_nbytes()
    print(f"  116 tokens streamed, cache stayed at {budget} tokens; bookkeeping overhead {overhead:.1f}%")


if __name__ == "__main__":
    test_streamingllm_keeps_sinks_and_recent()
    test_h2o_keeps_heavy_hitters_per_head()
    test_grouped_query_heads_are_summed()
    test_memory_stays_bounded_while_streaming()
    print("All tests passed")