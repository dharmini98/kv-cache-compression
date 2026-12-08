"""KV cache with a per-layer token budget and pluggable eviction policies."""
from dataclasses import dataclass

import torch


class EvictionPolicy:
    name = "base"

    def keep(self, scores: torch.Tensor, budget: int) -> torch.Tensor:
        """Return indices of slots to keep, shape (batch, kv_heads, budget), ascending."""
        raise NotImplementedError


class StreamingLLMPolicy(EvictionPolicy):
    """Keep the first `num_sinks` tokens plus the most recent ones."""
    name = "streamingllm"

    def __init__(self, num_sinks: int = 4):
        self.num_sinks = num_sinks

    def keep(self, scores, budget):
        batch, heads, tokens = scores.shape
        sinks = min(self.num_sinks, budget)
        recent = budget - sinks
        idx = torch.cat([torch.arange(sinks), torch.arange(tokens - recent, tokens)]).to(scores.device)
        return idx.expand(batch, heads, budget)


class H2OPolicy(EvictionPolicy):
    """Keep the most recent tokens plus the highest accumulated-attention older tokens."""
    name = "h2o"

    def __init__(self, recent_ratio: float = 0.5):
        self.recent_ratio = recent_ratio

    def keep(self, scores, budget):
        batch, heads, tokens = scores.shape
        recent = int(budget * self.recent_ratio)
        heavy = budget - recent
        # topk rather than a heap: every step changes every score
        heavy_idx = scores[..., : tokens - recent].topk(heavy, dim=-1).indices
        recent_idx = torch.arange(tokens - recent, tokens, device=scores.device).expand(batch, heads, recent)
        return torch.cat([heavy_idx, recent_idx], dim=-1).sort(dim=-1).values


@dataclass
class LayerState:
    keys: torch.Tensor        # (batch, kv_heads, tokens, head_dim)
    values: torch.Tensor
    scores: torch.Tensor      # (batch, kv_heads, tokens)
    positions: torch.Tensor   # (batch, kv_heads, tokens)


class EvictingKVStore:
    def __init__(self, policy: EvictionPolicy, budget: int):
        if budget < 1:
            raise ValueError("budget must be at least 1")
        self.policy = policy
        self.budget = budget
        self._layers = {}

    def append(self, layer_idx: int, keys: torch.Tensor, values: torch.Tensor, start_position: int) -> None:
        batch, heads, n, _ = keys.shape
        positions = torch.arange(start_position, start_position + n, device=keys.device,
                                 dtype=torch.int32).expand(batch, heads, n)
        scores = torch.zeros(batch, heads, n, device=keys.device, dtype=torch.float32)
        layer = self._layers.get(layer_idx)
        if layer is None:
            self._layers[layer_idx] = LayerState(keys, values, scores, positions)
            return
        layer.keys = torch.cat([layer.keys, keys], dim=2)
        layer.values = torch.cat([layer.values, values], dim=2)
        layer.scores = torch.cat([layer.scores, scores], dim=2)
        layer.positions = torch.cat([layer.positions, positions], dim=2)

    def add_attention(self, layer_idx: int, attention: torch.Tensor) -> None:
        """attention: (batch, query_heads, new_tokens, stored_tokens)."""
        layer = self._layers[layer_idx]
        batch, q_heads, q_len, tokens = attention.shape
        kv_heads = layer.scores.shape[1]
        if tokens != layer.scores.shape[2]:
            raise ValueError("attention must cover exactly the stored tokens")
        # query heads sharing a KV head are summed
        grouped = attention.reshape(batch, kv_heads, q_heads // kv_heads, q_len, tokens)
        layer.scores = layer.scores + grouped.sum(dim=(2, 3)).float()

    def evict(self, layer_idx: int) -> None:
        layer = self._layers[layer_idx]
        if layer.keys.shape[2] <= self.budget:
            return
        keep = self.policy.keep(layer.scores, self.budget)
        keep_kv = keep.unsqueeze(-1).expand(-1, -1, -1, layer.keys.shape[-1])
        layer.keys = layer.keys.gather(2, keep_kv)
        layer.values = layer.values.gather(2, keep_kv)
        layer.scores = layer.scores.gather(2, keep)
        layer.positions = layer.positions.gather(2, keep)

    def get(self, layer_idx: int):
        layer = self._layers[layer_idx]
        return layer.keys, layer.values

    def positions(self, layer_idx: int) -> torch.Tensor:
        return self._layers[layer_idx].positions

    def seq_length(self, layer_idx: int = 0) -> int:
        return self._layers[layer_idx].keys.shape[2]

    def kv_nbytes(self) -> int:
        return sum(t.numel() * t.element_size()
                   for layer in self._layers.values() for t in (layer.keys, layer.values))

    def metadata_nbytes(self) -> int:
        return sum(t.numel() * t.element_size()
                   for layer in self._layers.values() for t in (layer.scores, layer.positions))