"""KV caches that plug compression methods into Hugging Face models.

Hugging Face attention layers call cache.update(new_keys, new_values, layer_idx) and then
attend to whatever it returns. Overriding update() lets us change what the model sees.
"""
from transformers import DynamicCache

from .turboquant import TurboQuantMSE


class TurboQuantCache(DynamicCache):
    """A DynamicCache that passes new keys and values through TurboQuant before storing them.

    This is 'fake' compression: values are compressed then immediately decompressed, so the
    model sees exactly what real TurboQuant would give it (accuracy is real), but the cache
    still holds full-size numbers (memory is not actually saved).

    target:      compress "keys", "values" or "both".
    center_keys: subtract each layer's mean key (per head) before compressing and add it back
                 after. Qwen's keys are dominated by a constant shared by all tokens (the
                 "platform"); it carries no information for attention but would otherwise use
                 up TurboQuant's precision. The mean comes from the first block of tokens.
    layers:      which layer numbers to compress (None = all). Other layers are stored untouched.
    """

    def __init__(self, compressor: TurboQuantMSE, target: str = "both",
                 center_keys: bool = False, layers=None):
        super().__init__()
        if target not in ("both", "keys", "values"):
            raise ValueError("target must be 'both', 'keys' or 'values'")
        self.compressor = compressor
        self.target = target
        self.center_keys = center_keys
        self.compress_layers = None if layers is None else set(layers)  # set: instant "is it in?" check
        self.key_means = {}         # layer_idx -> mean key, shape (batch, kv_heads, 1, head_dim)
        self.compressed_calls = 0   # lets experiments confirm the model really used this cache

    def _compress_keys(self, key_states, layer_idx):
        if not self.center_keys:
            return self.compressor.roundtrip(key_states)
        if layer_idx not in self.key_means:
            # the "platform": the part of the key shared by all tokens
            self.key_means[layer_idx] = key_states.mean(dim=-2, keepdim=True)
        mean = self.key_means[layer_idx]
        # compress only the personal part, then put the platform back
        return self.compressor.roundtrip(key_states - mean) + mean

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        self.compressed_calls += 1
        if self.compress_layers is not None and layer_idx not in self.compress_layers:
            # this layer is not selected for compression: store as-is
            return super().update(key_states, value_states, layer_idx, *args, **kwargs)
        if self.target in ("both", "keys"):
            key_states = self._compress_keys(key_states, layer_idx)
        if self.target in ("both", "values"):
            value_states = self.compressor.roundtrip(value_states)
        return super().update(key_states, value_states, layer_idx, *args, **kwargs)