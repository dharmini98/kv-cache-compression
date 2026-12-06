"""KV caches that plug compression methods into Hugging Face models.

Hugging Face attention layers call cache.update(new_keys, new_values, layer_idx) and then
attend to whatever it returns. Overriding update() lets us change what the model sees.
"""
from transformers import DynamicCache

from .turboquant import TurboQuantMSE


class TurboQuantCache(DynamicCache):
    """A DynamicCache that passes every new key and value through TurboQuant before storing it.

    This is 'fake' compression: values are compressed then immediately decompressed, so the
    model sees exactly what real TurboQuant would give it (accuracy is real), but the cache
    still holds full-size numbers (memory is not actually saved).
    """

    def __init__(self, compressor: TurboQuantMSE, target: str = "both"):
        super().__init__()
        if target not in ("both", "keys", "values"):
            raise ValueError("target must be 'both', 'keys' or 'values'")
        self.compressor = compressor
        self.target = target
        self.compressed_calls = 0   # lets experiments confirm the model really used this cache

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        if self.target in ("both", "keys"):
            key_states = self.compressor.roundtrip(key_states)
        if self.target in ("both", "values"):
            value_states = self.compressor.roundtrip(value_states)
        self.compressed_calls += 1
        return super().update(key_states, value_states, layer_idx, *args, **kwargs)