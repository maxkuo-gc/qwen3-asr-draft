"""Qwen3-ASR's text decoder, rewritten so that the states in its middle can be read and the cache is ours.

The layers are those of `Qwen3ASRForConditionalGeneration`; only the loop over them is written here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

# What the model reads for one chunk. The system prompt is empty; <|audio_pad|> is replaced by one
# position per vector of the audio encoder. The six tokens after the last <|audio_pad|> are
# <|audio_end|> <|im_end|> \n <|im_start|> assistant \n.
PROMPT = (
    "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|>"
    "<|im_end|>\n<|im_start|>assistant\n"
)
SUFFIX = 6
AUDIO = 151_676  # <|audio_pad|>
PAD = 151_643  # <|endoftext|>
EOS = 151_645  # <|im_end|>
ENDS = frozenset({PAD, EOS})
MAX_NEW_TOKENS = 256
MIDDLE_COUNT = 3  # layers the draft model reads besides the last one
MEMORY_LAYER = 21  # the layer whose output at the audio positions is the draft model's "deep" memory


def middle_layers(num_layers: int, count: int = MIDDLE_COUNT) -> tuple[int, ...]:
    """Spread `count` layers over the decoder: 7, 14 and 21 of 28. A layer counts as the layers before it."""
    step = num_layers // (count + 1)
    return tuple(step * (i + 1) for i in range(count)) if step else ()


@dataclass
class Cache:
    """Keys and values of every layer, with room for the whole chunk, written in place."""

    keys: list[torch.Tensor]
    values: list[torch.Tensor]


class Decoder:
    """The decoder of a Qwen3-ASR model: the layers, the embedding and the final norm."""

    def __init__(self, thinker: Any) -> None:
        from qwen_asr.core.transformers_backend.modeling_qwen3_asr import apply_rotary_pos_emb

        self._rotate = apply_rotary_pos_emb
        self.model = thinker.model
        self.layers = self.model.layers
        self.embedding: torch.Tensor = self.model.embed_tokens.weight
        attention = self.layers[0].self_attn
        self.head_dim: int = attention.head_dim
        self.kv_heads: int = attention.k_proj.out_features // self.head_dim

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.model.embed_tokens(tokens)
        return out

    def new_cache(self, room: int) -> Cache:
        shape = (1, self.kv_heads, room, self.head_dim)
        dtype, device = self.embedding.dtype, self.embedding.device
        keys = [torch.zeros(shape, dtype=dtype, device=device) for _ in self.layers]
        values = [torch.zeros(shape, dtype=dtype, device=device) for _ in self.layers]
        return Cache(keys, values)

    def forward(
        self, x: torch.Tensor, at: int, cache: Cache, keep: tuple[int, ...] = ()
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Read embeddings into the cache from slot `at` on.

        Args:
            x: (1, n, width). Slot i holds position i.
            keep: Layers to return the output of, counting the layers before it: 7 is the output of the
                seventh layer, the input of the eighth.

        Returns:
            The output of the last layer after the final norm, and the kept layers, all (1, n, width).
        """
        n, device = x.shape[1], x.device
        pos = torch.arange(at, at + n, device=device)
        cos, sin = self.model.rotary_emb(x, pos[None])
        mask = (torch.arange(at + n, device=device)[None] <= pos[:, None]) if n > 1 else None
        kept = []
        for i, layer in enumerate(self.layers):
            attention, h = layer.self_attn, layer.input_layernorm(x)
            q = attention.q_norm(attention.q_proj(h).view(1, n, -1, self.head_dim)).transpose(1, 2)
            k = attention.k_norm(attention.k_proj(h).view(1, n, -1, self.head_dim)).transpose(1, 2)
            v = attention.v_proj(h).view(1, n, -1, self.head_dim).transpose(1, 2)
            q, k = self._rotate(q, k, cos, sin)
            cache.keys[i][:, :, at : at + n], cache.values[i][:, :, at : at + n] = k, v
            seen = F.scaled_dot_product_attention(
                q,
                cache.keys[i][:, :, : at + n],
                cache.values[i][:, :, : at + n],
                attn_mask=mask,
                enable_gqa=True,
                scale=attention.scaling,
            )
            x = x + attention.o_proj(seen.transpose(1, 2).reshape(1, n, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
            if i + 1 in keep:
                kept.append(x)
        last: torch.Tensor = self.model.norm(x)
        return last, kept

    def logits(self, states: torch.Tensor) -> torch.Tensor:
        """Qwen ties the output matrix to the token embedding."""
        return states @ self.embedding.T


def load_model(name: str, dtype: torch.dtype) -> Any:
    from qwen_asr.core.transformers_backend.modeling_qwen3_asr import Qwen3ASRForConditionalGeneration

    return Qwen3ASRForConditionalGeneration.from_pretrained(name, dtype=dtype)


def load_processor(name: str) -> Any:
    from qwen_asr.core.transformers_backend.processing_qwen3_asr import Qwen3ASRProcessor

    return Qwen3ASRProcessor.from_pretrained(name)
