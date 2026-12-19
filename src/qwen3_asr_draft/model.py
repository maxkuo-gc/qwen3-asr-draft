"""The draft model: small blocks that look at the audio and at Qwen3-ASR's own states."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn

IGNORE = -100
QWEN_VOCABULARY = 151_936  # rows of Qwen3-ASR's token embedding; the same for the 0.6B and the 1.7B model

Audio = list[tuple[torch.Tensor, torch.Tensor]]


@dataclass(frozen=True)
class DraftConfig:
    """Args:
    width, heads, kv_heads, head_dim, hidden: Sizes of Qwen's decoder layers: the width, the query heads, the
        key and value heads, the width of a head and the width of the feed-forward layer.
    blocks: Blocks of the draft model.
    middle: The decoder layers whose outputs it reads besides the last one. A layer counts as the number of
        layers it comes after, so 7 is the output of the seventh layer.
    guesses: Tokens it guessed in a row during training.
    eps: The epsilon of the RMSNorms.
    vocab: 0 to pick among all of Qwen's tokens, otherwise among this many frequent ones (`vocab_ids`).
    rope_theta: Above 0, queries and audio keys are rotated by their positions in Qwen's sequence, with this
        theta (Qwen's own). 0 means no positions at all.
    memory: What the blocks attend to. "aut" is the output of the audio encoder, which Qwen reads as the
        input of its first layer. "deep" is Qwen's hidden state at the audio positions after layer
        `memory_layer`, which has already been mixed with the text.
    memory_layer: The layer whose output the "deep" memory is, counted like `middle`. New models take 21 (the
        `features` option), the first ones 27 of 28, the input of the last layer. Every config.json says
        which, so this default only serves configs from before the field existed.
    base_model: The Qwen3-ASR checkpoint it belongs to. It is useless with any other.
    """

    width: int = 1024
    heads: int = 16
    kv_heads: int = 8
    head_dim: int = 128
    hidden: int = 3072
    blocks: int = 1
    middle: tuple[int, ...] = (7, 14, 21)
    guesses: int = 5
    eps: float = 1e-6
    vocab: int = 0
    rope_theta: float = 0.0
    memory: str = "aut"
    memory_layer: int = 27
    base_model: str = ""


def public_name(model: str) -> str:
    """What to call a model in files that may be published: never the path of a local folder."""
    return Path(model).resolve().name if Path(model).is_dir() else model


def rope(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    """Qwen's rotary embedding. With the same position for time, height and width, MRoPE is this one.

    Args:
        x: (batch, heads, positions, head_dim).
        pos: (batch, positions).
    """
    d = x.shape[-1]
    inverse = 1.0 / theta ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    angle = pos.float()[..., None] * inverse
    emb = torch.cat([angle, angle], dim=-1)[:, None]
    cos, sin = emb.cos().to(x.dtype), emb.sin().to(x.dtype)
    half = d // 2
    return x * cos + torch.cat([-x[..., half:], x[..., :half]], dim=-1) * sin


class Block(nn.Module):
    """Attention to the audio, then a SwiGLU feed-forward layer. No self-attention, so there is no cache.

    The shapes are those of one of Qwen's decoder layers, and so are the names of the weights.
    """

    def __init__(self, config: DraftConfig) -> None:
        super().__init__()
        self.config = config
        c = config
        self.n1, self.n2 = nn.RMSNorm(c.width, eps=c.eps), nn.RMSNorm(c.width, eps=c.eps)
        self.q = nn.Linear(c.width, c.heads * c.head_dim, bias=False)
        self.k = nn.Linear(c.width, c.kv_heads * c.head_dim, bias=False)
        self.v = nn.Linear(c.width, c.kv_heads * c.head_dim, bias=False)
        self.o = nn.Linear(c.heads * c.head_dim, c.width, bias=False)
        self.qn, self.kn = nn.RMSNorm(c.head_dim, eps=c.eps), nn.RMSNorm(c.head_dim, eps=c.eps)
        self.gate = nn.Linear(c.width, c.hidden, bias=False)
        self.up = nn.Linear(c.width, c.hidden, bias=False)
        self.down = nn.Linear(c.hidden, c.width, bias=False)
        if (
            c.memory == "deep"
        ):  # Qwen's hidden states are not normalized; its layers apply input_layernorm first
            self.nm = nn.RMSNorm(c.width, eps=c.eps)

    def audio(
        self, features: torch.Tensor, pos: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, n, _ = features.shape
        if self.config.memory == "deep":
            features = self.nm(features)
        k = self.kn(self.k(features).view(batch, n, self.config.kv_heads, -1)).transpose(1, 2)
        if self.config.rope_theta:
            assert pos is not None
            k = rope(k, pos, self.config.rope_theta)
        v = self.v(features).view(batch, n, self.config.kv_heads, -1).transpose(1, 2)
        return k, v

    def forward(
        self,
        x: torch.Tensor,
        audio: tuple[torch.Tensor, torch.Tensor],
        mask: torch.Tensor | None,
        pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, n, _ = x.shape
        q = self.qn(self.q(self.n1(x)).view(batch, n, self.config.heads, -1)).transpose(1, 2)
        if self.config.rope_theta:
            assert pos is not None
            q = rope(q, pos, self.config.rope_theta)
        seen = F.scaled_dot_product_attention(q, *audio, attn_mask=mask, enable_gqa=True)
        x = x + self.o(seen.transpose(1, 2).reshape(batch, n, -1))
        h = self.n2(x)
        out: torch.Tensor = x + self.down(F.silu(self.gate(h)) * self.up(h))
        return out


class Draft(nn.Module):
    """Guess the next tokens one after the other. The attribute names are the names in the weight file."""

    def __init__(self, config: DraftConfig) -> None:
        super().__init__()
        self.config = config
        self.fuse = nn.Linear((1 + len(config.middle)) * config.width, config.width, bias=False)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.blocks))
        self.we = nn.Linear(config.width, config.width, bias=False)
        self.out = nn.RMSNorm(config.width, eps=config.eps)
        self.vocab_ids: torch.Tensor
        self.to_draft: torch.Tensor
        if config.vocab:
            # Scoring 151,936 tokens is most of the cost of a guess, and a transcript uses a fraction of them.
            # A token outside the list is never guessed: Qwen still decides every token.
            self.register_buffer("vocab_ids", torch.zeros(config.vocab, dtype=torch.long))
            self.register_buffer(
                "to_draft", torch.full((QWEN_VOCABULARY,), IGNORE, dtype=torch.long), persistent=False
            )

    def set_vocab(self, ids: Sequence[int] | torch.Tensor) -> None:
        """Choose the tokens to pick among, most frequent first."""
        self.vocab_ids.copy_(torch.as_tensor(ids, dtype=torch.long))
        self.to_draft.fill_(IGNORE)
        self.to_draft[self.vocab_ids] = torch.arange(len(ids), device=self.to_draft.device)

    def out_words(self, words: torch.Tensor) -> torch.Tensor:
        """The rows of Qwen's token embedding the draft model picks from."""
        return words.index_select(0, self.vocab_ids) if self.config.vocab else words

    def pick(self, outputs: torch.Tensor, out_words: torch.Tensor) -> torch.Tensor:
        """Token ids from the outputs of the draft model."""
        best = (outputs @ out_words.T).argmax(-1)
        return self.vocab_ids[best] if self.config.vocab else best

    def encode_audio(self, memory: torch.Tensor, pos: torch.Tensor | None = None) -> Audio:
        """Call once per chunk.

        Args:
            memory: What the blocks attend to (see `DraftConfig.memory`), (batch, positions, width).
            pos: (batch, positions), where the memory sits in Qwen's sequence. Needed with rope.
        """
        return [block.audio(memory, pos) for block in self.blocks]  # type: ignore[operator]

    def join(self, states: torch.Tensor) -> torch.Tensor:
        """Put the states of one position side by side.

        Args:
            states: (..., 1 + middle layers, width), the last layer first. The last layer has been through
                Qwen's final RMSNorm. The others have not, so they are normalized here.
        """
        middle = F.rms_norm(states[..., 1:, :], states.shape[-1:], eps=self.config.eps)
        return torch.cat([states[..., :1, :], middle], dim=-2).flatten(-2)

    def step(
        self,
        state: torch.Tensor,
        token: torch.Tensor,
        audio: Audio,
        mask: torch.Tensor | None,
        words: torch.Tensor,
        pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        state = state + self.we(F.embedding(token, words))
        for block, seen in zip(self.blocks, audio, strict=True):
            state = block(state, seen, mask, pos)
        out: torch.Tensor = state
        return out

    def forward(
        self,
        joined: torch.Tensor,
        previous: torch.Tensor,
        audio: Audio,
        mask: torch.Tensor | None,
        words: torch.Tensor,
        pos: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        """Training: predict k tokens at every position, each from the true token before it.

        Args:
            joined: (batch, positions, joined width).
            previous: (batch, positions, k), the token before each prediction.
            mask: (batch, 1, 1, audio positions), True where the audio is real and not padding.
            words: Qwen's token embedding matrix.
            pos: (batch, positions), Qwen's position of the first prediction. The j-th one is at pos + j.

        Returns:
            k tensors of (batch, positions, width). Multiply by `out_words` to get logits.
        """
        state, outputs = self.fuse(joined), []
        for step in range(previous.shape[-1]):
            state = self.step(
                state, previous[..., step], audio, mask, words, None if pos is None else pos + step
            )
            outputs.append(self.out(state))
        return outputs

    @torch.inference_mode()
    def guess(
        self,
        states: torch.Tensor,
        token: torch.Tensor,
        k: int,
        audio: Audio,
        words: torch.Tensor,
        out_words: torch.Tensor | None = None,
        pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Guess the k tokens after `token`.

        Args:
            states: (batch, 1 + middle layers, width) at the position that chose `token`.
            token: (batch,).
            out_words: `self.out_words(words)`, for a caller that keeps it between rounds.
            pos: (batch,), Qwen's position of `token`, when the model uses rope.

        Returns:
            (batch, k).
        """
        out_words = self.out_words(words) if out_words is None else out_words
        state, guesses = self.fuse(self.join(states))[:, None], []
        for step in range(k):
            at = None if pos is None else (pos + step)[:, None]
            state = self.step(state, token[:, None], audio, None, words, at)
            token = self.pick(self.out(state)[:, 0], out_words)
            guesses.append(token)
        return torch.stack(guesses, dim=1)

    def start_from(self, layers: Sequence[Any], final_norm: Any) -> None:
        """Copy the attention, the feed-forward layer and the norms of Qwen's last decoder layers."""
        for block, layer in zip(self.blocks, layers[-len(self.blocks) :], strict=True):
            attention, mlp = layer.self_attn, layer.mlp
            pairs = (
                ("q", attention.q_proj),
                ("k", attention.k_proj),
                ("v", attention.v_proj),
                ("o", attention.o_proj),
                ("qn", attention.q_norm),
                ("kn", attention.k_norm),
                ("n1", layer.input_layernorm),
                ("n2", layer.post_attention_layernorm),
                ("gate", mlp.gate_proj),
                ("up", mlp.up_proj),
                ("down", mlp.down_proj),
            )
            for name, source in pairs:
                getattr(block, name).load_state_dict({k: v.float() for k, v in source.state_dict().items()})
            if self.config.memory == "deep":
                block.get_submodule("nm").load_state_dict(
                    {k: v.float() for k, v in layer.input_layernorm.state_dict().items()}
                )
        with torch.no_grad():
            # At first the draft model sees only the last layer and the plain token embedding.
            self.out.weight.copy_(final_norm.weight.float())
            self.fuse.weight.normal_(0, 1e-3)
            self.fuse.weight[:, : self.config.width] = torch.eye(self.config.width)
            self.we.weight.copy_(torch.eye(self.config.width))

    def save(self, folder: Path) -> None:
        """Write model.safetensors in float16 (the token list stays as it is) and config.json."""
        folder.mkdir(parents=True, exist_ok=True)
        weights = {
            name: (tensor.half() if tensor.is_floating_point() else tensor).cpu().contiguous()
            for name, tensor in self.state_dict().items()
        }
        save_file(weights, folder / "model.safetensors", metadata={"format": "pt"})
        content = {"model_type": "qwen3-asr-draft", **asdict(self.config), "dtype": "float16"}
        (folder / "config.json").write_text(json.dumps(content, indent=2) + "\n")

    @classmethod
    def load(cls, folder: str | Path, device: str = "cpu", dtype: torch.dtype = torch.float32) -> Draft:
        folder = Path(folder)
        content = json.loads((folder / "config.json").read_text())
        known = {name: content[name] for name in DraftConfig.__dataclass_fields__ if name in content}
        known["middle"] = tuple(known["middle"])
        draft = cls(DraftConfig(**known))
        weights = load_file(folder / "model.safetensors")
        draft.load_state_dict(weights)
        if draft.config.vocab:
            draft.set_vocab(weights["vocab_ids"])
        return draft.to(device, dtype).eval().requires_grad_(False)
