"""Try a draft model on Apple Silicon with MLX: transcribe a file with and without it, compare time and text.

Needs `pip install mlx-qwen3-asr`, which is not a dependency of qwen3-asr-draft, and an MLX version of the
Qwen3-ASR model the draft model was trained for. The draft model is the folder `qwen3-asr-draft train` wrote.

    python examples/mlx_try.py audio.wav --model path/to/qwen3-asr-mlx --draft my-draft [--guesses 5]

Qwen runs through its layers here (not through the library's generate), because the draft model reads the
states after layers 7, 14 and 21 and the hidden state at the audio positions. The cache is the library's
preallocated one, and the positions of wrong guesses are cut off with `trim`. The draft model is the same as
the PyTorch one (same names, same weight file); the token list of a vocabulary subset is scored with Qwen's
own quantized embedding. `DRAFT_BITS=8` quantizes the linear layers of the draft model, as Qwen's weights are.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_qwen3_asr.audio import compute_features
from mlx_qwen3_asr.decoder import KVCache, _create_causal_mask, _create_causal_mask_with_prefix
from mlx_qwen3_asr.load_models import load_model
from mlx_qwen3_asr.tokenizer import Tokenizer

from qwen3_asr_draft.audio import SAMPLE_RATE, cut_long, read_audio

ENDS, MAX_NEW = {151643, 151645}, 256


@dataclass(frozen=True)
class Config:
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


def rope(x: mx.array, offset: int, theta: float) -> mx.array:
    """Qwen's rotary embedding for x (batch, heads, positions, head_dim); position 0 of x is at `offset`."""
    return mx.fast.rope(x, x.shape[-1], traditional=False, base=theta, scale=1.0, offset=offset)


class Block(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.c = c
        self.n1, self.n2 = nn.RMSNorm(c.width, eps=c.eps), nn.RMSNorm(c.width, eps=c.eps)
        self.q = nn.Linear(c.width, c.heads * c.head_dim, bias=False)
        self.k = nn.Linear(c.width, c.kv_heads * c.head_dim, bias=False)
        self.v = nn.Linear(c.width, c.kv_heads * c.head_dim, bias=False)
        self.o = nn.Linear(c.heads * c.head_dim, c.width, bias=False)
        self.qn, self.kn = nn.RMSNorm(c.head_dim, eps=c.eps), nn.RMSNorm(c.head_dim, eps=c.eps)
        self.gate = nn.Linear(c.width, c.hidden, bias=False)
        self.up = nn.Linear(c.width, c.hidden, bias=False)
        self.down = nn.Linear(c.hidden, c.width, bias=False)
        if c.memory == "deep":
            self.nm = nn.RMSNorm(c.width, eps=c.eps)

    def audio(self, memory: mx.array, offset: int = 0) -> tuple[mx.array, mx.array]:
        b, n, _ = memory.shape
        if self.c.memory == "deep":
            memory = self.nm(memory)
        k = self.kn(self.k(memory).reshape(b, n, self.c.kv_heads, -1)).transpose(0, 2, 1, 3)
        if self.c.rope_theta:
            k = rope(k, offset, self.c.rope_theta)
        v = self.v(memory).reshape(b, n, self.c.kv_heads, -1).transpose(0, 2, 1, 3)
        return k, v

    def __call__(self, x: mx.array, audio: tuple[mx.array, mx.array], offset: int = 0) -> mx.array:
        b, t, _ = x.shape
        q = self.qn(self.q(self.n1(x)).reshape(b, t, self.c.heads, -1)).transpose(0, 2, 1, 3)
        if self.c.rope_theta:
            q = rope(q, offset, self.c.rope_theta)
        y = mx.fast.scaled_dot_product_attention(q, *audio, scale=self.c.head_dim**-0.5)
        x = x + self.o(y.transpose(0, 2, 1, 3).reshape(b, t, -1))
        h = self.n2(x)
        return x + self.down(nn.silu(self.gate(h)) * self.up(h))


class Draft(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.c = c
        self.fuse = nn.Linear((1 + len(c.middle)) * c.width, c.width, bias=False)
        self.blocks = [Block(c) for _ in range(c.blocks)]
        self.we = nn.Linear(c.width, c.width, bias=False)
        self.out = nn.RMSNorm(c.width, eps=c.eps)

    @classmethod
    def load(cls, folder: Path, dtype: Any = mx.float16) -> Draft:
        content = json.loads((folder / "config.json").read_text())
        known = {f.name: content[f.name] for f in fields(Config) if f.name in content}
        known["middle"] = tuple(known["middle"])
        draft = cls(Config(**known))
        weights = mx.load(str(folder / "model.safetensors"))
        vocab_ids = weights.pop("vocab_ids", None)
        draft.load_weights([(k, v.astype(dtype)) for k, v in weights.items()], strict=True)
        draft.vocab_ids = vocab_ids  # token ids of the draft model's own list, or None for all of Qwen's
        mx.eval(draft.parameters())
        return draft

    def encode_audio(self, memory: mx.array, offset: int = 0) -> list[tuple[mx.array, mx.array]]:
        """memory: what the blocks attend to; offset: Qwen's position of its first row."""
        return [block.audio(memory, offset) for block in self.blocks]

    def join(self, states: mx.array) -> mx.array:
        """states (1, 1 + middle, width): the last layer is already normalized, the middle ones are not."""
        middle = mx.fast.rms_norm(states[:, 1:, :], None, self.c.eps)
        return mx.concatenate([states[:, :1, :], middle], axis=1).reshape(states.shape[0], -1)

    def guess(
        self,
        states: mx.array,
        token: mx.array,
        k: int,
        audio: list[tuple[mx.array, mx.array]],
        embed: Callable[[mx.array], mx.array],
        score: Callable[[mx.array], mx.array],
        pos: int = 0,
    ) -> mx.array:
        """states (1, 1 + middle, width); token (1,), the token Qwen just chose, which will be read at `pos`.

        embed: token ids to Qwen's input vectors. score: outputs to scores over the draft model's list.
        """
        state, guesses = self.fuse(self.join(states))[:, None], []
        for step in range(k):
            state = state + self.we(embed(token)[:, None])
            for block, seen in zip(self.blocks, audio, strict=True):
                state = block(state, seen, pos + step)
            best = mx.argmax(score(self.out(state)[:, 0]), axis=-1)
            token = self.vocab_ids[best] if self.vocab_ids is not None else best
            guesses.append(token)
        return mx.stack(guesses, axis=1)


class Qwen:
    def __init__(self, folder: str, dtype: Any = mx.float16) -> None:
        self.model, _ = load_model(folder, dtype=dtype)
        self.tok = Tokenizer(folder)
        self.dtype = dtype
        self.lm = self.model.model
        self.embed = self.lm.embed_tokens  # quantized, tied with lm_head

    def prompt(self, wav: Any) -> tuple[mx.array, mx.array, int]:
        mel, lens = compute_features(wav)
        feats, _ = self.model.audio_tower(mel.astype(self.dtype), lens)
        prompt = self.tok.build_prompt_tokens(int(feats.shape[1]))
        ids = mx.array([prompt])
        x = self.model._inject_audio_features(self.embed(ids), feats, ids == self.model.audio_token_id)
        return x, feats, prompt.index(self.model.audio_token_id)

    def forward(self, x: mx.array, cache: Any, keep: tuple[int, ...] = ()) -> tuple[mx.array, list[mx.array]]:
        """Read embeddings x (1, n, width) into the cache. Returns the normed last layer and the kept ones."""
        n, at = x.shape[1], cache.offset
        pos = mx.arange(at, at + n)[None]
        cos, sin = self.lm.rotary_emb(mx.stack([pos, pos, pos], axis=1), dtype=x.dtype)
        mask = (
            None
            if n == 1
            else (
                _create_causal_mask(n, x.dtype)
                if at == 0
                else _create_causal_mask_with_prefix(seq_len=n, prefix_len=at, dtype=x.dtype)
            )
        )
        kept = []
        for i, layer in enumerate(self.lm.layers):
            x = layer(x, cos, sin, mask=mask, cache=cache, layer_idx=i)
            if i + 1 in keep:
                kept.append(x)
        return self.lm.norm(x), kept

    def scorer(self, draft: Draft) -> Callable[[mx.array], mx.array]:
        """Qwen's quantized embedding as the output matrix, or only the rows of the draft model's list."""
        if draft.vocab_ids is None:
            return self.embed.as_linear  # type: ignore[no-any-return]
        e = self.embed
        rows = (e.weight[draft.vocab_ids], e.scales[draft.vocab_ids], e.biases[draft.vocab_ids])
        mx.eval(rows)
        return lambda x: mx.quantized_matmul(x, *rows, transpose=True, group_size=e.group_size, bits=e.bits)

    def decode(
        self,
        wav: Any,
        draft: Draft | None = None,
        k: int = 0,
        score: Callable[[mx.array], mx.array] | None = None,
    ) -> tuple[list[int], int, float, float]:
        """Returns the tokens, the rounds, the seconds in total and the seconds without the prompt."""
        begin = time.perf_counter()
        x, feats, first_audio = self.prompt(wav)
        n_audio = int(feats.shape[1])
        cache = KVCache(len(self.lm.layers), max_seq_len=x.shape[1] + MAX_NEW + k + 2)
        deep = draft is not None and draft.c.memory == "deep"
        # The layers come back in the order of the layers, once each: the memory layer may be a middle one.
        keep = tuple(sorted({*draft.c.middle, *((draft.c.memory_layer,) if deep else ())})) if draft else ()
        seen = draft.encode_audio(feats, first_audio) if draft and not deep else None
        written: list[int] = []
        guessed: list[int] = []
        rounds, started = 0, None
        while len(written) < MAX_NEW:
            last, kept = self.forward(x, cache, keep)
            if draft and deep and seen is None:
                deeper = kept[keep.index(draft.c.memory_layer)]
                seen = draft.encode_audio(deeper[:, first_audio : first_audio + n_audio], first_audio)
            middle = [kept[keep.index(layer)] for layer in draft.c.middle] if draft else []
            rounds += 1
            base = x.shape[1] - 1 - len(guessed)
            choices = mx.argmax(self.model.lm_head(last[0, base:]), axis=-1).tolist()
            agreed = 0
            while agreed < len(guessed) and guessed[agreed] == choices[agreed]:
                agreed += 1
            new = choices[: agreed + 1]
            if started is None:
                started = time.perf_counter()  # the prompt has been read and the first token chosen
            if any(t in ENDS for t in new):
                written += new[: next(i for i, t in enumerate(new) if t in ENDS)]
                break
            written += new
            position = base + agreed
            cache.trim(x.shape[1] - position - 1)
            guessed = []
            if draft:
                assert seen is not None and score is not None
                states = mx.stack([last[0, position], *(m[0, position] for m in middle)])[None]
                guessed = draft.guess(
                    states, mx.array(new[-1:]), k, seen, self.embed, score, cache.offset
                ).tolist()[0]
            x = self.embed(mx.array([[new[-1], *guessed]]))
        end = time.perf_counter()
        return written[:MAX_NEW], rounds, end - begin, end - (started or begin)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("audio", type=Path)
    parser.add_argument("--model", required=True, help="the MLX version of Qwen3-ASR, a folder")
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--guesses", type=int, help="per round; as many as in training by default")
    args = parser.parse_args()
    draft = Draft.load(args.draft)
    if bits := int(os.environ.get("DRAFT_BITS", "0")):
        nn.quantize(draft, group_size=64, bits=bits)
        mx.eval(draft.parameters())
    qwen = Qwen(args.model)
    score = qwen.scorer(draft)
    k = args.guesses or draft.c.guesses
    samples = read_audio(args.audio)
    wavs = [samples[round(a * SAMPLE_RATE) : round(b * SAMPLE_RATE)] for a, b in cut_long(samples)]
    qwen.decode(wavs[0])  # warm up
    qwen.decode(wavs[0], draft, k, score)
    plain = [qwen.decode(w) for w in wavs]
    fast = [qwen.decode(w, draft, k, score) for w in wavs]
    for name, results in (("without draft", plain), ("with draft", fast)):
        total, decoding = sum(r[2] for r in results), sum(r[3] for r in results)
        per_round = sum(len(r[0]) for r in results) / max(1, sum(r[1] - 1 for r in results))
        print(f"{name:>13}: {total:6.2f} s, decoding {decoding:6.2f} s, {per_round:.2f} tokens per round")
    same = sum(a[0] == b[0] for a, b in zip(plain, fast, strict=True))
    print(f"chunks with identical tokens: {same} of {len(wavs)}")
    print("\n".join(qwen.tok.decode(r[0]).split("<asr_text>")[-1].strip() for r in fast))


if __name__ == "__main__":
    main()
