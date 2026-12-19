"""Transcribe with and without a draft model and compare text and time, one chunk at a time."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from qwen3_asr_draft.audio import SAMPLE_RATE, cut_long, read_audio
from qwen3_asr_draft.model import Draft
from qwen3_asr_draft.qwen import AUDIO, ENDS, MAX_NEW_TOKENS
from qwen3_asr_draft.teacher import Teacher


@dataclass
class Result:
    tokens: list[list[int]]  # one list per chunk, without the end token
    rounds: int  # times the decoder ran, the one that reads the prompt included
    seconds: float  # from the audio to the last token, the audio encoder included
    decode_seconds: float  # without the audio encoder and the prompt

    @property
    def tokens_per_round(self) -> float:
        """The round that reads the prompt and chooses the first token is not counted."""
        return sum(map(len, self.tokens)) / max(1, self.rounds - len(self.tokens))


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def decode_chunk(
    teacher: Teacher, wav: Any, draft: Draft | None = None, guesses: int = 0
) -> tuple[list[int], int, float, float]:
    """Greedy decoding.

    Each round reads the token Qwen has just chosen and the guesses after it in one step, keeps the guesses
    up to the first one Qwen would not have chosen, and takes one more token from Qwen itself. Positions of
    wrong guesses stay in the cache and are written over.

    Returns:
        The tokens, how many times the decoder ran, the seconds in total and the seconds without the prompt.
    """
    decoder, words, device = teacher.decoder, teacher.decoder.embedding, teacher.device
    _sync(device)
    begin = time.perf_counter()
    x, audio, ids = teacher.prompt(wav)
    cache = decoder.new_cache(x.shape[1] + MAX_NEW_TOKENS + guesses + 2)
    at_audio = (ids == AUDIO).nonzero()[:, 0]
    deep = draft is not None and draft.config.memory == "deep"
    # The decoder returns the kept layers in the order of the layers, and a layer once: the memory layer may
    # be one of the middle ones, or come before some of them.
    keep = (
        tuple(sorted({*draft.config.middle, *((draft.config.memory_layer,) if deep else ())}))
        if draft
        else ()
    )
    # The draft model runs in Qwen's dtype and picks tokens with Qwen's own embedding, never a converted copy:
    # converting the 151,936 x 1,024 matrix every round made decoding several times slower.
    # Its memory: the audio encoder's output, or (deep) Qwen's hidden states at the audio positions.
    seen = draft.encode_audio(audio.to(teacher.dtype), at_audio[None]) if draft and not deep else None
    out_words = draft.out_words(words) if draft else None
    written: list[int] = []
    guessed: list[int] = []
    at = rounds = 0
    started: float | None = None
    while len(written) < MAX_NEW_TOKENS:
        last, kept = decoder.forward(x, at, cache, keep)
        if draft and deep and seen is None:
            seen = draft.encode_audio(
                kept[keep.index(draft.config.memory_layer)][:, at_audio], at_audio[None]
            )
        middle = [kept[keep.index(layer)] for layer in draft.config.middle] if draft else []
        rounds += 1
        base = x.shape[1] - 1 - len(guessed)
        choices = decoder.logits(last[0, base:]).argmax(-1).tolist()  # after the token, after guess 1, ...
        agreed = 0
        while agreed < len(guessed) and guessed[agreed] == choices[agreed]:
            agreed += 1
        new = choices[: agreed + 1]  # the guesses Qwen agrees with, and one token of its own
        if started is None:
            started = time.perf_counter()  # the prompt has been read and the first token chosen
        if any(token in ENDS for token in new):
            written += new[: next(i for i, token in enumerate(new) if token in ENDS)]
            break
        written += new
        position = base + agreed
        at += position + 1
        guessed = []
        if draft:
            assert seen is not None
            states = torch.stack([last[0, position], *(m[0, position] for m in middle)])[None]
            token = torch.tensor(new[-1:], device=device)
            guessed = draft.guess(
                states, token, guesses, seen, words, out_words, torch.tensor([at], device=device)
            ).tolist()[0]
        x = decoder.embed(torch.tensor([new[-1], *guessed], device=device))[None]
    _sync(device)
    end = time.perf_counter()
    return written[:MAX_NEW_TOKENS], rounds, end - begin, end - (started or begin)


def check(teacher: Teacher, wav: Any) -> tuple[float, bool]:
    """Compare the decoder loop with the transformers forward pass on one prompt.

    Returns:
        The relative difference of the final states, and whether both choose the same token at the last
        position.
    """
    with torch.inference_mode():
        x, _, _ = teacher.prompt(wav)
        mine, _ = teacher.decoder.forward(x, 0, teacher.decoder.new_cache(x.shape[1] + 4))
        batch = teacher.inputs([wav])
        reference = teacher.thinker(**batch, output_hidden_states=True, use_cache=False).hidden_states[-1]
        relative = float((mine - reference).norm() / reference.norm())
        same = int(teacher.decoder.logits(mine[0, -1]).argmax()) == int(
            teacher.decoder.logits(reference[0, -1]).argmax()
        )
    return relative, same


def chunk_wavs(path: Path) -> list[Any]:
    """A file of up to 30 seconds is one chunk; a longer one is cut into pieces of speech."""
    samples = read_audio(path)
    return [samples[round(a * SAMPLE_RATE) : round(b * SAMPLE_RATE)] for a, b in cut_long(samples)]


def compare(teacher: Teacher, draft: Draft, wavs: Sequence[Any], guesses: int) -> tuple[Result, Result]:
    """Decode the chunks first without and then with the draft model."""
    decode_chunk(teacher, wavs[0], draft, guesses)  # warm up
    decode_chunk(teacher, wavs[0])
    results = []
    for helper in (None, draft):
        out = [decode_chunk(teacher, wav, helper, guesses if helper else 0) for wav in wavs]
        results.append(
            Result(
                [tokens for tokens, _, _, _ in out],
                sum(rounds for _, rounds, _, _ in out),
                sum(seconds for _, _, seconds, _ in out),
                sum(decoding for _, _, _, decoding in out),
            )
        )
    return results[0], results[1]
