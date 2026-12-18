"""How far does Qwen get in one round with this draft model?"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from qwen3_asr_draft.data import Item, load_batch
from qwen3_asr_draft.model import Draft


def rounds_needed(right: torch.Tensor, tokens: int, k: int) -> int:
    """Walk through one chunk as real decoding does.

    Each round takes the guesses up to the first wrong one, and then one token from Qwen itself.

    Args:
        right: (positions, guesses), whether each guess from each position is right.
        tokens: Tokens in the chunk, the end token included. The first one comes with the prompt and needs no
            round.
    """
    run = right[:, :k].int().cumprod(dim=1).sum(dim=1).tolist()
    position = rounds = 0
    while position < tokens - 1:
        position += run[position] + 1
        rounds += 1
    return rounds


@torch.no_grad()
def tokens_per_round(
    draft: Draft, words: torch.Tensor, items: Sequence[Item], rows: int = 16
) -> dict[int, float]:
    """Average tokens per round for 1, 2, ... guesses. Without a draft model this is 1."""
    longest = draft.config.guesses
    out_words = draft.out_words(words)
    written, rounds = 0, dict.fromkeys(range(1, longest + 1), 0)
    for first in range(0, len(items), rows):
        batch = load_batch(items[first : first + rows], longest, draft.config.memory).to(str(words.device))
        with torch.autocast(words.device.type, torch.bfloat16):
            outputs = draft(
                draft.join(batch.states),
                batch.previous,
                draft.encode_audio(batch.audio, batch.audio_pos),
                batch.audio_mask,
                words,
                batch.first_pos,
            )
            guesses = torch.stack([draft.pick(output, out_words) for output in outputs], dim=2)
        right = (guesses == batch.targets).cpu()
        # The last real token of a chunk has nothing after it.
        lengths = ((batch.targets[:, :, 0] >= 0).sum(dim=1) + 1).tolist()
        for row, length in enumerate(lengths):
            written += length - 1
            for k in rounds:
                rounds[k] += rounds_needed(right[row], length, k)
    return {k: written / max(1, count) for k, count in rounds.items()}


def report(draft: Draft, words: torch.Tensor, groups: dict[str, list[Item]]) -> str:
    longest = draft.config.guesses
    lines = [
        "| Audio | Chunks | "
        + " | ".join(f"{k} guess{'es'[: 2 * (k > 1)]}" for k in range(1, longest + 1))
        + " |"
    ]
    lines.append("|---" * (longest + 2) + "|")
    for name, items in groups.items():
        result = tokens_per_round(draft, words, items)
        lines.append(
            f"| {name} | {len(items)} | " + " | ".join(f"{value:.2f}" for value in result.values()) + " |"
        )
    return "\n".join(lines)
