"""Batches for the draft model from the files `qwen3-asr-draft features` wrote.

The chunk files are packed into a few dozen large shards, because reading many small files at random is far
slower than reading a few large ones in order. Each shard is a set of raw arrays (audio, states, deep as
float16, tokens as int64) and an index with the corpus, the number of audio positions and the number of tokens
of every chunk.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from safetensors.numpy import load_file

from qwen3_asr_draft.model import IGNORE
from qwen3_asr_draft.qwen import MIDDLE_COUNT, SUFFIX

HELD_OUT_CHUNKS = 400
PARTS = ("audio", "states", "tokens", "deep")
_SUFFIXES = {"audio": "f16", "states": "f16", "tokens": "i64", "deep": "f16"}

Item = dict[str, Any]


@dataclass
class Batch:
    audio: torch.Tensor  # (batch, audio positions, width), what the blocks attend to
    audio_mask: torch.Tensor  # (batch, 1, 1, audio positions), True where real
    states: torch.Tensor  # (batch, positions, 1 + middle layers, width)
    previous: torch.Tensor  # (batch, positions, k): the token before each prediction
    targets: torch.Tensor  # (batch, positions, k): the token to predict, IGNORE past the end
    audio_pos: torch.Tensor  # (batch, audio positions): positions in Qwen's sequence, counted from the first
    first_pos: torch.Tensor  # (batch, positions): position of each first prediction, on the same count

    def to(self, device: str) -> Batch:
        moved = (
            x.to(device, non_blocking=True)
            for x in (
                self.audio,
                self.audio_mask,
                self.states,
                self.previous,
                self.targets,
                self.audio_pos,
                self.first_pos,
            )
        )
        return Batch(*moved)


def load_batch(items: Sequence[Item], k: int, memory: str = "aut") -> Batch:
    """At position i Qwen has just chosen token i; the draft model predicts tokens i + 1 to i + k.

    Args:
        items: dicts with audio (audio positions, width), states (tokens, layers, width) and tokens (tokens,);
            with memory "deep" also deep (audio positions, width), which then takes the place of audio.
    """
    key = "deep" if memory == "deep" else "audio"
    most_audio, longest = max(len(i[key]) for i in items), max(len(i["tokens"]) for i in items)
    width, layers = items[0][key].shape[-1], items[0]["states"].shape[1]
    audio = torch.zeros(len(items), most_audio, width)
    audio_mask = torch.zeros(len(items), 1, 1, most_audio, dtype=torch.bool)
    states = torch.zeros(len(items), longest, layers, width)
    tokens = torch.full((len(items), longest + k), IGNORE)
    first_pos = torch.zeros(len(items), longest, dtype=torch.long)
    for row, item in enumerate(items):
        n, count = len(item[key]), len(item["tokens"])
        audio[row, :n], audio_mask[row, ..., :n] = item[key].float(), True
        states[row, :count], tokens[row, :count] = item["states"].float(), item["tokens"]
        # states[0] sits on the prompt's last token, n + SUFFIX - 1 after the first audio token. It chose
        # tokens[0], which Qwen reads one position later: that is the position the draft model stands in for.
        first_pos[row] = n + SUFFIX + torch.arange(longest)
    previous = torch.stack([tokens[:, j : j + longest] for j in range(k)], dim=2).clamp(min=0)
    targets = torch.stack([tokens[:, 1 + j : 1 + j + longest] for j in range(k)], dim=2)
    audio_pos = torch.arange(most_audio)[None].expand(len(items), most_audio)
    return Batch(audio, audio_mask, states, previous, targets, audio_pos, first_pos)


def pack(source: Path, target: Path, shards: int = 64, log: Callable[[str], None] = print) -> None:
    """Stream the chunk files of `source` into shards in `target`.

    The last recording of every corpus that has more than one is held out, up to 400 chunks of it, and
    written to `held`. Every other chunk goes to a random shard. A chunk is read once and appended to the end
    of its shard, so only one chunk is in memory.
    """
    by: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for path in sorted(source.glob("*.safetensors")):
        with safe_open(path, "pt") as file:
            about = file.metadata()
        by[about["corpus"]][about["recording"]].append(path.stem)
    where: dict[str, str] = {}
    corpus_of: dict[str, str] = {}
    rng = random.Random(0)
    for corpus in sorted(by):
        recordings = by[corpus]
        names = sorted(recordings)
        held = set(recordings[names.pop()][:HELD_OUT_CHUNKS]) if len(names) > 1 else set()
        for group in recordings.values():
            for name in group:
                where[name] = "held" if name in held else f"shard{rng.randrange(shards):03d}"
                corpus_of[name] = corpus
    if not where:
        return
    target.mkdir(parents=True, exist_ok=True)
    for old in [*target.glob("shard*"), *target.glob("held.*")]:
        old.unlink()
    index: dict[str, list[list[Any]]] = defaultdict(list)
    with ExitStack() as stack:
        outs = {
            shard: [
                stack.enter_context((target / f"{shard}.{part}.{_SUFFIXES[part]}").open("wb"))
                for part in PARTS
            ]
            for shard in {*where.values()}
        }
        for number, name in enumerate(sorted(where), start=1):
            item = load_file(str(source / f"{name}.safetensors"))
            for file, part in zip(outs[where[name]], PARTS, strict=True):
                file.write(item[part].tobytes())
            index[where[name]].append([corpus_of[name], len(item["audio"]), len(item["tokens"])])
            if number % 5000 == 0:
                log(f"packed {number} of {len(where)} chunks")
    for shard, entries in index.items():
        (target / f"{shard}.index.json").write_text(json.dumps(entries))  # last: a shard is complete with it
    trained = sum(len(v) for k, v in index.items() if k != "held")
    shards_made = len(index) - ("held" in index)
    log(f"packed {trained} chunks into {shards_made} shards, {len(index.get('held', []))} held out")


def read_pack(folder: Path, name: str, layers: int = 1 + MIDDLE_COUNT) -> list[Item]:
    """One shard as a list of items, each with its corpus.

    The width (1,024 for the 0.6B model, 2,048 for the 1.7B) follows from the size of the audio file.
    """
    index = json.loads((folder / f"{name}.index.json").read_text())
    width = (folder / f"{name}.audio.f16").stat().st_size // 2 // max(1, sum(n for _, n, _ in index))

    def array(part: str, dtype: Any) -> np.ndarray[Any, Any]:
        return np.fromfile(folder / f"{name}.{part}.{_SUFFIXES[part]}", dtype=dtype)

    audio = torch.from_numpy(array("audio", np.float16)).view(-1, width)
    deep = torch.from_numpy(array("deep", np.float16)).view(-1, width)
    states = torch.from_numpy(array("states", np.float16)).view(-1, layers, width)
    tokens = torch.from_numpy(array("tokens", np.int64))
    items: list[Item] = []
    a = t = 0
    for corpus, n_audio, n_tokens in index:
        items.append(
            {
                "audio": audio[a : a + n_audio],
                "deep": deep[a : a + n_audio],
                "states": states[t : t + n_tokens],
                "tokens": tokens[t : t + n_tokens],
                "corpus": corpus,
            }
        )
        a, t = a + n_audio, t + n_tokens
    return items


def by_corpus(items: Sequence[Item], prefix: str = "") -> dict[str, list[Item]]:
    named: dict[str, list[Item]] = defaultdict(list)
    for item in items:
        named[prefix + item["corpus"]].append(item)
    return dict(named)


def find_shards(folders: Sequence[Path]) -> dict[str, tuple[Path, str]]:
    """The training shards of one or several folders, by name. With one folder the names are the bare shard
    names; the shards of the others are called 1/shard000, 2/shard000 and so on."""
    return {
        (name if i == 0 else f"{i}/{name}"): (folder, name)
        for i, folder in enumerate(folders)
        for name in sorted(p.name[: -len(".index.json")] for p in folder.glob("shard*.index.json"))
    }


def shard_lengths(where: dict[str, tuple[Path, str]]) -> dict[str, list[int]]:
    """The number of tokens of every chunk of every shard, which is all a batch plan needs."""
    return {
        shard: [n for _, _, n in json.loads((folder / f"{name}.index.json").read_text())]
        for shard, (folder, name) in where.items()
    }


def held_out(folders: Sequence[Path]) -> dict[str, list[Item]]:
    """The chunks that were held out, by corpus."""
    items = [
        x for folder in folders if (folder / "held.index.json").exists() for x in read_pack(folder, "held")
    ]
    return by_corpus(items, "held out ")


def every_chunk(folders: Sequence[Path]) -> list[Item]:
    """All chunks, trained on or not, for audio that was not part of the training."""
    names = [
        (folder, p.name[: -len(".index.json")])
        for folder in folders
        for p in sorted(folder.glob("*.index.json"))
    ]
    return [x for folder, name in names for x in read_pack(folder, name)]


def most_frequent_tokens(where: dict[str, tuple[Path, str]], n: int) -> list[int]:
    """The tokens that occur most often in the training answers, end token included, most frequent first.

    Among tokens with the same count, the one that comes first in the data comes first.
    """
    counts: Counter[int] = Counter()
    for folder, name in where.values():
        counts.update(np.fromfile(folder / f"{name}.tokens.i64", dtype=np.int64).tolist())
    return [token for token, _ in counts.most_common(n)]


def plan(
    lengths: Sequence[int], budget: int = 640, most: int = 32, rng: random.Random | None = None
) -> list[list[int]]:
    """Group items into batches of similar length.

    A batch holds at most `most` items, and items x longest at most `budget` padded positions: the logits of
    all guesses over thousands of tokens per position decide the GPU memory, and a fixed number of items
    overflowed 8 GB whenever a few long ones met. An item longer than the budget gets a batch of its own.

    Returns:
        Lists of indices, in random order.
    """
    shuffle = rng or random.Random()
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches: list[list[int]] = []
    current: list[int] = []
    longest = 0
    for i in order:
        n = lengths[i]
        if current and (max(longest, n) * (len(current) + 1) > budget or len(current) >= most):
            batches.append(current)
            current, longest = [], 0
        current.append(i)
        longest = max(longest, n)
    if current:
        batches.append(current)
    shuffle.shuffle(batches)
    return batches


def epoch_plan(
    seed: int, epoch: int, shards: Sequence[str], lengths: dict[str, list[int]], budget: int, most: int
) -> list[tuple[list[str], list[list[int]]]]:
    """The batches of one epoch, decided before any data is read: same seed and epoch, same batches.

    Returns:
        Pairs of (two shards, batches as index lists into the items of the two read in order).
    """
    rng = random.Random(seed * 1_000_003 + epoch)
    order = list(shards)
    rng.shuffle(order)
    pairs = [order[i : i + 2] for i in range(0, len(order), 2)]
    return [(pair, plan([n for name in pair for n in lengths[name]], budget, most, rng)) for pair in pairs]
