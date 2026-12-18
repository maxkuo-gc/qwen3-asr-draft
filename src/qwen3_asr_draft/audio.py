"""Find audio files, cut long recordings into chunks of speech and read the chunks as 16 kHz samples."""

from __future__ import annotations

import itertools
import os
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import soundfile as sf
import soxr

from qwen3_asr_draft.errors import InputError

SAMPLE_RATE = 16_000
SUFFIXES = {".wav", ".flac", ".ogg", ".mp3"}
CHUNK_SECONDS = 30.0  # what Qwen3-ASR reads at most; longer files are cut into chunks
GAP = 0.3  # speech separated by less than this is one chunk
PAD = 0.2  # seconds added in front of and behind each chunk
MIN_SPEECH = 0.5  # a piece of speech shorter than this is dropped
CLIPS_PER_GROUP = 100  # short clips of one folder count as one recording per this many files

Samples = npt.NDArray[np.float32]


@dataclass(frozen=True)
class Chunk:
    """Up to 30 seconds of audio that Qwen3-ASR reads in one go.

    Args:
        id: Unique and usable as a file name.
        corpus: The first folder below the audio root. Held-out audio is chosen per corpus.
        group: The recording the chunk belongs to. Chunks of one recording share speakers and topic.
        path: The audio file.
        start, end: Seconds in the file; both None for a file that is one chunk.
    """

    id: str
    corpus: str
    group: str
    path: str
    start: float | None
    end: float | None

    def read(self) -> Samples:
        return read_audio(Path(self.path), self.start, self.end)[: round(CHUNK_SECONDS * SAMPLE_RATE)]

    def seconds(self) -> float:
        if self.start is None or self.end is None:
            return float(sf.info(self.path).duration)
        return self.end - self.start


def read_audio(path: Path, start: float | None = None, end: float | None = None) -> Samples:
    """Read a file, or the part between two times, as mono at 16 kHz. Several channels are averaged."""
    rate = sf.info(path).samplerate
    first = 0 if start is None else round(start * rate)
    stop = None if end is None else round(end * rate)
    samples, _ = sf.read(path, start=first, stop=stop, dtype="float32", always_2d=True)
    mono: Samples = samples.mean(axis=1)
    return mono if rate == SAMPLE_RATE else np.asarray(soxr.resample(mono, rate, SAMPLE_RATE), np.float32)


def merge_speech(spans: Sequence[tuple[float, float]], duration: float) -> list[tuple[float, float]]:
    """Turn the speech a voice activity detector found into chunks of at most 30 seconds.

    Speech less than 0.3 seconds apart is joined as long as the chunk stays within 30 seconds, a longer piece
    is cut into 30-second pieces, a piece shorter than half a second is dropped, and every chunk gets 0.2
    seconds of padding on both sides.

    Args:
        spans: (start, end) in seconds, in order.
        duration: Length of the recording, which the padding may not pass.
    """
    joined: list[list[float]] = []
    for start, end in spans:
        if joined and start - joined[-1][1] <= GAP and end - joined[-1][0] <= CHUNK_SECONDS:
            joined[-1][1] = end
        else:
            joined.append([start, end])
    pieces: list[tuple[float, float]] = []
    for start, end in joined:
        while end - start > CHUNK_SECONDS:
            pieces.append((start, start + CHUNK_SECONDS))
            start += CHUNK_SECONDS
        if end - start >= MIN_SPEECH:
            pieces.append((start, end))
    return [(max(0.0, start - PAD), min(duration, end + PAD)) for start, end in pieces]


def speech_chunks(samples: Samples) -> list[tuple[float, float]]:
    """Cut a long recording with Silero VAD. Needs `pip install "qwen3-asr-draft[vad]"`."""
    try:
        import torch
        from silero_vad import get_speech_timestamps, load_silero_vad
    except ImportError:
        raise InputError(
            "a file is longer than 30 seconds and has to be cut into pieces of speech, "
            'which needs Silero VAD: pip install "qwen3-asr-draft[vad]"'
        ) from None
    found = get_speech_timestamps(
        torch.from_numpy(samples), load_silero_vad(onnx=True), sampling_rate=SAMPLE_RATE, return_seconds=True
    )
    return merge_speech([(item["start"], item["end"]) for item in found], len(samples) / SAMPLE_RATE)


def cut_long(samples: Samples) -> list[tuple[float, float]]:
    """The chunks of a recording of any length: itself if it is short, pieces of speech otherwise."""
    if len(samples) <= CHUNK_SECONDS * SAMPLE_RATE:
        return [(0.0, len(samples) / SAMPLE_RATE)]
    return speech_chunks(samples)


def find_chunks(root: Path) -> list[Chunk]:
    """List the chunks of every audio file below root.

    A file of up to 30 seconds is one chunk. A longer file is cut into pieces of speech. Hidden files are
    ignored and unreadable ones skipped with a warning. The short clips of one folder, in name order, count
    as one recording per 100 files; a long file is a recording of its own.
    """
    root = root.absolute()  # the paths end up in the labels, which may be read from another folder
    # Path.rglob does not enter linked folders, and corpora are often linked instead of copied.
    walk = os.walk(root, followlinks=True)
    chunks: list[Chunk] = []
    clips: dict[Path, int] = {}
    for path in sorted(Path(folder, name) for folder, _, names in walk for name in names):
        if path.suffix.lower() not in SUFFIXES or path.name.startswith("."):
            continue
        try:
            seconds = sf.info(path).duration
        except sf.LibsndfileError:
            warnings.warn(f"skipped, not readable as audio: {path}", stacklevel=2)
            continue
        name, corpus = _name(root, path), _corpus(root, path)
        if seconds <= CHUNK_SECONDS:
            index = clips[path.parent] = clips.get(path.parent, -1) + 1
            group = f"{_name(root, path.parent)}_{index // CLIPS_PER_GROUP:04d}"
            chunks.append(Chunk(name, corpus, group, str(path), None, None))
            continue
        pieces = cut_long(read_audio(path))
        if not pieces:
            warnings.warn(f"skipped, no speech found: {path}", stacklevel=2)
        for number, (start, end) in enumerate(pieces):
            chunks.append(
                Chunk(f"{name}__{number:04d}", corpus, name, str(path), round(start, 2), round(end, 2))
            )
    chunks.sort(key=lambda chunk: chunk.id)
    for one, two in itertools.pairwise(chunks):
        if one.id == two.id:
            raise InputError(f"{one.path} and {two.path} would both be called {one.id}; rename one")
    return chunks


def _corpus(root: Path, path: Path) -> str:
    parts = path.relative_to(root).parts
    return parts[0] if len(parts) > 1 else "audio"


def _name(root: Path, path: Path) -> str:
    return "__".join(path.relative_to(root).parts) or "audio"
