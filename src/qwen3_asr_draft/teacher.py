"""Let Qwen3-ASR transcribe chunks of audio and keep what the draft model has to learn from.

Two passes. `label` transcribes every chunk greedily and writes the tokens. `features` reads the same tokens
again in one step (teacher forcing) and stores the states the draft model will see.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

from qwen3_asr_draft.audio import Chunk
from qwen3_asr_draft.errors import InputError
from qwen3_asr_draft.model import public_name
from qwen3_asr_draft.qwen import (
    AUDIO,
    ENDS,
    EOS,
    MAX_NEW_TOKENS,
    MEMORY_LAYER,
    PAD,
    PROMPT,
    Decoder,
    load_model,
    load_processor,
    middle_layers,
)

Log = Callable[[str], None]
LABELS = "labels.jsonl"
LAYER_NOTE = "memory-layer.txt"


class Teacher:
    """A Qwen3-ASR checkpoint that transcribes and shows its states. It is never trained."""

    def __init__(self, name: str, model: Any, processor: Any) -> None:
        self.name, self.model, self.processor = name, model, processor
        self.thinker = model.thinker
        self.decoder = Decoder(self.thinker)
        self.device: torch.device = self.decoder.embedding.device
        self.dtype: torch.dtype = self.decoder.embedding.dtype
        self.num_layers: int = len(self.decoder.layers)
        self.middle = middle_layers(self.num_layers)

    @classmethod
    def load(cls, name: str, device: str) -> Teacher:
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        model = load_model(name, dtype).to(device).eval()
        model.requires_grad_(False)
        return cls(name, model, load_processor(name))

    def to_text(self, tokens: Sequence[int]) -> str:
        """The transcript. Qwen writes "language Chinese<asr_text>" in front of it."""
        text = str(self.processor.tokenizer.decode(list(tokens), skip_special_tokens=False))
        return text.split("<asr_text>")[-1].strip()

    def inputs(self, wavs: Sequence[Any]) -> Any:
        """Prompts and audio features, one chunk per row, on the device. Prompts are padded on the left."""
        batch = self.processor(text=[PROMPT] * len(wavs), audio=list(wavs), return_tensors="pt", padding=True)
        batch["input_features"] = batch["input_features"].to(self.device, self.dtype)
        return batch.to(self.device)

    def prompt(self, wav: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One chunk: the embeddings of the prompt with the audio in place, (1, n, width), the audio
        encoder's output (1, audio positions, width) and the token ids of the prompt."""
        batch = self.inputs([wav])
        ids = batch["input_ids"][0]
        audio = self.thinker.get_audio_features(
            batch["input_features"], feature_attention_mask=batch["feature_attention_mask"]
        )
        embedded = self.decoder.embed(ids)
        embedded[ids == AUDIO] = audio.to(embedded.dtype)
        return embedded[None], audio[None], ids

    @torch.inference_mode()
    def transcribe(self, wavs: Sequence[Any]) -> list[list[int]]:
        """Greedy decoding of several chunks side by side, with left padding. The end token is left out."""
        batch = self.inputs(wavs)
        out = self.model.generate(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            input_features=batch["input_features"],
            feature_attention_mask=batch["feature_attention_mask"],
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
        )
        rows = out.sequences[:, batch["input_ids"].shape[1] :].tolist()
        return [_until_end(row) for row in rows]

    def label(self, chunks: Sequence[Chunk], out: Path, batch: int = 8, log: Log = print) -> None:
        """Transcribe every chunk and append one JSON line per chunk to out/labels.jsonl.

        `batch` chunks of similar length run side by side. Chunks that already have a line are skipped.
        """
        claim(out, self.name)
        path = out / LABELS
        known = {item["id"]: item for item in read_labels(path)}
        for chunk in chunks:
            if (item := known.get(chunk.id)) and item["path"] != chunk.path:
                raise InputError(
                    f"{path} has {chunk.id} from {item['path']} and not from {chunk.path}; "
                    "rename one of the audio folders or use another --out"
                )
        waiting = sorted((chunk for chunk in chunks if chunk.id not in known), key=Chunk.seconds)
        log(f"{len(waiting)} of {len(chunks)} chunks to transcribe")
        begin, seconds = time.monotonic(), 0.0
        with path.open("a") as file:
            for first in range(0, len(waiting), batch):
                part = waiting[first : first + batch]
                for chunk, tokens in zip(
                    part, self.transcribe([chunk.read() for chunk in part]), strict=True
                ):
                    item = {**asdict(chunk), "tokens": tokens, "text": self.to_text(tokens)}
                    file.write(json.dumps(item, ensure_ascii=False) + "\n")
                    seconds += chunk.seconds()
                file.flush()
                speed = seconds / (time.monotonic() - begin)
                log(f"{first + len(part)} of {len(waiting)} chunks, {speed:.1f}x real time so far")

    @torch.inference_mode()
    def features(
        self, labels: Path, out: Path, rows: int = 8, log: Log = print, memory_layer: int = MEMORY_LAYER
    ) -> None:
        """Store, for each chunk, what the draft model sees. One file per chunk in `out`.

        Qwen reads its own answer after the prompt in one step. The file holds
        audio: the output of the audio encoder, (audio positions, width), which replaces <|audio_pad|>;
        states: (tokens + 1, 1 + middle layers, width), the last layer after the final norm first, then three
            layers in the middle. The i-th is the state that chose tokens[i];
        tokens: the answer and the end token;
        deep: Qwen's hidden states at the audio positions, the output of layer `memory_layer`. That layer
            is written to `memory-layer.txt` in `out`, and a folder keeps one layer only.
        """
        check_memory_layer(memory_layer, self.num_layers)
        claim(labels, self.name)
        claim(out, self.name)
        claim_layer(out, memory_layer, self.num_layers)
        out.mkdir(parents=True, exist_ok=True)
        chunks = read_labels(labels / LABELS)
        todo = sorted(
            (item for item in chunks if not chunk_file(out, item["id"]).exists()),
            key=lambda item: len(item["tokens"]),
        )
        log(f"{len(todo)} of {len(chunks)} chunks to store")
        agree = total = 0
        begin = time.monotonic()
        for first in range(0, len(todo), rows):
            part = todo[first : first + rows]
            right, count = self._store(part, out, memory_layer)
            agree, total = agree + right, total + count
            log(
                f"{first + len(part)} of {len(todo)} chunks, {time.monotonic() - begin:.0f} s, "
                f"the same token as in the label: {agree / max(1, total):.4f}"
            )

    def _store(self, part: Sequence[dict[str, Any]], out: Path, memory_layer: int) -> tuple[int, int]:
        wavs = [Chunk(**{k: item[k] for k in Chunk.__dataclass_fields__}).read() for item in part]
        batch = self.inputs(wavs)
        prompts = [
            ids[mask.bool()].tolist()
            for ids, mask in zip(batch["input_ids"], batch["attention_mask"], strict=True)
        ]
        answers = [[t for t in item["tokens"] if t not in ENDS] for item in part]
        sequences = [p + a for p, a in zip(prompts, answers, strict=True)]
        longest = max(map(len, sequences))
        ids = torch.full((len(sequences), longest), PAD, device=self.device)
        mask = torch.zeros((len(sequences), longest), dtype=torch.long, device=self.device)
        for row, sequence in enumerate(sequences):
            ids[row, : len(sequence)], mask[row, : len(sequence)] = torch.tensor(sequence), 1
        audio = self.thinker.get_audio_features(
            batch["input_features"], feature_attention_mask=batch["feature_attention_mask"]
        )
        # The audio goes in once and does not run through the encoder a second time.
        embedded = self.decoder.embed(ids)
        embedded[ids == AUDIO] = audio.to(embedded.dtype)
        hidden = self.thinker(
            inputs_embeds=embedded, attention_mask=mask, output_hidden_states=True, use_cache=False
        ).hidden_states
        # hidden[i] is the output of the i-th layer (hidden[0] the embedding), hidden[-1] has been through
        # the final norm. The middle layers and the memory layer are counted the same way.
        states = torch.stack([hidden[-1], *(hidden[i] for i in self.middle)], dim=2)
        deep = hidden[memory_layer]
        counts = [p.count(AUDIO) for p in prompts]
        audio_rows = torch.split(audio, counts)
        words = self.decoder.embedding.float()
        agree = total = 0
        for row, item in enumerate(part):
            n, at = len(answers[row]), len(prompts[row]) - 1
            kept = states[row, at : at + n + 1]
            tokens = torch.tensor([*answers[row], EOS])
            chosen = (kept[:, 0].float() @ words.T).argmax(-1).cpu()
            agree, total = agree + int((chosen == tokens).sum()), total + len(tokens)
            first = prompts[row].index(AUDIO)
            target = chunk_file(out, item["id"])
            partial = target.with_suffix(".partial")
            save_file(
                {
                    "audio": audio_rows[row].half().cpu().contiguous(),
                    "states": kept.half().cpu().contiguous(),
                    "tokens": tokens,
                    "deep": deep[row, first : first + counts[row]].half().cpu().contiguous(),
                },
                partial,
                metadata={"corpus": item["corpus"], "recording": item["group"]},
            )
            partial.replace(target)
        return agree, total


def _until_end(row: Sequence[int]) -> list[int]:
    return list(row[: next((i for i, token in enumerate(row) if token in ENDS), len(row))])


def chunk_file(folder: Path, chunk_id: str) -> Path:
    return folder / f"{chunk_id}.safetensors"


def read_labels(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def claim(folder: Path, model: str) -> None:
    """Note which model the files of a folder belong to, and refuse to mix two models."""
    folder.mkdir(parents=True, exist_ok=True)
    note, name = folder / "made-with.txt", public_name(model)
    if not note.exists():
        note.write_text(name + "\n")
    elif (known := note.read_text().strip()) != name:
        raise InputError(
            f"{folder} was made with {known} and not with {name}; use another folder, "
            f"or delete {note} if the two are the same model"
        )


def check_memory_layer(layer: int, num_layers: int) -> None:
    """The memory layer is the output of a layer, counted as the layers before it. The last one is left out:
    its output is what the draft model reads already, after the final norm."""
    if not 1 <= layer <= num_layers - 1:
        raise InputError(
            f"the memory layer is {layer}, but it has to be between 1 and {num_layers - 1} "
            f"for a model with {num_layers} decoder layers"
        )


def read_layer(folder: Path, num_layers: int) -> int | None:
    """The memory layer a features folder was made with. Folders from before the layer was an option have
    no note and hold the input of the last layer, `num_layers - 1`. None for a folder with nothing in it."""
    note = folder / LAYER_NOTE
    if note.exists():
        return int(note.read_text().strip())
    if any(folder.glob("*.safetensors")) or any(folder.glob("shard*.index.json")):
        return num_layers - 1
    return None


def claim_layer(folder: Path, layer: int, num_layers: int) -> None:
    """Note which memory layer the files of a folder were made with, and refuse to mix two."""
    if (known := read_layer(folder, num_layers)) is not None and known != layer:
        raise InputError(
            f"{folder} was made with memory layer {known} and not with {layer}; use another folder, "
            f"or delete the chunks in it"
        )
    (folder / LAYER_NOTE).write_text(f"{layer}\n")


def common_layer(folders: Sequence[Path], num_layers: int) -> int:
    """The memory layer of the features folders, which has to be the same in all of them."""
    layers = {folder: read_layer(folder, num_layers) or num_layers - 1 for folder in folders}
    if len(set(layers.values())) > 1:
        listed = ", ".join(f"{folder}: {layer}" for folder, layer in layers.items())
        raise InputError(f"the features folders were made with different memory layers ({listed})")
    return next(iter(layers.values()), num_layers - 1)
