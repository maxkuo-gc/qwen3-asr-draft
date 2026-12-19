"""Train the draft model on stored states. Qwen is not in memory, so 8 GB of GPU memory is enough."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from qwen3_asr_draft.data import (
    Batch,
    epoch_plan,
    find_shards,
    held_out,
    load_batch,
    most_frequent_tokens,
    read_pack,
    shard_lengths,
)
from qwen3_asr_draft.errors import InputError
from qwen3_asr_draft.evaluate import report
from qwen3_asr_draft.model import IGNORE, Draft, DraftConfig, public_name
from qwen3_asr_draft.qwen import load_model, middle_layers
from qwen3_asr_draft.teacher import claim, common_layer


@dataclass(frozen=True)
class TrainConfig:
    """The defaults are the recipe that worked best.

    Args:
        budget: Padded positions of a batch at most: chunks x the longest answer. The logits of all guesses
            over the vocabulary decide the memory, so a batch is filled up to a size and not to a number.
        max_chunks: Chunks of a batch at most.
        warmup_steps: At most a tenth of all steps, so that a short run also reaches the full learning rate.
        guesses: Tokens to guess in a row. Train more than you will use; the first guesses do not suffer.
        decay: The loss of each further guess counts this much of the one before.
        blocks: Blocks of the draft model, each started from one of Qwen's last decoder layers.
        vocab: The draft model picks among this many of the most frequent tokens of the answers. 0 for all.
        rope: Rotate queries and audio keys by their positions in Qwen's sequence, as Qwen does.
        memory: "deep" lets the blocks attend to Qwen's hidden states at the audio positions, "aut" to the
            output of the audio encoder.
        save_every: Steps between two saves of the full state, which a restart continues from.
        stop_after: Stop after this many steps, to try the restart.
    """

    epochs: int = 10
    budget: int = 640
    max_chunks: int = 32
    learning_rate: float = 3e-4
    warmup_steps: int = 200
    guesses: int = 5
    decay: float = 0.9
    blocks: int = 1
    vocab: int = 32768
    rope: bool = True
    memory: str = "deep"
    seed: int = 0
    log_every: int = 200
    save_every: int = 1000
    stop_after: int | None = None


def new_draft(
    base_model: str,
    config: TrainConfig,
    vocab_ids: Sequence[int] | None,
    features: Sequence[Path] = (),
) -> tuple[Draft, torch.Tensor]:
    """A draft model that starts from Qwen's last decoder layers, and Qwen's token embedding.

    Its "deep" memory comes from the layer the `features` folders were made with (see `common_layer`)."""
    model = load_model(base_model, torch.float32)
    text = model.config.thinker_config.text_config
    thinker = model.thinker.model
    layers = thinker.layers
    attention = layers[0].self_attn
    words = thinker.embed_tokens.weight.detach().clone()
    draft = Draft(
        DraftConfig(
            width=words.shape[1],
            heads=attention.q_proj.out_features // attention.head_dim,
            kv_heads=attention.k_proj.out_features // attention.head_dim,
            head_dim=attention.head_dim,
            hidden=layers[0].mlp.gate_proj.out_features,
            blocks=config.blocks,
            middle=middle_layers(len(layers)),
            guesses=config.guesses,
            eps=float(text.rms_norm_eps),
            vocab=len(vocab_ids) if vocab_ids else 0,
            rope_theta=float(text.rope_theta) if config.rope else 0.0,
            memory=config.memory,
            memory_layer=common_layer(features, len(layers)),
            base_model=public_name(base_model),
        )
    )
    draft.start_from(layers, thinker.norm)
    return draft, words


def loss_of(
    draft: Draft, batch: Batch, words: torch.Tensor, decay: float = 0.9, out_words: torch.Tensor | None = None
) -> torch.Tensor:
    """The cross entropy of every guess, the j-th one counting `decay` ** j as much as the first."""
    outputs = draft(
        draft.join(batch.states),
        batch.previous,
        draft.encode_audio(batch.audio, batch.audio_pos),
        batch.audio_mask,
        words,
        batch.first_pos,
    )
    out_words = draft.out_words(words) if out_words is None else out_words
    total = torch.zeros((), device=words.device)
    weights = [decay**step for step in range(len(outputs))]
    for step, (output, weight) in enumerate(zip(outputs, weights, strict=True)):
        target = batch.targets[:, :, step]
        if (
            draft.config.vocab
        ):  # targets as positions in the draft's list; tokens outside it are not trained on
            target = torch.where(target == IGNORE, IGNORE, draft.to_draft[target.clamp(min=0)])
        wanted = target != IGNORE
        if wanted.any():
            # bf16 logits: fp32 ones over the whole vocabulary overflow 8 GB
            total = total + weight * F.cross_entropy(output[wanted] @ out_words.T, target[wanted])
    return total / sum(weights)


def train(
    features: Sequence[Path],
    out: Path,
    base_model: str,
    config: TrainConfig,
    device: str = "cuda",
    log: Callable[[str], None] = print,
) -> Draft:
    """Train and write the draft model to `out`.

    Evaluates after every epoch and writes `epoch1`, `epoch2` ... next to the final model. Batches are grouped
    by length (see `data.plan`) and read from two shards at a time. The full state (weights, optimizer,
    schedule, position in the epoch) goes to out/latest.pt every `save_every` steps and after every epoch.
    When that file exists the run continues from it and skips the shards it has done.

    Args:
        features: The folders `features` wrote. With several, their shards are mixed, so they have to hold
            the same memory layer.
    """
    torch.manual_seed(config.seed)
    out = Path(out)
    for folder in features:
        claim(folder, base_model)
    where = find_shards(features)
    if not where:
        raise InputError(f"no shards in {', '.join(map(str, features))}; run `features` first")
    shards = sorted(where)
    lengths = shard_lengths(where)
    total = sum(map(len, lengths.values()))
    counts = [
        sum(
            len(batches)
            for _, batches in epoch_plan(config.seed, e, shards, lengths, config.budget, config.max_chunks)
        )
        for e in range(1, config.epochs + 1)
    ]
    steps = sum(counts)
    named = held_out(features)
    vocab_ids = most_frequent_tokens(where, config.vocab) if config.vocab else None
    draft, words = new_draft(base_model, config, vocab_ids, features)
    draft, words = draft.to(device), words.to(device)
    if vocab_ids:
        draft.set_vocab(vocab_ids)
    warmup = min(config.warmup_steps, max(1, steps // 10))
    optimizer = torch.optim.AdamW(
        draft.parameters(), config.learning_rate, betas=(0.9, 0.98), weight_decay=0.01
    )

    def rate(step: int) -> float:
        decay = 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps)))
        return min(1.0, (step + 1) / warmup) * decay

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    epoch, done, step = 1, 0, 0
    latest = out / "latest.pt"
    settings = {k: v for k, v in asdict(config).items() if k not in ("log_every", "save_every", "stop_after")}
    if latest.exists():
        state = torch.load(latest, map_location=device)
        if state["settings"] != settings:
            raise InputError(f"{latest} was made with other settings {state['settings']}; use another --out")
        draft.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        epoch, done, step = state["epoch"], state["done"], state["step"]
        if vocab_ids:
            draft.set_vocab(draft.vocab_ids.clone())
        log(f"continuing from {latest}: epoch {epoch}, batch {done}, step {step}")
    out.mkdir(parents=True, exist_ok=True)
    held = {name: len(v) for name, v in named.items()}
    size = sum(p.numel() for p in draft.parameters()) / 1e6
    log(
        f"{total} chunks in {len(shards)} shards, about {counts[0]} batches per epoch (at most "
        f"{config.max_chunks} chunks and {config.budget} padded positions each), {steps} steps; "
        f"held out: {held}; {size:.1f} M parameters"
    )

    def save(epoch: int, done: int, step: int) -> None:
        partial = out / "latest.pt.partial"
        state = {
            "model": draft.state_dict(),
            "optimizer": optimizer.state_dict(),
            "schedule": schedule.state_dict(),
            "epoch": epoch,
            "done": done,
            "step": step,
            "settings": settings,
        }
        torch.save(state, partial)
        partial.replace(latest)

    out_words = draft.out_words(words)
    begin, recent = time.monotonic(), list[float]()
    while epoch <= config.epochs:
        for batch in _batches(where, shards, lengths, config, epoch, done):
            step, done = step + 1, done + 1
            with torch.autocast(torch.device(device).type, torch.bfloat16):
                loss = loss_of(draft, batch.to(device), words, config.decay, out_words)
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(draft.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
            recent.append(loss.item())
            if step % config.log_every == 0:
                mean, seconds = sum(recent) / len(recent), time.monotonic() - begin
                log(f"step {step}/{steps}  loss {mean:.3f}  {seconds:.0f} s")
                recent.clear()
            if step % config.save_every == 0:
                save(epoch, done, step)
            if config.stop_after and step >= config.stop_after:
                save(epoch, done, step)
                log(f"stopped after {step} steps")
                return draft
        draft.eval()
        draft.save(out / f"epoch{epoch}")
        log(f"== epoch {epoch} done, step {step}, {time.monotonic() - begin:.0f} s")
        if named:
            log(report(draft, words, named))
        draft.train()
        epoch, done = epoch + 1, 0
        save(epoch, done, step)
    draft.eval()
    draft.save(out)
    log(f"done: {out}")
    return draft


def _batches(
    where: dict[str, tuple[Path, str]],
    shards: Sequence[str],
    lengths: dict[str, list[int]],
    config: TrainConfig,
    epoch: int,
    skip: int,
) -> Iterator[Batch]:
    """This epoch's batches after the first `skip`. Shards whose batches are all done are not read."""
    todo: list[tuple[list[str], list[list[int]]]] = []
    for pair, batches in epoch_plan(config.seed, epoch, shards, lengths, config.budget, config.max_chunks):
        if skip >= len(batches):
            skip -= len(batches)
            continue
        todo.append((pair, batches[skip:]))
        skip = 0

    def read(pair: list[str]) -> list[dict[str, Any]]:
        return [x for name in pair for x in read_pack(*where[name])]

    with ThreadPoolExecutor(1) as pool:
        ahead = pool.submit(read, todo[0][0]) if todo else None
        for number, (_, batches) in enumerate(todo):
            assert ahead is not None
            items = ahead.result()
            if number + 1 < len(todo):
                ahead = pool.submit(read, todo[number + 1][0])
            with ThreadPoolExecutor(2) as build:
                yield from build.map(
                    lambda group, items=items: load_batch(
                        [items[i] for i in group], config.guesses, config.memory
                    ),
                    batches,
                )
