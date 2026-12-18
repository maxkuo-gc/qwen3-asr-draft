import json
import random

import torch
from conftest import WIDTH
from safetensors.torch import load_file

from qwen3_asr_draft.data import (
    SUFFIX,
    epoch_plan,
    every_chunk,
    find_shards,
    held_out,
    load_batch,
    most_frequent_tokens,
    pack,
    plan,
    read_pack,
    shard_lengths,
)
from qwen3_asr_draft.model import IGNORE


def _items(count=3):
    torch.manual_seed(1)
    return [
        {
            "audio": torch.randn(5 + i, WIDTH).half(),
            "deep": torch.randn(5 + i, WIDTH).half(),
            "states": torch.randn(4 + i, 4, WIDTH).half(),
            "tokens": torch.tensor([*range(10, 13 + i), 151_645]),
        }
        for i in range(count)
    ]


def test_targets_are_the_following_tokens():
    batch = load_batch(_items(), 2)
    tokens = batch.previous[0, :, 0].tolist()
    assert tokens[:4] == [10, 11, 12, 151_645]
    assert batch.targets[0, 0].tolist() == tokens[1:3]
    assert batch.targets[0, 2].tolist() == [151_645, IGNORE], "nothing comes after the end token"
    assert (batch.targets[0, 3:] == IGNORE).all(), "padding is not trained on"
    assert batch.targets[2, 5].tolist() == [IGNORE, IGNORE]


def test_positions_count_from_the_first_audio_token():
    batch = load_batch(_items(), 2)
    for row, n_audio in enumerate((5, 6, 7)):
        assert batch.audio_pos[row].tolist() == list(range(7))
        assert batch.audio_mask[row, 0, 0].tolist() == [True] * n_audio + [False] * (7 - n_audio)
        # states[0] sits on the last prompt token; the token it chose is read one position later
        assert batch.first_pos[row, :3].tolist() == [n_audio + SUFFIX + i for i in range(3)]


def test_the_memory_is_the_deep_state_or_the_audio_encoder_output():
    items = _items()
    assert torch.equal(load_batch(items, 1, "deep").audio[0, :5], items[0]["deep"].float())
    assert torch.equal(load_batch(items, 1, "aut").audio[0, :5], items[0]["audio"].float())


def test_pack_and_read_round_trip(chunk_files, tmp_path):
    lines: list[str] = []
    pack(chunk_files, tmp_path / "packed", shards=3, log=lines.append)
    folder = tmp_path / "packed"
    assert "held out" in lines[-1]
    names = sorted(p.name[: -len(".index.json")] for p in folder.glob("*.index.json"))
    assert "held" in names and 1 <= len(names) - 1 <= 3
    read = [x for name in names for x in read_pack(folder, name)]
    assert len(read) == 24, "every chunk is in exactly one file"
    originals = [load_file(path) for path in chunk_files.glob("*.safetensors")]
    for item in read:
        assert any(
            torch.equal(item["tokens"], other["tokens"]) and torch.equal(item["audio"], other["audio"])
            for other in originals
        )
        assert item["deep"].shape == item["audio"].shape
        assert item["states"].shape[0] == len(item["tokens"])
    assert sum(item["audio"].numel() for item in read) == sum(o["audio"].numel() for o in originals)


def test_the_last_recording_of_each_corpus_is_held_out(chunk_files, tmp_path):
    pack(chunk_files, tmp_path / "packed", shards=2, log=lambda line: None)
    held = held_out([tmp_path / "packed"])
    assert {name: len(items) for name, items in held.items()} == {"held out a": 4, "held out b": 4}
    assert len(every_chunk([tmp_path / "packed"])) == 24


def test_a_corpus_with_one_recording_is_only_trained_on(chunk_files, tmp_path):
    for path in list(chunk_files.glob("b[12]__*")):
        path.unlink()
    pack(chunk_files, tmp_path / "packed", shards=2, log=lambda line: None)
    assert list(held_out([tmp_path / "packed"])) == ["held out a"]


def test_packing_again_replaces_the_old_shards(chunk_files, tmp_path):
    pack(chunk_files, tmp_path / "packed", shards=8, log=lambda line: None)
    pack(chunk_files, tmp_path / "packed", shards=1, log=lambda line: None)
    assert sorted(find_shards([tmp_path / "packed"])) == ["shard000"]


def test_the_vocabulary_is_the_most_frequent_answer_tokens(chunk_files, tmp_path):
    pack(chunk_files, tmp_path / "packed", shards=2, log=lambda line: None)
    where = find_shards([tmp_path / "packed"])
    everything = [
        t
        for _, name in where.values()
        for x in read_pack(tmp_path / "packed", name)
        for t in x["tokens"].tolist()
    ]
    top = most_frequent_tokens(where, 5)
    assert top[0] == 151_645, "every chunk ends with the end token"
    assert len(top) == 5 and len(set(top)) == 5
    counts = [everything.count(t) for t in top]
    assert counts == sorted(counts, reverse=True)
    assert max(everything.count(t) for t in set(everything) - set(top)) <= counts[-1]


def _reference_plan(lengths, budget, most, rng):
    """The batches as the research scripts made them."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches, current, longest = [], [], 0
    for i in order:
        n = lengths[i]
        if current and (max(longest, n) * (len(current) + 1) > budget or len(current) >= most):
            batches.append(current)
            current, longest = [], 0
        current.append(i)
        longest = max(longest, n)
    if current:
        batches.append(current)
    rng.shuffle(batches)
    return batches


def _reference_epoch(seed, epoch, shards, lengths, budget, most):
    rng = random.Random(seed * 1_000_003 + epoch)
    order = list(shards)
    rng.shuffle(order)
    pairs = [order[i : i + 2] for i in range(0, len(order), 2)]
    return [
        (pair, _reference_plan([n for name in pair for n in lengths[name]], budget, most, rng))
        for pair in pairs
    ]


def _lengths():
    rng = random.Random(3)
    return {f"shard{i:03d}": [rng.randint(3, 120) for _ in range(rng.randint(40, 90))] for i in range(5)}


def test_batches_are_filled_by_size_not_by_number():
    lengths = [10] * 5 + [50] * 3 + [700]
    batches = plan(lengths, budget=100, most=4, rng=random.Random(0))
    assert sorted(i for batch in batches for i in batch) == list(range(9))
    for batch in batches:
        assert len(batch) <= 4
        assert len(batch) * max(lengths[i] for i in batch) <= 100 or len(batch) == 1
    assert [8] in batches, "an item over the budget gets a batch of its own"


def test_an_epoch_is_decided_by_seed_and_epoch_alone():
    lengths = _lengths()
    shards = sorted(lengths)
    first = epoch_plan(0, 1, shards, lengths, 640, 32)
    assert first == epoch_plan(0, 1, shards, lengths, 640, 32)
    assert first != epoch_plan(0, 2, shards, lengths, 640, 32)
    assert first != epoch_plan(1, 1, shards, lengths, 640, 32)
    assert sorted(name for pair, _ in first for name in pair) == shards, "every shard once per epoch"
    covered = [(pair, sorted(i for b in batches for i in b)) for pair, batches in first]
    for pair, indices in covered:
        assert indices == list(range(sum(len(lengths[name]) for name in pair)))


def test_the_batches_are_those_of_the_research_scripts():
    lengths = _lengths()
    shards = sorted(lengths)
    for seed, epoch in ((0, 1), (0, 7), (3, 2)):
        assert epoch_plan(seed, epoch, shards, lengths, 640, 32) == _reference_epoch(
            seed, epoch, shards, lengths, 640, 32
        )


def test_one_folder_keeps_the_shard_names_and_more_folders_are_numbered(chunk_files, tmp_path):
    for name in ("one", "two"):
        pack(chunk_files, tmp_path / name, shards=2, log=lambda line: None)
    names = set(find_shards([tmp_path / "one"]))
    assert names == {n for n in names if n.startswith("shard")}
    both = find_shards([tmp_path / "one", tmp_path / "two"])
    assert set(both) == names | {f"1/{n}" for n in names}
    assert set(shard_lengths(both)) == set(both)
    assert json.loads((tmp_path / "one" / "held.index.json").read_text())[0][0] in ("a", "b")
