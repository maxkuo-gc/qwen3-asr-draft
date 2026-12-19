import json

import numpy as np
import pytest
import torch
from conftest import LAYERS
from safetensors import safe_open
from safetensors.torch import load_file

from qwen3_asr_draft.audio import find_chunks
from qwen3_asr_draft.errors import InputError
from qwen3_asr_draft.qwen import AUDIO, ENDS, EOS, middle_layers
from qwen3_asr_draft.speculate import check
from qwen3_asr_draft.teacher import (
    LABELS,
    _until_end,
    check_memory_layer,
    claim_layer,
    common_layer,
    read_labels,
    read_layer,
)


def _wav(seed: int, seconds: float):
    return np.random.default_rng(seed).normal(0, 0.1, round(16_000 * seconds)).astype(np.float32)


def test_middle_layers():
    assert middle_layers(28) == (7, 14, 21)
    assert middle_layers(8) == (2, 4, 6)
    assert middle_layers(3) == ()


def test_the_decoder_loop_matches_transformers(teacher):
    relative, same = check(teacher, _wav(0, 3))
    assert relative < 1e-4
    assert same


def test_the_kept_layers_are_the_outputs_of_the_layers_before_them(teacher):
    wav = _wav(1, 4)
    x, _, _ = teacher.prompt(wav)
    cache = teacher.decoder.new_cache(x.shape[1])
    _, kept = teacher.decoder.forward(x, 0, cache, (2, 4, LAYERS - 1))
    batch = teacher.inputs([wav])
    hidden = teacher.thinker(**batch, output_hidden_states=True, use_cache=False).hidden_states
    assert len(hidden) == LAYERS + 1
    for layer, states in zip((2, 4, LAYERS - 1), kept, strict=True):
        torch.testing.assert_close(states, hidden[layer], atol=1e-4, rtol=1e-4)


def test_reading_in_pieces_gives_the_same_states_as_reading_at_once(teacher):
    x, _, _ = teacher.prompt(_wav(2, 3))
    whole, _ = teacher.decoder.forward(x, 0, teacher.decoder.new_cache(x.shape[1]))
    cache = teacher.decoder.new_cache(x.shape[1])
    first, _ = teacher.decoder.forward(x[:, :20], 0, cache)
    second, _ = teacher.decoder.forward(x[:, 20:], 20, cache)
    torch.testing.assert_close(torch.cat([first, second], dim=1), whole, atol=1e-4, rtol=1e-4)


def test_a_batch_gives_the_text_of_one_at_a_time(teacher):
    """Left padding and the audio of other chunks in the batch must not change what Qwen writes."""
    wavs = [_wav(3, 2), _wav(4, 5), _wav(5, 3.3)]
    together = teacher.transcribe(wavs)
    alone = [teacher.transcribe([wav])[0] for wav in wavs]
    assert together == alone
    assert len({tuple(row) for row in together}) > 1, "the test needs chunks that give different text"
    assert all(len(row) == 10 for row in together)


def test_the_answer_ends_at_the_first_end_token():
    assert _until_end([5, 6, EOS, 7, 8]) == [5, 6]
    assert _until_end([5, 6]) == [5, 6]
    assert _until_end([151_643, 1]) == []
    assert {151_643, EOS} == ENDS


def test_label_writes_one_line_per_chunk_and_resumes(teacher, write_wav, tmp_path):
    write_wav("a/1.wav", 3)
    write_wav("a/2.wav", 5)
    write_wav("b/3.wav", 2)
    chunks = find_chunks(tmp_path / "audio")
    lines: list[str] = []
    teacher.label(chunks, tmp_path / "labels", batch=2, log=lines.append)
    labels = read_labels(tmp_path / "labels" / LABELS)
    assert sorted(item["id"] for item in labels) == ["a__1.wav", "a__2.wav", "b__3.wav"]
    first = labels[0]
    assert {"id", "corpus", "group", "path", "start", "end", "tokens", "text"} <= set(first)
    assert first["start"] is None and first["corpus"] in ("a", "b") and first["text"]
    assert lines[0] == "3 of 3 chunks to transcribe"
    by_id = {item["id"]: item for item in labels}
    assert by_id["a__2.wav"]["tokens"] == teacher.transcribe([_wav_of(tmp_path, "a/2.wav")])[0]
    before = (tmp_path / "labels" / LABELS).read_text()
    teacher.label(chunks, tmp_path / "labels", batch=2, log=lines.append)
    assert (tmp_path / "labels" / LABELS).read_text() == before
    assert lines[-1] == "0 of 3 chunks to transcribe"


def _wav_of(tmp_path, name):
    from qwen3_asr_draft.audio import read_audio

    return read_audio(tmp_path / "audio" / name)


def test_labels_of_another_run_are_not_reused(teacher, write_wav, tmp_path):
    write_wav("talks/1.wav", 3)
    chunks = find_chunks(tmp_path / "audio")
    teacher.label(chunks, tmp_path / "labels", log=lambda line: None)
    elsewhere = [type(chunks[0])(chunks[0].id, "talks", "x", "/elsewhere/talks/1.wav", None, None)]
    with pytest.raises(InputError, match="rename one of the audio folders"):
        teacher.label(elsewhere, tmp_path / "labels")
    teacher.name = "other"
    try:
        with pytest.raises(InputError, match="made with tiny and not with other"):
            teacher.label(chunks, tmp_path / "labels")
    finally:
        teacher.name = "tiny"


def test_features_hold_what_the_draft_model_needs(teacher, write_wav, tmp_path):
    write_wav("a/1.wav", 3)
    write_wav("a/2.wav", 6)
    write_wav("b/3.wav", 4.5)
    chunks = find_chunks(tmp_path / "audio")
    teacher.label(chunks, tmp_path / "labels", log=lambda line: None)
    lines: list[str] = []
    teacher.features(
        tmp_path / "labels", tmp_path / "chunks", rows=2, log=lines.append, memory_layer=LAYERS - 1
    )
    labels = {item["id"]: item for item in read_labels(tmp_path / "labels" / LABELS)}
    assert sorted(p.stem for p in (tmp_path / "chunks").glob("*.safetensors")) == sorted(labels)
    assert lines[-1].startswith("3 of 3 chunks")
    for name, label in labels.items():
        item = load_file(tmp_path / "chunks" / f"{name}.safetensors")
        n = len(label["tokens"])
        assert item["tokens"].tolist() == [*label["tokens"], EOS]
        assert item["states"].shape == (n + 1, 4, 32)
        chosen = teacher.decoder.logits(item["states"][:-1, 0].float()).argmax(-1)
        assert chosen.tolist() == label["tokens"], "the stored states choose Qwen's own answer"
        assert item["audio"].shape == item["deep"].shape
        assert item["audio"].shape[1] == 32
        with safe_open(tmp_path / "chunks" / f"{name}.safetensors", "pt") as file:
            assert file.metadata() == {"corpus": label["corpus"], "recording": label["group"]}
        _check_against_transformers(teacher, tmp_path, name, label, item)
    assert not list((tmp_path / "chunks").glob("*.partial"))


def _check_against_transformers(teacher, tmp_path, name, label, item):
    """One chunk alone, with no padding, through the plain transformers forward pass."""
    wav = _wav_of(tmp_path, label["path"].split("audio/")[-1])
    batch = teacher.inputs([wav])
    ids = torch.cat([batch["input_ids"], torch.tensor([label["tokens"]], dtype=torch.long)], dim=1)
    mask = torch.ones_like(ids)
    batch["input_ids"], batch["attention_mask"] = ids, mask
    hidden = teacher.thinker(**batch, output_hidden_states=True, use_cache=False).hidden_states
    n_audio = item["audio"].shape[0]
    first = int((batch["input_ids"][0] == AUDIO).nonzero()[0])
    prompt = batch["input_ids"].shape[1] - len(label["tokens"])
    torch.testing.assert_close(
        item["deep"].float(), hidden[LAYERS - 1][0, first : first + n_audio], atol=1e-2, rtol=2e-3
    )
    states = item["states"].float()
    torch.testing.assert_close(states[:, 0], hidden[-1][0, prompt - 1 :], atol=1e-2, rtol=2e-3)
    for column, layer in enumerate(teacher.middle, start=1):
        torch.testing.assert_close(states[:, column], hidden[layer][0, prompt - 1 :], atol=1e-2, rtol=2e-3)
    audio = teacher.thinker.get_audio_features(
        batch["input_features"], feature_attention_mask=batch["feature_attention_mask"]
    )
    torch.testing.assert_close(item["audio"].float(), audio, atol=1e-2, rtol=2e-3)


def test_features_skip_finished_chunks_and_replace_nothing(teacher, write_wav, tmp_path):
    write_wav("a/1.wav", 3)
    chunks = find_chunks(tmp_path / "audio")
    teacher.label(chunks, tmp_path / "labels", log=lambda line: None)
    teacher.features(tmp_path / "labels", tmp_path / "chunks", log=lambda line: None, memory_layer=LAYERS - 1)
    (path,) = (tmp_path / "chunks").glob("*.safetensors")
    before = path.stat().st_mtime_ns
    lines: list[str] = []
    teacher.features(tmp_path / "labels", tmp_path / "chunks", log=lines.append, memory_layer=LAYERS - 1)
    assert path.stat().st_mtime_ns == before
    assert lines[0] == "0 of 1 chunks to store"


def test_a_label_is_json_lines(teacher, write_wav, tmp_path):
    write_wav("a/1.wav", 3)
    teacher.label(find_chunks(tmp_path / "audio"), tmp_path / "labels", log=lambda line: None)
    (line,) = (tmp_path / "labels" / LABELS).read_text().splitlines()
    assert json.loads(line)["text"].startswith("")


@pytest.mark.parametrize("layer", [0, -1, LAYERS, 21])
def test_a_memory_layer_outside_the_decoder_is_an_error(teacher, write_wav, tmp_path, layer):
    with pytest.raises(InputError, match=rf"memory layer is {layer}, .* between 1 and {LAYERS - 1} "):
        check_memory_layer(layer, LAYERS)
    write_wav("a/1.wav", 3)
    teacher.label(find_chunks(tmp_path / "audio"), tmp_path / "labels", log=lambda line: None)
    with pytest.raises(InputError, match="memory layer"):
        teacher.features(tmp_path / "labels", tmp_path / "chunks", memory_layer=layer)
    assert not (tmp_path / "chunks").exists(), "nothing is written for a layer that does not exist"


def test_every_layer_up_to_the_last_but_one_is_allowed():
    for layer in range(1, LAYERS):
        check_memory_layer(layer, LAYERS)


@pytest.mark.parametrize("layer", [3, 6])
def test_the_deep_states_are_the_output_of_the_chosen_layer(teacher, write_wav, tmp_path, layer):
    write_wav("a/1.wav", 3)
    teacher.label(find_chunks(tmp_path / "audio"), tmp_path / "labels", log=lambda line: None)
    teacher.features(tmp_path / "labels", tmp_path / "chunks", log=lambda line: None, memory_layer=layer)
    (path,) = (tmp_path / "chunks").glob("*.safetensors")
    item = load_file(path)
    (label,) = read_labels(tmp_path / "labels" / LABELS)
    wav = _wav_of(tmp_path, label["path"].split("audio/")[-1])
    batch = teacher.inputs([wav])
    ids = torch.cat([batch["input_ids"], torch.tensor([label["tokens"]], dtype=torch.long)], dim=1)
    batch["input_ids"], batch["attention_mask"] = ids, torch.ones_like(ids)
    hidden = teacher.thinker(**batch, output_hidden_states=True, use_cache=False).hidden_states
    first = int((ids[0] == AUDIO).nonzero()[0])
    n_audio = item["deep"].shape[0]
    torch.testing.assert_close(
        item["deep"].float(), hidden[layer][0, first : first + n_audio], atol=1e-2, rtol=2e-3
    )


def test_the_memory_layer_is_written_next_to_the_features_and_read_back(teacher, write_wav, tmp_path):
    write_wav("a/1.wav", 3)
    teacher.label(find_chunks(tmp_path / "audio"), tmp_path / "labels", log=lambda line: None)
    teacher.features(tmp_path / "labels", tmp_path / "chunks", log=lambda line: None, memory_layer=5)
    assert read_layer(tmp_path / "chunks", LAYERS) == 5
    assert common_layer([tmp_path / "chunks"], LAYERS) == 5


def test_a_folder_keeps_one_memory_layer(teacher, write_wav, tmp_path):
    write_wav("a/1.wav", 3)
    teacher.label(find_chunks(tmp_path / "audio"), tmp_path / "labels", log=lambda line: None)
    teacher.features(tmp_path / "labels", tmp_path / "chunks", log=lambda line: None, memory_layer=5)
    with pytest.raises(InputError, match="made with memory layer 5 and not with 6"):
        teacher.features(tmp_path / "labels", tmp_path / "chunks", log=lambda line: None, memory_layer=6)
    teacher.features(tmp_path / "labels", tmp_path / "chunks", log=lambda line: None, memory_layer=5)


def test_a_folder_from_before_the_option_has_the_input_of_the_last_layer(tmp_path):
    old = tmp_path / "old"
    old.mkdir()
    assert read_layer(old, 28) is None, "an empty folder has no layer yet"
    (old / "shard000.index.json").write_text("[]")
    assert read_layer(old, 28) == 27
    assert common_layer([old], 28) == 27
    claim_layer(old, 27, 28)  # the same layer is fine
    with pytest.raises(InputError, match="made with memory layer 27 and not with 21"):
        claim_layer(old, 21, 28)
    chunks = tmp_path / "chunks"
    chunks.mkdir()
    (chunks / "a__1.wav.safetensors").write_bytes(b"")
    assert read_layer(chunks, 28) == 27


def test_features_folders_with_different_memory_layers_are_an_error(tmp_path):
    first, second, old = (tmp_path / name for name in ("first", "second", "old"))
    for folder, layer in ((first, 21), (second, 21)):
        folder.mkdir()
        claim_layer(folder, layer, 28)
    assert common_layer([first, second], 28) == 21
    old.mkdir()
    (old / "shard000.index.json").write_text("[]")
    with pytest.raises(InputError, match="different memory layers"):
        common_layer([first, old], 28)
    (second / "memory-layer.txt").write_text("14\n")
    with pytest.raises(InputError, match="different memory layers"):
        common_layer([first, second], 28)
