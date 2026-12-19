import copy

import pytest
import torch
from conftest import CONFIG, LAYERS, WIDTH
from safetensors.torch import load_file

from qwen3_asr_draft import train as train_module
from qwen3_asr_draft.data import SUFFIX, find_shards, load_batch, pack, read_pack
from qwen3_asr_draft.errors import InputError
from qwen3_asr_draft.evaluate import rounds_needed, tokens_per_round
from qwen3_asr_draft.model import Draft, DraftConfig, rope
from qwen3_asr_draft.speculate import decode_chunk
from qwen3_asr_draft.train import TrainConfig, loss_of, train


def _words():
    torch.manual_seed(5)
    return torch.randn(151_936, WIDTH) * 0.5


def _random(config: DraftConfig) -> Draft:
    """Weights that matter: a draft model from start_from alone would ignore the audio."""
    torch.manual_seed(0)
    draft = Draft(config).eval()
    for parameter in draft.parameters():
        if parameter.dim() > 1:
            torch.nn.init.normal_(parameter, std=0.2)
    return draft


def _with(**changes) -> DraftConfig:
    return DraftConfig(**{**CONFIG.__dict__, **changes})


def test_rope_depends_only_on_the_distance():
    torch.manual_seed(0)
    q, k = torch.randn(1, 2, 3, 16), torch.randn(1, 2, 5, 16)
    near = rope(q, torch.tensor([[10, 11, 12]]), 1e6) @ rope(k, torch.arange(5)[None], 1e6).transpose(-1, -2)
    far = rope(q, torch.tensor([[110, 111, 112]]), 1e6) @ rope(
        k, torch.arange(100, 105)[None], 1e6
    ).transpose(-1, -2)
    torch.testing.assert_close(near, far, atol=1e-4, rtol=0)
    assert not torch.allclose(
        near, rope(q, torch.tensor([[10, 11, 12]]), 1e6) @ k.transpose(-1, -2), atol=1e-2
    )


@pytest.mark.parametrize("vocab", [0, 40])
@pytest.mark.parametrize("memory", ["deep", "aut"])
def test_guessing_agrees_with_the_training_pass(vocab, memory):
    """Training sees all positions at once, decoding one round at a time, from an absolute position."""
    config = _with(vocab=vocab, memory=memory)
    draft, words = _random(config), _words()
    if vocab:
        draft.set_vocab(torch.randperm(1000)[:vocab])
    n_audio, n_tokens = 7, 6
    item = {
        "audio": torch.randn(n_audio, WIDTH),
        "deep": torch.randn(n_audio, WIDTH),
        "states": torch.randn(n_tokens, 4, WIDTH),
        "tokens": torch.randint(0, 1000, (n_tokens,)),
    }
    batch = load_batch([item], config.guesses, memory)
    key = "deep" if memory == "deep" else "audio"
    with torch.no_grad():
        outputs = draft(
            draft.join(batch.states),
            batch.previous,
            draft.encode_audio(batch.audio, batch.audio_pos),
            batch.audio_mask,
            words,
            batch.first_pos,
        )
        out_words = draft.out_words(words)
        trained = torch.stack([draft.pick(o, out_words) for o in outputs], dim=2)[0]
        first_audio = 9  # the audio sits at an absolute position in Qwen's sequence; only distances count
        seen = draft.encode_audio(item[key][None], (first_audio + torch.arange(n_audio))[None])
        for i in range(n_tokens - 1):
            state_position = first_audio + n_audio + SUFFIX - 1 + i
            pos = torch.tensor([state_position + 1])
            guessed = draft.guess(item["states"][i][None], item["tokens"][i : i + 1], 1, seen, words, pos=pos)
            assert guessed[0, 0] == trained[i, 0]
        # Several guesses in a row: each one is fed the one before. Training gets those as the true tokens.
        pos = torch.tensor([first_audio + n_audio + SUFFIX])
        guessed = draft.guess(item["states"][0][None], item["tokens"][:1], 3, seen, words, pos=pos)
        previous = torch.cat([item["tokens"][:1], guessed[0, :2]])[None, None]
        again = draft(
            draft.join(batch.states[:, :1]),
            previous,
            draft.encode_audio(batch.audio, batch.audio_pos),
            batch.audio_mask,
            words,
            batch.first_pos[:, :1],
        )
        assert [int(draft.pick(o, out_words)[0, 0]) for o in again] == guessed[0].tolist()


def test_a_model_without_rope_ignores_positions():
    config = _with(rope_theta=0.0, memory="aut", blocks=1)
    draft, words = _random(config), _words()
    audio, states, token = torch.randn(1, 7, WIDTH), torch.randn(1, 4, WIDTH), torch.tensor([5])
    plain = draft.guess(states, token, 2, draft.encode_audio(audio, None), words)
    moved = draft.guess(
        states, token, 2, draft.encode_audio(audio, torch.arange(7)[None]), words, pos=torch.tensor([50])
    )
    assert torch.equal(plain, moved)


def test_audio_padding_does_not_change_the_result():
    draft, words = _random(CONFIG), _words()
    items = [
        {
            "audio": torch.randn(n, WIDTH),
            "deep": torch.randn(n, WIDTH),
            "states": torch.randn(5, 4, WIDTH),
            "tokens": torch.randint(0, 1000, (5,)),
        }
        for n in (7, 12)
    ]

    def first_outputs(batch):
        with torch.no_grad():
            audio = draft.encode_audio(batch.audio, batch.audio_pos)
            out = draft(
                draft.join(batch.states), batch.previous, audio, batch.audio_mask, words, batch.first_pos
            )
        return out[0]

    together = first_outputs(load_batch(items, 3, "deep"))
    alone = first_outputs(load_batch(items[:1], 3, "deep"))
    torch.testing.assert_close(together[:1], alone, atol=1e-4, rtol=1e-4)


def test_save_and_load(tmp_path):
    draft = _random(_with(vocab=30))
    draft.set_vocab(torch.randperm(5000)[:30])
    draft.save(tmp_path)
    again = Draft.load(tmp_path)
    assert again.config == draft.config
    assert torch.equal(again.vocab_ids, draft.vocab_ids)
    assert torch.equal(again.to_draft, draft.to_draft), "the table from token to place is rebuilt"
    for name, tensor in again.state_dict().items():
        torch.testing.assert_close(tensor, draft.state_dict()[name], atol=1e-2, rtol=1e-2)
    assert (tmp_path / "config.json").exists()
    assert load_file(tmp_path / "model.safetensors")["vocab_ids"].dtype == torch.int64
    assert load_file(tmp_path / "model.safetensors")["fuse.weight"].dtype == torch.float16


def test_a_draft_without_a_vocabulary_has_no_token_list(tmp_path):
    draft = _random(_with(vocab=0))
    draft.save(tmp_path)
    assert "vocab_ids" not in load_file(tmp_path / "model.safetensors")
    assert Draft.load(tmp_path).config.vocab == 0


def test_start_from_copies_qwen(model):
    thinker = model.thinker.model
    draft = Draft(CONFIG)
    draft.start_from(thinker.layers, thinker.norm)
    last = thinker.layers[-1]
    assert torch.equal(draft.blocks[-1].q.weight, last.self_attn.q_proj.weight)
    assert torch.equal(draft.blocks[-1].kn.weight, last.self_attn.k_norm.weight)
    assert torch.equal(draft.blocks[-1].down.weight, last.mlp.down_proj.weight)
    assert torch.equal(draft.blocks[-1].nm.weight, last.input_layernorm.weight)
    assert torch.equal(draft.out.weight, thinker.norm.weight)


def test_rounds_needed():
    right = torch.tensor([[1, 1], [0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], dtype=torch.bool)
    assert rounds_needed(right, 7, 2) == 2, "two guesses and one token of Qwen's own, twice"
    assert rounds_needed(right, 7, 1) == 4
    assert rounds_needed(torch.zeros(6, 2, dtype=torch.bool), 7, 2) == 6, (
        "useless guesses cost rounds, not text"
    )


def _loud(model):
    """A copy whose token embedding is large, so that a few steps can move the loss."""
    loud = copy.deepcopy(model)
    loud.thinker.model.embed_tokens.weight.mul_(20)
    return loud


def test_training_lowers_the_loss(chunk_files, tmp_path, model, monkeypatch):
    model = _loud(model)
    monkeypatch.setattr(train_module, "load_model", lambda name, dtype: model)
    folder = tmp_path / "features"
    pack(chunk_files, folder, shards=2, log=lambda line: None)
    config = TrainConfig(
        epochs=60, guesses=3, vocab=64, warmup_steps=5, log_every=30, save_every=100, learning_rate=3e-3
    )
    lines: list[str] = []
    trained = train([folder], tmp_path / "out", "tiny", config, "cpu", lines.append)
    items = read_pack(*next(iter(find_shards([folder]).values())))[:8]  # chunks it was trained on
    words = model.thinker.model.embed_tokens.weight.detach()
    start, _ = train_module.new_draft("tiny", config, trained.vocab_ids.tolist())
    start.set_vocab(trained.vocab_ids)
    batch = load_batch(items, 3, "deep")
    assert loss_of(trained, batch, words).item() < loss_of(start, batch, words).item() / 2
    assert (tmp_path / "out" / "model.safetensors").exists()
    assert (tmp_path / "out" / "epoch1" / "model.safetensors").exists()
    assert (tmp_path / "out" / "epoch60" / "config.json").exists()
    assert any("| held out a | 4 |" in line for line in lines)
    result = tokens_per_round(trained, words, items)
    assert 1 <= result[1] <= result[2] <= result[3] <= 4
    assert trained.config.vocab == len(trained.vocab_ids) <= 64
    assert trained.config.base_model == "tiny" and trained.config.rope_theta == 1e6
    assert trained.config.middle == (2, 4, 6) and trained.config.memory_layer == 7


def test_training_continues_where_it_stopped(chunk_files, tmp_path, model, monkeypatch):
    model = _loud(model)
    monkeypatch.setattr(train_module, "load_model", lambda name, dtype: model)
    folder = tmp_path / "features"
    pack(chunk_files, folder, shards=4, log=lambda line: None)
    # budget 130 padded positions: a few batches per epoch, so there is something in the middle to stop at
    common = {"epochs": 3, "guesses": 2, "vocab": 64, "budget": 130, "log_every": 1000, "seed": 1}
    straight = train([folder], tmp_path / "straight", "tiny", TrainConfig(**common), "cpu", lambda line: None)
    lines: list[str] = []
    out = tmp_path / "split"
    train([folder], out, "tiny", TrainConfig(**common, stop_after=4), "cpu", lines.append)
    assert (out / "latest.pt").exists() and "stopped after 4 steps" in lines[-1]
    resumed = train([folder], out, "tiny", TrainConfig(**common), "cpu", lines.append)
    assert any(line.startswith("continuing from") for line in lines)
    for name, tensor in straight.state_dict().items():
        torch.testing.assert_close(resumed.state_dict()[name], tensor, atol=1e-5, rtol=1e-4, msg=name)
    with pytest.raises(InputError, match="other settings"):
        train([folder], out, "tiny", TrainConfig(**{**common, "guesses": 3}), "cpu", lambda line: None)


def _packed(chunk_files, tmp_path, name, layer=None):
    folder = tmp_path / name
    pack(chunk_files, folder, shards=2, log=lambda line: None)
    if layer is not None:
        (folder / "memory-layer.txt").write_text(f"{layer}\n")
    return folder


QUICK = TrainConfig(epochs=1, guesses=2, vocab=64, budget=130, log_every=1000)


def test_the_draft_model_takes_the_memory_layer_from_the_features(chunk_files, tmp_path, model, monkeypatch):
    monkeypatch.setattr(train_module, "load_model", lambda name, dtype: model)
    folder = _packed(chunk_files, tmp_path, "features", layer=5)
    trained = train([folder], tmp_path / "out", "tiny", QUICK, "cpu", lambda line: None)
    assert trained.config.memory_layer == 5
    assert Draft.load(tmp_path / "out").config.memory_layer == 5


def test_features_from_before_the_layer_was_an_option_use_the_input_of_the_last_layer(
    chunk_files, tmp_path, model, monkeypatch
):
    monkeypatch.setattr(train_module, "load_model", lambda name, dtype: model)
    folder = _packed(chunk_files, tmp_path, "features")  # no memory-layer.txt, as the old code wrote it
    assert not (folder / "memory-layer.txt").exists()
    trained = train([folder], tmp_path / "out", "tiny", QUICK, "cpu", lambda line: None)
    assert trained.config.memory_layer == LAYERS - 1


def test_several_features_folders_have_to_agree_on_the_memory_layer(
    chunk_files, tmp_path, model, monkeypatch
):
    monkeypatch.setattr(train_module, "load_model", lambda name, dtype: model)
    first = _packed(chunk_files, tmp_path, "first", layer=5)
    same = _packed(chunk_files, tmp_path, "same", layer=5)
    other = _packed(chunk_files, tmp_path, "other", layer=3)
    old = _packed(chunk_files, tmp_path, "old")
    ok = train([first, same], tmp_path / "ok", "tiny", QUICK, "cpu", lambda line: None)
    assert ok.config.memory_layer == 5
    for second in (other, old):
        with pytest.raises(InputError, match="different memory layers"):
            train([first, second], tmp_path / "bad", "tiny", QUICK, "cpu", lambda line: None)
    assert not (tmp_path / "bad").exists(), "nothing is trained on mixed layers"


@pytest.mark.parametrize("layer", [7, 4, 3, 1])  # the last but one, a middle layer (2, 4, 6), others
def test_the_draft_model_reads_the_memory_layer_also_when_it_is_a_middle_layer(teacher, model, layer):
    """The kept layers come back once each and in the order of the layers, whatever `memory_layer` is."""
    import numpy as np

    from qwen3_asr_draft.qwen import AUDIO

    thinker = model.thinker.model
    draft = Draft(_with(memory_layer=layer))
    draft.start_from(thinker.layers, thinker.norm)
    draft.eval()
    seen: list[torch.Tensor] = []
    encode = draft.encode_audio
    draft.encode_audio = lambda states, pos: (seen.append(states), encode(states, pos))[1]  # type: ignore[method-assign]
    wav = np.random.default_rng(0).normal(0, 0.1, 16_000 * 3).astype(np.float32)
    plain, _, _, _ = decode_chunk(teacher, wav)
    fast, _, _, _ = decode_chunk(teacher, wav, draft, 2)
    assert fast == plain
    batch = teacher.inputs([wav])
    hidden = teacher.thinker(**batch, output_hidden_states=True, use_cache=False).hidden_states
    at_audio = (batch["input_ids"][0] == AUDIO).nonzero()[:, 0]
    assert len(seen) == 1
    torch.testing.assert_close(seen[0][0], hidden[layer][0, at_audio], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("memory", ["deep", "aut"])
@pytest.mark.parametrize("guesses", [1, 2, 4])
def test_the_text_does_not_change(teacher, model, memory, guesses):
    import numpy as np

    thinker = model.thinker.model
    draft = Draft(_with(memory=memory))
    draft.start_from(thinker.layers, thinker.norm)
    draft.eval()
    for seed in range(3):
        wav = np.random.default_rng(seed).normal(0, 0.1, 16_000 * (2 + seed)).astype(np.float32)
        plain, plain_rounds, _, _ = decode_chunk(teacher, wav)
        fast, rounds, _, _ = decode_chunk(teacher, wav, draft, guesses)
        assert fast == plain
        assert rounds <= plain_rounds


def test_stored_features_and_the_decoding_loop_agree_on_positions(teacher, write_wav, tmp_path):
    """What `features` stores and `train` learns from is what `decode_chunk` hands to the draft model."""
    from qwen3_asr_draft.audio import find_chunks, read_audio
    from qwen3_asr_draft.qwen import AUDIO

    write_wav("a/1.wav", 4)
    teacher.label(find_chunks(tmp_path / "audio"), tmp_path / "labels", log=lambda line: None)
    teacher.features(tmp_path / "labels", tmp_path / "chunks", log=lambda line: None, memory_layer=LAYERS - 1)
    item = load_file(tmp_path / "chunks" / "a__1.wav.safetensors")
    item = {key: value.float() if value.is_floating_point() else value for key, value in item.items()}
    _, _, ids = teacher.prompt(read_audio(tmp_path / "audio" / "a" / "1.wav"))
    at_audio = (ids == AUDIO).nonzero()[:, 0]
    n_audio = len(item["deep"])
    assert len(at_audio) == n_audio
    assert len(ids) == int(at_audio[0]) + n_audio + SUFFIX, "SUFFIX is what follows the audio in the prompt"
    draft, words = _random(CONFIG), _words()
    batch = load_batch([item], CONFIG.guesses, "deep")
    with torch.no_grad():
        outputs = draft(
            draft.join(batch.states),
            batch.previous,
            draft.encode_audio(batch.audio, batch.audio_pos),
            batch.audio_mask,
            words,
            batch.first_pos,
        )
        trained = draft.pick(outputs[0], words)[0]
        seen = draft.encode_audio(item["deep"][None], at_audio[None])
        for i in range(len(item["tokens"]) - 1):
            # after round i the decoding loop has read len(ids) + i positions and asks for guesses
            pos = torch.tensor([len(ids) + i])
            guessed = draft.guess(item["states"][i][None], item["tokens"][i : i + 1], 1, seen, words, pos=pos)
            assert guessed[0, 0] == trained[i]
