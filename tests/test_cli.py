"""The commands of the README, one after the other."""

import sys

import pytest

from qwen3_asr_draft import audio
from qwen3_asr_draft import qwen as qwen_module
from qwen3_asr_draft import teacher as teacher_module
from qwen3_asr_draft import train as train_module
from qwen3_asr_draft.cli import _parser, main


@pytest.fixture
def tiny(model, teacher, monkeypatch):
    monkeypatch.setattr(teacher_module.Teacher, "load", lambda name, device: teacher)
    monkeypatch.setattr(train_module, "load_model", lambda name, dtype: model)
    monkeypatch.setattr(qwen_module, "load_model", lambda name, dtype: model)
    monkeypatch.setattr(audio, "CLIPS_PER_GROUP", 2)  # so that a corpus of four clips has two recordings


def test_all_steps(tiny, write_wav, tmp_path, capsys):
    for corpus in ("talks", "meetings"):
        for index in range(4):
            write_wav(f"{corpus}/{index}.wav", 2 + index)
    folders = {name: str(tmp_path / name) for name in ("audio", "labels", "features", "draft")}
    common = ["--model", "tiny", "--device", "cpu"]
    main(["label", *common, "--audio", folders["audio"], "--out", folders["labels"], "--batch", "3"])
    layer = ["--memory-layer", "7"]  # the tiny model has 8 layers, the default 21 does not fit
    features = ["features", *common, "--labels", folders["labels"], "--out", folders["features"]]
    main([*features, "--shards", "2", *layer])
    assert (tmp_path / "features" / "memory-layer.txt").read_text() == "7\n"
    assert (tmp_path / "features" / "held.index.json").exists()
    assert (tmp_path / "features" / "chunks").is_dir()
    train = ["--features", folders["features"], "--out", folders["draft"], "--epochs", "2", "--vocab", "50"]
    main(["train", *common, *train, "--guesses", "3", "--memory", "deep"])
    assert (tmp_path / "draft" / "epoch1" / "config.json").exists()
    capsys.readouterr()
    main(["evaluate", *common, "--draft", folders["draft"], "--features", folders["features"]])
    out = capsys.readouterr().out
    assert "| held out talks | 2 |" in out and "| held out meetings | 2 |" in out
    main(["evaluate", *common, "--draft", folders["draft"], "--features", folders["features"], "--all"])
    assert "| all chunks | 8 |" in capsys.readouterr().out
    clip = str(tmp_path / "audio" / "talks" / "3.wav")
    main(["try", *common, clip, "--draft", folders["draft"], "--guesses", "2"])
    out = capsys.readouterr().out
    assert "chunks with identical tokens: 1 of 1" in out
    assert "without draft" in out and "with draft" in out and "tokens per round" in out


def test_an_empty_folder_is_an_error(tmp_path):
    with pytest.raises(SystemExit, match="no audio files"):
        main(["label", "--model", "x", "--audio", str(tmp_path), "--out", str(tmp_path / "o")])


def test_a_long_file_without_the_vad_is_an_error(write_wav, tmp_path, monkeypatch):
    write_wav("talks/long.wav", 40)
    monkeypatch.setitem(sys.modules, "silero_vad", None)
    with pytest.raises(SystemExit, match=r"error: .*Silero VAD"):
        main(["label", "--model", "x", "--audio", str(tmp_path / "audio"), "--out", str(tmp_path / "o")])


def test_the_defaults_are_the_chosen_recipe():
    args = _parser().parse_args(["train", "--model", "m", "--features", "f", "--out", "o"])
    assert (args.epochs, args.blocks, args.vocab, args.rope, args.memory, args.guesses, args.seed) == (
        10,
        1,
        32768,
        True,
        "deep",
        5,
        0,
    )
    assert (args.budget, args.max_chunks) == (640, 32)


def test_the_memory_layer_is_chosen_with_the_features():
    parser = _parser()
    args = parser.parse_args(["features", "--model", "m", "--labels", "l", "--out", "o"])
    assert args.memory_layer == 21
    args = parser.parse_args(
        ["features", "--model", "m", "--labels", "l", "--out", "o", "--memory-layer", "14"]
    )
    assert args.memory_layer == 14
    with pytest.raises(SystemExit):  # training reads the layer from the features
        parser.parse_args(["train", "--model", "m", "--features", "f", "--out", "o", "--memory-layer", "14"])


def test_a_memory_layer_the_model_does_not_have_is_an_error(tiny, tmp_path):
    with pytest.raises(SystemExit, match=r"error: the memory layer is 21, but .* between 1 and 7"):
        main(["features", "--model", "tiny", "--labels", "l", "--out", str(tmp_path / "f")])


def test_the_options_of_the_other_recipes():
    recipe = ["--no-rope", "--memory", "aut", "--blocks", "2", "--vocab", "0", "--epochs", "3"]
    args = _parser().parse_args(
        [
            "train",
            "--model",
            "m",
            "--features",
            "a",
            "b",
            "--out",
            "o",
            *recipe,
            "--guesses",
            "4",
            "--seed",
            "7",
        ]
    )
    assert [str(f) for f in args.features] == ["a", "b"]
    assert (args.rope, args.memory, args.blocks, args.vocab, args.epochs, args.guesses, args.seed) == (
        False,
        "aut",
        2,
        0,
        3,
        4,
        7,
    )


def test_the_other_commands_parse():
    parser = _parser()
    assert parser.parse_args(["label", "--model", "m", "--audio", "a", "--out", "o"]).batch == 8
    assert parser.parse_args(["features", "--model", "m", "--labels", "l", "--out", "o"]).shards == 64
    assert parser.parse_args(["evaluate", "--model", "m", "--draft", "d", "--features", "f"]).all is False
    attempt = parser.parse_args(["try", "x.wav", "--model", "m", "--draft", "d", "--guesses", "3"])
    assert (str(attempt.audio), attempt.guesses) == ("x.wav", 3)
    with pytest.raises(SystemExit):
        parser.parse_args(["train", "--model", "m", "--features", "f", "--out", "o", "--epochs", "0"])
    with pytest.raises(SystemExit):
        parser.parse_args(["try", "x.wav", "--draft", "d"])  # no --model
