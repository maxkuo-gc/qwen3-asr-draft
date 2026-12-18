import sys

import pytest

from qwen3_asr_draft import audio
from qwen3_asr_draft.audio import SAMPLE_RATE, Chunk, find_chunks, merge_speech, read_audio
from qwen3_asr_draft.errors import InputError


def _flat(spans):
    return [x for span in spans for x in span]


def test_speech_is_joined_cut_and_padded():
    spans = [(1.0, 2.0), (2.2, 3.0), (3.2, 3.4), (10.0, 10.3), (20.0, 61.0), (70.0, 70.2)]
    expected = [
        (0.8, 3.6),  # three pieces less than 0.3 s apart
        (19.8, 50.2),  # 41 s of speech: the first 30 s ...
        (49.8, 61.2),  # ... and the rest
    ]
    assert _flat(merge_speech(spans, 100.0)) == pytest.approx(_flat(expected)), (
        "the piece of 0.3 s and the one of 0.2 s are shorter than half a second"
    )


def test_joining_stops_at_30_seconds():
    found = merge_speech([(0.0, 20.0), (20.1, 40.0)], 40.0)
    assert _flat(found) == pytest.approx([0.0, 20.2, 19.9, 40.0])


def test_padding_stays_inside_the_recording():
    assert merge_speech([(0.1, 1.0)], 1.1) == [(0.0, 1.1)]


def test_short_files_are_chunks_and_a_folder_is_one_recording_per_100(write_wav, tmp_path):
    write_wav("talks/a.wav", 5)
    write_wav("talks/b.wav", 7)
    write_wav("meetings/c.wav", 1)
    write_wav("top.wav", 1)
    found = {chunk.id: chunk for chunk in find_chunks(tmp_path / "audio")}
    assert set(found) == {"talks__a.wav", "talks__b.wav", "meetings__c.wav", "top.wav"}
    assert {c.corpus for c in found.values()} == {"talks", "meetings", "audio"}
    assert found["talks__a.wav"].group == found["talks__b.wav"].group == "talks_0000"
    assert found["talks__a.wav"].start is None
    assert len(found["talks__b.wav"].read()) == 7 * SAMPLE_RATE


def test_a_folder_of_clips_is_cut_into_recordings_of_100(write_wav, tmp_path):
    for index in range(103):
        write_wav(f"clips/{index:03d}.wav", 0.5)
    groups = [chunk.group for chunk in find_chunks(tmp_path / "audio")]
    assert groups.count("clips_0000") == 100
    assert groups.count("clips_0001") == 3


def test_a_long_file_is_cut_where_the_speech_is(write_wav, tmp_path, monkeypatch):
    write_wav("meetings/long.wav", 45)
    monkeypatch.setattr(audio, "speech_chunks", lambda samples: [(1.0, 20.0), (22.0, 44.0)])
    chunks = find_chunks(tmp_path / "audio")
    assert [(c.id, c.group, c.start, c.end) for c in chunks] == [
        ("meetings__long.wav__0000", "meetings__long.wav", 1.0, 20.0),
        ("meetings__long.wav__0001", "meetings__long.wav", 22.0, 44.0),
    ]
    assert len(chunks[1].read()) == 22 * SAMPLE_RATE
    assert chunks[1].seconds() == 22.0


def test_a_chunk_is_never_longer_than_30_seconds(write_wav, tmp_path):
    write_wav("x.wav", 40)
    path = str(tmp_path / "audio" / "x.wav")
    assert len(Chunk("x", "audio", "x", path, 0.0, 40.0).read()) == 30 * SAMPLE_RATE


def test_a_long_file_needs_the_vad(write_wav, tmp_path, monkeypatch):
    write_wav("long.wav", 40)
    monkeypatch.setitem(sys.modules, "silero_vad", None)  # an import then raises ImportError
    with pytest.raises(InputError, match=r"qwen3-asr-draft\[vad\]"):
        find_chunks(tmp_path / "audio")


def test_other_sample_rates_are_resampled_and_channels_averaged(write_wav, tmp_path):
    write_wav("a.wav", 2, rate=8000)
    samples = read_audio(tmp_path / "audio" / "a.wav")
    assert samples.dtype.name == "float32"
    assert len(samples) == pytest.approx(2 * SAMPLE_RATE, abs=2)


def test_a_part_of_a_file_is_read_at_the_rate_of_the_file(write_wav, tmp_path):
    write_wav("a.wav", 10, rate=8000)
    part = read_audio(tmp_path / "audio" / "a.wav", 2.0, 3.5)
    assert len(part) == pytest.approx(1.5 * SAMPLE_RATE, abs=2)


def test_linked_folders_are_searched(write_wav, tmp_path):
    write_wav("talks/1.wav", 2)
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "linked").symlink_to(tmp_path / "audio" / "talks")
    assert [chunk.corpus for chunk in find_chunks(tmp_path / "other")] == ["linked"]


def test_files_that_are_not_audio_are_skipped(write_wav, tmp_path):
    write_wav("talks/1.wav", 2)
    (tmp_path / "audio" / "talks" / "._1.wav").write_bytes(b"macOS metadata")
    (tmp_path / "audio" / "talks" / "broken.wav").write_bytes(b"not audio")
    (tmp_path / "audio" / "talks" / "notes.txt").write_text("hello")
    with pytest.warns(UserWarning, match=r"broken\.wav"):
        assert [chunk.id for chunk in find_chunks(tmp_path / "audio")] == ["talks__1.wav"]


def test_two_chunks_cannot_share_an_id(write_wav, tmp_path):
    write_wav("talks/1.wav", 2)
    write_wav("talks__1.wav", 2)
    with pytest.raises(InputError, match="rename one"):
        find_chunks(tmp_path / "audio")


def test_a_long_file_without_speech_is_skipped_with_a_warning(write_wav, tmp_path, monkeypatch):
    write_wav("talks/quiet.wav", 40)
    write_wav("talks/short.wav", 2)
    monkeypatch.setattr(audio, "speech_chunks", lambda samples: [])
    with pytest.warns(UserWarning, match="no speech found"):
        assert [chunk.id for chunk in find_chunks(tmp_path / "audio")] == ["talks__short.wav"]
