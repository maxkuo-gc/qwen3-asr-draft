"""A Qwen3-ASR model with random weights, small enough to run every step on a CPU in seconds."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import soundfile as sf
import torch
from qwen_asr.core.transformers_backend.configuration_qwen3_asr import Qwen3ASRConfig
from qwen_asr.core.transformers_backend.modeling_qwen3_asr import Qwen3ASRForConditionalGeneration
from qwen_asr.core.transformers_backend.processing_qwen3_asr import _get_feat_extract_output_lengths
from safetensors.torch import save_file
from transformers import BatchFeature, WhisperFeatureExtractor

from qwen3_asr_draft import speculate
from qwen3_asr_draft import teacher as teacher_module
from qwen3_asr_draft.audio import SAMPLE_RATE
from qwen3_asr_draft.model import DraftConfig
from qwen3_asr_draft.qwen import AUDIO, PAD
from qwen3_asr_draft.teacher import Teacher

WIDTH, LAYERS = 32, 8
# The prompt without the audio, as the real tokenizer writes it.
BEFORE = [151644, 8948, 198, 151645, 198, 151644, 872, 198, 151669]
AFTER = [151670, 151645, 198, 151644, 77091, 198]
CONFIG = DraftConfig(
    width=WIDTH,
    heads=4,
    kv_heads=2,
    head_dim=16,
    hidden=64,
    blocks=1,
    middle=(2, 4, 6),
    guesses=3,
    vocab=0,
    rope_theta=1e6,
    memory="deep",
    memory_layer=LAYERS - 1,
)


class StubTokenizer:
    def decode(self, tokens: list[int], skip_special_tokens: bool = False) -> str:
        return "language Chinese<asr_text>" + "".join(chr(0x4E00 + token % 1000) for token in tokens)


class StubProcessor:
    """What Qwen3ASRProcessor returns for the prompt of this package, without the tokenizer files."""

    tokenizer = StubTokenizer()

    def __init__(self) -> None:
        self.extractor = WhisperFeatureExtractor(feature_size=128)

    def __call__(self, text: list[str], audio: list[Any], return_tensors: str, padding: bool) -> BatchFeature:
        features = self.extractor(
            audio,
            sampling_rate=SAMPLE_RATE,
            padding=True,
            truncation=False,
            return_attention_mask=True,
            return_tensors="pt",
        )
        heard = features["attention_mask"]
        rows = [
            [*BEFORE, *[AUDIO] * int(count), *AFTER]
            for count in _get_feat_extract_output_lengths(heard.sum(-1))
        ]
        longest = max(map(len, rows))
        ids = torch.tensor([[PAD] * (longest - len(row)) + row for row in rows])
        mask = torch.tensor([[0] * (longest - len(row)) + [1] * len(row) for row in rows])
        return BatchFeature(
            {
                "input_ids": ids,
                "attention_mask": mask,
                "input_features": features["input_features"],
                "feature_attention_mask": heard,
            },
            tensor_type=return_tensors,
        )


@pytest.fixture(scope="session")
def model() -> Qwen3ASRForConditionalGeneration:
    torch.manual_seed(0)
    config = Qwen3ASRConfig(
        thinker_config={
            "audio_config": {
                "d_model": WIDTH,
                "encoder_layers": 1,
                "encoder_attention_heads": 2,
                "encoder_ffn_dim": 64,
                "output_dim": WIDTH,
                "downsample_hidden_size": 16,
                "num_mel_bins": 128,
                "n_window": 50,
                "n_window_infer": 800,
            },
            "text_config": {
                "vocab_size": 151_936,
                "hidden_size": WIDTH,
                "intermediate_size": 64,
                "num_hidden_layers": LAYERS,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1e6,
                "rope_scaling": {"rope_type": "default", "mrope_section": [24, 20, 20], "interleaved": True},
                "max_position_embeddings": 4096,
                "tie_word_embeddings": True,
            },
            "audio_token_id": AUDIO,
        }
    )
    model = Qwen3ASRForConditionalGeneration(config).eval().requires_grad_(False)
    thinker = model.thinker
    thinker.lm_head.weight = thinker.model.embed_tokens.weight  # the decoder loop reads the embedding
    for layer in thinker.model.layers:  # let the layers, not the token embedding, decide what comes next
        layer.self_attn.o_proj.weight.mul_(100)
        layer.mlp.down_proj.weight.mul_(100)
    return model


@pytest.fixture(scope="session")
def teacher(model: Qwen3ASRForConditionalGeneration) -> Teacher:
    return Teacher("tiny", model, StubProcessor())


@pytest.fixture(autouse=True)
def short_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    """A random model never writes the end token, so cap what it writes."""
    monkeypatch.setattr(teacher_module, "MAX_NEW_TOKENS", 10)
    monkeypatch.setattr(speculate, "MAX_NEW_TOKENS", 10)


@pytest.fixture
def write_wav(tmp_path) -> Callable[..., None]:  # type: ignore[no-untyped-def]
    def write(name: str, seconds: float, rate: int = SAMPLE_RATE) -> None:
        path = tmp_path / "audio" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        noise = np.random.default_rng(len(name)).normal(0, 0.1, int(seconds * rate))
        sf.write(path, noise.astype(np.float32), rate)

    return write


@pytest.fixture
def chunk_files(tmp_path):  # type: ignore[no-untyped-def]
    """Chunk files as `features` writes them, whose text counts up, which the draft model can learn."""
    torch.manual_seed(0)
    folder = tmp_path / "chunks"
    folder.mkdir()
    for corpus in ("a", "b"):
        for recording in range(3):
            for index in range(4):
                first, n = int(torch.randint(0, 50, ())), 10 + index
                audio = 7 + index
                item = {
                    "audio": torch.randn(audio, WIDTH).half(),
                    "deep": torch.randn(audio, WIDTH).half(),
                    "states": torch.randn(n + 1, 4, WIDTH).half(),
                    "tokens": torch.tensor([*range(first, first + n), 151_645]),
                }
                name = f"{corpus}{recording}__{index:03d}"
                save_file(
                    item,
                    folder / f"{name}.safetensors",
                    metadata={"corpus": corpus, "recording": f"{corpus}{recording}"},
                )
    return folder
