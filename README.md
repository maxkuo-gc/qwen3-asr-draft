# qwen3-asr-draft

Make a Qwen3-ASR model write faster by training a small helper for it. The helper, called a draft model, guesses the next few tokens. Qwen3-ASR checks all the guesses in one step and keeps only those it agrees with, so Qwen3-ASR still decides every token. This is speculative decoding.

This repository contains the complete training recipe for draft models of [Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) and [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B), and of models fine-tuned from them. You need no transcripts: the draft model learns from what Qwen3-ASR itself writes. It is the Qwen counterpart of [whisper-draft](https://github.com/maxkuo-gc/whisper-draft).

[繁體中文](README.zh-TW.md) · [Training guide](docs/training.md) · Released models: TODO (links to the draft models on the Hugging Face Hub)

## Results

TODO: the measured numbers go here. Keep the layout of the whisper-draft README: one sentence on what was measured and on which hardware, then a table.

Decoding time of TODO (model) on TODO (hardware, dtype), measured with `qwen3-asr-draft try` on TODO (clips, length, how many were not used for training). Each number is the median of TODO runs. The audio encoder takes the same time with and without a draft model.

| Clip | Without draft | 2 guesses | 5 guesses |
|---|---|---|---|
| TODO | TODO s | TODO s, TODO x | TODO s, TODO x |

TODO: how many chunks gave the same tokens with and without the draft model. That is not guaranteed: reading several tokens at once rounds float numbers differently, so two choices that are almost tied can swap.

TODO: the Apple Silicon numbers from [examples/mlx_try.py](examples/mlx_try.py), and one sentence on how the gain changes in a faster engine or with larger batches.

## Try it

```bash
uv venv && uv pip install --torch-backend=auto "qwen3-asr-draft[vad] @ git+https://github.com/maxkuo-gc/qwen3-asr-draft"
source .venv/bin/activate
hf download TODO/draft-model --local-dir qwen-draft
qwen3-asr-draft try audio.wav --model Qwen/Qwen3-ASR-0.6B --draft qwen-draft
```

This decodes the file twice, without and with the draft model, and prints the time, the tokens per round, the number of chunks with identical tokens and the text. The first run downloads Qwen3-ASR. Python 3.11 to 3.13. WAV, FLAC, OGG and MP3 files work.

A file of up to 30 seconds is decoded as one chunk. A longer file is cut into pieces of speech with [Silero VAD](https://github.com/snakers4/silero-vad), which the `vad` extra installs.

## Train one for your Qwen3-ASR model

Put the audio in one subfolder per corpus, for example `audio/meetings/` and `audio/talks/`. Use the kind of recordings you want to speed up. Then:

```bash
MODEL=Qwen/Qwen3-ASR-0.6B                   # or your own fine-tuned Qwen3-ASR
qwen3-asr-draft label    --model $MODEL --audio audio --out labels
qwen3-asr-draft features --model $MODEL --labels labels --out features
qwen3-asr-draft train    --model $MODEL --features features --out my-draft
qwen3-asr-draft evaluate --model $MODEL --features features --draft my-draft
qwen3-asr-draft try test.wav --model $MODEL --draft my-draft
```

1. **label** lets Qwen3-ASR transcribe every chunk of audio. A file of up to 30 seconds is one chunk; a longer file is cut into pieces of speech of up to 30 seconds. The tokens are stored together with the chunk list.
2. **features** stores what the draft model will see, with one file per chunk, and then packs the files into shards.
3. **train** trains the draft model. Qwen3-ASR stays frozen and is not in memory. A run that was interrupted continues where it stopped when you start it again with the same command.
4. **evaluate** counts how many tokens Qwen3-ASR advances per round, on the last recording of each corpus, which was not trained on.
5. **try** measures real decoding.

[docs/training.md](docs/training.md) covers the data, the time and disk space each step takes and the options of `train`.

## How it works

After Qwen3-ASR accepts a token, the draft model gets Qwen's final decoder state at that position, the states after layers 7, 14 and 21 of its 28, the token itself, and Qwen's hidden states at the audio positions. One small block turns this into a guess for the next token, and the guess goes back in to make the one after it. A block is built like one of Qwen's decoder layers, but it has no self-attention: its attention looks only at the audio, so there is no cache. Queries and audio keys are rotated by their positions in Qwen's sequence, as Qwen does. The block starts as a copy of Qwen's last decoder layer. Tokens are picked with Qwen's own embedding matrix, restricted to the 32,768 tokens that occur most often in the transcripts: a token outside the list is never guessed, and Qwen still decides every token.

Every choice above is an option of `train`: `--blocks`, `--no-rope`, `--memory aut` for the output of the audio encoder instead of Qwen's hidden states, `--vocab`. The defaults are the recipe we chose. The sizes are read from the model, so the 0.6B and the 1.7B model both work.

For Qwen3-ASR-0.6B the draft model has TODO million parameters.

## Use it in your own code

`train` writes `model.safetensors` and `config.json`. On Apple Silicon, [examples/mlx_try.py](examples/mlx_try.py) runs the same files with MLX; it needs `mlx-qwen3-asr`, which is not a dependency of this package.

```python
import torch
from qwen3_asr_draft.model import Draft

draft = Draft.load("my-draft", "cuda", torch.bfloat16)
words = qwen.thinker.model.embed_tokens.weight  # qwen: your Qwen3ASRForConditionalGeneration
seen = draft.encode_audio(deep, audio_positions[None])  # once per chunk, see below
guesses = draft.guess(states, token, 5, seen, words, pos=position)  # once per round
```

`decode_chunk` in [speculate.py](src/qwen3_asr_draft/speculate.py) is a complete decoding loop of about 60 lines and a good place to start from. `Draft.guess` needs the states of one position (the last layer after the final norm, then layers 7, 14 and 21 as they are), the token Qwen just chose, and the position that token will have in Qwen's sequence. `deep` is Qwen's hidden state at the audio positions on its way into the last layer, and `audio_positions` are the positions of the audio in the prompt.

## Limits

* A draft model works only with the Qwen3-ASR checkpoint it was trained for. A fine-tuned Qwen3-ASR needs its own.
* It is not an `assistant_model` for transformers. You need a decoding loop that calls it, such as `decode_chunk`.
* The gain shrinks when several chunks are decoded together, because checking extra tokens then costs more.
* Greedy decoding only, one chunk of up to 30 seconds at a time.
* `try` is a measurement and not a transcription tool: it writes no timestamps and does not carry text from one chunk to the next.
* qwen-asr, which provides the model code, pins an exact version of transformers.

## License

The code is [Apache-2.0](LICENSE); parts of it follow Qwen3-ASR, see [NOTICE](NOTICE). TODO: the license of the released draft weights. If you train your own, check the licenses of your audio and of your Qwen3-ASR checkpoint.
