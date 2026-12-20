# qwen3-asr-draft

Make a Qwen3-ASR model write faster by training a small helper for it. The helper, called a draft model, guesses the next few tokens. Qwen3-ASR checks all the guesses in one step and keeps only those it agrees with, so Qwen3-ASR still decides every token. This is speculative decoding.

This repository contains the complete training recipe for draft models of [Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) and [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B), and of models fine-tuned from them. You need no transcripts: the draft model learns from what Qwen3-ASR itself writes. It is the Qwen counterpart of [whisper-draft](https://github.com/maxkuo-gc/whisper-draft).

[繁體中文](README.zh-TW.md) · [Training guide](docs/training.md) · [Technical report (PDF)](docs/EchoDraft-report.pdf) · [Illustrated write-up](https://huggingface.co/spaces/Maxkuo/echodraft) · Released models: [0.6B](https://huggingface.co/Maxkuo/Qwen3-ASR-0.6B-zh-TW-draft), [1.7B](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-zh-TW-draft) · EAGLE-3 drafts: [0.6B](https://huggingface.co/Maxkuo/Qwen3-ASR-0.6B-zh-TW-eagle3) (the baseline of the report), [1.7B](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-zh-TW-eagle3)

[![Qwen3-ASR-1.7B-zh-TW on an RTX 3060 Ti, without and with the draft model](docs/media/rtx3060ti-1.7b-k5.gif)](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-zh-TW-draft/blob/main/demo-rtx3060ti-k5.mp4)

Ten minutes of a four-person meeting from AliMeeting, a corpus not used for training, cut into 144 speech segments and replayed in real time: Qwen3-ASR-1.7B-zh-TW took 67.7 s without the draft model and 34.4 s with 5 guesses per round. 139 of the 144 segments gave identical output; in the other 5, a few words differ, because bfloat16 rounding can swap two almost tied tokens and the next words can then follow a different path. The card used 2.53 Wh and 1.26 Wh. These times include the audio encoder; the [video](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-zh-TW-draft/blob/main/demo-rtx3060ti-k5.mp4) has the details.

[![Qwen3-ASR-0.6B-zh-TW on an RTX 3060 Ti, without and with the draft model](docs/media/rtx3060ti-0.6b-k5.gif)](https://huggingface.co/Maxkuo/Qwen3-ASR-0.6B-zh-TW-draft/blob/main/demo-rtx3060ti-k5.mp4)

The same meeting with Qwen3-ASR-0.6B-zh-TW: 70.0 s without the draft model and 34.9 s with 5 guesses per round, 133 of the 144 segments identical (the others differ by one to four characters), 1.58 Wh and 0.94 Wh ([video](https://huggingface.co/Maxkuo/Qwen3-ASR-0.6B-zh-TW-draft/blob/main/demo-rtx3060ti-k5.mp4)).

## Results

Decoding time of [Qwen3-ASR-0.6B-zh-TW](https://huggingface.co/Maxkuo/Qwen3-ASR-0.6B-zh-TW) and [Qwen3-ASR-1.7B-zh-TW](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-zh-TW) with their released draft models on an NVIDIA GeForce RTX 3060 Ti in bfloat16, one segment at a time, 50 segments from each of four test sets that were not used for training and the first 100 test clips of the NTU machine learning lectures. Meeting segments are cut at speech boundaries (median 3.6 s for these AliMeeting segments, 17 s for AISHELL-4). Decoding time only, the mean of three runs after a warm-up; the audio encoder takes the same time with and without a draft model.

| Test set | 0.6B, 5 guesses | 1.7B, 5 guesses | 1.7B, 7 guesses |
|---|---|---|---|
| Mandarin meetings, far-field (AliMeeting) | **2.43x** | **2.46x** | **2.55x** |
| Mandarin meeting (AISHELL-4 test) | **2.57x** | **2.69x** | **2.96x** |
| English meetings (AMI) | **1.82x** | **2.14x** | **2.16x** |
| Taiwan Mandarin, read (Common Voice 19 test) | **2.52x** | **2.64x** | **3.12x** |
| NTU machine learning lectures, Taiwan Mandarin with English terms (NTUML2021 test) | **2.92x** | **3.03x** | **3.40x** |

These are the draft models that read Qwen's layer 21, released on 2026-12-20. Most segments gave identical tokens; the others differ by a word or two where two choices are almost tied, because reading several tokens at once rounds bfloat16 numbers differently. Over all 913 AMI and 300 Common Voice sentences, the error rate with the draft model was within 0.1 points of the error rate without it, in both directions, and with Qwen in float32 the 0.6B output was identical. With CUDA Graphs, which remove most of the fixed cost of each call, the gains were 2.0 to 3.1 times (measured with our own loop, which is not part of this package).

On an Apple M5 (a fanless MacBook Air under sustained load; MLX, 8-bit Qwen, float16 draft model, the loop of [examples/mlx_try.py](examples/mlx_try.py)), 4 guesses per round made decoding 1.54 to 2.31 times faster for 0.6B and 1.79 to 2.40 times for 1.7B. More guesses do not pay there: checking 6 positions at once costs noticeably more than checking 5. In an engine with less overhead per round, such as vLLM, or with several segments decoded together, the gain is smaller.

## Try it

```bash
uv venv && uv pip install --torch-backend=auto "qwen3-asr-draft[vad] @ git+https://github.com/maxkuo-gc/qwen3-asr-draft"
source .venv/bin/activate
hf download Maxkuo/Qwen3-ASR-0.6B-zh-TW-draft --local-dir qwen-draft
qwen3-asr-draft try audio.wav --model Maxkuo/Qwen3-ASR-0.6B-zh-TW --draft qwen-draft
```

This decodes the file twice, without and with the draft model, and prints the time, the tokens per round, the number of chunks with identical tokens and the text. The first run downloads Qwen3-ASR-0.6B-zh-TW. The released draft models work only with the checkpoint they were trained for. Python 3.11 to 3.13. WAV, FLAC, OGG and MP3 files work.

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

After Qwen3-ASR accepts a token, the draft model gets Qwen's final decoder state at that position, the states after layers 7, 14 and 21 of its 28, the token itself, and Qwen's hidden states at the audio positions after layer 21. One small block turns this into a guess for the next token, and the guess goes back in to make the one after it. A block is built like one of Qwen's decoder layers, but it has no self-attention: its attention looks only at the audio, so there is no cache. Queries and audio keys are rotated by their positions in Qwen's sequence, as Qwen does. The block starts as a copy of Qwen's last decoder layer. Tokens are picked with Qwen's own embedding matrix, restricted to the 32,768 tokens that occur most often in the transcripts: a token outside the list is never guessed, and Qwen still decides every token.

Which states it reads matters most. With everything else the same, the 0.6B draft model advanced 2.83 tokens per round with the audio encoder's output, 3.20 with the states entering Qwen's last layer (layer 27, our previous release) and 3.44 with layer 21 (5 guesses, averaged over four test sets, three seeds each); see the [training guide](docs/training.md#what-we-learned).

Every choice above is an option: `features --memory-layer` picks the layer (21), and `train` has `--blocks`, `--no-rope`, `--memory aut` for the output of the audio encoder instead of Qwen's hidden states, and `--vocab`. The defaults are the recipe we chose. The sizes are read from the model, so the 0.6B and the 1.7B model both work.

For Qwen3-ASR-0.6B the draft model has 21.0 million parameters, for 1.7B 71.3 million.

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

`decode_chunk` in [speculate.py](src/qwen3_asr_draft/speculate.py) is a complete decoding loop of about 60 lines and a good place to start from. `Draft.guess` needs the states of one position (the last layer after the final norm, then layers 7, 14 and 21 as they are), the token Qwen just chose, and the position that token will have in Qwen's sequence. `deep` is Qwen's hidden state at the audio positions after layer `draft.config.memory_layer` (21 for the current release, 27 for the previous one), and `audio_positions` are the positions of the audio in the prompt.

## Limits

* A draft model works only with the Qwen3-ASR checkpoint it was trained for. A fine-tuned Qwen3-ASR needs its own.
* It is not an `assistant_model` for transformers. You need a decoding loop that calls it, such as `decode_chunk`.
* The gain shrinks when several chunks are decoded together, because checking extra tokens then costs more.
* Greedy decoding only, one chunk of up to 30 seconds at a time.
* `try` is a measurement and not a transcription tool: it writes no timestamps and does not carry text from one chunk to the next.
* qwen-asr, which provides the model code, pins an exact version of transformers.

## License

The code is [Apache-2.0](LICENSE); parts of it follow Qwen3-ASR, see [NOTICE](NOTICE). The released draft weights are CC BY-SA 4.0, because some of their training audio is; see their model cards. If you train your own, check the licenses of your audio and of your Qwen3-ASR checkpoint.
