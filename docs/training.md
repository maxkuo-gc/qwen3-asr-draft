# Training guide

## What it costs

| | Qwen3-ASR-0.6B | Qwen3-ASR-1.7B |
|---|---|---|
| Audio | 122.6 hours, 99,409 chunks of up to 30 seconds | the same |
| `label` | The released models were labelled with vLLM 0.34.0 in bfloat16: about 18 minutes for 56,731 chunks. This package's `label` uses transformers and was tested on a few clips only. | about 33 minutes with vLLM |
| `features` | about 19 chunks per second; 25 GB per 56,731 chunks for one copy | about 9.5 chunks per second; 49 GB per 56,731 chunks for one copy |
| `train` | 37,852 steps (10 epochs), about 82 minutes, about 5 GB of GPU memory | 38,235 steps, about 2.4 hours, 5.4 GB of GPU memory |

All on an NVIDIA GeForce RTX 3060 Ti with 8 GB, under WSL2. Put `features` on an SSD: every training step reads a few batches of shards. With 16 GB of RAM the 1.7B run needs about 7 GB; Qwen itself is loaded once at the start to copy its last layer and takes about 10 GB for a moment.

`label` and `features` skip chunks that are done, so an interrupted run can be started again with the same command. They stop with a message when a folder was made with another model. `train` writes the full state to `latest.pt` every 1,000 steps and after every epoch, and continues from it when you start it again with the same command; it refuses to continue with other settings. `--stop-after N` ends a run after N steps, which is a quick way to try this.

Disk space, as an estimate: one chunk of 30 seconds has about 390 audio positions, so for the 0.6B model (width 1,024) the audio, the hidden states at the audio positions and the states of the answer come to roughly 2.5 MB, and to roughly 5 MB for the 1.7B model (width 2,048). `features` writes them twice, once as one file per chunk in `features/chunks` and once as shards. When `features` is done you can delete `features/chunks`; `train` reads only the shards. Measured for 56,731 chunks of 1 to 30 seconds: 25 GB for the 0.6B model and 49 GB for the 1.7B model, per copy.

`features --memory-layer` picks the layer of Qwen whose output at the audio positions the draft model reads; the default is 21. `train` takes it from the features folder, and the code that runs the draft model reads it from `config.json`.

Check the setup first with a few minutes of audio and `--epochs 2`. Such a short run shows only that everything works: the draft model is of no use yet.

## How much audio you need

Tokens per round with the 0.6B model, 10 epochs each. The first run used 83 hours of meetings, online video, code-switching, English calls and speeches; the second added 40 hours of Taiwan Mandarin (Common Voice 19 outside its test split, and lectures).

| Audio | Steps | Training time | AliMeeting, 1 / 2 / 5 guesses | Common Voice 19 test, 1 / 2 / 5 guesses |
|---|---|---|---|---|
| 83.0 hours | 23,600 | about 60 min | 1.74 / 2.28 / 3.07 | 1.71 / 2.21 / 2.87 |
| 122.6 hours | 37,852 | about 82 min | 1.74 / 2.29 / 3.10 | 1.80 / 2.41 / 3.61 |

The added audio helped mostly where it matched: Common Voice 19 test shares the corpus with part of the added audio (other speakers, no shared sentence). The other test sets stayed the same or improved slightly. Gains flatten after about 8 epochs.

## Your data

* **No transcripts are needed, and human transcripts would not help.** The draft model has to predict what Qwen3-ASR writes, including its mistakes.
* **Use the kind of audio you will transcribe, in every language you need.**
* **One subfolder per corpus.** A file of up to 30 seconds is one chunk, and so is a piece of speech cut from a longer file. A longer file is cut with Silero VAD (`pip install "qwen3-asr-draft[vad]"`): speech less than 0.3 seconds apart is joined as long as the chunk stays within 30 seconds, a longer piece is cut into pieces of 30 seconds, a piece shorter than half a second is dropped, and each chunk gets 0.2 seconds of padding on both sides. These are the chunks Qwen3-ASR sees when it transcribes a meeting.
* **Held-out audio.** Chunks of one recording share speakers and topic, so a split by chunk would look too good. A long file is one recording. The short clips of one folder, in name order, count as one recording per 100 files; to get more than one recording out of a corpus of short clips, put them in several subfolders. The last recording of each corpus (by name), up to 400 of its chunks, is held out, and `evaluate` reports it on one line per corpus. A corpus with a single recording is only trained on. `evaluate --all` uses every chunk, for audio that was not part of the training.
* Hidden files and files that cannot be read are skipped. Files with several channels are averaged into one, and other sample rates are resampled to 16 kHz.
* `label` stops after 256 new tokens, as `try` does. It runs `--batch` chunks side by side with left padding; the batched text can differ from one chunk at a time in a case where two tokens are almost tied, which is harmless because `features` reads the stored tokens back and the draft model learns from those. `--batch 1` transcribes one chunk at a time.
* Check the licenses of your audio and of your Qwen3-ASR checkpoint.

## The options of `train`

| Option | Default | |
|---|---|---|
| `--epochs` | 10 | The learning rate warms up for at most 200 steps, then follows a cosine down to 5%. |
| `--blocks` | 1 | Blocks of the draft model. Each starts as a copy of one of Qwen's last decoder layers. |
| `--vocab` | 32768 | The draft model picks among this many of the most frequent tokens of the transcripts. 0 for all 151,936. |
| `--no-rope` | rope on | Without it, the blocks do not know where the audio and the token are. |
| `--memory` | `deep` | What the blocks attend to: Qwen's hidden state at the audio positions after the layer chosen in `features` (`deep`), or the output of the audio encoder (`aut`). |
| `--guesses` | 5 | Tokens to guess in a row. Train more than you will use. |
| `--budget`, `--max-chunks` | 640, 32 | A batch has at most 32 chunks and at most 640 padded positions (chunks x longest answer). The logits over the vocabulary decide the memory, so batches are filled up to a size and not to a number. |
| `--features A B` | | Several folders can be mixed. |

Chunks of similar length go in one batch, and a batch is read from two shards at a time. The batches of an epoch depend only on the seed and the epoch, which is what makes continuing possible. After every epoch the draft model is saved as `epoch1`, `epoch2` and so on next to the final one, and the held-out audio is evaluated.

The optimizer is AdamW with betas 0.9 and 0.98, weight decay 0.01 and a learning rate of 3e-4. The loss is the cross entropy of every guess, and each further guess counts 0.9 times the one before.

## What we learned

`evaluate` counts the average number of tokens Qwen3-ASR advances per round; without a draft model this is 1. It leaves out the round that reads the prompt, so it shows a few percent more than `try`.

Designs compared on the 0.6B model, after 3 epochs of a 6-epoch schedule (the first version after its full 10), tokens per round with 5 guesses:

| Design | Parameters | AliMeeting | Common Voice 19 test |
|---|---|---|---|
| First version: 2 blocks, all 151,936 tokens, audio encoder output, no rope (10 epochs) | 36.7 M | 2.55 | 2.39 |
| 2 blocks, 32,768 tokens, audio encoder output | 36.7 M | 2.24 | 2.09 |
| + rope | 36.7 M | 2.39 | 2.15 |
| + Qwen's hidden states at the audio positions (`deep`) | 36.7 M | 2.86 | 2.73 |
| 1 block, the default | 21.0 M | 2.74 | 2.54 |

* **Reading Qwen's hidden states at the audio was the change that mattered.** With the encoder output, the draft model missed 14 to 25% of the Chinese characters Qwen was more than 95% sure of.
* **A middle-to-deep layer is better than the last one.** Later, with the default recipe (1 block, 10 epochs), we compared the layers on the 0.6B model. Tokens per round with 5 guesses, averaged over AliMeeting, AISHELL-4 test, Common Voice 19 test and AMI, and over the held-out audio, which is what the layer was chosen on:

  | Memory | Seeds | Four test sets | Held-out |
  |---|---|---|---|
  | None (not an option) | 3 | 2.14 | 2.28 |
  | Audio encoder output (`aut`) | 3 | 2.83 | 3.18 |
  | Layer 7 | 1 | 3.29 | 3.73 |
  | Layer 14 | 1 | 3.39 | 3.80 |
  | Layer 18 | 1 | 3.44 | 3.89 |
  | Layer 21, the default | 3 (held-out: 2) | 3.44 | 3.85 |
  | Layer 24 | 1 | 3.37 | 3.81 |
  | Layer 27, the previous default | 3 | 3.20 | 3.62 |
  | Layer 28 | 2 | 3.12 | 3.52 |

  Layers 18 and 21 were within 0.05 of each other, and we kept 21. The block starts as a copy of Qwen's last layer either way; with a randomly initialized block, layer 27 still beat the encoder output by about 0.3 tokens per round, so the copy is not why the decoder states work.
* **Rope helps a little on its own.**
* **One block is almost as good as two, and on a Mac it is faster**, because every guess reads the block's weights.
* **The 32,768-token vocabulary covers 99.9% of the transcripts it is built from** (99.94% for the 0.6B data above, 99.88% and 99.92% for the full data of the released 0.6B and 1.7B models) and makes a guess several times cheaper on a Mac, where scoring 151,936 tokens took most of the time of a guess.
* An 8-bit draft model and stopping when the draft model is unsure did not make the Mac faster.
* Terms in the system prompt (1–3 that occur and 2–6 that do not) changed tokens per round by less than 0.1.

## How close is this to the released models?

This package is a cleaned-up version of the scripts that trained the released models, with the same design, loss, schedule and defaults, and the same file format: the released weights load and give the same guesses. The released models were trained with the research scripts, and no full rerun with this package was compared. The current release (layer 21) was trained on an RTX 4090 with features of layer 21; the previous release read layer 27. The main difference is that `label` uses transformers instead of vLLM, so a transcript can differ in a rare near-tie.
