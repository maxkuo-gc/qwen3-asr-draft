# Training guide

## What it costs

| | Qwen3-ASR-0.6B | Qwen3-ASR-1.7B |
|---|---|---|
| Audio | TODO hours, TODO chunks of up to 30 seconds | TODO |
| `label` | TODO x real time, TODO GB of GPU memory with `--batch 8` | TODO |
| `features` | TODO chunks per second, TODO GB of disk space | TODO |
| `train` | TODO steps (10 epochs), TODO hours, TODO GB of GPU memory | TODO |

All on TODO (hardware). Put `features` on an SSD: every training step reads a few batches of shards.

`label` and `features` skip chunks that are done, so an interrupted run can be started again with the same command. They stop with a message when a folder was made with another model. `train` writes the full state to `latest.pt` every 1,000 steps and after every epoch, and continues from it when you start it again with the same command; it refuses to continue with other settings. `--stop-after N` ends a run after N steps, which is a quick way to try this.

Disk space, as an estimate: one chunk of 30 seconds has about 390 audio positions, so for the 0.6B model (width 1,024) the audio, the hidden states at the audio positions and the states of the answer come to roughly 2.5 MB, and to roughly 5 MB for the 1.7B model (width 2,048). `features` writes them twice, once as one file per chunk in `features/chunks` and once as shards. When `features` is done you can delete `features/chunks`; `train` reads only the shards. TODO: replace the estimate with the measured size.

Check the setup first with a few minutes of audio and `--epochs 2`. Such a short run shows only that everything works: the draft model is of no use yet.

## How much audio you need

TODO: tokens per round on held-out recordings for runs with different amounts of audio, in the layout of the whisper-draft guide.

| Audio | Steps | Training time | Corpus 1, 1 / 2 / 5 guesses | Corpus 2, 1 / 2 / 5 guesses |
|---|---|---|---|---|
| TODO | TODO | TODO | TODO | TODO |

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
| `--memory` | `deep` | What the blocks attend to: Qwen's hidden state at the audio positions on its way into the last layer (`deep`), or the output of the audio encoder (`aut`). |
| `--guesses` | 5 | Tokens to guess in a row. Train more than you will use. |
| `--budget`, `--max-chunks` | 640, 32 | A batch has at most 32 chunks and at most 640 padded positions (chunks x longest answer). The logits over the vocabulary decide the memory, so batches are filled up to a size and not to a number. |
| `--features A B` | | Several folders can be mixed. |

Chunks of similar length go in one batch, and a batch is read from two shards at a time. The batches of an epoch depend only on the seed and the epoch, which is what makes continuing possible. After every epoch the draft model is saved as `epoch1`, `epoch2` and so on next to the final one, and the held-out audio is evaluated.

The optimizer is AdamW with betas 0.9 and 0.98, weight decay 0.01 and a learning rate of 3e-4. The loss is the cross entropy of every guess, and each further guess counts 0.9 times the one before.

## What we learned

`evaluate` counts the average number of tokens Qwen3-ASR advances per round; without a draft model this is 1. It leaves out the round that reads the prompt, so it shows a few percent more than `try`.

TODO: the table of designs that were compared (blocks, rope, memory, vocabulary), each with its parameters and tokens per round, and the notes on what helped.

## How close is this to the released models?

This package is a cleaned-up version of the scripts that trained the released models, with the same design, loss, schedule and defaults. The file format is the same. TODO: say whether a rerun with this package was compared with the released model, and what differs (label uses transformers instead of vLLM, so the transcripts can differ in rare near-ties).
