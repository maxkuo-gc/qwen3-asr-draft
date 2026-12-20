# qwen3-asr-draft

幫 Qwen3-ASR 模型訓練一個小幫手，讓它寫字變快。小幫手（draft model，草稿模型）先猜接下來幾個字，Qwen3-ASR 一次檢查完，只留下它同意的，所以每個字還是由 Qwen3-ASR 決定。這個做法叫推測解碼（speculative decoding）。

這裡是 [Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B)、[Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)，以及從它們微調出來的模型的完整訓練方法。訓練不需要逐字稿，草稿模型學的是 Qwen3-ASR 自己寫出來的內容。這是 [whisper-draft](https://github.com/maxkuo-gc/whisper-draft) 的 Qwen 版。

[English](README.md) · [訓練說明（英文）](docs/training.md) · [技術報告（英文 PDF）](docs/EchoDraft-report.pdf) · [圖文介紹（英文）](https://huggingface.co/spaces/Maxkuo/echodraft) · 訓練好的模型：[0.6B](https://huggingface.co/Maxkuo/Qwen3-ASR-0.6B-zh-TW-draft)、[1.7B](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-zh-TW-draft) · EAGLE-3 草稿模型：[0.6B](https://huggingface.co/Maxkuo/Qwen3-ASR-0.6B-zh-TW-eagle3)（報告的對照組）、[1.7B](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-zh-TW-eagle3)

[![Qwen3-ASR-1.7B-zh-TW 在 RTX 3060 Ti 上，不用與使用草稿模型](docs/media/rtx3060ti-1.7b-k5.gif)](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-zh-TW-draft/blob/main/demo-rtx3060ti-k5.mp4)

上面是一場 10 分鐘的四人會議（AliMeeting，訓練完全沒用過這個語料），切成 144 個說話段，照實際時間重播：Qwen3-ASR-1.7B-zh-TW 不用草稿模型 67.7 秒，每輪猜 5 個 34.4 秒。144 段有 139 段輸出完全相同，另外 5 段差幾個字，原因是 bfloat16 的捨入會讓分數幾乎一樣的兩個字互換，後面的字可能跟著不同。顯示卡用電 2.53 和 1.26 瓦時。這裡的時間含編碼器，細節見[影片](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-zh-TW-draft/blob/main/demo-rtx3060ti-k5.mp4)。

[![Qwen3-ASR-0.6B-zh-TW 在 RTX 3060 Ti 上，不用與使用草稿模型](docs/media/rtx3060ti-0.6b-k5.gif)](https://huggingface.co/Maxkuo/Qwen3-ASR-0.6B-zh-TW-draft/blob/main/demo-rtx3060ti-k5.mp4)

同一場會議換成 Qwen3-ASR-0.6B-zh-TW：不用草稿模型 70.0 秒，每輪猜 5 個 34.9 秒，144 段有 133 段相同（其他各差 1～4 個字），用電 1.58 和 0.94 瓦時（[影片](https://huggingface.co/Maxkuo/Qwen3-ASR-0.6B-zh-TW-draft/blob/main/demo-rtx3060ti-k5.mp4)）。

## 成績

[Qwen3-ASR-0.6B-zh-TW](https://huggingface.co/Maxkuo/Qwen3-ASR-0.6B-zh-TW) 與 [Qwen3-ASR-1.7B-zh-TW](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-zh-TW) 配上公開的草稿模型，在 NVIDIA GeForce RTX 3060 Ti、bfloat16 上一次解一段的解碼時間。四份評測集各取 50 段、台大機器學習課取測試集前 100 段，都沒拿來訓練；會議依說話段切（這幾段的中位數 AliMeeting 3.6 秒、AISHELL-4 17 秒）。只算解碼，暖機後量 3 次取平均；音訊編碼器的時間開不開草稿模型都一樣。

| 評測集 | 0.6B 猜 5 個 | 1.7B 猜 5 個 | 1.7B 猜 7 個 |
|---|---|---|---|
| 華語會議，遠場（AliMeeting） | **2.43 倍** | **2.46 倍** | **2.55 倍** |
| 華語會議（AISHELL-4 測試集） | **2.57 倍** | **2.69 倍** | **2.96 倍** |
| 英文會議（AMI） | **1.82 倍** | **2.14 倍** | **2.16 倍** |
| 台灣華語朗讀（Common Voice 19 測試集） | **2.52 倍** | **2.64 倍** | **3.12 倍** |
| 台大機器學習課，台灣華語夾英文術語（NTUML2021 測試集） | **2.92 倍** | **3.03 倍** | **3.40 倍** |

這是 2026-12-20 公開、讀 Qwen 第 21 層的版本。大部分段落開與不開的 token 完全相同；其他段落在兩個選項幾乎同分的地方差一兩個詞，因為一次讀好幾個 token 時 bfloat16 的捨入不同。全部 913 句 AMI 與 300 句 Common Voice 上，開與不開的錯誤率差在 0.1 個百分點以內，有增有減；Qwen 用 float32 時，0.6B 的輸出完全相同。用 CUDA Graphs 去掉每次呼叫的固定開銷後，解碼仍快 2.0～3.1 倍（用我們自己的迴圈量，不在這個套件裡）。

在 Apple M5 上（無風扇的 MacBook Air、持續負載；MLX、Qwen 8-bit、草稿模型 float16，用 [examples/mlx_try.py](examples/mlx_try.py) 的迴圈），每輪猜 4 個時，0.6B 解碼快 1.54～2.31 倍，1.7B 快 1.79～2.40 倍。Mac 上猜更多不划算：一次檢查 6 個位置比 5 個明顯貴。換成每輪固定開銷比較小的引擎（例如 vLLM），或好幾段一起解碼時，好處會比較小。

## 試用

```bash
uv venv && uv pip install --torch-backend=auto "qwen3-asr-draft[vad] @ git+https://github.com/maxkuo-gc/qwen3-asr-draft"
source .venv/bin/activate
hf download Maxkuo/Qwen3-ASR-0.6B-zh-TW-draft --local-dir qwen-draft
qwen3-asr-draft try audio.wav --model Maxkuo/Qwen3-ASR-0.6B-zh-TW --draft qwen-draft
```

它會把同一個檔案解碼兩次，一次不用、一次使用草稿模型，再印出時間、每輪前進幾個 token、文字相同的段數和轉錄內容。第一次執行會下載 Qwen3-ASR-0.6B-zh-TW；公開的草稿模型只配它訓練時用的那個模型。需要 Python 3.11 到 3.13，可以讀 WAV、FLAC、OGG、MP3。

30 秒以內的檔案當作一段來解碼。比 30 秒長的檔案，用 [Silero VAD](https://github.com/snakers4/silero-vad) 切成一段一段的說話，`vad` 這個選配套件會裝好它。

## 幫你的 Qwen3-ASR 訓練一個

每種來源的錄音各放一個子資料夾，例如 `audio/meetings/`、`audio/talks/`。之後要轉什麼樣的錄音，就拿什麼樣的來訓練。接著執行：

```bash
MODEL=Qwen/Qwen3-ASR-0.6B                   # 也可以換成你自己微調的 Qwen3-ASR
qwen3-asr-draft label    --model $MODEL --audio audio --out labels
qwen3-asr-draft features --model $MODEL --labels labels --out features
qwen3-asr-draft train    --model $MODEL --features features --out my-draft
qwen3-asr-draft evaluate --model $MODEL --features features --draft my-draft
qwen3-asr-draft try test.wav --model $MODEL --draft my-draft
```

1. **label**：讓 Qwen3-ASR 轉每一段錄音。30 秒以內的檔案是一段；更長的檔案切成最長 30 秒的說話段。轉出來的 token 跟段落清單存在一起。
2. **features**：每一段存一個檔案，內容是草稿模型看得到的東西，然後把這些檔案打包成幾個大檔。
3. **train**：訓練草稿模型。Qwen3-ASR 不會被改動，訓練時也不在記憶體裡。中途停掉的話，用同一個指令再執行一次，就會從停下來的地方接著練。
4. **evaluate**：每種來源最後一段錄音沒有拿來訓練，用它算 Qwen3-ASR 每輪平均前進幾個 token。
5. **try**：實際解碼，量時間。

資料怎麼準備、每一步花多少時間和硬碟空間、`train` 有哪些選項，都寫在 [docs/training.md](docs/training.md)（英文）。

## 運作方式

Qwen3-ASR 每確定一個 token，草稿模型會拿到幾樣東西：Qwen 在那個位置的最後狀態、28 層裡第 7、14、21 層之後的狀態、那個 token，以及 Qwen 第 21 層在聲音位置的輸出。它用一個小區塊猜出下一個 token，再把猜的結果放回去猜下一個。區塊的做法跟 Qwen 的解碼層一樣，只是沒有自注意力，它的注意力只看聲音，所以不用存快取。查詢和聲音的鍵會依照它們在 Qwen 序列裡的位置旋轉，跟 Qwen 做的一樣。區塊一開始是 Qwen 最後一層解碼層的複本。選字直接用 Qwen 的詞向量，範圍縮小到逐字稿裡最常出現的 32,768 個 token：不在名單裡的 token 永遠不會被猜，而每個 token 還是由 Qwen 決定。

讀哪一份狀態影響最大。其他設定都一樣時，0.6B 的草稿模型讀聲音編碼器的輸出，每輪前進 2.83 個 token；讀進 Qwen 最後一層之前的狀態（第 27 層，上一版）是 3.20；讀第 21 層是 3.44（猜 5 個、四份評測集平均、各 3 個種子），詳見[訓練說明](docs/training.md#what-we-learned)。

上面每個選擇都是選項：`features --memory-layer` 決定讀哪一層（21），`train` 有 `--blocks`、`--no-rope`、`--memory aut`（改看聲音編碼器的輸出，不看 Qwen 的隱藏狀態）和 `--vocab`。預設值就是我們選定的做法。尺寸都從模型讀出來，所以 0.6B 和 1.7B 都能用。

配 Qwen3-ASR-0.6B 的版本有 2,100 萬個參數，1.7B 的有 7,130 萬個。

## 接到自己的程式

`train` 會寫出 `model.safetensors` 和 `config.json`。在 Apple Silicon 上，[examples/mlx_try.py](examples/mlx_try.py) 用 MLX 讀同樣的檔案；它需要 `mlx-qwen3-asr`，這個套件不是本專案的相依套件。

```python
import torch
from qwen3_asr_draft.model import Draft

draft = Draft.load("my-draft", "cuda", torch.bfloat16)
words = qwen.thinker.model.embed_tokens.weight  # qwen：你的 Qwen3ASRForConditionalGeneration
seen = draft.encode_audio(deep, audio_positions[None])  # 每一段一次，見下面
guesses = draft.guess(states, token, 5, seen, words, pos=position)  # 每輪一次
```

[speculate.py](src/qwen3_asr_draft/speculate.py) 的 `decode_chunk` 是完整的解碼迴圈，大約 60 行，可以從它改起。`Draft.guess` 要的是某個位置的狀態（最後一層過了最後的正規化，再加上第 7、14、21 層原樣）、Qwen 剛選的那個 token，以及那個 token 在 Qwen 序列裡的位置。`deep` 是 Qwen 第 `draft.config.memory_layer` 層在聲音位置的輸出（這一版是 21，上一版是 27），`audio_positions` 是聲音在提示裡的位置。

## 限制

* 草稿模型只能配訓練時用的那一個 Qwen3-ASR。微調過的 Qwen3-ASR 要自己再訓練一個。
* transformers 的 `assistant_model` 不能直接用它，要自己寫解碼迴圈來呼叫，例如 `decode_chunk`。
* 同時解碼好幾段時，加速會變小，因為多檢查的 token 比較花時間。
* 只支援每次選分數最高的字（greedy），而且一次處理一段最長 30 秒的錄音。
* `try` 是用來量速度的，不是轉錄工具：它不寫時間戳，也不會把前一段的文字帶到下一段。
* 提供模型程式碼的 qwen-asr 把 transformers 的版本釘死了。

## 授權

程式碼是 [Apache-2.0](LICENSE)，其中一部分照 Qwen3-ASR 的做法寫，見 [NOTICE](NOTICE)。公開的草稿模型權重是 CC BY-SA 4.0，因為一部分訓練錄音是這個授權，詳見模型頁。自己訓練時，請先確認錄音和 Qwen3-ASR 模型的授權。
