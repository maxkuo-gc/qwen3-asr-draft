# Contributing

```bash
git clone https://github.com/maxkuo-gc/qwen3-asr-draft && cd qwen3-asr-draft
uv sync --extra vad
uv run ruff format . && uv run ruff check . && uv run mypy && uv run pytest
```

Tests use a tiny Qwen3-ASR model with random weights, so they need neither a GPU nor a download. Changes to the draft model, the stored states, the batching or the loss change the recipe: say in the pull request how you checked the result.
