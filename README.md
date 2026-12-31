> **Coding agents:** skip this README and read [AGENTS.md](AGENTS.md) directly.

# Hyperflare Audio Recipes

Audio and speech model recipes and preparation components for
[Hyperflare](https://github.com/NVIDIA/hyperflare-inference) (Flare / Helios).

## Registered recipes

- `qwen3-tts-0.6b-base` (`Qwen/Qwen3-TTS-12Hz-0.6B-Base`) — 24 kHz 12.5 Hz
  speech synthesis and zero-shot voice cloning over `/v1/audio/speech`.
- `whisper-large-v3-turbo`
  (`openai/whisper-large-v3-turbo@41f01f3fe87f28c78e2fbf8b568835947dd65ed9`) —
  16 kHz 100-language automatic speech recognition and speech-to-English
  translation over `/v1/audio/transcriptions` and `/v1/audio/translations`,
  supporting automatic language identification, `<|startofprev|>` context
  prompts, conditional `<|0.00|>..<|30.00|>` timestamp generation, and
  `--quantization {bf16,mxfp8}`.
- `whisper-large-turbo-audio-captioning-v1.0`
  (`cahya/whisper-large-turbo-audio-captioning-v1.0@87506c6c32008eea7041a35fe30fefdafb8e65fe`) —
  16 kHz non-speech environmental audio scene captioning over
  `/v1/audio/transcriptions` (`--quantization {bf16,mxfp8}`).
- `whisper-large-v3-turbo-rich`
  (`openai/whisper-large-v3-turbo@41f01f3fe87f28c78e2fbf8b568835947dd65ed9` +
  GPU auxiliary heads) — pairs frozen Whisper `large-v3-turbo` with a 32-layer
  `TL-TR-512` 527-class timed AudioSet event head, a 7-class speech emotion and
  continuous `[arousal, valence, dominance]` head, cuFFT-free signal prosody
  extraction, and zero-KV-pollution `saved_prefill_logits` structured metadata
  token readout (`--quantization {bf16,mxfp8}`).

## Repository layout

- `hyperflare_audio_recipes/recipes/` — audio/speech model recipes registered
  with `ignition.cli.main`.
- `hyperflare_audio_recipes/components/` — reusable CUDA-graph-safe audio
  preparation components.
- `hyperflare_audio_recipes/parameters.py`,
  `hyperflare_audio_recipes/cli.py` — offline-importable audio parameter helpers
  and the `ignition-audio` CLI entrypoint.
- `tests/` — CPU contract/unit tests and CUDA/serving integration tests.

## Usage

Install dependencies and export a runtime core:

```sh
uv sync --extra test
.venv/bin/ignition-audio export whisper-large-v3-turbo --gpus 0
.venv/bin/ignition-audio export whisper-large-v3-turbo --gpus 0 --quantization mxfp8
```

Serve the exported core with the native `flare` binary from
`NVIDIA/hyperflare-inference`:

```sh
flare run whisper-large-v3-turbo
```

Run the CPU test suite:

```sh
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest tests/ -q
```

GPU and native serving tests require a CUDA device, a `flare` binary on `PATH`
(or set via `FLARE_BIN`), and the test opt-in environment variables checked in
each suite.

## Licensing and contributions

Project code is licensed under the [Apache License 2.0](LICENSE). Contributions
require Developer Certificate of Origin sign-off per
[CONTRIBUTING.md](CONTRIBUTING.md) and commit design review per
[docs/design-review.md](docs/design-review.md). Unresolved recipe work is
tracked in [docs/TODO.txt](docs/TODO.txt).
