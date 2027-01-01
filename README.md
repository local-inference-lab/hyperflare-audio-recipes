> **Coding agents:** skip this README and read [AGENTS.md](AGENTS.md) directly.

# Hyperflare Audio Recipes

Audio and speech model recipes and preparation components for
[Hyperflare](https://github.com/NVIDIA/hyperflare-inference) (Flare / Helios).

## Registered recipes

| Alias | Checkpoint | Output geometry | Concurrency | Notes |
| --- | --- | --- | --- | --- |
| `qwen3-asr-1.7b` | `Qwen/Qwen3-ASR-1.7B` (`7278e1e7`) | `TOKEN_IDS` (`2,048`-token context) from `16,000 Hz` mono audio (up to `30 s`) | `--max-concurrency` default `8`, limit `16`, `16` audio feature slots | 30-language automatic speech recognition, speech-to-English translation, and context-primed ChatML audio understanding over `/v1/audio/transcriptions`, `/v1/audio/translations`, and `/v1/chat/completions`. |
| `qwen3-tts-0.6b-base` | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` (`5d839924`) | `24,000 Hz` mono `AUDIO_PCM_F32` (`1,920` samples / `80 ms` per decode step) | `--max-concurrency` default `4`, limit `8`, `16` audio feature slots | Autoregressive 12.5 Hz 16-codebook streaming speech synthesis with GPU ECAPA-TDNN zero-shot speaker conditioning over `/v1/audio/speech` and `/v1/audio/voices`. |
| `qwen3-tts-1.7b-base` | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (`fd4b2543`) | `24,000 Hz` mono `AUDIO_PCM_F32` (`1,920` samples / `80 ms` per decode step) | `--max-concurrency` default `4`, limit `8`, `16` audio feature slots | Autoregressive 12.5 Hz 16-codebook streaming speech synthesis with ECAPA-TDNN speaker conditioning, Mimi 12.5 Hz in-context voice cloning (`ref_text`), instruction-guided delivery, and 9 preset speakers. |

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
.venv/bin/ignition-audio export qwen3-asr-1.7b --gpus 0
.venv/bin/ignition-audio export qwen3-tts-1.7b-base --gpus 0 --max-concurrency 4
```

Serve the exported core with the native `flare` binary from
`NVIDIA/hyperflare-inference`:

```sh
flare run CORE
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
