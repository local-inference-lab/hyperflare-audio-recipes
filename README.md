> **Coding agents:** skip this README and read [AGENTS.md](AGENTS.md) directly.

# Hyperflare Audio Recipes

Audio and speech model recipes and preparation components for
[Hyperflare](https://github.com/NVIDIA/hyperflare-inference) (Flare / Helios).

## Registered recipes

| Alias | Checkpoint | Output geometry | Notes |
| --- | --- | --- | --- |
| `minicpm-o-5.5-speech` | `openbmb/MiniCPM-o-5_5` (`b2edea78`) | `24,000 Hz` mono `AUDIO_PCM_F32` (`15,360` samples / `320 ms` 8-token chunk per decode step) | Multi-stream (`--max-concurrency` default `4`, up to `8`) 20-layer Llama Talker + Conformer/DiT Causal Flow Matching + Causal HiFT 24 kHz zero-shot voice-cloning TTS (`en`, `zh`) with 8 GPU `AUDIO_ENCODE` voice slots, a built-in default reference voice, and optional `--default-voice-wav`. |
| `qwen3-tts-0.6b-base` | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` (`5d839924`) | `24,000 Hz` mono `AUDIO_PCM_F32` (`1,920` samples / `80 ms` per decode step) | Autoregressive 12.5 Hz 16-codebook speech synthesis with GPU `AUDIO_ENCODE` zero-shot speaker conditioning. |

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
.venv/bin/ignition-audio export minicpm-o-5.5-speech --gpus 0
.venv/bin/ignition-audio export minicpm-o-5.5-speech --max-concurrency 8 --gpus 0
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
