> **Coding agents:** skip this README and read [AGENTS.md](AGENTS.md) directly.

# Hyperflare Audio Recipes

Audio and speech model recipes and preparation components for
[Hyperflare](https://github.com/NVIDIA/hyperflare-inference) (Flare / Helios).

## Repository layout

- `hyperflare_audio_recipes/recipes/` — audio/speech model recipes registered
  with `ignition.cli.main`.
- `hyperflare_audio_recipes/components/` — reusable CUDA-graph-safe audio
  preparation components.
- `hyperflare_audio_recipes/parameters.py`,
  `hyperflare_audio_recipes/cli.py` — offline-importable audio parameter helpers
  and the `ignition-audio` CLI entrypoint.
- `tests/` — CPU contract/unit tests and CUDA/serving integration tests.

## Registered recipes

- `chatterbox` (`ResembleAI/chatterbox@5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18`) — 24 kHz
  English zero-shot voice-cloning speech synthesis with `AUDIO_ENCODE`
  (`/v1/audio/voices`, inline `ref_audio` up to 10.0 s, and built-in `conds.pt`
  preset marker WAV across 8 voice feature slots), runtime `exaggeration` and
  `cfg_weight` `core_parameters`, paired `[cond, uncond]` Llama-3 `T3` guidance,
  10-step `S3Gen` causal flow + FP32 `HiFTGenerator`, `--max-concurrency`
  multi-stream batching (default `4`, up to `8`), and `--quantization {bf16,mxfp8}`.
- `qwen3-tts-0.6b-base` (`Qwen/Qwen3-TTS-12Hz-0.6B-Base`) — 24 kHz 10-language
  zero-shot speaker-embedding speech synthesis.

## Usage

Install dependencies and export a runtime core:

```sh
uv sync --extra test
.venv/bin/ignition-audio export chatterbox --gpus 0
.venv/bin/ignition-audio export chatterbox --quantization mxfp8 --max-concurrency 8 --gpus 0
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
