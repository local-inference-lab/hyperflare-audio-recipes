> **Coding agents:** skip this README and read [AGENTS.md](AGENTS.md) directly.

# Hyperflare Audio Recipes

Audio and speech model recipes and preparation components for
[Hyperflare](https://github.com/NVIDIA/hyperflare-inference) (Flare / Helios).

## Repository layout

- `hyperflare_audio_recipes/recipes/` — audio/speech model recipes registered
  with `ignition.cli.main`:
  - `qwen3-tts-0.6b-base` (`Qwen/Qwen3-TTS-12Hz-0.6B-Base`, `POST /v1/audio/speech` + zero-shot voice cloning).
  - `wespeaker-voxceleb-resnet34-lm` (`pyannote/wespeaker-voxceleb-resnet34-LM`, stateless `GraphOperation::ENCODE` `256`-d speaker embeddings on `POST /v1/embeddings` in `BF16` and `b12x` `MXFP8`).
  - `nemotron-3-diarization` (`nvidia/Nemotron-3-Diarization`, `8`-speaker `10 ms` Sortformer diarization in `BF16` and `b12x` `MXFP8` supporting both `--mode encode` `30.40 s` windows on `POST /v1/embeddings` and `--mode stream` stateful Arrival-Order Speaker Cache `AOSC` streaming on `WS /v1/realtime`).
- `examples/diarize_with_flare.py` — zero-GPU streaming and batch speaker diarization client (`--mode {none,wespeaker,nemotron}`).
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
.venv/bin/ignition-audio export RECIPE --gpus 0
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
