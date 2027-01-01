> **Coding agents:** skip this README and read [AGENTS.md](AGENTS.md) directly.

# Hyperflare Audio Recipes

Audio and speech model recipes and preparation components for
[Hyperflare](https://github.com/NVIDIA/hyperflare-inference) (Flare / Helios).

## Registered recipes

| Alias | Checkpoint | Output geometry | Quantization flags | Notes |
| --- | --- | --- | --- | --- |
| `kokoro-82m` | `hexgrad/Kokoro-82M` (`f3ff3571`) | `24,000 Hz` mono `AUDIO_PCM_F32` (`2,400` samples / `100 ms` per decode step) | `--quantization {bf16,mxfp8}` | Multi-stream (`--max-concurrency` default `8`, up to `32`) StyleTTS 2 + ISTFTNet 24 kHz TTS (`2,400` mel frames / `60.0 s` per acoustic pass, multi-chunk `prefill_512` phoneme folding up to `120.0 s` / `2,880,000` samples per slot, `2,560`-token context) with all 54 built-in preset voices, runtime `speed` (`0.5..=2.0`), 178-token IPA `tokenizer.json`, and offline English G2P fallback (`phonemize_text`). |
| `qwen3-tts-0.6b-base` | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` | `24,000 Hz` mono `AUDIO_PCM_F32` (`1,920` samples / `80 ms` per decode step) | `bf16` | Autoregressive 12.5 Hz 16-codebook speech synthesis with GPU `AUDIO_ENCODE` zero-shot speaker conditioning. |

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
.venv/bin/ignition-audio export kokoro-82m --gpus 0
.venv/bin/ignition-audio export kokoro-82m --quantization mxfp8 --gpus 0
```

Serve the exported core with the native `flare` binary from
`NVIDIA/hyperflare-inference`:

```sh
flare run CORE
```

For `kokoro-82m`, register any of the 54 built-in preset voices (such as
`af_heart`, `af_bella`, `am_fenrir`, or `bf_emma`) through `POST /v1/audio/voices`
using the 16-sample PCM16 marker WAV returned by
`hyperflare_audio_recipes.recipes.kokoro_82m.preset_voice_wav_bytes(voice)` (or
pass it inline as base64 `ref_audio` on `POST /v1/audio/speech`), and pass either
Misaki/IPA phoneme strings or English text converted with
`hyperflare_audio_recipes.recipes.kokoro_82m.phonemize_text(text)`.

Run the CPU test suite:

```sh
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest tests/ -q
```

Run the Kokoro-82M CUDA graph, eager parity, and `CoreStorage` export suite:

```sh
.venv/bin/python -m pytest tests/test_kokoro_82m.py -q
```

## Licensing and contributions

Project code is licensed under the [Apache License 2.0](LICENSE). Contributions
require Developer Certificate of Origin sign-off per
[CONTRIBUTING.md](CONTRIBUTING.md) and commit design review per
[docs/design-review.md](docs/design-review.md). Unresolved recipe work is
tracked in [docs/TODO.txt](docs/TODO.txt).
