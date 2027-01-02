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

| Alias | Served model name | Upstream repository | Task | Qualification status |
| --- | --- | --- | --- | --- |
| `qwen3-tts-0.6b-base` | Qwen3-TTS-12Hz-0.6B-Base | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` | Text-to-speech | Recipe declaration present; GPU export and serving qualification tracked in [docs/TODO.txt](docs/TODO.txt) |
| `cohere-transcribe-2-2b` | Cohere Transcribe 2 | `CohereLabs/cohere-transcribe-2.0` | Speech-to-text (ASR) | Qualified on SM120 (gb202) single-GPU multi-stream (max_concurrency=8) export and live /v1/audio/transcriptions serving; SM103 and SM121 not yet tested |
| `cohere-transcribe-2-nano` | Cohere Transcribe 2 Nano | `CohereLabs/cohere-transcribe-2.0-nano` | Speech-to-text (ASR) | Qualified on SM120 (gb202) single-GPU multi-stream (max_concurrency=8) export and live /v1/audio/transcriptions serving; SM103 and SM121 not yet tested |

## Usage

Install dependencies and export a runtime core:

```sh
uv sync --extra test
.venv/bin/ignition-audio export cohere-transcribe-2-2b --gpus 0
# Or the smaller variant:
.venv/bin/ignition-audio export cohere-transcribe-2-nano --gpus 0
# Pass --max-concurrency N (1..=16, default 8) to override concurrent stream capacity.
# Pass --prefill-chunk-size N (multiples of 64 in 64..=512, default 64) to tune prefill chunking.
```

Serve the exported core with the native `flare` binary from
`NVIDIA/hyperflare-inference`:

```sh
flare run CORE
# Exported cores also support lowering runtime concurrency and enabling host
# prefix-cache offload:
# flare run CORE --max-concurrency N --prefix-cache-memory 1G
```

### Cohere Transcribe 2 transcription requests

Send a mono or convertible 16 kHz WAV clip to `/v1/audio/transcriptions`:

```sh
curl http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model="Cohere Transcribe 2" \
  -F file=@clip.wav \
  -F language=en
```

- Omit `language` (or pass `auto`) to select `<|unklang|>` automatic language
  identification.
- Omit `prompt` to select the default `verbatim` transcript mode. Passing
  `prompt="clean"` (case-insensitive) selects `clean` mode. Passing
  `prompt="verbatim"` or any free-form hotword text is rejected because the
  prompt template defaults to `verbatim` and accepts no custom prompt text.
- Supported languages (14 ISO codes): `ar`, `de`, `el`, `en`, `es`, `fr`, `it`,
  `ja`, `ko`, `nl`, `pl`, `pt`, `vi`, `zh`.

#### Scope and limitations

- Audio input is WAV only, single clip per request, `16` to `560,000` samples
  at 16 kHz mono (up to `35` seconds). Clips shorter than `320` samples
  (`20 ms`, fewer than `2` hop-aligned mel frames, where per-feature mean
  normalization removes single-frame signal) succeed with an empty transcript
  rather than emitting hallucinated tokens.
- Single-GPU multi-stream cores (`max_concurrency` default `8`, configurable
  `1..=16` via `--max-concurrency`; `prefill_chunk_size` default `64`,
  configurable as multiples of `64` in `64..=512` via `--prefill-chunk-size`;
  `feature_slots >= 16`) with `page_tokens == 64` and `context == 576` tokens
  (9 pages per stream holding `5` host prompt tokens, `1` in-graph prepended
  decoder start token, and a duration-scaled default generation cap of
  `ceil(duration_s * 14) + 16` — at most `506` generated tokens for a 35 s clip,
  keeping total sequence length within the checkpoint's `512`-token
  `max_length`).
- Response formats: `json`, `text`, and `verbose_json`, plus SSE streaming for
  `json`. `srt`, `vtt`, and `diarized_json` are unsupported.
- Unsupported features rejected with HTTP 400: `timestamp_granularities` (word
  timestamps), `/v1/audio/translations`, `chunking_strategy`, speaker
  diarization, streaming audio input, and custom hotword prompts (including
  explicit `prompt="verbatim"`).
- Prefix-cache checkpoints store the complete transferable decoder state in
  Helios-managed `STATE_ROWS` (`state_pool`, aliased onto `64 KiB` `KV_PAGES`),
  supporting resident GPU snapshots and host DRAM prefix-cache offload
  (`--prefix-cache-memory`) when served below the exported `--max-concurrency`.
- Feature-slot and request-slot allocation, fence-based retirement, and
  request scheduling belong to Helios; captured `AUDIO_ENCODE`, prefill,
  resume, and decode graphs additionally verify `(slot, generation)` ownership,
  rejecting live active-owner conflicts and invalid continuation indices with
  request-local error completions without mutating active owners.
- Dedicated ASR cores reject chat and text-completion routes with HTTP 400.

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
