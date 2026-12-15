# Working on Hyperflare Audio Recipes

This repository holds audio and speech model recipes, reusable CUDA-graph-safe
audio components, and recipe-level tests for
[Hyperflare](https://github.com/NVIDIA/hyperflare-inference) (Flare / Helios).

## Required setup, commit review, and prose rules

On entering a clone or worktree, and after pulling changes, read this file,
[docs/design-review.md](docs/design-review.md), and
[.agents/skills/repo-prose/SKILL.md](.agents/skills/repo-prose/SKILL.md). Enable
`.githooks/commit-msg` while preserving any active hooks, and complete the
staged-diff review before every commit.

Every commit must carry a DCO `Signed-off-by:` trailer (`git commit -s`) and
never add `Co-Authored-By:` lines.

## Scope and architecture

- Every recipe exports a self-contained Helios runtime core with declarative
  `ModelContract` (`AUDIO_PCM_F32`, `SpeechFrontend`, optional
  `AudioInputCapacity` + `AUDIO_ENCODE` for zero-shot voice cloning).
- Keep `hyperflare_audio_recipes/parameters.py` and recipe declarations
  offline-importable without CUDA or checkpoint downloads.
- Never read environment variables as feature toggles, tuning overrides, or
  debug switches; only documented CUDA, credential, cache, and test-opt-in
  variables are permitted.

## Running tests

```sh
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest tests/ -q
```
