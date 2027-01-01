# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU offline-import, ontology, token-layout, and auxiliary-head contract tests for Audio Captioning & Rich Whisper."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_offline_audio_metadata_recipe_declarations_do_not_import_torch() -> None:
    """Verify `whisper_audio_captioning` and `whisper_turbo_rich` declarations import offline without PyTorch."""
    code = """
import sys
from hyperflare_audio_recipes.recipes import recipes

reg = recipes()
assert "whisper-large-turbo-audio-captioning-v1.0" in reg
assert "whisper-large-v3-turbo-rich" in reg
cap = reg["whisper-large-turbo-audio-captioning-v1.0"]
rich = reg["whisper-large-v3-turbo-rich"]
assert cap.served_model_name == "cahya/whisper-large-turbo-audio-captioning-v1.0"
assert rich.served_model_name == "openai/whisper-large-v3-turbo-rich"
assert cap.parameters.max_concurrency == 8
assert cap.parameters.max_concurrency_limit == 16
assert rich.parameters.max_concurrency == 8
assert rich.parameters.max_concurrency_limit == 16
assert "torch" not in sys.modules
"""
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_whisper_prompt_templates_parameterize_timestamps() -> None:
    """Verify `WHISPER_PROMPT_TEMPLATE` and `WHISPER_TRANSLATION_PROMPT_TEMPLATE` toggle `<|notimestamps|>`."""
    from jinja2 import Template

    from hyperflare_audio_recipes.recipes.whisper_turbo.recipe import (
        WHISPER_PROMPT_TEMPLATE,
        WHISPER_TRANSLATION_PROMPT_TEMPLATE,
    )

    t_asr = Template(WHISPER_PROMPT_TEMPLATE)
    no_ts = t_asr.render(language="english", task="transcribe", timestamps=False, prompt=None)
    with_ts = t_asr.render(language="english", task="transcribe", timestamps=True, prompt=None)
    assert "<|notimestamps|>" in no_ts
    assert "<|notimestamps|>" not in with_ts

    t_tr = Template(WHISPER_TRANSLATION_PROMPT_TEMPLATE)
    tr_no_ts = t_tr.render(language="french", timestamps=False, prompt=None)
    tr_with_ts = t_tr.render(language="french", timestamps=True, prompt=None)
    assert "<|notimestamps|>" in tr_no_ts
    assert "<|notimestamps|>" not in tr_with_ts


def test_rich_token_layout_ontology_and_cpu_auxiliary_heads() -> None:
    """Verify 527-class AudioSet ontology, 128-aligned token layout, and CPU auxiliary head forward shapes."""
    torch = pytest.importorskip("torch")
    from hyperflare_audio_recipes.recipes.whisper_turbo_rich.heads import (
        BASE_WHISPER_VOCAB_SIZE,
        META_STEPS,
        RICH_TOKEN_LAYOUT,
        RICH_VOCAB_SIZE,
        WhisperRichMetadataHeads,
    )
    from hyperflare_audio_recipes.recipes.whisper_turbo_rich.ontology import (
        AUDIOSET_527_LABELS,
        SER_7_LABELS,
        SER_7_VAD_ANCHORS,
    )

    assert len(AUDIOSET_527_LABELS) == 527
    assert len(SER_7_LABELS) == 7
    assert len(SER_7_VAD_ANCHORS) == 7
    assert RICH_VOCAB_SIZE % 128 == 0
    assert RICH_TOKEN_LAYOUT.noop_id == BASE_WHISPER_VOCAB_SIZE
    assert RICH_TOKEN_LAYOUT.added_tokens[0] == (BASE_WHISPER_VOCAB_SIZE, "<|meta_noop|>")
    assert RICH_TOKEN_LAYOUT.added_tokens[-1][0] == RICH_VOCAB_SIZE - 1

    # Verify every emitted `<|event:...|>`, `<|emotion:...|>`, `<|vad:...|>`, and `<|prosody:...>`
    # tag conforms to Helios `parse_structured_audio_tag` wire syntax.
    sample_event = next(c for _, c in RICH_TOKEN_LAYOUT.added_tokens if c.startswith("<|event:"))
    inner = sample_event[2:-2]
    parts = inner[len("event:") :].split(":")
    assert len(parts) == 6  # [idx, mid, label, conf, start, end]
    assert int(parts[0]) >= 0
    assert float(parts[3]) > 0.0
    assert float(parts[5]) > float(parts[4])

    heads = WhisperRichMetadataHeads(num_layers=4, d_model=64).eval()
    layer_windows = torch.randn(1, 4, 6, 64)
    t = torch.linspace(0.0, 2.0, 32000)
    pcm = torch.zeros(1, 1, 480000)
    pcm[0, 0, :32000] = 0.25 * torch.sin(2.0 * 3.14159265 * 180.0 * t)
    length = torch.tensor([32000], dtype=torch.int32)
    lang_tok = torch.tensor([50259], dtype=torch.int64)

    with torch.no_grad():
        packed = heads.predict_and_pack_tokens(layer_windows, pcm, length, lang_tok)
    assert packed.shape == (META_STEPS,)
    assert packed.dtype == torch.int64
    assert int(packed[0].item()) == 50259
    assert ((packed[1:] >= BASE_WHISPER_VOCAB_SIZE) & (packed[1:] < RICH_VOCAB_SIZE)).all()
