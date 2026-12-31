#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Zero-GPU speaker diarization client against Hyperflare WeSpeaker and Nemotron 3 Diarization cores.

Supports three `--mode` options:
- `none`: pass-through duration check with zero diarization calls.
- `wespeaker`: energy-VAD turn segmentation + `POST /v1/embeddings` 256-d speaker embeddings
  against `wespeaker-voxceleb-resnet34-lm` with online arrival-ordered cosine tracking and
  optional enrolled owner voiceprint verification.
- `nemotron`: `10 ms` 8-speaker frame posteriors + `0.5` hysteresis segment decoding + overlap
  detection against `nemotron-3-diarization` over either `POST /v1/embeddings` (`30.40 s` windows
  on official `flare v0.8.1`) or `WS /v1/realtime` (`--transport ws` live `80 ms` streaming).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
from pathlib import Path
import urllib.request
import wave

import numpy as np


def load_wav_16k_pcm16(path: Path) -> np.ndarray:
    """Read a mono or multi-channel WAV file and normalize to `16,000 Hz` signed `int16` PCM."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        f32 = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        f32 = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width {sw} in {path}")
    if ch > 1:
        f32 = f32.reshape(-1, ch).mean(axis=1)
    if sr != 16_000 and f32.size > 0:
        out_len = max(1, round(f32.size * 16_000.0 / float(sr)))
        x_old = np.linspace(0.0, 1.0, f32.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, out_len, endpoint=False)
        f32 = np.interp(x_new, x_old, f32).astype(np.float32)
    return np.clip(np.round(f32 * 32767.0), -32768, 32767).astype(np.int16)


def post_embeddings(base_url: str, model: str, pcm16: np.ndarray) -> np.ndarray:
    """Invoke `POST /v1/embeddings` with `uint16`-mapped `16 kHz` `PCM16` token IDs."""
    tokens = pcm16.view(np.uint16).astype(np.int32).tolist()
    payload = json.dumps(
        {
            "model": model,
            "input": [tokens],
            "encoding_format": "float",
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/embeddings",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return np.asarray(body["data"][0]["embedding"], dtype=np.float32)


def segment_vad_turns(pcm16: np.ndarray, *, min_silence_ms: int = 300, rms_threshold: float = 350.0) -> list[tuple[int, int]]:
    """Split `16 kHz` `PCM16` audio into voiced `(start_sample, end_sample)` turns on `>= min_silence_ms` gaps."""
    hop = 320  # 20 ms
    min_sil_frames = max(1, min_silence_ms // 20)
    n_frames = len(pcm16) // hop
    turns: list[tuple[int, int]] = []
    in_speech = False
    start_f = 0
    sil_run = 0
    for f in range(n_frames):
        frame = pcm16[f * hop : (f + 1) * hop].astype(np.float32)
        rms = float(np.sqrt(np.mean(frame * frame) + 1e-8))
        if rms >= rms_threshold:
            if not in_speech:
                in_speech = True
                start_f = f
            sil_run = 0
        elif in_speech:
            sil_run += 1
            if sil_run >= min_sil_frames:
                end_f = f - sil_run + 1
                if (end_f - start_f) * hop >= 6400:  # >= 0.4 s
                    turns.append((start_f * hop, end_f * hop))
                in_speech = False
                sil_run = 0
    if in_speech and (n_frames - start_f) * hop >= 6400:
        turns.append((start_f * hop, n_frames * hop))
    return turns


def decode_nemotron_hysteresis(posteriors: np.ndarray, duration_s: float) -> list[dict]:
    """Decode `(T_10ms, 8)` speaker posteriors using `0.5` hysteresis preserving equal-threshold state."""
    segments: list[dict] = []
    positions = np.arange(1, len(posteriors) + 1)
    for spk in range(8):
        vals = posteriors[:, spk]
        events = np.where(vals != 0.5, positions, 0)
        last_ev = np.maximum.accumulate(events)
        act = np.concatenate(([False], vals > 0.5))[last_ev]
        changes = np.diff(np.pad(act.astype(np.int8), (1, 1)))
        for s_idx, e_idx in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
            s_sec = round(int(s_idx) / 100.0, 2)
            e_sec = round(min(duration_s, int(e_idx) / 100.0), 2)
            if s_sec < e_sec:
                conf = float(np.mean(vals[int(s_idx) : int(e_idx)]))
                segments.append(
                    {
                        "start": s_sec,
                        "end": e_sec,
                        "speaker": f"Speaker {chr(ord('A') + spk)}",
                        "confidence": round(conf, 4),
                    }
                )
    segments.sort(key=lambda item: (item["start"], item["end"], item["speaker"]))
    return segments


async def stream_nemotron_ws(ws_url: str, model: str, pcm16: np.ndarray, chunk_frames: int = 9, right_frames: int = 4) -> np.ndarray:
    """Stream `80 ms` (`1,280`-sample) `16 kHz` frames over `WS /v1/realtime` and collect `[T_10ms, 8]` posteriors."""
    import websockets

    sep = "&" if "?" in ws_url else "?"
    full_url = f"{ws_url}{sep}model={model}"
    blocks: list[np.ndarray] = []
    valid_10 = len(pcm16) // 160
    pad_steps = chunk_frames + right_frames
    padded = np.concatenate([pcm16, np.zeros(pad_steps * 1280, dtype=np.int16)])

    async with websockets.connect(full_url, subprotocols=["realtime"], max_size=32 * 1024 * 1024) as ws:
        created = json.loads(await ws.recv())
        if created.get("type") != "session.created":
            raise RuntimeError(f"Unexpected handshake event: {created}")
        await ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "input_audio_format": "pcm16",
                        "output_audio_format": "pcm_f32",
                        "core_parameters": {
                            "chunk_frames": float(chunk_frames),
                            "right_context_frames": float(right_frames),
                        },
                    },
                }
            )
        )
        updated = json.loads(await ws.recv())
        if updated.get("type") != "session.updated":
            raise RuntimeError(f"session.update failed: {updated}")

        window = chunk_frames + right_frames
        max_in_flight = min(56, max(32, window))
        sent_steps = 0
        collected = 0

        async def _drain_until(target_10ms: int) -> None:
            nonlocal collected
            while collected < target_10ms:
                ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=10.0))
                if ev.get("type") == "response.audio.delta":
                    raw = base64.b64decode(ev["delta"])
                    blk = np.frombuffer(raw, dtype="<f4").reshape(-1, 8).copy()
                    blocks.append(blk)
                    collected += len(blk)
                elif ev.get("type") == "error":
                    raise RuntimeError(f"Realtime stream error: {ev}")

        for off in range(0, len(padded) - 1279, 1280):
            consumed_floor = (collected // 8 + right_frames) if collected > 0 else 0
            if sent_steps - consumed_floor >= max_in_flight and sent_steps >= window:
                expected_chunks = 1 + (sent_steps - window) // max(1, chunk_frames)
                await _drain_until(expected_chunks * chunk_frames * 8)
            step = padded[off : off + 1280]
            await ws.send(
                json.dumps(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(step.tobytes()).decode("ascii"),
                    }
                )
            )
            sent_steps += 1

        await _drain_until(valid_10)

    return np.concatenate(blocks, axis=0)[:valid_10]


def main() -> None:
    parser = argparse.ArgumentParser(description="Diarize 16 kHz / 24 kHz WAV audio with Hyperflare runtime cores.")
    parser.add_argument("audio", type=Path, help="Input WAV audio file")
    parser.add_argument("--mode", choices=("none", "wespeaker", "nemotron"), default="nemotron")
    parser.add_argument("--url", default="http://127.0.0.1:8013", help="Flare server HTTP or WS base URL")
    parser.add_argument("--model", default="", help="Override served model ID")
    parser.add_argument("--transport", choices=("http", "ws"), default="http", help="Nemotron transport (http=/v1/embeddings, ws=/v1/realtime)")
    parser.add_argument("--owner-enroll-wav", type=Path, default=None, help="Optional owner reference WAV for WeSpeaker enrollment")
    parser.add_argument("--match-threshold", type=float, default=0.45, help="WeSpeaker cosine cluster match threshold")
    args = parser.parse_args()

    pcm16 = load_wav_16k_pcm16(args.audio)
    duration_s = round(len(pcm16) / 16_000.0, 2)
    if args.mode == "none":
        print(json.dumps({"mode": "none", "duration_s": duration_s, "segments": []}, indent=2))
        return

    if args.mode == "wespeaker":
        model = args.model or "pyannote/wespeaker-voxceleb-resnet34-LM"
        centroids: list[tuple[str, np.ndarray]] = []
        if args.owner_enroll_wav is not None:
            owner_pcm = load_wav_16k_pcm16(args.owner_enroll_wav)[:256_000]
            owner_vec = post_embeddings(args.url, model, owner_pcm)
            owner_vec /= max(1e-8, float(np.linalg.norm(owner_vec)))
            centroids.append(("Owner", owner_vec))

        turns = segment_vad_turns(pcm16)
        segments = []
        dyn_count = 0
        for s0, s1 in turns:
            clip = pcm16[s0 : min(s1, s0 + 256_000)]
            if len(clip) < 16_000:
                segments.append({"start": round(s0 / 16_000.0, 2), "end": round(s1 / 16_000.0, 2), "speaker": "PENDING", "confidence": 0.0})
                continue
            vec = post_embeddings(args.url, model, clip)
            vec /= max(1e-8, float(np.linalg.norm(vec)))
            best_label, best_sim, best_idx = None, -1.0, -1
            for idx, (lbl, cent) in enumerate(centroids):
                sim = float(np.dot(vec, cent))
                if sim > best_sim:
                    best_sim, best_label, best_idx = sim, lbl, idx
            thresh = 0.62 if best_label == "Owner" else args.match_threshold
            if best_label is not None and best_sim >= thresh:
                speaker = best_label
                if speaker != "Owner" and (s1 - s0) >= 24_000:
                    upd = 0.85 * centroids[best_idx][1] + 0.15 * vec
                    centroids[best_idx] = (speaker, upd / max(1e-8, float(np.linalg.norm(upd))))
            else:
                speaker = f"Speaker {chr(ord('A') + dyn_count)}"
                dyn_count += 1
                centroids.append((speaker, vec))
                best_sim = 1.0
            segments.append({"start": round(s0 / 16_000.0, 2), "end": round(s1 / 16_000.0, 2), "speaker": speaker, "confidence": round(best_sim, 4)})
        print(json.dumps({"mode": "wespeaker", "duration_s": duration_s, "segments": segments}, indent=2))
        return

    model = args.model or "nvidia/Nemotron-3-Diarization"
    if args.transport == "ws":
        ws_base = args.url.replace("http://", "ws://").replace("https://", "wss://").rstrip("/")
        if not ws_base.endswith("/v1/realtime"):
            ws_base += "/v1/realtime"
        posteriors = asyncio.run(stream_nemotron_ws(ws_base, model, pcm16))
    else:
        blocks = []
        for off in range(0, len(pcm16), 486_400):
            win = pcm16[off : off + 486_400]
            valid_10 = len(win) // 160
            if valid_10 == 0:
                break
            flat = post_embeddings(args.url, model, win)
            blocks.append(flat.reshape(3040, 8)[:valid_10])
        posteriors = np.concatenate(blocks, axis=0) if blocks else np.zeros((0, 8), dtype=np.float32)

    overlap_frames = int(np.sum(np.sum(posteriors > 0.5, axis=1) >= 2))
    segments = decode_nemotron_hysteresis(posteriors, duration_s)
    print(
        json.dumps(
            {
                "mode": "nemotron",
                "transport": args.transport,
                "duration_s": duration_s,
                "overlap_detected": overlap_frames >= 15,
                "overlap_seconds": round(overlap_frames / 100.0, 2),
                "segments": segments,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
