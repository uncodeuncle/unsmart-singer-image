"""Serverless GPU Singing Voice Conversion Service (Cloud Run L4 & Aliyun FC 3.0).

Single-request HTTP API (port ${PORT:-9000}):
- GET  /health -> GPU status & version
- POST /sing   -> Multipart (`song`, `ref`, `steps`, `acapella`, `auto_f0`,
                  `semi_tone_shift`, `straight_tone`, `cfg_rate`, `f0_ceiling_hz`)
                  Runs GPU UVR-MDX-Net vocal separation + Seed-VC F0 44kHz singing conversion
                  with edge-preserving straight-tone (de-vibrato) F0 smoothing and vocal-only
                  ceiling-safe pitch alignment, returning raw `audio/mpeg`.
"""

from __future__ import annotations

import hmac
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, Response, UploadFile
import torch

os.environ.setdefault("HF_HUB_CACHE", "/app/seed-vc/checkpoints/hf_cache")

SEEDVC_DIR = Path("/app/seed-vc")
SEP_MODEL_DIR = Path(os.environ.get("SEP_MODEL_DIR", "/app/sep_models"))
SEP_MODEL_NAME = os.environ.get("SEP_MODEL_NAME", "UVR-MDX-NET-Inst_HQ_3.onnx")
API_TOKEN = os.environ.get("SINGER_API_TOKEN", "").strip()
SERVICE_VERSION = "1.2.0"

app = FastAPI(title="Serverless GPU Singer", version=SERVICE_VERSION)

_LOCK = threading.Lock()


def _auth_check(token_header: str | None) -> None:
    if not API_TOKEN:
        return
    given = (token_header or "").strip()
    if not given or not hmac.compare_digest(given, API_TOKEN):
        raise HTTPException(status_code=401, detail="Invalid X-Singer-Token")


def _separate_vocal_and_bg(song_path: Path, work_dir: Path) -> tuple[Path | None, Path | None]:
    from audio_separator.separator import Separator

    sep = Separator(
        model_file_dir=str(SEP_MODEL_DIR),
        output_dir=str(work_dir),
        output_format="WAV",
    )
    sep.load_model(model_filename=SEP_MODEL_NAME)
    out_files = sep.separate(str(song_path))
    vocal_p: Path | None = None
    bg_p: Path | None = None
    for item in out_files or []:
        p = Path(item)
        if not p.is_absolute():
            p = work_dir / p
        if not p.is_file():
            continue
        low = p.name.lower()
        if "vocal" in low and "no_vocal" not in low and "instrumental" not in low:
            vocal_p = p
        elif any(k in low for k in ("instrumental", "no_vocal", "background", "accompaniment")):
            bg_p = p
    return vocal_p, bg_p


def _run_seed_vc(
    vocal_wav: Path,
    ref_wav: Path,
    out_dir: Path,
    *,
    steps: int = 25,
    auto_f0: bool = True,
    semi_tone_shift: int = 0,
    straight_tone: float = 0.90,
    cfg_rate: float = 0.55,
    f0_ceiling_hz: float = 475.0,
) -> tuple[Path, str]:
    eff_straight = max(0.0, min(1.0, float(straight_tone)))
    eff_cfg = max(0.1, min(1.0, float(cfg_rate)))
    eff_ceil = max(320.0, min(620.0, float(f0_ceiling_hz)))
    cmd = [
        sys.executable,
        str(SEEDVC_DIR / "inference.py"),
        "--source", str(vocal_wav),
        "--target", str(ref_wav),
        "--output", str(out_dir),
        "--diffusion-steps", str(max(2, min(50, int(steps)))),
        "--length-adjust", "1.0",
        "--inference-cfg-rate", f"{eff_cfg:.2f}",
        "--f0-condition", "True",
        "--auto-f0-adjust", "True" if auto_f0 else "False",
        "--semi-tone-shift", str(int(semi_tone_shift)),
        "--straight-tone", f"{eff_straight:.2f}",
        "--f0-ceiling-hz", f"{eff_ceil:.1f}",
        "--fp16", "True" if torch.cuda.is_available() else "False",
    ]
    env = dict(os.environ)
    env["HF_HUB_CACHE"] = str(SEEDVC_DIR / "checkpoints" / "hf_cache")
    proc = subprocess.run(
        cmd,
        cwd=str(SEEDVC_DIR),
        env=env,
        capture_output=True,
        text=True,
        timeout=260,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "")[-1200:]
        raise RuntimeError(f"Seed-VC failed (rc={proc.returncode}): {err}")
    auto_shift_hdr = ""
    for line in (proc.stdout or "").splitlines():
        if "[seed-vc]" in line:
            print(line, flush=True)
            m = re.search(r"auto_st=([+-]?\d+(?:\.\d+)?)", line)
            if m:
                auto_shift_hdr = m.group(1)
    wavs = sorted(out_dir.glob("vc_*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not wavs:
        wavs = sorted(out_dir.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not wavs:
        raise RuntimeError(f"Seed-VC produced no output wav. stdout={proc.stdout[-400:]}")
    return wavs[0], auto_shift_hdr


def _mix_to_mp3(kirara_vocal: Path, bg_wav: Path | None, out_mp3: Path, acapella: bool) -> None:
    if (not acapella) and bg_wav and bg_wav.is_file():
        filt = (
            "[0:a]aresample=48000,highpass=f=85,volume=1.18[v];"
            "[1:a]aresample=48000,volume=0.68[b];"
            "[v][b]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,alimiter=limit=0.92[out]"
        )
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(kirara_vocal), "-i", str(bg_wav),
            "-filter_complex", filt, "-map", "[out]",
            "-ar", "48000", "-ac", "2", "-b:a", "192k", str(out_mp3),
        ]
    else:
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(kirara_vocal),
            "-af", "aresample=48000,highpass=f=85,volume=1.08,alimiter=limit=0.92",
            "-ar", "48000", "-ac", "2", "-b:a", "192k", str(out_mp3),
        ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0 or not out_mp3.is_file():
        raise RuntimeError(f"ffmpeg mix failed: {proc.stderr[:300]}")


@app.get("/health")
def health() -> dict[str, Any]:
    cuda_ok = torch.cuda.is_available()
    return {
        "ok": True,
        "version": SERVICE_VERSION,
        "cuda": cuda_ok,
        "gpu": torch.cuda.get_device_name(0) if cuda_ok else "cpu",
    }


@app.post("/sing")
async def sing(
    song: UploadFile = File(...),
    ref: UploadFile = File(...),
    steps: int = Form(25),
    acapella: bool = Form(True),
    auto_f0: bool = Form(True),
    semi_tone_shift: int = Form(0),
    straight_tone: float = Form(0.90),
    cfg_rate: float = Form(0.55),
    f0_ceiling_hz: float = Form(475.0),
    skip_separate: bool = Form(False),
    x_singer_token: str | None = Header(default=None),
) -> Response:
    _auth_check(x_singer_token)
    t0 = time.monotonic()
    song_bytes = await song.read()
    ref_bytes = await ref.read()
    if not song_bytes or not ref_bytes:
        raise HTTPException(status_code=400, detail="song and ref audio files are required")

    auto_shift_hdr = ""
    try:
        with _LOCK:
            with tempfile.TemporaryDirectory(prefix="fc-sing-") as td:
                wdir = Path(td)
                raw_song = wdir / f"song{Path(song.filename or 'song.mp3').suffix or '.mp3'}"
                raw_ref = wdir / f"ref{Path(ref.filename or 'ref.wav').suffix or '.wav'}"
                raw_song.write_bytes(song_bytes)
                raw_ref.write_bytes(ref_bytes)

                vocal_p: Path | None = None
                bg_p: Path | None = None
                if not skip_separate:
                    try:
                        vocal_p, bg_p = _separate_vocal_and_bg(raw_song, wdir)
                    except Exception as exc:
                        print(f"[warn] vocal separation failed, falling back to full mix: {exc}", flush=True)
                        vocal_p, bg_p = None, None

                src_audio = vocal_p if (vocal_p and vocal_p.is_file()) else raw_song
                vc_in = wdir / "vc_in.wav"
                ref_in = wdir / "ref_in.wav"
                # Remove sub-bass rumble from isolated vocal before RMVPE F0 extraction
                subprocess.run(
                    ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src_audio), "-af", "highpass=f=85", "-ar", "44100", "-ac", "1", str(vc_in)],
                    check=True,
                    timeout=30,
                )
                subprocess.run(
                    ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(raw_ref), "-ar", "44100", "-ac", "1", str(ref_in)],
                    check=True,
                    timeout=30,
                )

                out_dir = wdir / "vc_out"
                out_dir.mkdir(exist_ok=True)
                kirara_wav, auto_shift_hdr = _run_seed_vc(
                    vc_in,
                    ref_in,
                    out_dir,
                    steps=steps,
                    auto_f0=auto_f0,
                    semi_tone_shift=semi_tone_shift,
                    straight_tone=straight_tone,
                    cfg_rate=cfg_rate,
                    f0_ceiling_hz=f0_ceiling_hz,
                )

                out_mp3 = wdir / "final.mp3"
                _mix_to_mp3(kirara_wav, bg_p, out_mp3, acapella=acapella)
                mp3_bytes = out_mp3.read_bytes()
    except HTTPException:
        raise
    except Exception as exc:
        tb = traceback.format_exc()
        print(f"[error] /sing failed:\n{tb}", flush=True)
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {str(exc)[-1200:]}")

    elapsed_ms = int((time.monotonic() - t0) * 1000)
    resp_headers = {
        "X-Elapsed-Ms": str(elapsed_ms),
        "X-Singer-Version": SERVICE_VERSION,
        "X-Straight-Tone": f"{max(0.0, min(1.0, float(straight_tone))):.2f}",
    }
    if auto_shift_hdr:
        resp_headers["X-Auto-Pitch-Shift"] = auto_shift_hdr
    return Response(
        content=mp3_bytes,
        media_type="audio/mpeg",
        headers=resp_headers,
    )
