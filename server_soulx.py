"""Serverless GPU Singing Voice Conversion Service powered by SoulX-Singer-SVC (Apache-2.0).

Single-request HTTP API (port ${PORT:-9000}):
- GET  /health -> GPU status, version, and weight readiness
- POST /warmup -> Download (once into mounted GCS volume) & preload Roformer + RMVPE + SoulX-Singer-SVC
- POST /sing   -> Multipart (`song`, `ref`, `steps`, `acapella`, `auto_f0`, `semi_tone_shift`,
                  `straight_tone`, `svc_cfg`, `f0_ceiling_hz`, `skip_separate`)
                  Pipeline:
                  1. Mel-Band Roformer Karaoke + Dereverb Mel-Band Roformer (SDR 19.17dB)
                  2. RMVPE 50fps F0 extraction on isolated vocal + prompt
                  3. Micro-dropout bridging + edge-preserving straight-tone (de-vibrato) F0 smoothing
                  4. Vocal-only ceiling-safe semitone alignment
                  5. SoulX-Singer-SVC (42,000h Mandarin/Cantonese/English singing model, 24kHz Vocos,
                     silence-aware vocal segmentation with zero mid-word chunk cuts)
                  6. Clean single-stage 48kHz stereo MP3 output (`audio/mpeg`).
"""

from __future__ import annotations

import gc
import hmac
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, Response, UploadFile
import numpy as np
import soundfile as sf
import torch

SOULX_DIR = Path(os.environ.get("SOULX_DIR", "/app/SoulX-Singer"))
if str(SOULX_DIR) not in sys.path:
    sys.path.insert(0, str(SOULX_DIR))

PRETRAINED_DIR = Path(os.environ.get("SOULX_WEIGHTS_DIR", "/app/pretrained_models"))
API_TOKEN = os.environ.get("SINGER_API_TOKEN", "").strip()
SERVICE_VERSION = "2.0.0-soulx"

REQUIRED_WEIGHTS: list[tuple[str, str, str]] = [
    ("Soul-AILab/SoulX-Singer", "model-svc.pt", "SoulX-Singer/model-svc.pt"),
    ("Soul-AILab/SoulX-Singer", "config.yaml", "SoulX-Singer/config.yaml"),
    (
        "Soul-AILab/SoulX-Singer-Preprocess",
        "mel-band-roformer-karaoke/mel_band_roformer_karaoke_becruily.ckpt",
        "SoulX-Singer-Preprocess/mel-band-roformer-karaoke/mel_band_roformer_karaoke_becruily.ckpt",
    ),
    (
        "Soul-AILab/SoulX-Singer-Preprocess",
        "mel-band-roformer-karaoke/config_karaoke_becruily.yaml",
        "SoulX-Singer-Preprocess/mel-band-roformer-karaoke/config_karaoke_becruily.yaml",
    ),
    (
        "Soul-AILab/SoulX-Singer-Preprocess",
        "dereverb_mel_band_roformer/dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
        "SoulX-Singer-Preprocess/dereverb_mel_band_roformer/dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
    ),
    (
        "Soul-AILab/SoulX-Singer-Preprocess",
        "dereverb_mel_band_roformer/dereverb_mel_band_roformer_anvuew.yaml",
        "SoulX-Singer-Preprocess/dereverb_mel_band_roformer/dereverb_mel_band_roformer_anvuew.yaml",
    ),
    (
        "Soul-AILab/SoulX-Singer-Preprocess",
        "rmvpe/rmvpe.pt",
        "SoulX-Singer-Preprocess/rmvpe/rmvpe.pt",
    ),
]

app = FastAPI(title="SoulX-Singer Serverless GPU Service", version=SERVICE_VERSION)

_LOCK = threading.Lock()
_MODELS: dict[str, Any] = {
    "sep": None,
    "f0": None,
    "svc": None,
    "cfg": None,
}


def _auth_check(token_header: str | None) -> None:
    if not API_TOKEN:
        return
    given = (token_header or "").strip()
    if not given or not hmac.compare_digest(given, API_TOKEN):
        raise HTTPException(status_code=401, detail="Invalid X-Singer-Token")


def _weights_ready() -> bool:
    return all((PRETRAINED_DIR / rel).is_file() and (PRETRAINED_DIR / rel).stat().st_size > 128 for _, _, rel in REQUIRED_WEIGHTS)


def _ensure_weights() -> None:
    """Download required SoulX-Singer-SVC weights once into PRETRAINED_DIR (GCS-FUSE safe, no symlinks)."""
    if _weights_ready():
        return
    from huggingface_hub import hf_hub_download

    PRETRAINED_DIR.mkdir(parents=True, exist_ok=True)
    for repo_id, hf_path, local_rel in REQUIRED_WEIGHTS:
        dst = PRETRAINED_DIR / local_rel
        if dst.is_file() and dst.stat().st_size > 128:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        print(f"[soulx] Downloading {repo_id}/{hf_path} -> {dst} ...", flush=True)
        with tempfile.TemporaryDirectory(prefix="hf-dl-") as dl_tmp:
            cached = hf_hub_download(
                repo_id=repo_id,
                filename=hf_path,
                cache_dir=dl_tmp,
            )
            part = dst.with_name(dst.name + ".tmp")
            shutil.copyfile(cached, part)
            os.replace(part, dst)
        print(f"[soulx] Saved {local_rel} ({dst.stat().st_size / 1e6:.1f} MB) in {time.monotonic() - t0:.1f}s", flush=True)


def _get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _ensure_loaded(*, need_sep: bool = True) -> None:
    _ensure_weights()
    device = _get_device()
    pp_dir = PRETRAINED_DIR / "SoulX-Singer-Preprocess"
    sx_dir = PRETRAINED_DIR / "SoulX-Singer"

    if need_sep and _MODELS["sep"] is None:
        from preprocess.tools.vocal_separation.model import VocalSeparator

        t0 = time.monotonic()
        _MODELS["sep"] = VocalSeparator(
            sep_model_path=str(pp_dir / "mel-band-roformer-karaoke/mel_band_roformer_karaoke_becruily.ckpt"),
            sep_config_path=str(pp_dir / "mel-band-roformer-karaoke/config_karaoke_becruily.yaml"),
            der_model_path=str(pp_dir / "dereverb_mel_band_roformer/dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"),
            der_config_path=str(pp_dir / "dereverb_mel_band_roformer/dereverb_mel_band_roformer_anvuew.yaml"),
            device=device,
        )
        print(f"[soulx] Loaded Mel-Band Roformer + Dereverb in {time.monotonic() - t0:.1f}s", flush=True)

    if _MODELS["f0"] is None:
        from preprocess.tools.f0_extraction import F0Extractor

        t0 = time.monotonic()
        _MODELS["f0"] = F0Extractor(
            model_path=str(pp_dir / "rmvpe/rmvpe.pt"),
            device=device,
        )
        print(f"[soulx] Loaded RMVPE F0Extractor in {time.monotonic() - t0:.1f}s", flush=True)

    if _MODELS["svc"] is None:
        from cli.inference_svc import build_model
        from soulxsinger.utils.file_utils import load_config

        t0 = time.monotonic()
        cfg = load_config(str(SOULX_DIR / "soulxsinger/config/soulxsinger.yaml"))
        model = build_model(
            model_path=str(sx_dir / "model-svc.pt"),
            config=cfg,
            device=device,
            use_fp16=(device == "cuda"),
        )
        _MODELS["cfg"] = cfg
        _MODELS["svc"] = model
        print(f"[soulx] Loaded SoulX-Singer-SVC in {time.monotonic() - t0:.1f}s", flush=True)


def _bridge_f0_dropouts(f0_np: np.ndarray, max_gap: int = 2) -> np.ndarray:
    """Bridge tiny 1-2 frame (20-40ms at 50fps) false RMVPE dropouts inside sustained vowels."""
    arr = np.asarray(f0_np, dtype=np.float64).copy()
    n = len(arr)
    i = 0
    while i < n:
        if arr[i] > 1.0:
            i += 1
            continue
        j = i
        while j < n and arr[j] <= 1.0:
            j += 1
        gap = j - i
        if 0 < gap <= max_gap and i > 0 and j < n:
            left, right = arr[i - 1], arr[j]
            if left > 1.0 and right > 1.0:
                if abs(12.0 * math.log2(right / left)) <= 2.5:
                    for k in range(gap):
                        alpha = (k + 1) / (gap + 1)
                        arr[i + k] = left * ((right / left) ** alpha)
        i = j
    return arr


def _smooth_straight_tone_f0_50fps(
    f0_np: np.ndarray,
    strength: float = 0.85,
    sigma_t: float = 8.0,
    sigma_r: float = 0.95,
    passes: int = 3,
) -> np.ndarray:
    """Edge-preserving straight-tone (de-vibrato) F0 smoothing at 50fps (20ms/frame).

    Flattens 4-8Hz singing vibrato while preserving real melodic note steps (>=1 semitone).
    """
    arr = _bridge_f0_dropouts(f0_np, max_gap=2)
    strength = float(max(0.0, min(1.0, strength)))
    if strength <= 1e-4 or len(arr) < 5:
        return arr.astype(np.asarray(f0_np).dtype, copy=False)

    out = arr.copy()
    voiced = arr > 1.0
    st = np.zeros_like(arr)
    st[voiced] = 12.0 * np.log2(arr[voiced] / 440.0)
    n = len(arr)
    gk = np.exp(-0.5 * (np.arange(-1, 2, dtype=np.float64) / 1.0) ** 2)
    gk /= gk.sum()

    i = 0
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        j = i
        while j < n and voiced[j]:
            j += 1
        seg = st[i:j]
        L = len(seg)
        if L >= 5:
            pad = np.pad(seg, 1, mode="edge")
            cur = np.array([np.median(pad[k : k + 3]) for k in range(L)], dtype=np.float64)
            rad = int(min(L - 1, round(sigma_t * 2.2)))
            for _ in range(int(passes)):
                nxt = np.empty_like(cur)
                for k in range(L):
                    a = max(0, k - rad)
                    b = min(L, k + rad + 1)
                    dt = np.arange(a, b, dtype=np.float64) - k
                    dr = cur[a:b] - cur[k]
                    w = np.exp(-0.5 * (dt / sigma_t) ** 2 - 0.5 * (dr / sigma_r) ** 2)
                    nxt[k] = np.sum(w * cur[a:b]) / (np.sum(w) + 1e-12)
                cur = nxt
            cur = np.convolve(np.pad(cur, 1, mode="edge"), gk, mode="valid")
            blended = (1.0 - strength) * seg + strength * cur
            out[i:j] = 440.0 * (2.0 ** (blended / 12.0))
        i = j
    return out.astype(np.asarray(f0_np).dtype, copy=False)


def _compute_vocal_safe_shift(
    gt_f0: np.ndarray,
    pt_f0: np.ndarray,
    *,
    auto_f0: bool = True,
    manual_shift: int = 0,
    ceiling_hz: float = 455.0,
) -> int:
    """Compute ceiling-safe integer semitone shift on isolated vocal RMVPE F0."""
    if not auto_f0:
        return int(manual_shift)
    vg = gt_f0[gt_f0 > 1.0]
    vp = pt_f0[pt_f0 > 1.0]
    if len(vg) < 4 or len(vp) < 4:
        return int(manual_shift)
    src_med = float(np.median(vg))
    src_p92 = float(np.percentile(vg, 92))
    ref_med = float(np.median(vp))
    ref_p92 = float(np.percentile(vp, 92))
    if src_med <= 50.0 or src_p92 <= 70.0 or ref_med <= 80.0:
        return int(manual_shift)
    target_med = min(315.0, ref_med * 0.88)
    eff_ceil = min(float(ceiling_hz), ref_p92 * 0.88 if ref_p92 > 220.0 else float(ceiling_hz))
    desired_st = 12.0 * math.log2(target_med / src_med)
    max_safe_st = 12.0 * math.log2(eff_ceil / src_p92)
    auto_st = int(round(max(-3.0, min(9.0, desired_st, max_safe_st))))
    return auto_st + int(manual_shift)


def _encode_mp3(vocal_wav: Path, bg_wav: Path | None, out_mp3: Path, acapella: bool) -> None:
    if (not acapella) and bg_wav and bg_wav.is_file():
        filt = (
            "[0:a]aresample=48000,highpass=f=85,volume=1.12[v];"
            "[1:a]aresample=48000,volume=0.65[b];"
            "[v][b]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,alimiter=limit=0.92[out]"
        )
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(vocal_wav), "-i", str(bg_wav),
            "-filter_complex", filt, "-map", "[out]",
            "-ar", "48000", "-ac", "2", "-b:a", "192k", str(out_mp3),
        ]
    else:
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(vocal_wav),
            "-af", "aresample=48000,highpass=f=80,alimiter=limit=0.92",
            "-ar", "48000", "-ac", "2", "-b:a", "192k", str(out_mp3),
        ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0 or not out_mp3.is_file():
        raise RuntimeError(f"ffmpeg encode failed: {proc.stderr[:300]}")


@app.get("/health")
def health() -> dict[str, Any]:
    cuda_ok = torch.cuda.is_available()
    return {
        "ok": True,
        "engine": "soulx-singer-svc",
        "version": SERVICE_VERSION,
        "cuda": cuda_ok,
        "gpu": torch.cuda.get_device_name(0) if cuda_ok else "cpu",
        "weights_ready": _weights_ready(),
        "models_loaded": _MODELS["svc"] is not None,
    }


@app.post("/warmup")
def warmup(x_singer_token: str | None = Header(default=None)) -> dict[str, Any]:
    _auth_check(x_singer_token)
    t0 = time.monotonic()
    with _LOCK:
        _ensure_loaded(need_sep=True)
    return {
        "ok": True,
        "version": SERVICE_VERSION,
        "elapsed_ms": int((time.monotonic() - t0) * 1000),
        "weights_ready": _weights_ready(),
    }


@app.post("/sing")
async def sing(
    song: UploadFile = File(...),
    ref: UploadFile = File(...),
    steps: int = Form(24),
    acapella: bool = Form(True),
    auto_f0: bool = Form(True),
    semi_tone_shift: int = Form(0),
    straight_tone: float = Form(0.85),
    svc_cfg: float = Form(1.6),
    f0_ceiling_hz: float = Form(455.0),
    skip_separate: bool = Form(False),
    x_singer_token: str | None = Header(default=None),
) -> Response:
    _auth_check(x_singer_token)
    t0 = time.monotonic()
    song_bytes = await song.read()
    ref_bytes = await ref.read()
    if not song_bytes or not ref_bytes:
        raise HTTPException(status_code=400, detail="song and ref audio files are required")

    eff_steps = max(4, min(48, int(steps)))
    eff_straight = max(0.0, min(1.0, float(straight_tone)))
    eff_cfg = max(0.8, min(3.5, float(svc_cfg)))
    eff_ceil = max(320.0, min(560.0, float(f0_ceiling_hz)))
    eff_shift = 0

    try:
        from soulxsinger.utils.audio_utils import load_wav

        with _LOCK:
            _ensure_loaded(need_sep=(not skip_separate))
            device = _get_device()
            cfg = _MODELS["cfg"]
            sr = int(cfg.audio.sample_rate)

            with tempfile.TemporaryDirectory(prefix="soulx-sing-") as td:
                wdir = Path(td)
                raw_song = wdir / f"song{Path(song.filename or 'song.mp3').suffix or '.mp3'}"
                raw_ref = wdir / f"ref{Path(ref.filename or 'ref.wav').suffix or '.wav'}"
                raw_song.write_bytes(song_bytes)
                raw_ref.write_bytes(ref_bytes)

                vocal_wav = wdir / "vocal_clean.wav"
                bg_wav: Path | None = None
                if not skip_separate and _MODELS["sep"] is not None:
                    sep_out = _MODELS["sep"].process(str(raw_song))
                    v_arr = sep_out.vocals_dereverbed
                    if v_arr.ndim == 2 and v_arr.shape[0] <= 2 and v_arr.shape[1] > v_arr.shape[0]:
                        v_arr = v_arr.T
                    sf.write(str(vocal_wav), v_arr, sep_out.sample_rate)
                    if not acapella and sep_out.accompaniment is not None:
                        bg_wav = wdir / "acc.wav"
                        a_arr = sep_out.accompaniment
                        if a_arr.ndim == 2 and a_arr.shape[0] <= 2 and a_arr.shape[1] > a_arr.shape[0]:
                            a_arr = a_arr.T
                        sf.write(str(bg_wav), a_arr, sep_out.sample_rate)
                else:
                    subprocess.run(
                        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(raw_song), "-ar", str(sr), "-ac", "1", str(vocal_wav)],
                        check=True,
                        timeout=30,
                    )

                # Normalize isolated vocal & reference to clean mono 24kHz for RMVPE + SoulX-Singer-SVC
                gt_24k = wdir / "gt_24k.wav"
                pt_24k = wdir / "pt_24k.wav"
                subprocess.run(
                    ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(vocal_wav), "-af", "highpass=f=80", "-ar", str(sr), "-ac", "1", str(gt_24k)],
                    check=True,
                    timeout=30,
                )
                subprocess.run(
                    ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(raw_ref), "-af", "highpass=f=80", "-ar", str(sr), "-ac", "1", str(pt_24k)],
                    check=True,
                    timeout=30,
                )

                pt_f0_np = _MODELS["f0"].process(str(pt_24k))
                gt_f0_raw = _MODELS["f0"].process(str(gt_24k))
                gt_f0_np = _smooth_straight_tone_f0_50fps(gt_f0_raw, strength=eff_straight)

                eff_shift = _compute_vocal_safe_shift(
                    gt_f0_np,
                    pt_f0_np,
                    auto_f0=auto_f0,
                    manual_shift=semi_tone_shift,
                    ceiling_hz=eff_ceil,
                )
                vg = gt_f0_np[gt_f0_np > 1.0]
                vp = pt_f0_np[pt_f0_np > 1.0]
                print(
                    f"[soulx] vocal_f0 med={float(np.median(vg)) if len(vg) else 0:.1f}Hz "
                    f"p92={float(np.percentile(vg, 92)) if len(vg) else 0:.1f}Hz "
                    f"ref_med={float(np.median(vp)) if len(vp) else 0:.1f}Hz "
                    f"-> shift={eff_shift:+d}st straight={eff_straight:.2f} cfg={eff_cfg:.2f} steps={eff_steps}",
                    flush=True,
                )

                pt_wav_t = load_wav(str(pt_24k), sr).to(device)
                gt_wav_t = load_wav(str(gt_24k), sr).to(device)
                pt_f0_t = torch.from_numpy(pt_f0_np.astype(np.float32)).unsqueeze(0).to(device)
                gt_f0_t = torch.from_numpy(gt_f0_np.astype(np.float32)).unsqueeze(0).to(device)

                with torch.no_grad():
                    gen_audio, _ = _MODELS["svc"].infer(
                        pt_wav=pt_wav_t,
                        gt_wav=gt_wav_t,
                        pt_f0=pt_f0_t,
                        gt_f0=gt_f0_t,
                        auto_shift=False,
                        pitch_shift=eff_shift,
                        n_steps=eff_steps,
                        cfg=eff_cfg,
                        use_fp16=(device == "cuda"),
                    )
                gen_np = gen_audio.squeeze().float().cpu().numpy()
                del pt_wav_t, gt_wav_t, pt_f0_t, gt_f0_t, gen_audio
                if device == "cuda":
                    torch.cuda.empty_cache()
                gc.collect()

                gen_wav = wdir / "generated.wav"
                sf.write(str(gen_wav), gen_np, sr)
                out_mp3 = wdir / "final.mp3"
                _encode_mp3(gen_wav, bg_wav, out_mp3, acapella=acapella)
                mp3_bytes = out_mp3.read_bytes()
    except HTTPException:
        raise
    except Exception as exc:
        tb = traceback.format_exc()
        print(f"[error] /sing failed:\n{tb}", flush=True)
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {str(exc)[-1200:]}")

    elapsed_ms = int((time.monotonic() - t0) * 1000)
    return Response(
        content=mp3_bytes,
        media_type="audio/mpeg",
        headers={
            "X-Elapsed-Ms": str(elapsed_ms),
            "X-Singer-Version": SERVICE_VERSION,
            "X-Auto-Pitch-Shift": str(eff_shift),
            "X-Straight-Tone": f"{eff_straight:.2f}",
        },
    )
