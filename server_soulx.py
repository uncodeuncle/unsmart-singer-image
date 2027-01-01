"""Serverless GPU Singing Service powered by SoulX-Singer (Apache-2.0):
- GET  /health -> GPU status, version, and weight readiness
- POST /warmup -> Cache & preload SVC weights (or SVS weights if mode=svs|all)
- POST /sing   -> SoulX-Singer-SVC (Mel-Band Roformer + Dereverb + RMVPE straight-tone F0
                  + 42k-hr 24kHz Vocos SVC + interlude hiss gate -> pure acapella MP3)
- POST /adapt  -> SoulX-Singer SVS (Mel-Band Roformer + Dereverb + ROSVOT MIDI note extractor
                  + user's EXACT custom lyrics via g2pM/ToJyutping/g2p_en -> 100% original melody
                  with 100% exact custom lyrics in pure acapella Kirara voice!)
"""

from __future__ import annotations

import gc
import hashlib
import hmac
import math
import os
from pathlib import Path
import re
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
SERVICE_VERSION = "2.1.3-soulx"

DEFAULT_KIRARA_REF_TEXT = "要和我打牌吗 好呀 等我把牌盒拿出来哦 我整理的可整齐了"

BASE_WEIGHTS: list[tuple[str, str, str]] = [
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

SVC_WEIGHTS: list[tuple[str, str, str]] = [
    ("Soul-AILab/SoulX-Singer", "model-svc.pt", "SoulX-Singer/model-svc.pt"),
]

SVS_WEIGHTS: list[tuple[str, str, str]] = [
    ("Soul-AILab/SoulX-Singer", "model.pt", "SoulX-Singer/model.pt"),
    ("Soul-AILab/SoulX-Singer-Preprocess", "rosvot/rosvot/model.pt", "SoulX-Singer-Preprocess/rosvot/rosvot/model.pt"),
    ("Soul-AILab/SoulX-Singer-Preprocess", "rosvot/rosvot/config.yaml", "SoulX-Singer-Preprocess/rosvot/rosvot/config.yaml"),
    ("Soul-AILab/SoulX-Singer-Preprocess", "rosvot/rwbd/model.pt", "SoulX-Singer-Preprocess/rosvot/rwbd/model.pt"),
    ("Soul-AILab/SoulX-Singer-Preprocess", "rosvot/rwbd/config.yaml", "SoulX-Singer-Preprocess/rosvot/rwbd/config.yaml"),
    ("Soul-AILab/SoulX-Singer-Preprocess", "rosvot/rmvpe/model.pt", "SoulX-Singer-Preprocess/rosvot/rmvpe/model.pt"),
]

app = FastAPI(title="SoulX-Singer Dual-Mode Serverless GPU Service", version=SERVICE_VERSION)

_LOCK = threading.Lock()
_MODELS: dict[str, Any] = {
    "sep": None,
    "f0": None,
    "svc": None,
    "svs": None,
    "note": None,
    "dp": None,
    "cfg": None,
}
_PROMPT_META_CACHE: dict[str, dict[str, Any]] = {}


def _auth_check(token_header: str | None) -> None:
    if not API_TOKEN:
        return
    given = (token_header or "").strip()
    if not given or not hmac.compare_digest(given, API_TOKEN):
        raise HTTPException(status_code=401, detail="Invalid X-Singer-Token")


def _check_weight_list(items: list[tuple[str, str, str]]) -> bool:
    return all((PRETRAINED_DIR / rel).is_file() and (PRETRAINED_DIR / rel).stat().st_size > 128 for _, _, rel in items)


def _ensure_weight_list(items: list[tuple[str, str, str]]) -> None:
    """Download missing weights once into PRETRAINED_DIR (GCS-FUSE safe, no symlinks)."""
    if _check_weight_list(items):
        return
    from huggingface_hub import hf_hub_download

    PRETRAINED_DIR.mkdir(parents=True, exist_ok=True)
    for repo_id, hf_path, local_rel in items:
        dst = PRETRAINED_DIR / local_rel
        if dst.is_file() and dst.stat().st_size > 128:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        print(f"[soulx] Downloading {repo_id}/{hf_path} -> {dst} ...", flush=True)
        with tempfile.TemporaryDirectory(prefix="hf-dl-") as dl_tmp:
            cached = hf_hub_download(repo_id=repo_id, filename=hf_path, cache_dir=dl_tmp)
            part = dst.with_name(dst.name + ".tmp")
            shutil.copyfile(cached, part)
            os.replace(part, dst)
        print(f"[soulx] Saved {local_rel} ({dst.stat().st_size / 1e6:.1f} MB) in {time.monotonic() - t0:.1f}s", flush=True)


def _get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _ensure_base_loaded(*, need_sep: bool = True) -> None:
    _ensure_weight_list(BASE_WEIGHTS)
    device = _get_device()
    pp_dir = PRETRAINED_DIR / "SoulX-Singer-Preprocess"

    if _MODELS["cfg"] is None:
        from soulxsinger.utils.file_utils import load_config
        _MODELS["cfg"] = load_config(str(SOULX_DIR / "soulxsinger/config/soulxsinger.yaml"))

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
        _MODELS["f0"] = F0Extractor(model_path=str(pp_dir / "rmvpe/rmvpe.pt"), device=device)
        print(f"[soulx] Loaded RMVPE F0Extractor in {time.monotonic() - t0:.1f}s", flush=True)


def _ensure_svc_loaded(*, need_sep: bool = True) -> None:
    _ensure_base_loaded(need_sep=need_sep)
    _ensure_weight_list(SVC_WEIGHTS)
    device = _get_device()
    sx_dir = PRETRAINED_DIR / "SoulX-Singer"

    if _MODELS["svc"] is None:
        # Offload SVS if resident to keep 16Gi host RAM comfortable
        if _MODELS["svs"] is not None:
            _MODELS["svs"] = None
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
        from cli.inference_svc import build_model
        t0 = time.monotonic()
        _MODELS["svc"] = build_model(
            model_path=str(sx_dir / "model-svc.pt"),
            config=_MODELS["cfg"],
            device=device,
            use_fp16=(device == "cuda"),
        )
        gc.collect()
        print(f"[soulx] Loaded SoulX-Singer-SVC in {time.monotonic() - t0:.1f}s", flush=True)


def _ensure_svs_loaded(*, need_sep: bool = True) -> None:
    _ensure_base_loaded(need_sep=need_sep)
    _ensure_weight_list(SVS_WEIGHTS)
    device = _get_device()
    pp_dir = PRETRAINED_DIR / "SoulX-Singer-Preprocess"
    sx_dir = PRETRAINED_DIR / "SoulX-Singer"

    if _MODELS["note"] is None:
        from preprocess.tools.note_transcription.model import NoteTranscriber
        t0 = time.monotonic()
        _MODELS["note"] = NoteTranscriber(
            rosvot_model_path=str(pp_dir / "rosvot/rosvot/model.pt"),
            rwbd_model_path=str(pp_dir / "rosvot/rwbd/model.pt"),
            device=device,
        )
        print(f"[soulx] Loaded ROSVOT NoteTranscriber in {time.monotonic() - t0:.1f}s", flush=True)

    if _MODELS["dp"] is None:
        from soulxsinger.utils.data_processor import DataProcessor
        cfg = _MODELS["cfg"]
        _MODELS["dp"] = DataProcessor(
            hop_size=cfg.audio.hop_size,
            sample_rate=cfg.audio.sample_rate,
            phoneset_path=str(SOULX_DIR / "soulxsinger/utils/phoneme/phone_set.json"),
            device=device,
        )

    if _MODELS["svs"] is None:
        # Offload SVC if resident to keep 16Gi host RAM comfortable
        if _MODELS["svc"] is not None:
            _MODELS["svc"] = None
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
        from cli.inference import build_model as build_svs_model
        t0 = time.monotonic()
        _MODELS["svs"] = build_svs_model(
            model_path=str(sx_dir / "model.pt"),
            config=_MODELS["cfg"],
            device=device,
            use_fp16=(device == "cuda"),
        )
        gc.collect()
        print(f"[soulx] Loaded SoulX-Singer SVS in {time.monotonic() - t0:.1f}s", flush=True)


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
    """Edge-preserving straight-tone (de-vibrato) F0 smoothing at 50fps (20ms/frame)."""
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


def _gate_long_interlude_hiss(audio_24k: np.ndarray, f0_50fps: np.ndarray, sr: int = 24000, hop: int = 480) -> np.ndarray:
    """Gently duck residual dereverb breath hiss only inside long unvoiced instrumental breaks (>=0.5s)."""
    out = np.asarray(audio_24k, dtype=np.float32).copy()
    n_frames = len(f0_50fps)
    if n_frames < 30 or len(out) < sr:
        return out
    min_silent_frames = 25  # 0.50s
    margin_frames = 6       # leave 120ms natural vocal breath/consonants untouched on each side
    fade_samples = int(0.08 * sr)
    i = 0
    while i < n_frames:
        if f0_50fps[i] > 1.0:
            i += 1
            continue
        j = i
        while j < n_frames and f0_50fps[j] <= 1.0:
            j += 1
        if (j - i) >= min_silent_frames:
            a = min(len(out), (i + margin_frames) * hop)
            b = min(len(out), max(a, (j - margin_frames) * hop))
            if b - a > 2 * fade_samples:
                gain = np.full(b - a, 0.03, dtype=np.float32)
                ramp_down = 0.03 + 0.97 * (0.5 * (1.0 + np.cos(np.linspace(0, np.pi, fade_samples, dtype=np.float32))))
                ramp_up = ramp_down[::-1]
                gain[:fade_samples] = ramp_down
                gain[-fade_samples:] = ramp_up
                out[a:b] *= gain
        i = j
    return out


def _compute_vocal_safe_shift(
    gt_f0: np.ndarray,
    pt_f0: np.ndarray,
    *,
    auto_f0: bool = True,
    manual_shift: int = 0,
    ceiling_hz: float = 455.0,
) -> int:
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


def _compute_midi_safe_shift(
    target_pitches: list[int],
    prompt_pitches: list[int],
    *,
    ceiling_hz: float = 455.0,
) -> int:
    tp = np.array([p for p in target_pitches if p > 0], dtype=np.float64)
    pp = np.array([p for p in prompt_pitches if p > 0], dtype=np.float64)
    if len(tp) < 3 or len(pp) < 3:
        return 0
    src_med = float(np.median(tp))
    src_p92 = float(np.percentile(tp, 92))
    ref_med = float(np.median(pp))
    ref_p92 = float(np.percentile(pp, 92))
    ceil_midi = 69.0 + 12.0 * math.log2(max(220.0, float(ceiling_hz)) / 440.0)
    target_med = min(63.8, ref_med - 0.5)  # sweet Kirara singing register (~320Hz, +3st on male ballads)
    eff_ceil = min(ceil_midi, ref_p92 - 1.5 if ref_p92 > 57.0 else ceil_midi)
    desired = target_med - src_med
    max_safe = eff_ceil - src_p92
    return int(round(max(-3.0, min(9.0, desired, max_safe))))


def _tokenize_lyrics_to_syllables(lyrics: str) -> list[str]:
    """Extract clean singable syllables (1 CJK char or 1 English word per token), stripping structure tags."""
    cleaned = re.sub(r"\[[^\]]{1,24}\]", "\n", lyrics or "")
    cleaned = re.sub(r"（[^）]{1,24}）|\([^)]{1,24}\)", " ", cleaned)
    tokens: list[str] = []
    for m in re.finditer(r"[\u4e00-\u9fff]|[A-Za-z]+(?:'[A-Za-z]+)?", cleaned):
        tokens.append(m.group(0))
    return tokens


def _detect_language(lyrics: str, hint: str = "auto") -> str:
    h = (hint or "auto").strip().lower()
    if h in ("cantonese", "yue", "粤语"):
        return "Cantonese"
    if h in ("english", "en", "英文", "英语"):
        return "English"
    if h in ("mandarin", "zh", "国语", "中文", "普通话"):
        return "Mandarin"
    cjk = re.findall(r"[\u4e00-\u9fff]", lyrics or "")
    en = re.findall(r"[A-Za-z]+", lyrics or "")
    if len(en) > len(cjk) * 2 and len(cjk) < 4:
        return "English"
    if any(ch in (lyrics or "") for ch in ("嘅", "咗", "啲", "唔", "喺", "睇", "佢", "哋")):
        return "Cantonese"
    return "Mandarin"


def _sanitize_phonemes(words: list[str], language: str, phone2idx: dict[str, int]) -> list[str]:
    """Convert words to SoulX-Singer phonemes and guarantee 100% membership in phone2idx (zero KeyError)."""
    from preprocess.tools.g2p import g2p_transform

    raw_phs = g2p_transform(words, language)
    safe: list[str] = []
    for ph in raw_phs:
        if ph in ("<SP>", "<AP>"):
            safe.append("<SP>")
            continue
        if ph.startswith("en_"):
            parts = [p for p in ph[3:].split("-") if p]
            kept = [p for p in parts if f"en_{p}" in phone2idx]
            safe.append("en_" + "-".join(kept) if kept else "<SP>")
            continue
        if ph in phone2idx:
            safe.append(ph)
            continue
        # Fallback: try matching same syllable with alternate tone (1..5) before dropping to <SP>
        m = re.match(r"^(zh_|yue_)([a-z]+)(\d*)$", ph)
        found = ""
        if m:
            pref, base = m.group(1), m.group(2)
            for t in ("1", "2", "3", "4", "5", "6", ""):
                cand = f"{pref}{base}{t}"
                if cand in phone2idx:
                    found = cand
                    break
        safe.append(found or "<SP>")
    return safe


def _clean_rosvot_notes(
    pitches: list[int],
    durs: list[float],
    note2words: list[int] | None = None,
    min_note_dur: float = 0.09,
    word_id_offset: int = 0,
) -> list[tuple[int, float, int]]:
    """Return clean (pitch, dur, word_id) tuples preserving RWBD slur groupings and merging micro-blips."""
    if not pitches or not durs:
        return []
    # RWBD predicts sparse phrase chunks on pop vocals (merging 2-5 syllables into slow slurs);
    # treat each cleaned ROSVOT musical note onset as 1 syllable slot to lock exact original tempo.
    use_n2w = False
    raw: list[tuple[int, float, int]] = []
    auto_wid = 0
    for idx, (p, d) in enumerate(zip(pitches, durs)):
        pi = int(p)
        df = max(0.02, float(d))
        if pi <= 0:
            raw.append((0, df, 0))
        elif use_n2w:
            wid = int(note2words[idx])
            raw.append((pi, df, (wid + word_id_offset) if wid > 0 else 0))
        else:
            auto_wid += 1
            raw.append((pi, df, auto_wid + word_id_offset))

    merged: list[tuple[int, float, int]] = []
    for p, d, w in raw:
        if merged and p == 0 and merged[-1][0] == 0:
            merged[-1] = (0, merged[-1][1] + d, 0)
        elif p > 0 and d < min_note_dur and merged and merged[-1][0] > 0:
            merged[-1] = (merged[-1][0], merged[-1][1] + d, merged[-1][2])
        else:
            merged.append((p, d, w))

    out: list[tuple[int, float, int]] = []
    i = 0
    while i < len(merged):
        p, d, w = merged[i]
        if p > 0 and d < min_note_dur and i + 1 < len(merged) and merged[i + 1][0] > 0:
            np_, nd, nw = merged[i + 1]
            out.append((np_, d + nd, nw))
            i += 2
        else:
            out.append((p, d, w))
            i += 1
    return out


def _align_syllables_to_notes(
    notes: list[tuple[int, float, int]],
    syllables: list[str],
    language: str,
    phone2idx: dict[str, int],
    *,
    trim_after_last_syllable: bool = True,
) -> dict[str, Any]:
    """Map user's exact syllables onto ROSVOT+RWBD melody notes, preserving slurs (note_type=3), pitches & pauses."""
    if not notes or not syllables:
        raise ValueError("Empty melody notes or empty lyrics")
    # Group consecutive sung notes sharing the same RWBD word_id into syllable slots
    slots: list[list[tuple[int, float]]] = []
    slot_is_rest: list[bool] = []
    last_wid = -1
    for item in notes:
        p, d = int(item[0]), float(item[1])
        wid = int(item[2]) if len(item) >= 3 else -1
        if p <= 0:
            if slot_is_rest and slot_is_rest[-1]:
                slots[-1][0] = (0, slots[-1][0][1] + d)
            else:
                slots.append([(0, d)])
                slot_is_rest.append(True)
            last_wid = -1
        else:
            if wid > 0 and wid == last_wid and slots and not slot_is_rest[-1]:
                slots[-1].append((p, d))
            else:
                slots.append([(p, d)])
                slot_is_rest.append(False)
                last_wid = wid

    # If user wrote more syllables than available sung slots, first split multi-note slurs then long notes
    def _sung_slot_idxs():
        return [i for i, is_r in enumerate(slot_is_rest) if not is_r]

    guard = 0
    while len(_sung_slot_idxs()) < len(syllables) and guard < 200:
        guard += 1
        s_idxs = _sung_slot_idxs()
        slur_idxs = [i for i in s_idxs if len(slots[i]) > 1]
        if slur_idxs:
            bi = max(slur_idxs, key=lambda i: len(slots[i]))
            grp = slots[bi]
            mid = len(grp) // 2
            slots[bi : bi + 1] = [grp[:mid], grp[mid:]]
            slot_is_rest[bi : bi + 1] = [False, False]
            continue
        bi = max(s_idxs, key=lambda i: slots[i][0][1]) if s_idxs else -1
        if bi < 0 or slots[bi][0][1] < 0.24:
            break
        p, d = slots[bi][0]
        slots[bi : bi + 1] = [[(p, round(d * 0.5, 3))], [(p, round(d * 0.5, 3))]]
        slot_is_rest[bi : bi + 1] = [False, False]

    words: list[str] = []
    durs: list[float] = []
    pitches: list[int] = []
    types: list[int] = []
    syl_i = 0
    for grp, is_rest in zip(slots, slot_is_rest):
        if is_rest:
            words.append("<SP>")
            durs.append(max(0.06, float(grp[0][1])))
            pitches.append(0)
            types.append(1)
        else:
            if syl_i < len(syllables):
                w = syllables[syl_i]
                syl_i += 1
                for k, (p, d) in enumerate(grp):
                    words.append(w)
                    durs.append(max(0.08, float(d)))
                    pitches.append(int(p))
                    types.append(2 if k == 0 else 3)
            elif trim_after_last_syllable:
                break
            else:
                for p, d in grp:
                    words.append(syllables[-1])
                    durs.append(max(0.08, float(d)))
                    pitches.append(int(p))
                    types.append(3)

    if trim_after_last_syllable:
        if not words or words[-1] != "<SP>":
            words.append("<SP>")
            durs.append(0.28)
            pitches.append(0)
            types.append(1)
        else:
            durs[-1] = min(0.45, max(0.22, durs[-1]))

    phs = _sanitize_phonemes(words, language, phone2idx)
    for idx, ph in enumerate(phs):
        if ph == "<SP>":
            words[idx] = "<SP>"
            pitches[idx] = 0
            types[idx] = 1

    return {
        "language": language,
        "aligned_syllables": syl_i,
        "total_syllables": len(syllables),
        "duration": " ".join(f"{d:.2f}" for d in durs),
        "text": " ".join(words),
        "phoneme": " ".join(phs),
        "note_pitch": " ".join(str(p) for p in pitches),
        "note_type": " ".join(str(t) for t in types),
        "total_sec": round(sum(durs), 2),
    }




def _split_notes_into_phrases(
    notes: list[tuple[int, float, int]],
    pause_thresh: float = 0.28,
) -> list[tuple[list[tuple[int, float, int]], float]]:
    """Split ROSVOT notes into (phrase_notes, trailing_rest_sec) at breaths >= pause_thresh."""
    phrases: list[tuple[list[tuple[int, float, int]], float]] = []
    cur: list[tuple[int, float, int]] = []
    for item in notes:
        p, d = int(item[0]), float(item[1])
        wid = int(item[2]) if len(item) >= 3 else 0
        if p <= 0 and d >= pause_thresh:
            if cur and any(x[0] > 0 for x in cur):
                phrases.append((cur, d))
                cur = []
        else:
            if p > 0 or cur:
                cur.append((p, d, wid))
    if cur and any(x[0] > 0 for x in cur):
        phrases.append((cur, 0.28))
    return phrases


def _count_sung_slots(notes: list[tuple[int, float, int]]) -> int:
    cnt, last_wid = 0, -1
    for item in notes:
        p = int(item[0])
        wid = int(item[2]) if len(item) >= 3 else -1
        if p <= 0:
            last_wid = -1
        else:
            if not (wid > 0 and wid == last_wid):
                cnt += 1
                last_wid = wid
    return cnt


def _align_lyrics_phrases_to_notes(
    notes: list[tuple[int, float, int]],
    lyrics: str,
    language: str,
    phone2idx: dict[str, int],
) -> dict[str, Any]:
    """Phrase-locked line-by-line alignment:
    1. Automatically skips leading non-lyric intro vocalizations (e.g. '啊~~~', <=3 slots & long avg dur)
       so Line 1 always starts dead on Beat 1 of the actual melody.
    2. Aligns each lyric line to matching musical phrase(s) so a +/-1 syllable nuance never cascades
       or drifts across subsequent lines.
    """
    cleaned = re.sub(r"\[[^\]]{1,24}\]", "\n", lyrics or "")
    raw_lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    line_syls = [_tokenize_lyrics_to_syllables(ln) for ln in raw_lines]
    line_syls = [ls for ls in line_syls if ls]
    all_syls = [s for ls in line_syls for s in ls]
    if not all_syls:
        raise ValueError("Empty lyrics")

    phrases = _split_notes_into_phrases(notes, pause_thresh=0.28)
    skipped_intro = False
    first_line_len = len(line_syls[0]) if line_syls else len(all_syls)

    # Drop leading sustained vocalize / pickup fragments (e.g., 1-3 long notes >= 0.70s avg, >= 1.4s total)
    while len(phrases) > 1 and first_line_len >= 5:
        p0_notes, _ = phrases[0]
        sung_p0 = [x for x in p0_notes if x[0] > 0]
        n_slots = _count_sung_slots(p0_notes)
        tot_sung = sum(x[1] for x in sung_p0)
        avg_slot = tot_sung / max(1, n_slots)
        if n_slots <= 3 and (avg_slot >= 0.65 or tot_sung >= 1.5):
            phrases.pop(0)
            skipped_intro = True
        else:
            break

    # Re-flatten remaining notes if single line or very few phrases
    if len(line_syls) <= 1 or len(phrases) <= 1:
        flat: list[tuple[int, float, int]] = []
        for idx, (pn, rest_d) in enumerate(phrases):
            flat.extend(pn)
            if idx + 1 < len(phrases) and rest_d > 0:
                flat.append((0, rest_d, 0))
        res = _align_syllables_to_notes(flat or notes, all_syls, language, phone2idx, trim_after_last_syllable=True)
        res["skipped_intro"] = skipped_intro
        return res

    # Phrase-locked greedy line alignment (keeps internal breaths, prevents cross-line drift!)
    all_words: list[str] = []
    all_durs: list[float] = []
    all_pitches: list[int] = []
    all_types: list[int] = []
    aligned_total = 0
    pi = 0
    li = 0
    while li < len(line_syls) and pi < len(phrases):
        cur_syls = list(line_syls[li])
        li += 1
        cur_notes, trail_rest = list(phrases[pi][0]), float(phrases[pi][1])
        pi += 1

        # If a single musical phrase is much longer than one line (2 lines sung without a long pause), pull next line(s)
        while li < len(line_syls) and _count_sung_slots(cur_notes) > int(round(len(cur_syls) * 1.45)):
            cur_syls.extend(line_syls[li])
            li += 1

        # If the musical phrase was split by an internal breath (e.g. '可偏偏 <SP> 汤太烫 <SP> 辣到我眼泪直转'),
        # merge subsequent short sub-phrases until slot count best matches cur_syls!
        while pi < len(phrases):
            cur_cnt = _count_sung_slots(cur_notes)
            nxt_cnt = _count_sung_slots(phrases[pi][0])
            if abs((cur_cnt + nxt_cnt) - len(cur_syls)) < abs(cur_cnt - len(cur_syls)):
                if trail_rest > 0:
                    cur_notes.append((0, min(0.45, trail_rest), 0))
                cur_notes.extend(phrases[pi][0])
                trail_rest = float(phrases[pi][1])
                pi += 1
            else:
                break

        # Align this locked line-block onto cur_notes cleanly (sustain final syllable if phrase has 1-2 extra tail notes)
        sub_trim = True
        sub = _align_syllables_to_notes(
            cur_notes,
            cur_syls,
            language,
            phone2idx,
            trim_after_last_syllable=sub_trim,
        )
        aligned_total += int(sub["aligned_syllables"])
        sw = sub["text"].split()
        sd = [float(x) for x in sub["duration"].split()]
        sp = [int(x) for x in sub["note_pitch"].split()]
        st = [int(x) for x in sub["note_type"].split()]
        # Strip trailing synthetic <SP> before adding the real inter-phrase breath
        if sw and sw[-1] == "<SP>":
            sw.pop(); sd.pop(); sp.pop(); st.pop()
        all_words.extend(sw)
        all_durs.extend(sd)
        all_pitches.extend(sp)
        all_types.extend(st)
        if li < len(line_syls) and pi < len(phrases):
            all_words.append("<SP>")
            all_durs.append(max(0.18, min(0.55, trail_rest)))
            all_pitches.append(0)
            all_types.append(1)

    if not all_words or all_words[-1] != "<SP>":
        all_words.append("<SP>")
        all_durs.append(0.30)
        all_pitches.append(0)
        all_types.append(1)

    phs = _sanitize_phonemes(all_words, language, phone2idx)
    for idx, ph in enumerate(phs):
        if ph == "<SP>":
            all_words[idx] = "<SP>"
            all_pitches[idx] = 0
            all_types[idx] = 1

    return {
        "language": language,
        "aligned_syllables": aligned_total,
        "total_syllables": len(all_syls),
        "skipped_intro": skipped_intro,
        "duration": " ".join(f"{d:.2f}" for d in all_durs),
        "text": " ".join(all_words),
        "phoneme": " ".join(phs),
        "note_pitch": " ".join(str(p) for p in all_pitches),
        "note_type": " ".join(str(t) for t in all_types),
        "total_sec": round(sum(all_durs), 2),
    }


def _extract_rosvot_notes_only(wav_path: Path, item_name: str = "seg", word_id_offset: int = 0) -> list[tuple[int, float, int]]:
    """Run ROSVOT + RWBD (no ASR!) to extract clean MIDI notes & slur groupings."""
    from preprocess.tools.note_transcription.model import infer_sample

    nt = _MODELS["note"]
    rosvot_out = infer_sample(
        {"item_name": item_name, "wav_fn": str(wav_path)},
        nt.hparams,
        nt.models,
        device=nt.device,
        apply_rwbd=True,
        no_save_midi=True,
        no_save_npy=True,
        verbose=False,
    )
    return _clean_rosvot_notes(
        rosvot_out.get("pitches") or [],
        rosvot_out.get("note_durs") or [],
        rosvot_out.get("note2words"),
        word_id_offset=word_id_offset,
    )


def _get_or_build_prompt_meta(pt_24k: Path, ref_bytes: bytes, ref_text: str, phone2idx: dict[str, int]) -> dict[str, Any]:
    txt = (ref_text or "").strip() or DEFAULT_KIRARA_REF_TEXT
    key = hashlib.sha1(ref_bytes + b"::" + txt.encode("utf-8")).hexdigest()[:16]
    cached = _PROMPT_META_CACHE.get(key)
    if cached is not None:
        return dict(cached)
    notes = _extract_rosvot_notes_only(pt_24k, item_name="prompt")
    if not any(item[0] > 0 for item in notes):
        raise RuntimeError("ROSVOT could not detect voiced notes in reference prompt audio")
    syls = _tokenize_lyrics_to_syllables(txt)
    lang = _detect_language(txt, "auto")
    meta = _align_syllables_to_notes(notes, syls, lang, phone2idx, trim_after_last_syllable=False)
    pt_f0 = _MODELS["f0"].process(str(pt_24k))
    meta["f0"] = " ".join(f"{float(x):.1f}" for x in pt_f0)
    _PROMPT_META_CACHE[key] = dict(meta)
    return meta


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
        "engine": "soulx-singer-dual",
        "version": SERVICE_VERSION,
        "cuda": cuda_ok,
        "gpu": torch.cuda.get_device_name(0) if cuda_ok else "cpu",
        "svc_weights_ready": _check_weight_list(BASE_WEIGHTS + SVC_WEIGHTS),
        "svs_weights_ready": _check_weight_list(BASE_WEIGHTS + SVS_WEIGHTS),
        "weights_ready": _check_weight_list(BASE_WEIGHTS + SVC_WEIGHTS),
        "svc_loaded": _MODELS["svc"] is not None,
        "svs_loaded": _MODELS["svs"] is not None,
    }


@app.post("/warmup")
def warmup(
    mode: str = Form("svc"),
    x_singer_token: str | None = Header(default=None),
) -> dict[str, Any]:
    _auth_check(x_singer_token)
    t0 = time.monotonic()
    m = (mode or "svc").strip().lower()
    with _LOCK:
        if m in ("svs", "adapt"):
            _ensure_svs_loaded(need_sep=True)
        elif m == "all":
            _ensure_weight_list(BASE_WEIGHTS + SVC_WEIGHTS + SVS_WEIGHTS)
            _ensure_svc_loaded(need_sep=True)
        else:
            _ensure_svc_loaded(need_sep=True)
    return {
        "ok": True,
        "version": SERVICE_VERSION,
        "mode": m,
        "elapsed_ms": int((time.monotonic() - t0) * 1000),
        "svc_weights_ready": _check_weight_list(BASE_WEIGHTS + SVC_WEIGHTS),
        "svs_weights_ready": _check_weight_list(BASE_WEIGHTS + SVS_WEIGHTS),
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
            _ensure_svc_loaded(need_sep=(not skip_separate))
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
                    f"[soulx-svc] vocal_f0 med={float(np.median(vg)) if len(vg) else 0:.1f}Hz "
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
                if acapella:
                    gen_np = _gate_long_interlude_hiss(gen_np, gt_f0_raw, sr=sr, hop=int(cfg.audio.hop_size))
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


@app.post("/adapt")
async def adapt(
    song: UploadFile = File(...),
    ref: UploadFile = File(...),
    lyrics: str = Form(...),
    ref_text: str = Form(DEFAULT_KIRARA_REF_TEXT),
    language: str = Form("auto"),
    steps: int = Form(24),
    svs_cfg: float = Form(2.5),
    f0_ceiling_hz: float = Form(455.0),
    acapella: bool = Form(True),
    skip_separate: bool = Form(False),
    x_singer_token: str | None = Header(default=None),
) -> Response:
    """Exact-melody custom-lyric singing via SoulX-Singer SVS (ROSVOT MIDI notes + user's exact lyrics, zero ASR)."""
    _auth_check(x_singer_token)
    t0 = time.monotonic()
    song_bytes = await song.read()
    ref_bytes = await ref.read()
    clean_lyrics = (lyrics or "").strip()
    if not song_bytes or not ref_bytes or not clean_lyrics:
        raise HTTPException(status_code=400, detail="song, ref, and lyrics are required")

    syllables = _tokenize_lyrics_to_syllables(clean_lyrics)
    if len(syllables) < 2:
        raise HTTPException(status_code=400, detail="lyrics must contain at least 2 singable syllables")

    eff_lang = _detect_language(clean_lyrics, language)
    eff_steps = max(8, min(48, int(steps)))
    eff_cfg = max(1.0, min(4.0, float(svs_cfg)))
    eff_ceil = max(320.0, min(560.0, float(f0_ceiling_hz)))
    eff_shift = 0
    aligned_cnt = 0

    try:
        with _LOCK:
            _ensure_svs_loaded(need_sep=(not skip_separate))
            device = _get_device()
            cfg = _MODELS["cfg"]
            dp = _MODELS["dp"]
            sr = int(cfg.audio.sample_rate)

            with tempfile.TemporaryDirectory(prefix="soulx-adapt-") as td:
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

                # Extract pure melody notes from isolated dry vocal (chunked <=25s for ROSVOT max_frames safety)
                wav_data, _ = sf.read(str(gt_24k), dtype="float32")
                if wav_data.ndim > 1:
                    wav_data = wav_data[:, 0]
                all_notes: list[tuple[int, float, int]] = []
                chunk_samples = int(24.0 * sr)
                for ci, st_idx in enumerate(range(0, len(wav_data), chunk_samples)):
                    part = wav_data[st_idx : st_idx + chunk_samples]
                    if len(part) < int(0.8 * sr):
                        continue
                    part_p = wdir / f"rosvot_part_{ci}.wav"
                    sf.write(str(part_p), part, sr)
                    part_notes = _extract_rosvot_notes_only(part_p, item_name=f"target_{ci}", word_id_offset=ci * 10000)
                    all_notes.extend(part_notes)

                if not any(item[0] > 0 for item in all_notes):
                    raise RuntimeError("No singable melody notes detected in source song vocal")

                # Strip leading long instrumental rest so custom lyrics start cleanly
                while all_notes and all_notes[0][0] == 0:
                    if all_notes[0][1] > 0.35:
                        all_notes[0] = (0, 0.25, 0)
                    break

                target_full = _align_lyrics_phrases_to_notes(
                    all_notes, clean_lyrics, eff_lang, dp.phone2idx
                )
                aligned_cnt = int(target_full["aligned_syllables"])
                prompt_meta = _get_or_build_prompt_meta(pt_24k, ref_bytes, ref_text, dp.phone2idx)

                t_pitches = [int(x) for x in target_full["note_pitch"].split()]
                p_pitches = [int(x) for x in prompt_meta["note_pitch"].split()]
                eff_shift = _compute_midi_safe_shift(t_pitches, p_pitches, ceiling_hz=eff_ceil)

                print(
                    f"[soulx-svs] lang={eff_lang} syllables={aligned_cnt}/{len(syllables)} "
                    f"dur={target_full['total_sec']:.1f}s shift={eff_shift:+d}st cfg={eff_cfg:.2f} steps={eff_steps}",
                    flush=True,
                )

                infer_prompt = dp.process(dict(prompt_meta), str(pt_24k))

                # Split long target (>26s) cleanly at <SP> boundaries so CFM stays in high-quality context window
                t_words = target_full["text"].split()
                t_phs = target_full["phoneme"].split()
                t_durs = [float(x) for x in target_full["duration"].split()]
                t_types = [int(x) for x in target_full["note_type"].split()]

                chunks_meta: list[dict[str, Any]] = []
                cur_idx = 0
                n_tok = len(t_phs)
                while cur_idx < n_tok:
                    acc = 0.0
                    end_idx = cur_idx
                    last_sp = -1
                    while end_idx < n_tok and acc < 26.0:
                        acc += t_durs[end_idx]
                        if t_phs[end_idx] == "<SP>" and acc >= 10.0:
                            last_sp = end_idx + 1
                        end_idx += 1
                    if end_idx < n_tok and last_sp > cur_idx:
                        end_idx = last_sp
                    chunks_meta.append({
                        "language": eff_lang,
                        "duration": " ".join(f"{x:.2f}" for x in t_durs[cur_idx:end_idx]),
                        "text": " ".join(t_words[cur_idx:end_idx]),
                        "phoneme": " ".join(t_phs[cur_idx:end_idx]),
                        "note_pitch": " ".join(str(x) for x in t_pitches[cur_idx:end_idx]),
                        "note_type": " ".join(str(x) for x in t_types[cur_idx:end_idx]),
                        "f0": "",
                    })
                    cur_idx = end_idx

                audio_parts: list[np.ndarray] = []
                for cm in chunks_meta:
                    infer_target = dp.process(dict(cm), None)
                    with torch.no_grad():
                        gen_chunk = _MODELS["svs"].infer(
                            {"prompt": infer_prompt, "target": infer_target},
                            auto_shift=False,
                            pitch_shift=eff_shift,
                            n_steps=eff_steps,
                            cfg=eff_cfg,
                            control="score",
                            use_fp16=(device == "cuda"),
                        )
                    audio_parts.append(gen_chunk.squeeze().float().cpu().numpy())
                    del infer_target, gen_chunk

                gen_np = np.concatenate(audio_parts) if len(audio_parts) > 1 else audio_parts[0]
                del infer_prompt
                if device == "cuda":
                    torch.cuda.empty_cache()
                gc.collect()

                gen_wav = wdir / "adapted.wav"
                sf.write(str(gen_wav), gen_np, sr)
                out_mp3 = wdir / "final.mp3"
                _encode_mp3(gen_wav, bg_wav, out_mp3, acapella=acapella)
                mp3_bytes = out_mp3.read_bytes()
    except HTTPException:
        raise
    except Exception as exc:
        tb = traceback.format_exc()
        print(f"[error] /adapt failed:\n{tb}", flush=True)
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {str(exc)[-1200:]}")

    elapsed_ms = int((time.monotonic() - t0) * 1000)
    return Response(
        content=mp3_bytes,
        media_type="audio/mpeg",
        headers={
            "X-Elapsed-Ms": str(elapsed_ms),
            "X-Singer-Version": SERVICE_VERSION,
            "X-Auto-Pitch-Shift": str(eff_shift),
            "X-Aligned-Syllables": f"{aligned_cnt}/{len(syllables)}",
            "X-Language": eff_lang,
            "X-Align-Debug": f"skip={int(bool(target_full.get('skipped_intro')))} dur={target_full.get('total_sec', 0)}s",
        },
    )
