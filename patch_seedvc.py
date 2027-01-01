#!/usr/bin/env python3
"""Patch /app/seed-vc/inference.py with:
1. Edge-preserving straight-tone (de-vibrato) F0 smoothing (--straight-tone 0.0..1.0)
2. Vocal-only ceiling-safe auto-F0 adjustment (--f0-ceiling-hz, prevents high-note cracks
   and removes the need for error-prone full-mix client pitch estimation).
"""

from __future__ import annotations

from pathlib import Path
import py_compile

TARGET = Path("/app/seed-vc/inference.py")
src = TARGET.read_text(encoding="utf-8")

HELPER_CODE = '''def _smooth_straight_tone_f0(f0_np, strength=0.0, sigma_t=16.0, sigma_r=0.95, passes=3):
    """Flatten 4-8Hz singing vibrato & RMVPE micro-jitter while preserving real melodic steps."""
    strength = float(max(0.0, min(1.0, strength)))
    if strength <= 1e-4 or f0_np is None or len(f0_np) < 7:
        return f0_np
    arr = np.asarray(f0_np, dtype=np.float64)
    out = arr.copy()
    voiced = arr > 1.0
    st = np.zeros_like(arr)
    st[voiced] = 12.0 * np.log2(arr[voiced] / 440.0)
    n = len(arr)
    gk = np.exp(-0.5 * (np.arange(-2, 3, dtype=np.float64) / 1.4) ** 2)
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
        if L >= 7:
            pad = np.pad(seg, 2, mode="edge")
            cur = np.array([np.median(pad[k : k + 5]) for k in range(L)], dtype=np.float64)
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
            cur = np.convolve(np.pad(cur, 2, mode="edge"), gk, mode="valid")
            blended = (1.0 - strength) * seg + strength * cur
            out[i:j] = 440.0 * (2.0 ** (blended / 12.0))
        i = j
    return out.astype(np.asarray(f0_np).dtype, copy=False)


def adjust_f0_semitones(f0_sequence, n_semitones):'''

OLD_ADJ = "def adjust_f0_semitones(f0_sequence, n_semitones):"
assert OLD_ADJ in src, "Could not locate adjust_f0_semitones in inference.py"
src = src.replace(OLD_ADJ, HELPER_CODE, 1)

OLD_F0_BLOCK = """    if f0_condition:
        F0_ori = f0_fn(ori_waves_16k[0], thred=0.03)
        F0_alt = f0_fn(converted_waves_16k[0], thred=0.03)

        F0_ori = torch.from_numpy(F0_ori).to(device)[None]
        F0_alt = torch.from_numpy(F0_alt).to(device)[None]

        voiced_F0_ori = F0_ori[F0_ori > 1]
        voiced_F0_alt = F0_alt[F0_alt > 1]

        log_f0_alt = torch.log(F0_alt + 1e-5)
        voiced_log_f0_ori = torch.log(voiced_F0_ori + 1e-5)
        voiced_log_f0_alt = torch.log(voiced_F0_alt + 1e-5)
        median_log_f0_ori = torch.median(voiced_log_f0_ori)
        median_log_f0_alt = torch.median(voiced_log_f0_alt)

        # shift alt log f0 level to ori log f0 level
        shifted_log_f0_alt = log_f0_alt.clone()
        if auto_f0_adjust:
            shifted_log_f0_alt[F0_alt > 1] = log_f0_alt[F0_alt > 1] - median_log_f0_alt + median_log_f0_ori
        shifted_f0_alt = torch.exp(shifted_log_f0_alt)
        if pitch_shift != 0:
            shifted_f0_alt[F0_alt > 1] = adjust_f0_semitones(shifted_f0_alt[F0_alt > 1], pitch_shift)"""

NEW_F0_BLOCK = """    if f0_condition:
        import math as _math
        F0_ori = f0_fn(ori_waves_16k[0], thred=0.03)
        F0_alt = f0_fn(converted_waves_16k[0], thred=0.03)
        straight_tone = float(getattr(args, "straight_tone", 0.0) or 0.0)
        f0_ceiling_hz = float(getattr(args, "f0_ceiling_hz", 475.0) or 475.0)
        if straight_tone > 1e-4:
            F0_alt = _smooth_straight_tone_f0(F0_alt, strength=straight_tone)

        F0_ori = torch.from_numpy(F0_ori).to(device)[None]
        F0_alt = torch.from_numpy(F0_alt).to(device)[None]

        voiced_F0_ori = F0_ori[F0_ori > 1]
        voiced_F0_alt = F0_alt[F0_alt > 1]

        shifted_f0_alt = F0_alt.clone()
        auto_st = 0.0
        if auto_f0_adjust and voiced_F0_alt.numel() >= 4 and voiced_F0_ori.numel() >= 4:
            src_med = float(torch.median(voiced_F0_alt).item())
            src_p92 = float(torch.quantile(voiced_F0_alt.float(), 0.92).item())
            ref_med = float(torch.median(voiced_F0_ori).item())
            ref_p92 = float(torch.quantile(voiced_F0_ori.float(), 0.92).item())
            if src_med > 50.0 and src_p92 > 70.0 and ref_med > 80.0:
                target_med = min(325.0, ref_med * 0.90)
                eff_ceil = min(f0_ceiling_hz, ref_p92 * 0.90 if ref_p92 > 220.0 else f0_ceiling_hz)
                desired_st = 12.0 * _math.log2(target_med / src_med)
                max_safe_st = 12.0 * _math.log2(eff_ceil / src_p92)
                auto_st = max(-3.0, min(9.0, desired_st, max_safe_st))
                shifted_f0_alt[F0_alt > 1] = adjust_f0_semitones(shifted_f0_alt[F0_alt > 1], auto_st)
                print(
                    f"[seed-vc] vocal_f0 med={src_med:.1f}Hz p92={src_p92:.1f}Hz ref_med={ref_med:.1f}Hz "
                    f"-> auto_st={auto_st:+.2f} straight_tone={straight_tone:.2f}",
                    flush=True,
                )
        elif auto_f0_adjust and voiced_F0_alt.numel() > 0 and voiced_F0_ori.numel() > 0:
            ratio = float(torch.median(voiced_F0_ori).item()) / max(1.0, float(torch.median(voiced_F0_alt).item()))
            shifted_f0_alt[F0_alt > 1] = shifted_f0_alt[F0_alt > 1] * ratio

        if pitch_shift != 0:
            shifted_f0_alt[F0_alt > 1] = adjust_f0_semitones(shifted_f0_alt[F0_alt > 1], pitch_shift)
        # Guard extreme single-frame pitch outliers so vocoder never breaks
        if voiced_F0_alt.numel() > 0:
            shifted_f0_alt[F0_alt > 1] = torch.clamp(shifted_f0_alt[F0_alt > 1], min=85.0, max=580.0)"""

assert OLD_F0_BLOCK in src, "Could not locate exact F0 block in inference.py"
src = src.replace(OLD_F0_BLOCK, NEW_F0_BLOCK, 1)

OLD_ARGS = '    parser.add_argument("--semi-tone-shift", type=int, default=0)'
NEW_ARGS = (
    '    parser.add_argument("--semi-tone-shift", type=int, default=0)\n'
    '    parser.add_argument("--straight-tone", type=float, default=0.0)\n'
    '    parser.add_argument("--f0-ceiling-hz", type=float, default=475.0)'
)
assert OLD_ARGS in src, "Could not locate --semi-tone-shift arg in inference.py"
src = src.replace(OLD_ARGS, NEW_ARGS, 1)

TARGET.write_text(src, encoding="utf-8")
py_compile.compile(str(TARGET), doraise=True)
print("Successfully patched & compiled /app/seed-vc/inference.py")
