"""Build-time weight prewarmer for Aliyun FC 3.0 Serverless GPU Singing Container.

Downloads all required Seed-VC (F0 44kHz singing) + UVR MDX-Net separation weights
into the exact cache directories used by `inference.py` and `hf_utils.py`, so
cold starts on Aliyun FC 3.0 run 100% offline with zero network downloads.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.chdir("/app/seed-vc")
os.environ["HF_HUB_CACHE"] = "/app/seed-vc/checkpoints/hf_cache"
sys.path.insert(0, "/app/seed-vc")

from hf_utils import load_custom_model_from_hf  # noqa: E402
from transformers import AutoFeatureExtractor, WhisperModel  # noqa: E402
from modules.bigvgan import bigvgan  # noqa: E402
from audio_separator.separator import Separator  # noqa: E402


def main() -> None:
    Path("/app/seed-vc/checkpoints/hf_cache").mkdir(parents=True, exist_ok=True)
    sep_dir = os.environ.get("SEP_MODEL_DIR", "/app/sep_models")
    Path(sep_dir).mkdir(parents=True, exist_ok=True)

    print("[prewarm] Verifying inference.py imports...")
    import inference  # noqa: F401

    print("[prewarm] Downloading Seed-VC F0 44kHz checkpoint & config via hf_utils...")
    load_custom_model_from_hf(
        "Plachta/Seed-VC",
        "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth",
        "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml",
    )

    print("[prewarm] Downloading RMVPE & CAMPPlus via hf_utils...")
    load_custom_model_from_hf("lj1995/VoiceConversionWebUI", "rmvpe.pt", None)
    load_custom_model_from_hf("funasr/campplus", "campplus_cn_common.bin", None)

    print("[prewarm] Downloading Whisper-Small & BigVGAN v2 44kHz into HF_HUB_CACHE...")
    AutoFeatureExtractor.from_pretrained("openai/whisper-small")
    WhisperModel.from_pretrained("openai/whisper-small")
    bigvgan.BigVGAN.from_pretrained("nvidia/bigvgan_v2_44khz_128band_512x", use_cuda_kernel=False)

    print("[prewarm] Downloading UVR-MDX-NET-Inst_HQ_3.onnx vocal separator...")
    sep = Separator(model_file_dir=sep_dir, output_format="WAV")
    sep.load_model(model_filename="UVR-MDX-NET-Inst_HQ_3.onnx")
    print("[prewarm] All singing & separation weights baked successfully.")


if __name__ == "__main__":
    main()
