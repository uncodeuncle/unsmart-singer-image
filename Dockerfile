FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_CACHE=/app/seed-vc/checkpoints/hf_cache \
    TRANSFORMERS_CACHE=/app/seed-vc/checkpoints/hf_cache \
    TORCH_HOME=/app/cache/torch \
    SEP_MODEL_DIR=/app/sep_models

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg git libsndfile1 ca-certificates curl build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN git clone --depth 1 https://github.com/Plachtaa/seed-vc.git /app/seed-vc

RUN pip install --upgrade pip && pip install \
    fastapi==0.115.6 \
    uvicorn==0.34.0 \
    python-multipart==0.0.20 \
    scipy==1.13.1 \
    librosa==0.10.2 \
    huggingface-hub>=0.28.1 \
    munch==4.0.0 \
    einops==0.8.0 \
    pydub==0.25.1 \
    transformers==4.46.3 \
    accelerate==1.1.1 \
    soundfile==0.12.1 \
    numpy==1.26.4 \
    hydra-core==1.3.2 \
    pyyaml \
    matplotlib==3.9.2 \
    pillow \
    tqdm \
    onnxruntime-gpu==1.19.2 \
    audio-separator==0.24.4

COPY prewarm.py server.py /app/

# Bake all ~1.6 GB singing models directly into the container so FC 3.0 cold start needs zero downloads
RUN python /app/prewarm.py

EXPOSE 9000
CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port ${PORT:-9000} --workers 1"]
