# Unified RunPod Serverless L40S Worker:
#   - v2 Scene (DA3METRIC-LARGE + GeoCalib + SAM 2.1 + KeypointRCNN) in /opt/venv-v2
#   - ML-SHARP + Difix3D+ (nvidia/difix_ref) in /opt/venv-sharp
# Both venvs share base PyTorch 2.6 + CUDA 12.4 via --system-site-packages (zero torch duplication, zero version conflicts).
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

LABEL org.opencontainers.image.source="https://github.com/Neonserg/igenai-l40s-worker"
LABEL org.opencontainers.image.description="Unified RunPod Serverless L40S worker for v2 Scene, ML-SHARP, and Difix3D+"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_NO_CACHE=1 \
    UV_LINK_MODE=copy

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        curl \
        ffmpeg \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast dependency resolution
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# 1. System Python: RunPod SDK + HTTP client for handler.py
RUN uv pip install --system "runpod>=1.7.0" "requests>=2.31.0" "psutil>=5.9.0"

# 2. Clone upstream model repositories (code only, weights live on /runpod-volume)
RUN mkdir -p /app/vendor \
    && git clone --depth 1 https://github.com/cvg/GeoCalib.git /app/vendor/GeoCalib \
    && git clone --depth 1 https://github.com/ByteDance-Seed/Depth-Anything-3.git /app/vendor/Depth-Anything-3 \
    && git clone --depth 1 https://github.com/apple/ml-sharp.git /app/vendor/ml-sharp \
    && git clone --depth 1 https://github.com/nv-tlabs/Difix3D.git /app/vendor/Difix3D \
    && rm -rf /app/vendor/*/.git

# 3. Venv 1 (/opt/venv-v2): v2 Scene (pinned to exact tested versions from bench/.venv compatible with PyTorch 2.6)
RUN uv venv /opt/venv-v2 --system-site-packages --python /opt/conda/bin/python \
    && uv pip install --python /opt/venv-v2/bin/python \
        "transformers==5.27.1" \
        "huggingface-hub==2.7.0" \
        "safetensors>=0.4.5" \
        "opencv-python-headless>=4.10.0" \
        "scipy>=1.13.0" \
        "timm>=1.0.0" \
        "kornia>=0.7.3" \
        "omegaconf>=2.3.0" \
        "addict>=2.4.0" \
        "einops>=0.8.0" \
        "matplotlib>=3.8.0" \
        "pyyaml>=6.0" \
    && rm -rf /opt/venv-v2/lib/python*/site-packages/torch /opt/venv-v2/lib/python*/site-packages/torchvision

# 4. Venv 2 (/opt/venv-sharp): ML-SHARP + Difix3D+ (Difix3D pins diffusers==0.25.1 + transformers==4.38.2 + peft==0.9.0)
RUN uv venv /opt/venv-sharp --system-site-packages --python /opt/conda/bin/python \
    && uv pip install --python /opt/venv-sharp/bin/python \
        "diffusers==0.25.1" \
        "transformers==4.38.2" \
        "peft==0.9.0" \
        "huggingface-hub==0.25.1" \
        "accelerate>=0.27.0" \
        "safetensors>=0.4.5" \
        "scipy>=1.13.0" \
        "timm>=1.0.0" \
        "einops>=0.8.0" \
        "plyfile>=1.0.3" \
        "pillow-heif>=0.18.0" \
        "imageio[ffmpeg]>=2.34.0" \
        "click>=8.1.0" \
        "matplotlib>=3.8.0" \
        "sentencepiece>=0.2.0" \
        "protobuf>=4.25.0" \
        "tokenizers==0.15.2" \
    && uv pip install --python /opt/venv-sharp/bin/python --no-deps /app/vendor/ml-sharp \
    && rm -rf /opt/venv-sharp/lib/python*/site-packages/torch /opt/venv-sharp/lib/python*/site-packages/torchvision

# Quick build-time import sanity check for both venvs (including GeoCalib, DA3, SAM 2.1, SHARP, Difix3D)
RUN /opt/venv-v2/bin/python -c "import sys; sys.path[:0]=['/app/vendor/GeoCalib','/app/vendor/Depth-Anything-3/src']; import torch, torchvision, cv2, kornia, timm, transformers; from transformers import Sam2Model, Sam2Processor; from geocalib import GeoCalib; from depth_anything_3.cfg import load_config; print('venv-v2 OK:', torch.__version__, transformers.__version__)" \
    && /opt/venv-sharp/bin/python -c "import sys; sys.path.insert(0,'/app/vendor/Difix3D/src'); import torch, diffusers, transformers, peft, sharp; import diffusers.loaders; diffusers.loaders.FromOriginalVAEMixin = getattr(diffusers.loaders, 'FromOriginalVAEMixin', diffusers.loaders.FromOriginalModelMixin); from pipeline_difix import DifixPipeline; from sharp.cli.predict import predict_image; print('venv-sharp OK:', torch.__version__, diffusers.__version__, transformers.__version__)"

# 5. Copy worker code
COPY algorithms/ /app/algorithms/
COPY worker_v2.py worker_sharp_difix.py handler.py /app/

CMD ["/opt/conda/bin/python", "-u", "/app/handler.py"]
