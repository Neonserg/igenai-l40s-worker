# Unified RunPod Serverless L40S Worker:
#   - v2 Scene (DA3METRIC-LARGE + GeoCalib + SAM 2.1 + KeypointRCNN) in /opt/venv-v2
#   - ML-SHARP + Difix3D+ (nvidia/difix_ref) in /opt/venv-sharp
# Both venvs share base PyTorch 2.6 + CUDA 12.4 via --system-site-packages (standard pip respects system torch!).
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel

LABEL org.opencontainers.image.source="https://github.com/Neonserg/igenai-l40s-worker"
LABEL org.opencontainers.image.description="Unified RunPod Serverless L40S worker for v2 Scene, ML-SHARP, and Difix3D+"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        curl \
        ffmpeg \
        ninja-build \
        build-essential \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1. System Python: RunPod SDK + HTTP client for handler.py
RUN pip install --no-cache-dir "runpod>=1.7.0" "requests>=2.31.0" "psutil>=5.9.0"

# 2. Clone upstream model repositories (code only, weights live on /runpod-volume)
RUN mkdir -p /app/vendor \
    && git clone --depth 1 https://github.com/cvg/GeoCalib.git /app/vendor/GeoCalib \
    && git clone --depth 1 https://github.com/ByteDance-Seed/Depth-Anything-3.git /app/vendor/Depth-Anything-3 \
    && git clone --depth 1 https://github.com/apple/ml-sharp.git /app/vendor/ml-sharp \
    && git clone --depth 1 https://github.com/nv-tlabs/Difix3D.git /app/vendor/Difix3D \
    && rm -rf /app/vendor/*/.git

# 3. Venv 1 (/opt/venv-v2): v2 Scene (standard pip respects system torch 2.6 + torchvision 0.21!)
RUN /opt/conda/bin/python -m venv --system-site-packages /opt/venv-v2 \
    && /opt/venv-v2/bin/pip install --no-cache-dir \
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
        "plyfile>=1.0.3" \
        "imageio[ffmpeg]>=2.34.0" \
    && TORCH_CUDA_ARCH_LIST="8.9" MAX_JOBS=4 /opt/venv-v2/bin/pip install --no-cache-dir --no-build-isolation "gsplat==1.5.3"

# 4. Venv 2 (/opt/venv-sharp): ML-SHARP + Difix3D+ (Difix3D pins diffusers==0.25.1 + transformers==4.38.2 + peft==0.9.0)
RUN /opt/conda/bin/python -m venv --system-site-packages /opt/venv-sharp \
    && /opt/venv-sharp/bin/pip install --no-cache-dir \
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
    && /opt/venv-sharp/bin/pip install --no-cache-dir --no-deps /app/vendor/ml-sharp

# Build-time import & metadata sanity check for BOTH venvs
RUN /opt/venv-v2/bin/python -c "import sys, importlib.metadata; sys.path[:0]=['/app/vendor/GeoCalib','/app/vendor/Depth-Anything-3/src']; import torch, torchvision, cv2, kornia, timm, transformers, gsplat, plyfile; from transformers import Sam2Model, Sam2Processor; from geocalib import GeoCalib; from depth_anything_3.cfg import load_config; print('venv-v2 OK:', torch.__version__, importlib.metadata.version('torch'), transformers.__version__, 'gsplat:', gsplat.__version__)" \
    && /opt/venv-sharp/bin/python -c "import sys, importlib.metadata; sys.path.insert(0,'/app/vendor/Difix3D/src'); import torch, diffusers, transformers, peft, sharp; from pipeline_difix import DifixPipeline; from sharp.models import PredictorParams, create_predictor; from sharp.utils import io as sharp_io; from sharp.utils.gaussians import save_ply, unproject_gaussians; print('venv-sharp OK:', torch.__version__, importlib.metadata.version('torch'), diffusers.__version__, transformers.__version__)"

# 4b. Add AnySplat (feed-forward multi-view 3DGS) as a cached layer AFTER gsplat compile
RUN git clone --depth 1 https://github.com/InternRobotics/AnySplat.git /app/vendor/AnySplat \
    && rm -rf /app/vendor/AnySplat/.git \
    && /opt/venv-v2/bin/pip install --no-cache-dir \
        "dacite>=1.8.0" \
        "jaxtyping>=0.2.28" \
        "beartype>=0.18.0" \
        "e3nn>=0.5.1" \
        "scikit-image>=0.22.0" \
        "colorspacious>=1.1.2" \
        "colorama>=0.4.6" \
        "tabulate>=0.9.0" \
        "hydra-core>=1.3.2" \
        "lpips>=0.1.4"

# 4c. Add VGGT-1B (facebookresearch/vggt) + pycolmap (360° loop-closing BA) as cached layer
RUN git clone --depth 1 https://github.com/facebookresearch/vggt.git /app/vendor/vggt \
    && rm -rf /app/vendor/vggt/.git \
    && /opt/venv-v2/bin/pip install --no-cache-dir "pycolmap>=3.10.0"

# 5. Copy worker code
COPY algorithms/ /app/algorithms/
COPY worker_v2.py worker_sharp_difix.py handler.py /app/

# Verify AnySplat, VGGT, and pycolmap import cleanly at build time
RUN /opt/venv-v2/bin/python -c "import sys; sys.path.insert(0,'/app/algorithms'); import anysplat_pipeline as asp; asp._install_shims(); sys.path.insert(0,'/app/vendor/AnySplat'); from src.model.model.anysplat import AnySplat; from src.utils.image import process_image; sys.path.insert(0,'/app/vendor/vggt'); from vggt.models.vggt import VGGT; import pycolmap; print('AnySplat + VGGT + pycolmap OK!', getattr(pycolmap, '__version__', 'installed'), hasattr(pycolmap, 'incremental_mapping'))"

CMD ["/opt/conda/bin/python", "-u", "/app/handler.py"]
