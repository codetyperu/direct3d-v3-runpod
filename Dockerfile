# Optimized RunPod Serverless worker for DreamTechAI/Direct3D-V3 (1536^3) + VecShape
# Built specifically for NVIDIA RTX 5090 (Blackwell sm_120, CUDA 12.8, Python 3.12)
FROM nvidia/cuda:12.8.0-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    CUDA_HOME=/usr/local/cuda \
    FORCE_CUDA=1 \
    TORCH_CUDA_ARCH_LIST="12.0" \
    MAX_JOBS=2 \
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    HF_XET_HIGH_PERFORMANCE=1 \
    DINOV3_LOCAL_DIR="/opt/models/dinov3-vith16plus" \
    DINOV2_LOCAL_DIR="/opt/models/dinov2-large"

# System packages (headless OpenGL/EGL, build toolchain, Ubuntu 24.04 Python 3.12)
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-dev \
    python3-pip \
    git \
    git-lfs \
    wget \
    curl \
    build-essential \
    ninja-build \
    cmake \
    pkg-config \
    libjpeg-turbo8-dev \
    libpng-dev \
    libgl1 \
    libglib2.0-0 \
    libegl1 \
    libgles2 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3 /usr/bin/python

RUN python3 -m pip install --ignore-installed --upgrade pip "setuptools>=77.0.3" wheel packaging ninja psutil pybind11

# PyTorch 2.8.0 with native CUDA 12.8 (Blackwell sm_120) support
RUN python3 -m pip install \
    torch==2.8.0 torchvision==0.23.0 \
    --index-url https://download.pytorch.org/whl/cu128

# Core Python dependencies for Direct3D-V3 + VecShape + CuMesh + RunPod Serverless
RUN python3 -m pip install \
    "numpy==1.26.4" \
    "opencv-python-headless<4.12" \
    pillow \
    scipy \
    "scikit-image>=0.22,<0.27" \
    "trimesh>=4.5" \
    pyfqmr \
    "transformers>=4.57.0,<5.0.0" \
    "accelerate>=1.0.0,<2.0.0" \
    "huggingface_hub>=0.34.0,<1.0.0" \
    safetensors \
    hf_transfer \
    "timm>=1.0" \
    "kornia>=0.7" \
    "einops>=0.8" \
    tqdm \
    xatlas \
    runpod \
    boto3 \
    requests

# Prebuilt FlashAttention 2.8.3 wheel matching PyTorch 2.8 cu128 cp312 (zero source compile)
RUN ABI=$(python3 -c "import torch; print('TRUE' if torch._C._GLIBCXX_USE_CXX11_ABI else 'FALSE')") \
    && echo "Installing prebuilt flash-attn 2.8.3 for torch 2.8 cu12 cp312 cxx11abi=${ABI}" \
    && python3 -m pip install --no-deps \
       "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.8cxx11abi${ABI}-cp312-cp312-linux_x86_64.whl"

# Clone Direct3D-V3, VecShape, and GitHub Eigen mirror (avoids gitlab.com blocks)
WORKDIR /opt
RUN git clone --depth 1 https://github.com/DreamTechAI/Direct3D-V3.git /opt/Direct3D-V3 \
    && git clone --depth 1 https://github.com/DreamTechAI/VecShape.git /opt/VecShape \
    && python3 -m pip install --no-deps /opt/VecShape \
    && git clone --depth 1 https://github.com/sailfishos-mirror/eigen.git /opt/eigen

# Compile Direct3D-V3 CUDA extensions + nvdiffrast + CuMesh for RTX 5090 (sm_120)
RUN MAX_JOBS=2 python3 -m pip install --no-build-isolation /opt/Direct3D-V3/third_party/voxelization \
    && MAX_JOBS=2 python3 -m pip install --no-build-isolation /opt/Direct3D-V3/third_party/fill_holes \
    && mkdir -p /tmp/extensions \
    && git clone --depth 1 -b v0.4.0 https://github.com/NVlabs/nvdiffrast.git /tmp/extensions/nvdiffrast \
    && MAX_JOBS=2 python3 -m pip install --no-build-isolation /tmp/extensions/nvdiffrast \
    && git clone --depth 1 https://github.com/JeffreyXiang/CuMesh.git /tmp/extensions/CuMesh \
    && rm -rf /tmp/extensions/CuMesh/third_party/cubvh \
    && git clone --depth 1 -b trellis.2 https://github.com/JeffreyXiang/cubvh.git /tmp/extensions/CuMesh/third_party/cubvh \
    && rm -rf /tmp/extensions/CuMesh/third_party/cubvh/third_party/eigen \
    && cp -r /opt/eigen /tmp/extensions/CuMesh/third_party/cubvh/third_party/eigen \
    && MAX_JOBS=2 python3 -m pip install --no-build-isolation /tmp/extensions/CuMesh \
    && rm -rf /tmp/extensions /opt/eigen

ENV PYTHONPATH="/opt/Direct3D-V3:/opt/VecShape"

# Bake fp16 DINOv3-ViTH16plus + fp16 DINOv2-Large into image (zero gated-repo / network fetch at runtime)
RUN mkdir -p /opt/models \
    && python3 -c "import torch; from transformers import DINOv3ViTModel, AutoModel; \
        m3 = DINOv3ViTModel.from_pretrained('bschooled/dinov3-vith16plus-pretrain-lvd1689m', torch_dtype=torch.float16); \
        m3.save_pretrained('/opt/models/dinov3-vith16plus', safe_serialization=True); \
        DINOv3ViTModel.from_pretrained('/opt/models/dinov3-vith16plus', local_files_only=True); \
        m2 = AutoModel.from_pretrained('facebook/dinov2-large', torch_dtype=torch.float16); \
        m2.save_pretrained('/opt/models/dinov2-large', safe_serialization=True); \
        AutoModel.from_pretrained('/opt/models/dinov2-large', local_files_only=True); \
        print('Baked DINOv3-ViTH16plus and DINOv2-Large ok')" \
    && rm -rf /root/.cache/huggingface

WORKDIR /opt/Direct3D-V3
COPY handler.py /opt/Direct3D-V3/handler.py

CMD ["python3", "-u", "/opt/Direct3D-V3/handler.py"]
