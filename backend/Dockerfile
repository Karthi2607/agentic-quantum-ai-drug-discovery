# â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”
# backend/Dockerfile â€” Phase 1 corrected after self-audit
#
# Base image changed: python:3.11-slim â†’ python:3.10-slim
#
# Why Python 3.10?
#   vina==1.2.7 (see backend/requirements.txt) has pre-built
#   manylinux wheels on PyPI for cp39/cp310/cp312, but no cp311
#   wheel. Using a version/interpreter combo without a matching
#   wheel makes pip fall back to compiling vina from source, which
#   needs Boost + SWIG + a C++ toolchain and fails with
#   "Boost library location was not found" even with
#   build-essential present. Python 3.10 has a matching wheel, so
#   the fast, deterministic binary install path is used instead.
#
#   libboost-all-dev is still installed below as a defense-in-depth
#   fallback (e.g. if this ever runs on an arch/interpreter PyPI
#   doesn't ship a vina wheel for), so a source build succeeds
#   instead of hard-failing.
#
#   Python 3.10 is:
#   - Within the project's requires-python=">=3.10" constraint
#   - Supported until October 2026
#   - Compatible with every other dependency: torch 2.8.0,
#     PyG 2.6.1, deepchem 2.8.0, qiskit 1.2.4, langchain 0.3.x
#
# Other changes vs original Dockerfile:
#   - Added curl, wget, git (Bug 12 â€” healthcheck needs curl)
#   - Added libxrender1, libxext6, libgl1, libglib2.0-0 (Bug 13)
#   - Added libssl-dev, libffi-dev (Bug 13 â€” cryptography)
#   - Added ca-certificates (Bug 13 â€” HTTPS pip installs)
#   - Set ENV PYTHONPATH=/app (Bug 14 â€” absolute imports)
#   - Install torch before requirements (ensures correct wheel sel.)
# â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”â”

FROM python:3.10-slim

# â”€â”€ System packages â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
RUN apt-get update && apt-get install -y --no-install-recommends \
    # Compilation tools (psycopg2-binary, some pip builds)
    build-essential \
    libpq-dev \
    # RDKit rendering
    libxrender1 \
    libxext6 \
    # ML / OpenCV dependencies
    libgl1 \
    libglib2.0-0 \
    # cryptography / python-jose
    libssl-dev \
    libffi-dev \
    # Boost dev headers â€” fallback only. vina==1.2.7 installs from a
    # prebuilt manylinux wheel on cp310/x86_64 (no compilation
    # happens), but if pip ever has to build vina from source
    # (e.g. a different arch/interpreter with no matching wheel),
    # this makes that build succeed instead of failing with
    # "Boost library location was not found".
    libboost-all-dev \
    # Network tools (healthchecks, HTTPS pip downloads)
    curl \
    wget \
    git \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# â”€â”€ Python environment variables â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# PYTHONPATH=/app ensures all absolute imports (from config, agents,
# api, ml_core â€¦) resolve correctly regardless of how the process
# is launched (uvicorn, python -m, arq worker, pytest).
ENV PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# â”€â”€ Install Python dependencies â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Step 1: install CUDA-enabled PyTorch first from the official index.
#         This must happen before requirements.txt so that
#         torch-geometric, deepchem, and captum all detect the
#         already-installed CUDA-enabled torch and download matching wheels.
# ── Install Python dependencies ───────────────────────────────────────────────
# Torch is deliberately installed separately because the project requires
# CUDA support for the NVIDIA RTX 5060 Laptop GPU.
COPY requirements.txt .

RUN echo "torch==2.8.0" > /tmp/torch-constraint.txt && \
    pip install --upgrade pip --no-cache-dir && \
    pip install --no-cache-dir \
        torch==2.8.0 \
        --index-url https://download.pytorch.org/whl/cu128 && \
    python -c "import torch; print('AFTER TORCH INSTALL:', torch.__version__, torch.version.cuda)" && \
    pip install --no-cache-dir \
        torch-geometric==2.6.1 && \
    python -c "import torch; print('AFTER PYG INSTALL:', torch.__version__, torch.version.cuda)" && \
    pip install --no-cache-dir \
        -r requirements.txt \
        --constraint /tmp/torch-constraint.txt && \
    python -c "import torch; print('AFTER REQUIREMENTS:', torch.__version__, torch.version.cuda)" && \
    pip check

# â”€â”€ Copy source code â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
COPY . .

# â”€â”€ Create runtime directories â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
RUN mkdir -p /app/reports /app/checkpoints /app/mlruns /app/data/raw

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

