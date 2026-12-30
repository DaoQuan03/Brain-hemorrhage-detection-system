# Dockerfile đóng gói PBL6 ICH AI Server (hỗ trợ cả CPU và GPU NVIDIA)
# Build CPU:
#   docker build -f deploy/Dockerfile -t pbl6-ich-ai:cpu .
# Build GPU (CUDA 12.1):
#   docker build -f deploy/Dockerfile --build-arg BASE_IMAGE=pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime -t pbl6-ich-ai:gpu .

ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Thư viện hệ thống tối thiểu cho OpenCV headless
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/requirements.txt

COPY ai_server /app/ai_server

# File trọng số .pt được mount từ bên ngoài qua volume (/app/weights)
# giúp thay thế phiên bản model mới mà không cần build lại Docker image
RUN mkdir -p /app/weights

EXPOSE 8000

ENV AI_HOST=0.0.0.0 \
    AI_PORT=8000 \
    MODEL_ARCH=ich_ensemble_v2 \
    MODEL_PATH=/app/weights/rsna_ich_full512_ens_deploy.pt

CMD ["uvicorn", "ai_server.main:app", "--host", "0.0.0.0", "--port", "8000"]
