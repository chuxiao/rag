# 共享模型运行时镜像；两个入口：embed_app / rerank_app。
#
# Mac containers have no GPU, so torch is installed from the CPU wheel index
# (--index-url https://download.pytorch.org/whl/cpu) and the ~2GB CUDA payload
# is never downloaded. Note: the cpu index ships linux/arm64 wheels only up to
# torch 2.5.1 — that pin is deliberate, not stale.
# Weights are NOT baked into the image: first boot downloads them from the HF
# mirror (HF_ENDPOINT, set by compose) into the /models/hf volume.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/hf \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir "transformers>=4.56,<5" "fastapi>=0.115,<1" "uvicorn>=0.30,<1"

COPY docker/model-svc/embed.py docker/model-svc/rerank.py \
     docker/model-svc/embed_app.py docker/model-svc/rerank_app.py ./

EXPOSE 8001
CMD ["uvicorn", "embed_app:app", "--host", "0.0.0.0", "--port", "8001"]
