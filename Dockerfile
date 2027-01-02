# EchoMind 智能客服系统 — Docker 多阶段构建
# 目标：生产镜像尽量精简，开发镜像包含调试工具

# ── 阶段 1：基础环境 ──────────────────────────────────────────────────────────
FROM python:3.12-slim-bookworm AS base

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app

# curl 用于健康检查
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ── 阶段 2：安装 Python 依赖 ──────────────────────────────────────────────────
FROM base AS dependencies

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# Chroma verifies the downloaded archive before loading the ONNX model.
RUN python -c "from chromadb.utils.embedding_functions import DefaultEmbeddingFunction; DefaultEmbeddingFunction()(['warmup'])"

FROM scratch AS sources
COPY api/ /app/api/
COPY echomind/ /app/echomind/
COPY skills/ /app/skills/
COPY fixtures/retrieval_regression.json /app/fixtures/
COPY fixtures/shipping.json /app/fixtures/

# ── 阶段 3：开发镜像 ──────────────────────────────────────────────────────────
FROM dependencies AS development

COPY requirements-dev.txt pyproject.toml ./
RUN pip install -r requirements-dev.txt && pip check
COPY --from=sources /app/ ./
COPY scripts/ ./scripts/
COPY benchmarks/ ./benchmarks/
COPY fixtures/ ./fixtures/
COPY tests/ ./tests/
COPY docs/evidence/ ./docs/evidence/

RUN mkdir -p /app/data/chroma /app/logs /app/config /app/tests && \
    chown -R 1000:1000 /app/data /app/logs

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]

FROM development AS test
CMD ["python", "-m", "pytest", "-q"]

# ── 阶段 4：生产镜像 ──────────────────────────────────────────────────────────
FROM base AS runtime

# 非 root 用户运行。先创建用户，后续 COPY 直接带 owner，避免 chown -R 复制出额外大层。
RUN useradd -m -u 1000 echomind

# 从依赖阶段复制已安装的包
COPY --from=dependencies /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=dependencies /usr/local/bin /usr/local/bin
# 复制预下载的 ONNX 模型缓存
COPY --from=dependencies --chown=echomind:echomind /root/.cache/chroma /home/echomind/.cache/chroma

# 复制应用代码
COPY --from=sources --chown=echomind:echomind /app/ ./
COPY --chown=echomind:echomind scripts/__init__.py scripts/reindex_knowledge.py ./scripts/

# 创建必要目录，只调整运行期需要写入的目录权限，避免递归 chown 整个应用。
RUN mkdir -p /app/data/chroma /app/logs /app/config && \
    chown echomind:echomind /app/data /app/data/chroma /app/logs /app/config
USER echomind

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/ready || exit 1

CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]

# Opt-in CPU ranking image. Model weights stay in a read-only host mount.
FROM runtime AS ranking
USER root
COPY requirements/reranker.txt ./requirements/
RUN python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 && \
    python -m pip install -r requirements/reranker.txt && python -m pip check
ENV OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
USER echomind

# Keep ordinary docker build and the base Compose stack on the small image.
FROM runtime AS production
