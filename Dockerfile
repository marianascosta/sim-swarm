ARG BASE_IMAGE=rayproject/ray:2.55.1-py310-cu129
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/serve_app/pysimbay/src:/serve_app:/serve_app/src \
    OTEL_EXPORTER_OTLP_ENDPOINT=http://tempo.observability.svc.cluster.local:4318 \
    OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf \
    OTEL_SERVICE_NAME=pysimbay \
    MUJOCO_GL=egl \
    PYOPENGL_PLATFORM=egl \
    UV_SYSTEM_PYTHON=1 \
    UV_NO_CACHE=1

USER root

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
    libegl1 \
    libgl1 \
 && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /serve_app

COPY pyproject.toml uv.lock ./
COPY src ./src

RUN uv sync --frozen --no-dev

# gpustat (+ pynvml) lets Ray's node reporter emit GPU metrics
# (ray_node_gpus_available, ray_node_gpus_utilization, ray_node_gram_*).
# Without it Ray silently skips all GPU node metrics.
RUN uv pip install --system gpustat

USER ray

CMD ["bash"]