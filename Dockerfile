ARG BASE_IMAGE=rayproject/ray:2.55.1-py310-cu129
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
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

# Bake the MuJoCo scene into the image at /serve_app/scene. The scene + meshes
# are ~159 MiB, over Ray's runtime_env working_dir upload limit, so warp
# experiments reference it by absolute path instead of shipping it per run.
COPY demo/scene ./scene

# Install pysimbay's dependencies (mujoco, mujoco-warp, ray, ...) into the SAME
# interpreter the Ray worker process uses (/home/ray/anaconda3, the base image
# python). `uv sync` would create a separate /serve_app/.venv that Ray never
# activates, so mujoco/mujoco-warp would be missing at runtime even though they
# are "installed". --system targets the base interpreter (UV_SYSTEM_PYTHON=1).
RUN uv pip install --system .

# gpustat (+ pynvml) lets Ray's node reporter emit GPU metrics
# (ray_node_gpus_available, ray_node_gpus_utilization, ray_node_gram_*).
# Without it Ray silently skips all GPU node metrics.
RUN uv pip install --system gpustat

USER ray

CMD ["bash"]