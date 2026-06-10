ARG BASE_IMAGE=rayproject/ray:2.55.1-py312-cu129
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/serve_app/pysimbay/src:/serve_app:/serve_app/src \
    PYSIMBAY_OTLP_ENDPOINT=http://tempo.observability.svc.cluster.local:4318 \
    PYSIMBAY_OTLP_PROTOCOL=http/protobuf \
    PYSIMBAY_OTEL_SERVICE_NAME=pysimbay \
    OTEL_EXPORTER_OTLP_ENDPOINT=http://tempo.observability.svc.cluster.local:4318 \
    OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf \
    OTEL_SERVICE_NAME=pysimbay \
    MUJOCO_GL=egl \
    PYOPENGL_PLATFORM=egl

USER root

RUN apt-get update && apt-get install -y --no-install-recommends \
    libegl1 \
    libglew2.2 \
    libglfw3 \
    libgl1 \
    libosmesa6 \
    libxext6 \
    libxrender1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /serve_app

RUN python -m pip install --no-cache-dir --upgrade pip

COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip install --no-cache-dir \
    . \
    "matplotlib>=3.10.9,<4.0.0" \
    "open3d>=0.19.0,<0.20.0" \
    "opentelemetry-proto>=1.34.1,<1.35.0" \
    "opentelemetry-exporter-otlp-proto-grpc>=1.34.1,<1.35.0" \
    "opentelemetry-exporter-otlp-proto-http>=1.34.1,<1.35.0" \
    "proto-plus>=1.26,<2.0" \
    "py-spy>=0.4.2,<0.5.0"

RUN python -c "import importlib.util; assert importlib.util.find_spec('pysimbay.tracing')"

RUN mkdir -p saved_plots outputs && chown -R ray /serve_app

USER ray

CMD ["bash"]
