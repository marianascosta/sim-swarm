from __future__ import annotations

import functools
import inspect
import logging
import os
import sys
import threading
from contextlib import contextmanager
from collections.abc import Callable
from collections.abc import Iterator
from typing import Any
from urllib.parse import urlparse

from opentelemetry import context as otel_context
from opentelemetry import propagate
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from pysimbay.logging import setup_logging
try:
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
        OTLPSpanExporter as OTLPGrpcSpanExporter,
    )
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
        OTLPSpanExporter as OTLPHttpSpanExporter,
    )
    _OTLP_EXPORTER_IMPORT_ERROR: ImportError | None = None
except ImportError as exc:
    OTLPGrpcSpanExporter = None
    OTLPHttpSpanExporter = None
    _OTLP_EXPORTER_IMPORT_ERROR = exc

OTLP_ENDPOINT_ENV = "PYSIMBAY_OTLP_ENDPOINT"
SERVICE_NAME_ENV = "PYSIMBAY_OTEL_SERVICE_NAME"
OTEL_EXPORTER_OTLP_ENDPOINT_ENV = "OTEL_EXPORTER_OTLP_ENDPOINT"
OTEL_SERVICE_NAME_ENV = "OTEL_SERVICE_NAME"
OTLP_PROTOCOL_ENV = "PYSIMBAY_OTLP_PROTOCOL"
OTEL_EXPORTER_OTLP_PROTOCOL_ENV = "OTEL_EXPORTER_OTLP_PROTOCOL"
OTLP_EXPORT_ENV = "PYSIMBAY_OTLP_EXPORT"
# No default endpoint: a public library must not bake in one org's internal
# observability topology. Set PYSIMBAY_OTLP_ENDPOINT to opt in.
DEFAULT_OTLP_ENDPOINT: str | None = None
DEFAULT_OTLP_PROTOCOL = "http/protobuf"
DEFAULT_SERVICE_NAME = "pysimbay"

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
_LOCK = threading.Lock()
_CONFIGURED = False


def setup_tracing() -> None:
    global _CONFIGURED
    setup_logging()
    if _CONFIGURED:
        logger.debug("PySimbay OpenTelemetry tracing already configured")
        return

    with _LOCK:
        if _CONFIGURED:
            logger.debug("PySimbay OpenTelemetry tracing already configured")
            return

        endpoint = os.environ.get(
            OTLP_ENDPOINT_ENV,
            os.environ.get(OTEL_EXPORTER_OTLP_ENDPOINT_ENV, DEFAULT_OTLP_ENDPOINT),
        )
        service_name = os.environ.get(
            SERVICE_NAME_ENV,
            os.environ.get(OTEL_SERVICE_NAME_ENV, DEFAULT_SERVICE_NAME),
        )
        protocol = os.environ.get(
            OTLP_PROTOCOL_ENV,
            os.environ.get(
                OTEL_EXPORTER_OTLP_PROTOCOL_ENV,
                _default_otlp_protocol(endpoint),
            ),
        )
        _log_tracing_setup(
            "Setting up PySimbay OpenTelemetry tracing "
            "(endpoint=%s, protocol=%s, service_name=%s, pid=%s)",
            endpoint,
            protocol,
            service_name,
            os.getpid(),
        )

        try:
            provider = TracerProvider(
                resource=Resource.create({"service.name": service_name})
            )
            exporter = None
            if _should_export_spans(endpoint):
                exporter = _build_span_exporter(endpoint=endpoint, protocol=protocol)
            if exporter is not None:
                provider.add_span_processor(BatchSpanProcessor(exporter))
                _log_tracing_setup(
                    "tracing health status=healthy exporter=enabled endpoint=%s protocol=%s service_name=%s pid=%s",
                    endpoint,
                    protocol,
                    service_name,
                    os.getpid(),
                )
            else:
                _log_tracing_setup(
                    "Skipping PySimbay OTLP export in this process "
                    "(endpoint=%s is Kubernetes-local)",
                    endpoint,
                )
                _log_tracing_setup(
                    "tracing health status=degraded exporter=disabled endpoint=%s protocol=%s service_name=%s pid=%s",
                    endpoint,
                    protocol,
                    service_name,
                    os.getpid(),
                )
            trace.set_tracer_provider(provider)
            _CONFIGURED = True

            _log_tracing_setup("PySimbay OpenTelemetry tracing provider installed")
        except Exception:
            logger.exception("Failed to set up PySimbay OpenTelemetry tracing")
            print(
                "[pysimbay.tracing] Failed to set up OpenTelemetry tracing",
                file=sys.stderr,
                flush=True,
            )
            raise


def _build_span_exporter(endpoint: str, protocol: str) -> Any | None:
    if _OTLP_EXPORTER_IMPORT_ERROR is not None:
        _log_tracing_setup(
            "Skipping PySimbay OTLP export because exporter package is missing: %s",
            _OTLP_EXPORTER_IMPORT_ERROR,
        )
        return None

    normalized_protocol = protocol.strip().lower()
    if normalized_protocol in {"http/protobuf", "http"}:
        return OTLPHttpSpanExporter(endpoint=_http_trace_endpoint(endpoint))

    if normalized_protocol == "grpc":
        return OTLPGrpcSpanExporter(
            endpoint=endpoint,
            insecure=_uses_plaintext_otlp(endpoint),
        )

    raise ValueError(f"Unsupported OTLP protocol: {protocol!r}")


def _should_export_spans(endpoint: str | None) -> bool:
    export_override = os.environ.get(OTLP_EXPORT_ENV)
    if export_override is not None:
        return export_override.strip().lower() not in {"0", "false", "no", "off"}

    # No endpoint configured: export disabled (the library default).
    if not endpoint:
        return False

    if _is_kubernetes_service_endpoint(endpoint) and not _running_in_kubernetes():
        return False

    return True


def _is_kubernetes_service_endpoint(endpoint: str) -> bool:
    host = urlparse(endpoint).hostname or endpoint.split(":", 1)[0]
    return host.endswith(".svc.cluster.local") or ".svc." in host


def _running_in_kubernetes() -> bool:
    return bool(os.environ.get("KUBERNETES_SERVICE_HOST"))


def _default_otlp_protocol(endpoint: str | None) -> str:
    if endpoint and (endpoint.endswith(":4317") or ":4317/" in endpoint):
        return "grpc"
    return DEFAULT_OTLP_PROTOCOL


def _http_trace_endpoint(endpoint: str) -> str:
    return endpoint.rstrip("/") + "/v1/traces"


def _uses_plaintext_otlp(endpoint: str) -> bool:
    return not endpoint.startswith("https://")


def flush_tracing() -> None:
    provider = trace.get_tracer_provider()
    force_flush = getattr(provider, "force_flush", None)

    try:
        if force_flush:
            _log_tracing_setup("Flushing PySimbay OpenTelemetry traces")
            force_flush(timeout_millis=5000)
            _log_tracing_setup(
                "tracing health status=healthy flush=completed provider=%s pid=%s",
                type(provider).__name__,
                os.getpid(),
            )
    except Exception:
        logger.exception("Failed to flush PySimbay OpenTelemetry tracing")
        _log_tracing_setup(
            "tracing health status=unhealthy flush=failed provider=%s pid=%s",
            type(provider).__name__,
            os.getpid(),
        )
        print(
            "[pysimbay.tracing] Failed to flush OpenTelemetry tracing",
            file=sys.stderr,
            flush=True,
        )


def _log_tracing_setup(message: str, *args: Any) -> None:
    formatted = message % args if args else message
    logger.info(formatted)
    print(f"[pysimbay.tracing] {formatted}", file=sys.stderr, flush=True)


def inject_trace_context() -> dict[str, str]:
    carrier: dict[str, str] = {}
    propagate.inject(carrier)
    return carrier


@contextmanager
def attach_trace_context(carrier: dict[str, str] | None) -> Iterator[None]:
    if not carrier:
        yield
        return

    token = otel_context.attach(propagate.extract(carrier))
    try:
        yield
    finally:
        otel_context.detach(token)


@contextmanager
def start_trace_span(
    name: str,
    attributes: dict[str, Any] | None = None,
    carrier: dict[str, str] | None = None,
) -> Iterator[dict[str, str]]:
    with attach_trace_context(carrier):
        tracer = trace.get_tracer(__name__)
        with tracer.start_as_current_span(name, attributes=attributes):
            yield inject_trace_context()


def start_attached_trace_span(
    name: str,
    attributes: dict[str, Any] | None = None,
    carrier: dict[str, str] | None = None,
) -> tuple[Any, Any, dict[str, str]]:
    parent_context = propagate.extract(carrier) if carrier else None
    tracer = trace.get_tracer(__name__)
    span = tracer.start_span(name, context=parent_context, attributes=attributes)
    token = otel_context.attach(trace.set_span_in_context(span))
    return span, token, inject_trace_context()


def end_attached_trace_span(span: Any | None, token: Any | None) -> None:
    try:
        if span is not None:
            span.end()
    finally:
        if token is not None:
            otel_context.detach(token)


def trace_methods(cls: type[Any]) -> type[Any]:
    # Opt-in: wrapping every method with an OTel span is overhead the consumer
    # should choose to pay. Without PYSIMBAY_OBSERVABILITY set, leave the class
    # untouched. Each wrapped method costs a span-context check per call; see
    # _trace_function.
    from pysimbay.observability import observability_enabled

    if not observability_enabled():
        return cls
    for name, value in list(cls.__dict__.items()):
        if name.startswith("__") and name != "__init__":
            continue
        if isinstance(value, staticmethod):
            setattr(cls, name, staticmethod(_trace_function(cls, name, value.__func__)))
        elif isinstance(value, classmethod):
            setattr(cls, name, classmethod(_trace_function(cls, name, value.__func__)))
        elif isinstance(value, property):
            setattr(cls, name, _trace_property(cls, name, value))
        elif inspect.isfunction(value):
            setattr(cls, name, _trace_function(cls, name, value))
    return cls


def _trace_function(
    cls: type[Any],
    name: str,
    function: Callable[..., Any],
) -> Callable[..., Any]:
    if getattr(function, "__pysimbay_traced__", False):
        return function

    span_name = f"{cls.__qualname__}.{name}"
    attributes = {
        "code.namespace": cls.__module__,
        "code.function": name,
        "pysimbay.class": cls.__qualname__,
        "pysimbay.method": name,
    }

    @functools.wraps(function)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        span_context = trace.get_current_span().get_span_context()
        if not getattr(span_context, "is_valid", False):
            return function(*args, **kwargs)

        tracer = trace.get_tracer(cls.__module__)
        with tracer.start_as_current_span(span_name, attributes=attributes):
            return function(*args, **kwargs)

    wrapped.__pysimbay_traced__ = True
    return wrapped


def _trace_property(
    cls: type[Any],
    name: str,
    prop: property,
) -> property:
    return property(
        _trace_function(cls, name, prop.fget) if prop.fget else None,
        _trace_function(cls, f"{name}.setter", prop.fset) if prop.fset else None,
        _trace_function(cls, f"{name}.deleter", prop.fdel) if prop.fdel else None,
        prop.__doc__,
    )
