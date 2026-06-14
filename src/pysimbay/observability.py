from __future__ import annotations

import logging
import os
from threading import Lock

from pysimbay.logging import setup_logging
from pysimbay.metrics import start_metrics_server

_LOCK = Lock()
_CONFIGURED = False

ENABLE_ENV = "PYSIMBAY_OBSERVABILITY"

logger = logging.getLogger(__name__)


def observability_enabled() -> bool:
    """Whether the consumer has opted into metrics/tracing.

    A library should not start an HTTP metrics server or an OTLP exporter
    unless the caller explicitly asks for it. Opt in by setting
    ``PYSIMBAY_OBSERVABILITY`` to a truthy value (1/true/yes/on).
    """
    value = os.environ.get(ENABLE_ENV)
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "on"}


def setup_observability() -> None:
    global _CONFIGURED
    if not observability_enabled():
        return
    configured = setup_logging()
    if configured:
        logger.info(
            "logging configured level=%s pid=%s",
            logging.getLevelName(logging.getLogger().level),
            os.getpid(),
        )

    if _CONFIGURED:
        return

    with _LOCK:
        if _CONFIGURED:
            return
        start_metrics_server()
        try:
            from pysimbay.tracing import setup_tracing
            setup_tracing()
        except Exception:
            logger.warning("tracing setup failed, continuing without traces", exc_info=True)
        _CONFIGURED = True
