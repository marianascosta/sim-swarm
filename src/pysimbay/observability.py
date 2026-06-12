from __future__ import annotations

import logging
import os
from threading import Lock

from pysimbay.logging import setup_logging
from pysimbay.metrics import start_metrics_server

_LOCK = Lock()
_CONFIGURED = False

logger = logging.getLogger(__name__)


def setup_observability() -> None:
    global _CONFIGURED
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
