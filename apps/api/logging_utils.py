"""Logging setup with mandatory secret redaction (ADR-07)."""

from __future__ import annotations

import logging

from core.vsr_cloud.kill_switch import redact_secrets


class SecretRedactingFilter(logging.Filter):
    """Redacts Modal, HuggingFace, RunPod, and Google OAuth credentials from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact_secrets(record.getMessage())
        record.args = ()
        if record.exc_info:
            record.exc_text = redact_secrets(logging.Formatter().formatException(record.exc_info))
        elif record.exc_text:
            record.exc_text = redact_secrets(record.exc_text)
        if record.stack_info:
            record.stack_info = redact_secrets(record.stack_info)
        return True


def configure_studio_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure root studio logger with secret redaction and clean technical format."""
    logger = logging.getLogger("studio")
    logger.setLevel(level)
    if not any(isinstance(f, SecretRedactingFilter) for f in logger.filters):
        logger.addFilter(SecretRedactingFilter())
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.addFilter(SecretRedactingFilter())
        handler.setFormatter(
            logging.Formatter("[%(asctime)s] [%(levelname)s] %(name)s: %(message)s")
        )
        logger.addHandler(handler)
    return logger
