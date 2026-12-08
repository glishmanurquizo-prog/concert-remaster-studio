"""Logging setup with mandatory secret redaction (ADR-07)."""

from __future__ import annotations

import logging

from core.vsr_cloud.kill_switch import redact_secrets


class SecretRedactingFilter(logging.Filter):
    """Redacts Modal, HuggingFace, RunPod, and Google OAuth credentials from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: redact_secrets(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(a) if isinstance(a, str) else a for a in record.args
                )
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
