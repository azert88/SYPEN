"""Keep API keys out of the access log: the live streams (EventSource cannot send headers) take `?key=` in the URL, and
uvicorn's access log prints the full request line. The filter blanks the value; the key never reaches a log file."""
from __future__ import annotations

import copy
import logging
import re

import uvicorn.config

SECRET_PARAM = re.compile(r"([?&](?:key|api_key|token)=)[^&\s\"']*", re.IGNORECASE)


def redact(text: str) -> str:
    return SECRET_PARAM.sub(r"\1***", text)


class RedactKey(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple):
            record.args = tuple(redact(a) if isinstance(a, str) else a for a in record.args)
        if isinstance(record.msg, str):
            record.msg = redact(record.msg)
        return True


def log_config() -> dict:
    """uvicorn's own logging configuration with the redacting filter on its access log."""
    cfg = copy.deepcopy(uvicorn.config.LOGGING_CONFIG)
    cfg.setdefault("filters", {})["redact_key"] = {"()": f"{__name__}.RedactKey"}
    cfg["handlers"]["access"]["filters"] = ["redact_key"]
    return cfg
