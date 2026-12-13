"""
One rotating, redacted log file for the whole app.

    handler = configure_logging(log_file)

* RotatingFileHandler: LOG_MAX_BYTES per file, LOG_BACKUPS old files kept.
* RedactionFilter scrubs API keys, tokens, passwords, connection-string
  credentials and e-mail addresses from every record before it is written.
* Line format "time - LEVEL - message" matches the admin log viewer's parser.
"""

import logging
import re
from logging.handlers import RotatingFileHandler

LOG_MAX_BYTES = 2 * 1024 * 1024
LOG_BACKUPS = 5
FORMAT = '%(asctime)s - %(levelname)s - %(name)s: %(message)s'
LOGGER_NAMES = ('feynml', 'webapp', 'engine', 'werkzeug')

_PATTERNS = [
    (re.compile(r'(?i)\b(api[_-]?key|secret[_-]?key|secret|token|passw(?:or)?d|pwd|authorization|cookie)'
                r'(["\']?\s*[:=]\s*["\']?)([^\s"\',;&]{3,})'), r'\1\2[REDACTED]'),
    (re.compile(r'(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}'), 'Bearer [REDACTED]'),
    (re.compile(r'\b(?:sk|gsk|pk|rk)[-_][A-Za-z0-9_-]{16,}\b'), '[REDACTED]'),
    (re.compile(r'\bAIza[0-9A-Za-z_-]{30,}\b'), '[REDACTED]'),
    (re.compile(r'\bAKIA[0-9A-Z]{16}\b'), '[REDACTED]'),
    (re.compile(r'\bgh[pousr]_[A-Za-z0-9]{30,}\b'), '[REDACTED]'),
    (re.compile(r'(?i)\b([a-z][a-z0-9+.-]*://)[^\s:/@]+:[^\s@/]+@'), r'\1[REDACTED]@'),
    (re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b'), '[EMAIL]'),
]


def redact(text):
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text


class RedactionFilter(logging.Filter):
    def filter(self, record):
        try:
            message = record.getMessage()
        except Exception:
            message = str(record.msg)
        cleaned = redact(message)
        if record.exc_info and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = redact(record.exc_text)
        record.msg, record.args = cleaned, None
        return True


def configure_logging(log_file, level=logging.INFO, extra_loggers=()):
    """Attach one shared rotating handler; safe to call more than once."""
    for name in LOGGER_NAMES + tuple(extra_loggers):
        for handler in logging.getLogger(name).handlers:
            if getattr(handler, '_feynml_shared', False):
                return handler
    handler = RotatingFileHandler(log_file, maxBytes=LOG_MAX_BYTES, backupCount=LOG_BACKUPS,
                                  encoding='utf-8', delay=True)
    handler._feynml_shared = True
    handler.setFormatter(logging.Formatter(FORMAT))
    handler.addFilter(RedactionFilter())
    for name in LOGGER_NAMES + tuple(extra_loggers):
        logger = logging.getLogger(name)
        logger.addHandler(handler)
        if logger.level == logging.NOTSET or logger.level > level:
            logger.setLevel(level)
    return handler


def tail(log_file, lines=200):
    """Last lines of the log, redacted again in case older files predate the filter."""
    try:
        with open(log_file, encoding='utf-8', errors='replace') as handle:
            return [redact(line.rstrip('\n')) for line in handle.readlines()[-lines:]]
    except OSError:
        return []
