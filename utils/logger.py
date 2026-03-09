"""
Centralized logging configuration for the Job Application Agent.

Every module should use:
    from utils.logger import get_logger
    logger = get_logger(__name__)

This gives structured, consistent logging across the entire system.
"""

import logging
import sys
import os


def get_logger(name: str) -> logging.Logger:
    """
    Create a logger with consistent formatting.

    Args:
        name: Module name (typically __name__)

    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)

    # Avoid adding handlers multiple times
    if not logger.handlers:
        level = os.getenv("LOG_LEVEL", "INFO").upper()
        logger.setLevel(getattr(logging, level, logging.INFO))

        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(getattr(logging, level, logging.INFO))

        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger
