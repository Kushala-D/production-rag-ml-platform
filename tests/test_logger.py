
import logging

from src.utils.logger import get_logger


def test_get_logger_creates_configured_logger():
    """Test that get_logger creates a logger with a console handler."""

    logger_name = "test_configured_logger"
    logger = logging.getLogger(logger_name)

    logger.handlers.clear()

    result = get_logger(logger_name)

    assert result.name == logger_name
    assert result.level == logging.INFO
    assert len(result.handlers) == 1
    assert isinstance(result.handlers[0], logging.StreamHandler)


def test_get_logger_does_not_add_duplicate_handlers():
    """Test that calling get_logger repeatedly does not add handlers."""

    logger_name = "test_duplicate_logger"
    logger = logging.getLogger(logger_name)

    logger.handlers.clear()

    first_logger = get_logger(logger_name)
    second_logger = get_logger(logger_name)

    assert first_logger is second_logger
    assert len(second_logger.handlers) == 1
