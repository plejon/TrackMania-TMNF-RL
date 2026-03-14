import logging

import pytest

from trackmania_rl.utils.logger import setup_logger


# ── Return type ────────────────────────────────────────────────────────────


class TestReturnType:
    def test_returns_a_logging_logger(self, tmp_path):
        logger = setup_logger("test_return", str(tmp_path))
        assert isinstance(logger, logging.Logger)


# ── Logger name ────────────────────────────────────────────────────────────


class TestLoggerName:
    def test_logger_has_correct_name(self, tmp_path):
        logger = setup_logger("my_logger", str(tmp_path))
        assert logger.name == "my_logger"


# ── Handlers ───────────────────────────────────────────────────────────────


class TestHandlers:
    def test_has_at_least_two_handlers(self, tmp_path):
        logger = setup_logger("handler_test", str(tmp_path))
        assert len(logger.handlers) >= 2

    def test_has_stream_handler(self, tmp_path):
        logger = setup_logger("stream_test", str(tmp_path))
        handler_types = [type(h) for h in logger.handlers]
        assert logging.StreamHandler in handler_types or any(
            isinstance(h, logging.StreamHandler) for h in logger.handlers
        )

    def test_has_file_handler(self, tmp_path):
        logger = setup_logger("file_test", str(tmp_path))
        assert any(isinstance(h, logging.FileHandler) for h in logger.handlers)


# ── Directory creation ─────────────────────────────────────────────────────


class TestDirectoryCreation:
    def test_creates_log_dir_if_missing(self, tmp_path):
        log_dir = tmp_path / "subdir" / "logs"
        assert not log_dir.exists()

        setup_logger("dir_test", str(log_dir))

        assert log_dir.exists()


# ── Idempotency ────────────────────────────────────────────────────────────


class TestIdempotency:
    def test_no_duplicate_handlers_on_repeated_calls(self, tmp_path):
        logger1 = setup_logger("idempotent", str(tmp_path))
        handler_count = len(logger1.handlers)

        logger2 = setup_logger("idempotent", str(tmp_path))

        assert logger1 is logger2
        assert len(logger2.handlers) == handler_count
