"""Tests for trackmania_rl.agents.callbacks module."""

import pytest
from unittest.mock import MagicMock, patch


class TestCheckpointCallback:
    """Tests for CheckpointCallback."""

    @patch("trackmania_rl.agents.callbacks.BaseCallback", new_callable=MagicMock)
    def test_instantiation(self, mock_base_callback):
        """CheckpointCallback should instantiate without errors."""
        from trackmania_rl.agents.callbacks import CheckpointCallback

        callback = CheckpointCallback(save_freq=5000, save_path="checkpoints/")
        assert callback is not None

    @patch("trackmania_rl.agents.callbacks.BaseCallback", new_callable=MagicMock)
    def test_has_correct_save_freq(self, mock_base_callback):
        """CheckpointCallback should store the save_freq parameter."""
        from trackmania_rl.agents.callbacks import CheckpointCallback

        callback = CheckpointCallback(save_freq=5000, save_path="checkpoints/")
        assert callback.save_freq == 5000

    @patch("trackmania_rl.agents.callbacks.BaseCallback", new_callable=MagicMock)
    def test_has_correct_save_path(self, mock_base_callback):
        """CheckpointCallback should store the save_path parameter."""
        from trackmania_rl.agents.callbacks import CheckpointCallback

        callback = CheckpointCallback(save_freq=5000, save_path="/tmp/models/")
        assert callback.save_path == "/tmp/models/"

    def test_is_base_callback_subclass(self):
        """CheckpointCallback should be a subclass of BaseCallback."""
        from trackmania_rl.agents.callbacks import CheckpointCallback
        from stable_baselines3.common.callbacks import BaseCallback

        assert issubclass(CheckpointCallback, BaseCallback)


class TestLoggingCallback:
    """Tests for LoggingCallback."""

    @patch("trackmania_rl.agents.callbacks.BaseCallback", new_callable=MagicMock)
    def test_instantiation(self, mock_base_callback):
        """LoggingCallback should instantiate without errors."""
        from trackmania_rl.agents.callbacks import LoggingCallback

        callback = LoggingCallback()
        assert callback is not None

    def test_is_base_callback_subclass(self):
        """LoggingCallback should be a subclass of BaseCallback."""
        from trackmania_rl.agents.callbacks import LoggingCallback
        from stable_baselines3.common.callbacks import BaseCallback

        assert issubclass(LoggingCallback, BaseCallback)


class TestCallbacksImport:
    """Tests for module-level imports."""

    def test_checkpoint_callback_importable(self):
        """CheckpointCallback should be importable from the callbacks module."""
        from trackmania_rl.agents.callbacks import CheckpointCallback
        assert CheckpointCallback is not None

    def test_logging_callback_importable(self):
        """LoggingCallback should be importable from the callbacks module."""
        from trackmania_rl.agents.callbacks import LoggingCallback
        assert LoggingCallback is not None
