from unittest.mock import MagicMock, patch

import pytest

from trackmania_rl import main


# ── main() CLI dispatch ────────────────────────────────────────────────────


class TestMainDispatch:
    @patch.object(main, "train")
    def test_train_mode_calls_train(self, mock_train):
        main.main(["train"])
        mock_train.assert_called_once()

    @patch.object(main, "evaluate")
    def test_eval_mode_calls_evaluate(self, mock_evaluate):
        main.main(["eval"])
        mock_evaluate.assert_called_once()


# ── train() ────────────────────────────────────────────────────────────────


class TestTrain:
    @patch("trackmania_rl.main.PPOAgent")
    @patch("trackmania_rl.main.TrackManiaEnv")
    def test_train_creates_env_and_agent(self, mock_env_cls, mock_agent_cls):
        mock_agent = MagicMock()
        mock_agent_cls.return_value = mock_agent

        main.train()

        mock_env_cls.assert_called_once()
        mock_agent_cls.assert_called_once()

    @patch("trackmania_rl.main.PPOAgent")
    @patch("trackmania_rl.main.TrackManiaEnv")
    def test_train_calls_agent_train_and_save(self, mock_env_cls, mock_agent_cls):
        mock_agent = MagicMock()
        mock_agent_cls.return_value = mock_agent

        main.train()

        mock_agent.train.assert_called_once()
        mock_agent.save.assert_called_once()


# ── evaluate() ─────────────────────────────────────────────────────────────


class TestEvaluate:
    @patch("trackmania_rl.main.PPOAgent")
    @patch("trackmania_rl.main.TrackManiaEnv")
    def test_evaluate_loads_model_and_runs_eval(self, mock_env_cls, mock_agent_cls):
        mock_agent = MagicMock()
        mock_agent.evaluate.return_value = {"mean_reward": 42.0}
        mock_agent_cls.return_value = mock_agent

        main.evaluate()

        mock_agent.load.assert_called_once()
        mock_agent.evaluate.assert_called_once()
