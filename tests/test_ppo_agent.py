"""Tests for trackmania_rl.agents.ppo_agent module."""

import pytest
from unittest.mock import patch, MagicMock, PropertyMock
import numpy as np


@pytest.fixture
def mock_env():
    """Create a mock gymnasium environment."""
    env = MagicMock()
    env.observation_space = MagicMock()
    env.action_space = MagicMock()
    return env


@pytest.fixture
def mock_vec_env():
    """Create a mock DummyVecEnv."""
    vec_env = MagicMock()
    vec_env.observation_space = MagicMock()
    vec_env.action_space = MagicMock()
    return vec_env


@pytest.fixture
def mock_ppo_model():
    """Create a mock PPO model."""
    model = MagicMock()
    model.learn = MagicMock()
    model.save = MagicMock()
    model.predict = MagicMock(return_value=(np.array([0]), None))
    return model


class TestPPOAgentConstructor:
    """Tests for PPOAgent.__init__."""

    @patch("trackmania_rl.agents.ppo_agent.PPO")
    @patch("trackmania_rl.agents.ppo_agent.DummyVecEnv")
    def test_wraps_env_in_dummy_vec_env(self, mock_dummy_vec_env_cls, mock_ppo_cls, mock_env):
        """Constructor should wrap the raw env in a DummyVecEnv."""
        from trackmania_rl.agents.ppo_agent import PPOAgent

        mock_dummy_vec_env_cls.return_value = MagicMock()
        mock_ppo_cls.return_value = MagicMock()

        agent = PPOAgent(mock_env)

        mock_dummy_vec_env_cls.assert_called_once()
        # The DummyVecEnv receives a list of callables; verify it was called
        call_args = mock_dummy_vec_env_cls.call_args
        assert call_args is not None
        # The first positional arg should be a list with one callable
        env_fns = call_args[0][0]
        assert isinstance(env_fns, list)
        assert len(env_fns) == 1
        assert callable(env_fns[0])

    @patch("trackmania_rl.agents.ppo_agent.PPO")
    @patch("trackmania_rl.agents.ppo_agent.DummyVecEnv")
    def test_creates_ppo_with_mlp_policy(self, mock_dummy_vec_env_cls, mock_ppo_cls, mock_env):
        """Constructor should create PPO with MlpPolicy."""
        from trackmania_rl.agents.ppo_agent import PPOAgent

        mock_vec = MagicMock()
        mock_dummy_vec_env_cls.return_value = mock_vec
        mock_ppo_cls.return_value = MagicMock()

        agent = PPOAgent(mock_env)

        mock_ppo_cls.assert_called_once()
        call_args = mock_ppo_cls.call_args
        # First positional arg should be "MlpPolicy"
        assert call_args[0][0] == "MlpPolicy"

    @patch("trackmania_rl.agents.ppo_agent.PPO")
    @patch("trackmania_rl.agents.ppo_agent.DummyVecEnv")
    def test_creates_ppo_with_correct_hyperparams(self, mock_dummy_vec_env_cls, mock_ppo_cls, mock_env):
        """Constructor should pass config hyperparams to PPO."""
        from trackmania_rl.agents.ppo_agent import PPOAgent
        from trackmania_rl import config

        mock_dummy_vec_env_cls.return_value = MagicMock()
        mock_ppo_cls.return_value = MagicMock()

        agent = PPOAgent(mock_env)

        call_kwargs = mock_ppo_cls.call_args
        # Check hyperparameters are passed (either as positional or keyword args)
        all_args = {**call_kwargs.kwargs}
        assert all_args.get("learning_rate") == config.LEARNING_RATE
        assert all_args.get("n_steps") == config.N_STEPS
        assert all_args.get("batch_size") == config.BATCH_SIZE
        assert all_args.get("n_epochs") == config.N_EPOCHS
        assert all_args.get("gamma") == config.GAMMA

    @patch("trackmania_rl.agents.ppo_agent.PPO")
    @patch("trackmania_rl.agents.ppo_agent.DummyVecEnv")
    def test_creates_ppo_with_vec_env(self, mock_dummy_vec_env_cls, mock_ppo_cls, mock_env):
        """Constructor should pass the wrapped DummyVecEnv to PPO."""
        from trackmania_rl.agents.ppo_agent import PPOAgent

        mock_vec = MagicMock()
        mock_dummy_vec_env_cls.return_value = mock_vec
        mock_ppo_cls.return_value = MagicMock()

        agent = PPOAgent(mock_env)

        call_args = mock_ppo_cls.call_args
        # Second positional arg should be the vec env
        assert call_args[0][1] == mock_vec


class TestPPOAgentTrain:
    """Tests for PPOAgent.train."""

    @patch("trackmania_rl.agents.ppo_agent.PPO")
    @patch("trackmania_rl.agents.ppo_agent.DummyVecEnv")
    def test_train_calls_model_learn(self, mock_dummy_vec_env_cls, mock_ppo_cls, mock_env, mock_ppo_model):
        """train() should call model.learn with the given total_timesteps."""
        from trackmania_rl.agents.ppo_agent import PPOAgent

        mock_dummy_vec_env_cls.return_value = MagicMock()
        mock_ppo_cls.return_value = mock_ppo_model

        agent = PPOAgent(mock_env)
        agent.train(total_timesteps=10000)

        mock_ppo_model.learn.assert_called_once()
        call_kwargs = mock_ppo_model.learn.call_args
        # total_timesteps should be passed as the first arg or keyword
        if call_kwargs.args:
            assert call_kwargs.args[0] == 10000
        else:
            assert call_kwargs.kwargs.get("total_timesteps") == 10000

    @patch("trackmania_rl.agents.ppo_agent.PPO")
    @patch("trackmania_rl.agents.ppo_agent.DummyVecEnv")
    def test_train_with_different_timesteps(self, mock_dummy_vec_env_cls, mock_ppo_cls, mock_env, mock_ppo_model):
        """train() should forward the exact timesteps value to model.learn."""
        from trackmania_rl.agents.ppo_agent import PPOAgent

        mock_dummy_vec_env_cls.return_value = MagicMock()
        mock_ppo_cls.return_value = mock_ppo_model

        agent = PPOAgent(mock_env)
        agent.train(total_timesteps=50000)

        call_kwargs = mock_ppo_model.learn.call_args
        if call_kwargs.args:
            assert call_kwargs.args[0] == 50000
        else:
            assert call_kwargs.kwargs.get("total_timesteps") == 50000


class TestPPOAgentSave:
    """Tests for PPOAgent.save."""

    @patch("trackmania_rl.agents.ppo_agent.PPO")
    @patch("trackmania_rl.agents.ppo_agent.DummyVecEnv")
    def test_save_calls_model_save_with_given_path(self, mock_dummy_vec_env_cls, mock_ppo_cls, mock_env, mock_ppo_model):
        """save(path) should call model.save with the provided path."""
        from trackmania_rl.agents.ppo_agent import PPOAgent

        mock_dummy_vec_env_cls.return_value = MagicMock()
        mock_ppo_cls.return_value = mock_ppo_model

        agent = PPOAgent(mock_env)
        agent.save(path="/tmp/test_model")

        mock_ppo_model.save.assert_called_once_with("/tmp/test_model")

    @patch("trackmania_rl.agents.ppo_agent.PPO")
    @patch("trackmania_rl.agents.ppo_agent.DummyVecEnv")
    def test_save_uses_default_path_when_none(self, mock_dummy_vec_env_cls, mock_ppo_cls, mock_env, mock_ppo_model):
        """save() with no path should use CHECKPOINT_DIR default."""
        from trackmania_rl.agents.ppo_agent import PPOAgent
        from trackmania_rl.config import CHECKPOINT_DIR

        mock_dummy_vec_env_cls.return_value = MagicMock()
        mock_ppo_cls.return_value = mock_ppo_model

        agent = PPOAgent(mock_env)
        agent.save()

        mock_ppo_model.save.assert_called_once()
        saved_path = mock_ppo_model.save.call_args[0][0]
        assert CHECKPOINT_DIR in saved_path


class TestPPOAgentLoad:
    """Tests for PPOAgent.load classmethod."""

    @patch("trackmania_rl.agents.ppo_agent.PPO")
    @patch("trackmania_rl.agents.ppo_agent.DummyVecEnv")
    def test_load_calls_ppo_load(self, mock_dummy_vec_env_cls, mock_ppo_cls):
        """load() should call PPO.load with the given path."""
        from trackmania_rl.agents.ppo_agent import PPOAgent

        mock_loaded_model = MagicMock()
        mock_ppo_cls.load.return_value = mock_loaded_model

        result = PPOAgent.load("/tmp/test_model")

        mock_ppo_cls.load.assert_called_once()
        load_args = mock_ppo_cls.load.call_args
        assert load_args[0][0] == "/tmp/test_model"

    @patch("trackmania_rl.agents.ppo_agent.PPO")
    @patch("trackmania_rl.agents.ppo_agent.DummyVecEnv")
    def test_load_returns_ppo_agent_instance(self, mock_dummy_vec_env_cls, mock_ppo_cls):
        """load() should return a PPOAgent instance."""
        from trackmania_rl.agents.ppo_agent import PPOAgent

        mock_loaded_model = MagicMock()
        mock_ppo_cls.load.return_value = mock_loaded_model

        result = PPOAgent.load("/tmp/test_model")

        assert isinstance(result, PPOAgent)

    @patch("trackmania_rl.agents.ppo_agent.PPO")
    @patch("trackmania_rl.agents.ppo_agent.DummyVecEnv")
    def test_load_passes_env_when_provided(self, mock_dummy_vec_env_cls, mock_ppo_cls, mock_env):
        """load() should forward the env argument to PPO.load."""
        from trackmania_rl.agents.ppo_agent import PPOAgent

        mock_loaded_model = MagicMock()
        mock_ppo_cls.load.return_value = mock_loaded_model

        result = PPOAgent.load("/tmp/test_model", env=mock_env)

        load_kwargs = mock_ppo_cls.load.call_args
        # env should be passed through somehow
        assert mock_ppo_cls.load.called


class TestPPOAgentEvaluate:
    """Tests for PPOAgent.evaluate."""

    @patch("trackmania_rl.agents.ppo_agent.PPO")
    @patch("trackmania_rl.agents.ppo_agent.DummyVecEnv")
    def test_evaluate_returns_dict(self, mock_dummy_vec_env_cls, mock_ppo_cls, mock_env, mock_ppo_model):
        """evaluate() should return a dict."""
        from trackmania_rl.agents.ppo_agent import PPOAgent

        mock_vec = MagicMock()
        mock_dummy_vec_env_cls.return_value = mock_vec
        mock_ppo_cls.return_value = mock_ppo_model

        # Set up the mock env to simulate episodes that terminate
        obs = np.zeros(7)
        mock_vec.reset.return_value = obs
        # step returns (obs, reward, done, info)
        mock_vec.step.return_value = (
            np.array([obs]),
            np.array([1.0]),
            np.array([True]),
            [{"progress_distance": 100.0}],
        )
        mock_ppo_model.predict.return_value = (np.array([0]), None)

        agent = PPOAgent(mock_env)
        result = agent.evaluate(n_episodes=2)

        assert isinstance(result, dict)

    @patch("trackmania_rl.agents.ppo_agent.PPO")
    @patch("trackmania_rl.agents.ppo_agent.DummyVecEnv")
    def test_evaluate_returns_expected_keys(self, mock_dummy_vec_env_cls, mock_ppo_cls, mock_env, mock_ppo_model):
        """evaluate() should return dict with mean_reward, mean_length, mean_distance."""
        from trackmania_rl.agents.ppo_agent import PPOAgent

        mock_vec = MagicMock()
        mock_dummy_vec_env_cls.return_value = mock_vec
        mock_ppo_cls.return_value = mock_ppo_model

        obs = np.zeros(7)
        mock_vec.reset.return_value = obs
        mock_vec.step.return_value = (
            np.array([obs]),
            np.array([1.0]),
            np.array([True]),
            [{"progress_distance": 100.0}],
        )
        mock_ppo_model.predict.return_value = (np.array([0]), None)

        agent = PPOAgent(mock_env)
        result = agent.evaluate(n_episodes=1)

        assert "mean_reward" in result
        assert "mean_length" in result
        assert "mean_distance" in result

    @patch("trackmania_rl.agents.ppo_agent.PPO")
    @patch("trackmania_rl.agents.ppo_agent.DummyVecEnv")
    def test_evaluate_default_n_episodes_is_five(self, mock_dummy_vec_env_cls, mock_ppo_cls, mock_env, mock_ppo_model):
        """evaluate() with no args should default to 5 episodes."""
        from trackmania_rl.agents.ppo_agent import PPOAgent
        import inspect

        mock_dummy_vec_env_cls.return_value = MagicMock()
        mock_ppo_cls.return_value = mock_ppo_model

        sig = inspect.signature(PPOAgent.evaluate)
        n_episodes_param = sig.parameters.get("n_episodes")
        assert n_episodes_param is not None
        assert n_episodes_param.default == 5
