"""Tests for TrackManiaEnv gymnasium environment."""

import math
from unittest.mock import MagicMock, patch

import gymnasium
import numpy as np
import pytest

from trackmania_rl.config import (
    MAX_EPISODE_STEPS,
    STEP_DELAY,
    STUCK_SPEED_THRESHOLD,
    STUCK_TIME_THRESHOLD,
)
from trackmania_rl.env.tm_env import TrackManiaEnv


# Number of consecutive low-speed steps needed to trigger stuck detection.
STUCK_STEPS = int(STUCK_TIME_THRESHOLD / STEP_DELAY)


def _make_mock_interface():
    """Create a mock GameInterface with sensible defaults."""
    iface = MagicMock()
    iface.get_state.return_value = {
        "speed": 50.0,
        "gear": 2,
        "checkpoint_index": 0,
        "x": 100.0,
        "y": 10.0,
        "z": 200.0,
        "progress_distance": 0.0,
        "is_finished": False,
        "is_racing": True,
    }
    return iface


@pytest.fixture
def mock_interface():
    """Provide a fresh mock GameInterface."""
    return _make_mock_interface()


@pytest.fixture
def env(mock_interface):
    """Provide a TrackManiaEnv with a mocked game interface and patched sleep."""
    with patch("trackmania_rl.env.tm_env.time.sleep"):
        e = TrackManiaEnv(game_interface=mock_interface)
        yield e
        e.close()


# ---------------------------------------------------------------------------
# 1. observation_space shape and bounds
# ---------------------------------------------------------------------------


class TestObservationSpace:
    def test_shape(self, env):
        assert env.observation_space.shape == (7,)

    def test_is_box(self, env):
        assert isinstance(env.observation_space, gymnasium.spaces.Box)

    def test_dtype_is_float(self, env):
        assert np.issubdtype(env.observation_space.dtype, np.floating)

    def test_low_is_finite_or_neg_inf(self, env):
        # Bounds should be defined (not NaN).
        assert not np.any(np.isnan(env.observation_space.low))

    def test_high_is_finite_or_pos_inf(self, env):
        assert not np.any(np.isnan(env.observation_space.high))


# ---------------------------------------------------------------------------
# 2. action_space is Discrete(9)
# ---------------------------------------------------------------------------


class TestActionSpace:
    def test_type(self, env):
        assert isinstance(env.action_space, gymnasium.spaces.Discrete)

    def test_n(self, env):
        assert env.action_space.n == 9


# ---------------------------------------------------------------------------
# 3. ACTION_MAP has 9 entries with correct format
# ---------------------------------------------------------------------------


class TestActionMap:
    EXPECTED_MAP = [
        (-1.0, True, False),
        (-0.5, True, False),
        (0.0, True, False),
        (0.5, True, False),
        (1.0, True, False),
        (-1.0, False, False),
        (0.0, False, False),
        (1.0, False, False),
        (0.0, False, True),
    ]

    def test_length(self, env):
        assert len(env.ACTION_MAP) == 9

    def test_entries_are_tuples_of_three(self, env):
        for entry in env.ACTION_MAP:
            assert len(entry) == 3, f"Expected 3 elements, got {len(entry)}: {entry}"

    def test_steer_values(self, env):
        for steer, _, _ in env.ACTION_MAP:
            assert -1.0 <= steer <= 1.0

    def test_gas_brake_are_bool(self, env):
        for _, gas, brake in env.ACTION_MAP:
            assert isinstance(gas, bool)
            assert isinstance(brake, bool)

    def test_exact_mapping(self, env):
        assert env.ACTION_MAP == self.EXPECTED_MAP


# ---------------------------------------------------------------------------
# 4. reset() calls restart_race and returns obs of correct shape
# ---------------------------------------------------------------------------


class TestReset:
    def test_calls_restart_race(self, env, mock_interface):
        with patch("trackmania_rl.env.tm_env.time.sleep"):
            env.reset()
        mock_interface.restart_race.assert_called()

    def test_returns_obs_and_info(self, env, mock_interface):
        with patch("trackmania_rl.env.tm_env.time.sleep"):
            result = env.reset()
        assert isinstance(result, tuple)
        assert len(result) == 2
        obs, info = result
        assert isinstance(info, dict)

    def test_obs_shape(self, env, mock_interface):
        with patch("trackmania_rl.env.tm_env.time.sleep"):
            obs, _ = env.reset()
        assert obs.shape == (7,)

    def test_obs_in_observation_space(self, env, mock_interface):
        with patch("trackmania_rl.env.tm_env.time.sleep"):
            obs, _ = env.reset()
        assert env.observation_space.contains(obs)


# ---------------------------------------------------------------------------
# 5. step() returns correct tuple structure
# ---------------------------------------------------------------------------


class TestStepStructure:
    def test_returns_five_tuple(self, env, mock_interface):
        with patch("trackmania_rl.env.tm_env.time.sleep"):
            env.reset()
            result = env.step(2)  # straight + gas
        assert isinstance(result, tuple)
        assert len(result) == 5

    def test_tuple_types(self, env, mock_interface):
        with patch("trackmania_rl.env.tm_env.time.sleep"):
            env.reset()
            obs, reward, terminated, truncated, info = env.step(2)
        assert isinstance(obs, np.ndarray)
        assert obs.shape == (7,)
        assert isinstance(float(reward), float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

    def test_obs_in_observation_space(self, env, mock_interface):
        with patch("trackmania_rl.env.tm_env.time.sleep"):
            env.reset()
            obs, *_ = env.step(2)
        assert env.observation_space.contains(obs)


# ---------------------------------------------------------------------------
# 6. step() maps action index to correct steer/gas/brake
# ---------------------------------------------------------------------------


class TestActionMapping:
    @pytest.mark.parametrize(
        "action_idx, expected_steer, expected_gas, expected_brake",
        [
            (0, -1.0, True, False),
            (1, -0.5, True, False),
            (2, 0.0, True, False),
            (3, 0.5, True, False),
            (4, 1.0, True, False),
            (5, -1.0, False, False),
            (6, 0.0, False, False),
            (7, 1.0, False, False),
            (8, 0.0, False, True),
        ],
    )
    def test_sends_correct_inputs(
        self,
        env,
        mock_interface,
        action_idx,
        expected_steer,
        expected_gas,
        expected_brake,
    ):
        with patch("trackmania_rl.env.tm_env.time.sleep"):
            env.reset()
            env.step(action_idx)
        mock_interface.send_inputs.assert_called()
        call_args = mock_interface.send_inputs.call_args
        # Accept both positional and keyword argument styles.
        if call_args.args:
            steer, gas, brake = call_args.args[0], call_args.args[1], call_args.args[2]
        else:
            steer = call_args.kwargs.get("steer")
            gas = call_args.kwargs.get("gas")
            brake = call_args.kwargs.get("brake")
        assert steer == pytest.approx(expected_steer)
        assert gas == expected_gas
        assert brake == expected_brake


# ---------------------------------------------------------------------------
# 7. is_stuck() returns True after enough low-speed steps
# ---------------------------------------------------------------------------


class TestIsStuck:
    def test_becomes_stuck(self, env, mock_interface):
        """Car at near-zero speed for STUCK_STEPS consecutive steps is stuck."""
        mock_interface.get_state.return_value = {
            "speed": 0.0,
            "gear": 0,
            "checkpoint_index": 0,
            "x": 100.0,
            "y": 10.0,
            "z": 200.0,
            "progress_distance": 0.0,
            "is_finished": False,
            "is_racing": True,
        }
        with patch("trackmania_rl.env.tm_env.time.sleep"):
            env.reset()
            # Step through enough ticks to trigger stuck detection.
            for i in range(STUCK_STEPS):
                _, _, terminated, _, _ = env.step(2)
                if terminated:
                    break
            assert terminated, (
                f"Expected episode to terminate after {STUCK_STEPS} stuck steps"
            )

    def test_not_stuck_before_threshold(self, env, mock_interface):
        """Car should NOT be considered stuck before the threshold is reached."""
        mock_interface.get_state.return_value = {
            "speed": 0.0,
            "gear": 0,
            "checkpoint_index": 0,
            "x": 100.0,
            "y": 10.0,
            "z": 200.0,
            "progress_distance": 0.0,
            "is_finished": False,
            "is_racing": True,
        }
        with patch("trackmania_rl.env.tm_env.time.sleep"):
            env.reset()
            # Step just under the threshold.
            for _ in range(STUCK_STEPS - 1):
                _, _, terminated, _, _ = env.step(2)
            assert not terminated


# ---------------------------------------------------------------------------
# 8. is_stuck() resets when speed recovers
# ---------------------------------------------------------------------------


class TestStuckResets:
    def test_speed_recovery_resets_counter(self, env, mock_interface):
        """If speed recovers before the threshold, stuck counter should reset."""
        slow_state = {
            "speed": 0.0,
            "gear": 0,
            "checkpoint_index": 0,
            "x": 100.0,
            "y": 10.0,
            "z": 200.0,
            "progress_distance": 0.0,
            "is_finished": False,
            "is_racing": True,
        }
        fast_state = {
            "speed": 50.0,
            "gear": 2,
            "checkpoint_index": 0,
            "x": 110.0,
            "y": 10.0,
            "z": 210.0,
            "progress_distance": 10.0,
            "is_finished": False,
            "is_racing": True,
        }
        with patch("trackmania_rl.env.tm_env.time.sleep"):
            env.reset()
            # Go slow for almost-stuck ticks.
            mock_interface.get_state.return_value = slow_state
            for _ in range(STUCK_STEPS - 1):
                env.step(2)

            # Speed up -- counter should reset.
            mock_interface.get_state.return_value = fast_state
            env.step(2)

            # Go slow again for STUCK_STEPS - 1 -- should NOT be stuck yet.
            mock_interface.get_state.return_value = slow_state
            for _ in range(STUCK_STEPS - 1):
                _, _, terminated, _, _ = env.step(2)
            assert not terminated, (
                "Stuck counter was not reset after speed recovery"
            )


# ---------------------------------------------------------------------------
# 9. Episode ends (truncated) at MAX_EPISODE_STEPS
# ---------------------------------------------------------------------------


class TestMaxEpisodeSteps:
    def test_truncated_at_limit(self, env, mock_interface):
        """Episode should be truncated after MAX_EPISODE_STEPS steps."""
        mock_interface.get_state.return_value = {
            "speed": 50.0,
            "gear": 2,
            "checkpoint_index": 0,
            "x": 100.0,
            "y": 10.0,
            "z": 200.0,
            "progress_distance": 0.0,
            "is_finished": False,
            "is_racing": True,
        }
        with patch("trackmania_rl.env.tm_env.time.sleep"):
            env.reset()
            truncated = False
            for step_num in range(MAX_EPISODE_STEPS):
                _, _, terminated, truncated, _ = env.step(2)
                if terminated or truncated:
                    break
            assert truncated, "Episode was not truncated at MAX_EPISODE_STEPS"
            assert not terminated, (
                "Episode should be truncated, not terminated, at step limit"
            )
            assert step_num == MAX_EPISODE_STEPS - 1

    def test_not_truncated_before_limit(self, env, mock_interface):
        """Episode should not be truncated before MAX_EPISODE_STEPS."""
        mock_interface.get_state.return_value = {
            "speed": 50.0,
            "gear": 2,
            "checkpoint_index": 0,
            "x": 100.0,
            "y": 10.0,
            "z": 200.0,
            "progress_distance": 0.0,
            "is_finished": False,
            "is_racing": True,
        }
        with patch("trackmania_rl.env.tm_env.time.sleep"):
            env.reset()
            for _ in range(100):
                _, _, terminated, truncated, _ = env.step(2)
            assert not truncated
            assert not terminated


# ---------------------------------------------------------------------------
# 10. Episode ends (terminated) when race finished
# ---------------------------------------------------------------------------


class TestRaceFinished:
    def test_terminated_on_finish(self, env, mock_interface):
        """Episode should terminate when is_finished is True."""
        with patch("trackmania_rl.env.tm_env.time.sleep"):
            env.reset()
            # First step: still racing.
            mock_interface.get_state.return_value = {
                "speed": 80.0,
                "gear": 3,
                "checkpoint_index": 5,
                "x": 500.0,
                "y": 10.0,
                "z": 800.0,
                "progress_distance": 500.0,
                "is_finished": False,
                "is_racing": True,
            }
            _, _, terminated, truncated, _ = env.step(2)
            assert not terminated
            assert not truncated

            # Second step: race finished.
            mock_interface.get_state.return_value = {
                "speed": 80.0,
                "gear": 3,
                "checkpoint_index": 6,
                "x": 510.0,
                "y": 10.0,
                "z": 810.0,
                "progress_distance": 510.0,
                "is_finished": True,
                "is_racing": True,
            }
            _, _, terminated, truncated, _ = env.step(2)
            assert terminated
            assert not truncated


# ---------------------------------------------------------------------------
# 11. Episode ends (terminated) when stuck, with stuck penalty
# ---------------------------------------------------------------------------


class TestStuckPenalty:
    def test_terminated_with_penalty(self, env, mock_interface):
        """Stuck termination should report a negative reward component."""
        mock_interface.get_state.return_value = {
            "speed": 0.0,
            "gear": 0,
            "checkpoint_index": 0,
            "x": 100.0,
            "y": 10.0,
            "z": 200.0,
            "progress_distance": 0.0,
            "is_finished": False,
            "is_racing": True,
        }
        with patch("trackmania_rl.env.tm_env.time.sleep"):
            env.reset()
            reward_at_termination = None
            info_at_termination = None
            for _ in range(STUCK_STEPS + 10):
                _, reward, terminated, _, info = env.step(2)
                if terminated:
                    reward_at_termination = reward
                    info_at_termination = info
                    break
            assert terminated, "Episode did not terminate from being stuck"
            # The reward on the stuck-termination step should include a penalty.
            assert reward_at_termination < 0, (
                f"Expected negative reward on stuck termination, got {reward_at_termination}"
            )


# ---------------------------------------------------------------------------
# 12. close() disconnects
# ---------------------------------------------------------------------------


class TestClose:
    def test_disconnect_called(self, mock_interface):
        """close() should disconnect the game interface."""
        with patch("trackmania_rl.env.tm_env.time.sleep"):
            e = TrackManiaEnv(game_interface=mock_interface)
            e.close()
        mock_interface.disconnect.assert_called()
