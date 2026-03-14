"""TrackMania Gymnasium environment.

Wraps the TMInterface game connection as a gymnasium.Env so it can be
used with standard RL libraries such as stable-baselines3.
"""

import time

import gymnasium
import numpy as np
from gymnasium import spaces

from trackmania_rl.config import (
    MAX_EPISODE_STEPS,
    STEP_DELAY,
    STUCK_SPEED_THRESHOLD,
    STUCK_TIME_THRESHOLD,
)
from trackmania_rl.env.game_interface import GameInterface
from trackmania_rl.rewards.reward_fn import compute_reward


class TrackManiaEnv(gymnasium.Env):
    """Gymnasium environment for TrackMania Nations Forever.

    Observations are a 7-element vector:
        [speed, gear, checkpoint_index, x, y, z, progress_distance]

    Actions are Discrete(9) mapped to (steer, gas, brake) tuples.
    """

    metadata = {"render_modes": []}

    # 9 discrete actions: steer/gas/brake combinations.
    ACTION_MAP = [
        (-1.0, True, False),   # 0: full left + gas
        (-0.5, True, False),   # 1: half left + gas
        (0.0, True, False),    # 2: straight + gas
        (0.5, True, False),    # 3: half right + gas
        (1.0, True, False),    # 4: full right + gas
        (-1.0, False, False),  # 5: full left, coast
        (0.0, False, False),   # 6: straight, coast
        (1.0, False, False),   # 7: full right, coast
        (0.0, False, True),    # 8: brake
    ]

    def __init__(self, game_interface=None):
        super().__init__()

        # Connect to the game (or use an injected mock).
        if game_interface is None:
            self.game_interface = GameInterface()
            self.game_interface.connect()
        else:
            self.game_interface = game_interface

        # Observation: [speed, gear, checkpoint_index, x, y, z, progress_distance]
        self.observation_space = spaces.Box(
            low=np.array([-np.inf] * 7, dtype=np.float32),
            high=np.array([np.inf] * 7, dtype=np.float32),
            dtype=np.float32,
        )

        # 9 discrete actions.
        self.action_space = spaces.Discrete(9)

        # Episode bookkeeping.
        self.step_count = 0
        self._stuck_counter = 0
        self.prev_state = None

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(self, seed=None, options=None):
        """Restart the race and return the initial observation."""
        super().reset(seed=seed)

        self.game_interface.restart_race()
        time.sleep(STEP_DELAY)  # give the game a moment to reset

        state = self.game_interface.get_state()

        # Reset episode tracking.
        self.step_count = 0
        self._stuck_counter = 0
        self.prev_state = state

        obs = self._build_obs(state)
        info = {"state": state}
        return obs, info

    def step(self, action):
        """Execute one environment step.

        Returns:
            (obs, reward, terminated, truncated, info)
        """
        # Map discrete action to (steer, gas, brake).
        steer, gas, brake = self.ACTION_MAP[action]
        self.game_interface.send_inputs(steer, gas, brake)
        time.sleep(STEP_DELAY)

        # Read new state from the game.
        state = self.game_interface.get_state()
        self.step_count += 1

        # Update stuck tracking.
        if state["speed"] < STUCK_SPEED_THRESHOLD:
            self._stuck_counter += 1
        else:
            self._stuck_counter = 0

        stuck = self.is_stuck()

        # Compute reward using the shared reward function.
        reward, reward_components = compute_reward(
            self.prev_state, state, is_stuck=stuck
        )

        # Determine episode end conditions.
        terminated = False
        truncated = False

        if state["is_finished"]:
            terminated = True
        elif stuck:
            terminated = True
        elif self.step_count >= MAX_EPISODE_STEPS:
            truncated = True

        # Update previous state for next step's reward computation.
        self.prev_state = state

        obs = self._build_obs(state)
        info = {"state": state, "reward_components": reward_components}
        return obs, reward, terminated, truncated, info

    def close(self):
        """Disconnect from the game interface."""
        self.game_interface.disconnect()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_obs(self, state):
        """Convert a state dict into the 7-element observation array.

        Handles both the mock test format (flat x/y/z keys) and the real
        GameInterface format (position tuple).
        """
        # Gear: use value from state if available, else default to 1.
        gear = state.get("gear", 1)

        # Position: support both flat keys and tuple format.
        if "x" in state:
            x, y, z = state["x"], state["y"], state["z"]
        else:
            x, y, z = state["position"]

        progress_distance = state.get("progress_distance", 0.0)

        return np.array(
            [state["speed"], gear, state["checkpoint_index"], x, y, z, progress_distance],
            dtype=np.float32,
        )

    def is_stuck(self):
        """Return True if the car has been below the speed threshold long enough."""
        stuck_steps_needed = int(STUCK_TIME_THRESHOLD / STEP_DELAY)
        return self._stuck_counter >= stuck_steps_needed
