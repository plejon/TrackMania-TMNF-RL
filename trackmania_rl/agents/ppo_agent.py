"""PPO agent wrapper using stable-baselines3."""

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from trackmania_rl import config


class PPOAgent:
    """Wrapper around stable-baselines3 PPO for TrackMania."""

    def __init__(self, env):
        self.vec_env = DummyVecEnv([lambda: env])
        self.model = PPO(
            "MlpPolicy",
            self.vec_env,
            learning_rate=config.LEARNING_RATE,
            n_steps=config.N_STEPS,
            batch_size=config.BATCH_SIZE,
            n_epochs=config.N_EPOCHS,
            gamma=config.GAMMA,
        )

    def train(self, total_timesteps):
        """Train the agent for the given number of timesteps."""
        self.model.learn(total_timesteps=total_timesteps)

    def evaluate(self, n_episodes=5):
        """Run evaluation episodes and return summary statistics.

        Returns:
            dict with mean_reward, mean_length, mean_distance.
        """
        episode_rewards = []
        episode_lengths = []
        episode_distances = []

        for _ in range(n_episodes):
            obs = self.vec_env.reset()
            done = False
            total_reward = 0.0
            length = 0
            distance = 0.0

            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, done_arr, infos = self.vec_env.step(action)
                total_reward += float(reward[0])
                length += 1
                done = bool(done_arr[0])
                if infos and "progress_distance" in infos[0]:
                    distance = infos[0]["progress_distance"]

            episode_rewards.append(total_reward)
            episode_lengths.append(length)
            episode_distances.append(distance)

        return {
            "mean_reward": float(np.mean(episode_rewards)),
            "mean_length": float(np.mean(episode_lengths)),
            "mean_distance": float(np.mean(episode_distances)),
        }

    def save(self, path=None):
        """Save the model to disk.

        Args:
            path: File path. Defaults to CHECKPOINT_DIR + 'ppo_trackmania'.
        """
        if path is None:
            path = config.CHECKPOINT_DIR + "ppo_trackmania"
        self.model.save(path)

    @classmethod
    def load(cls, path, env=None):
        """Load a saved model and return a PPOAgent instance.

        Args:
            path: Path to the saved model file.
            env: Optional environment to attach to the loaded model.

        Returns:
            A PPOAgent instance with the loaded model.
        """
        agent = cls.__new__(cls)
        agent.vec_env = env
        agent.model = PPO.load(path, env=env)
        return agent
