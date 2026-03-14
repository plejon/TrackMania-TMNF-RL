"""Callbacks for PPO training with stable-baselines3."""

import os

from stable_baselines3.common.callbacks import BaseCallback


class CheckpointCallback(BaseCallback):
    """Save the model every ``save_freq`` steps.

    Parameters
    ----------
    save_freq : int
        Number of timesteps between each checkpoint save.
    save_path : str
        Directory where model checkpoints are written.
    """

    def __init__(self, save_freq: int, save_path: str, verbose: int = 0):
        super().__init__(verbose)
        self.save_freq = save_freq
        self.save_path = save_path

    def _on_step(self) -> bool:
        if self.num_timesteps % self.save_freq == 0:
            os.makedirs(self.save_path, exist_ok=True)
            path = os.path.join(
                self.save_path, f"model_{self.num_timesteps}_steps"
            )
            self.model.save(path)
            if self.verbose > 0:
                print(f"Saved checkpoint to {path}")
        return True


class LoggingCallback(BaseCallback):
    """Log reward components from the info dict to TensorBoard.

    Expects each environment info dict to optionally contain a
    ``"reward_components"`` key mapping component names to float values.
    """

    def __init__(self, verbose: int = 0):
        super().__init__(verbose)

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            reward_components = info.get("reward_components", {})
            for key, value in reward_components.items():
                self.logger.record(f"reward/{key}", value)
        return True
