"""Screen capture utilities for future vision-based observations."""

import numpy as np


def capture_screen(region=None):
    """Capture a screenshot of the game window.

    Placeholder for future CNN-based observation space.
    Currently unused - the env uses telemetry-based observations.

    Args:
        region: Optional (x, y, width, height) tuple for capture area.

    Returns:
        np.ndarray: RGB image array.
    """
    raise NotImplementedError("Screen capture not yet implemented")
