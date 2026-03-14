"""Input handling utilities for TrackMania control mapping."""


# Discrete action index to (steer, gas, brake) mapping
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


def action_to_inputs(action_index):
    """Convert a discrete action index to game inputs.

    Args:
        action_index: Integer 0-8 selecting from ACTION_MAP.

    Returns:
        Tuple of (steer, gas, brake).
    """
    return ACTION_MAP[action_index]
