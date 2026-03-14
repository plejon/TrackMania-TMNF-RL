"""
Reward function for the TrackMania RL environment.

Computes a shaped reward based on checkpoint progress, forward distance,
speed, race completion, backwards movement, and stuck detection.
"""

# Normalization constant used to scale the raw reward sum into a
# roughly [-1, +1] range for more stable training.
NORMALIZATION_FACTOR = 50.0


def compute_reward(
    prev_state: dict,
    curr_state: dict,
    is_stuck: bool = False,
) -> tuple[float, dict]:
    """Compute the step reward from two consecutive environment states.

    Args:
        prev_state: State dict from the previous step with keys:
            speed, checkpoint_index, progress_distance, is_finished.
        curr_state: State dict from the current step (same keys).
        is_stuck: Whether the car has been detected as stuck.

    Returns:
        A tuple of (normalized_reward, components_dict) where
        components_dict contains the individual reward terms and
        the raw (un-normalized) total.
    """

    # -- Checkpoint reward: +50 per new checkpoint reached --
    checkpoint_diff = curr_state["checkpoint_index"] - prev_state["checkpoint_index"]
    checkpoint_reward = max(checkpoint_diff, 0) * 50.0

    # -- Forward progress reward: +0.1 per unit of distance gained --
    delta_distance = curr_state["progress_distance"] - prev_state["progress_distance"]
    progress_reward = delta_distance * 0.1

    # -- Speed bonus: small incentive to maintain high speed --
    speed_reward = 0.01 * curr_state["speed"]

    # -- Finish bonus: large reward for completing the race --
    finish_reward = 500.0 if curr_state["is_finished"] else 0.0

    # -- Backwards penalty: flat -1 if the car lost ground --
    backwards_penalty = -1.0 if delta_distance < 0 else 0.0

    # -- Stuck penalty: -10 when the car is detected as stuck --
    stuck_penalty = -10.0 if is_stuck else 0.0

    # -- Aggregate --
    raw_total = (
        checkpoint_reward
        + progress_reward
        + speed_reward
        + finish_reward
        + backwards_penalty
        + stuck_penalty
    )

    normalized_reward = raw_total / NORMALIZATION_FACTOR

    components = {
        "checkpoint": checkpoint_reward,
        "progress": progress_reward,
        "speed": speed_reward,
        "finish": finish_reward,
        "backwards": backwards_penalty,
        "stuck": stuck_penalty,
        "raw_total": raw_total,
    }

    return normalized_reward, components
