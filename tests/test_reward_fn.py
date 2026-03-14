import pytest

from trackmania_rl.rewards.reward_fn import compute_reward

NORMALIZATION_FACTOR = 50.0

EXPECTED_COMPONENT_KEYS = {
    "checkpoint",
    "progress",
    "speed",
    "finish",
    "backwards",
    "stuck",
    "raw_total",
}


def _make_state(speed=0.0, checkpoint_index=0, progress_distance=0.0, is_finished=False):
    return {
        "speed": speed,
        "checkpoint_index": checkpoint_index,
        "progress_distance": progress_distance,
        "is_finished": is_finished,
    }


# ── Component keys ──────────────────────────────────────────────────────────


class TestComponentsDict:
    def test_components_has_all_expected_keys(self):
        prev = _make_state()
        curr = _make_state()
        _, components = compute_reward(prev, curr)
        assert set(components.keys()) == EXPECTED_COMPONENT_KEYS

    def test_components_values_are_numeric(self):
        prev = _make_state()
        curr = _make_state()
        _, components = compute_reward(prev, curr)
        for key, value in components.items():
            assert isinstance(value, (int, float)), f"Component '{key}' is not numeric"


# ── Checkpoint reward ───────────────────────────────────────────────────────


class TestCheckpointReward:
    def test_single_checkpoint_gained(self):
        prev = _make_state(checkpoint_index=0)
        curr = _make_state(checkpoint_index=1)
        _, components = compute_reward(prev, curr)
        assert components["checkpoint"] == 50.0

    def test_multiple_checkpoints_gained(self):
        prev = _make_state(checkpoint_index=1)
        curr = _make_state(checkpoint_index=4)
        _, components = compute_reward(prev, curr)
        assert components["checkpoint"] == 150.0

    def test_no_checkpoint_gained(self):
        prev = _make_state(checkpoint_index=3)
        curr = _make_state(checkpoint_index=3)
        _, components = compute_reward(prev, curr)
        assert components["checkpoint"] == 0.0

    def test_checkpoint_does_not_penalize_on_same_index(self):
        prev = _make_state(checkpoint_index=5)
        curr = _make_state(checkpoint_index=5)
        _, components = compute_reward(prev, curr)
        assert components["checkpoint"] >= 0.0


# ── Forward progress reward ─────────────────────────────────────────────────


class TestForwardProgressReward:
    def test_positive_progress(self):
        prev = _make_state(progress_distance=100.0)
        curr = _make_state(progress_distance=120.0)
        _, components = compute_reward(prev, curr)
        expected = (120.0 - 100.0) * 0.1
        assert components["progress"] == pytest.approx(expected)

    def test_zero_progress(self):
        prev = _make_state(progress_distance=50.0)
        curr = _make_state(progress_distance=50.0)
        _, components = compute_reward(prev, curr)
        assert components["progress"] == pytest.approx(0.0)

    def test_large_progress(self):
        prev = _make_state(progress_distance=0.0)
        curr = _make_state(progress_distance=500.0)
        _, components = compute_reward(prev, curr)
        expected = 500.0 * 0.1
        assert components["progress"] == pytest.approx(expected)


# ── Speed bonus ─────────────────────────────────────────────────────────────


class TestSpeedBonus:
    def test_speed_bonus_at_100(self):
        prev = _make_state()
        curr = _make_state(speed=100.0)
        _, components = compute_reward(prev, curr)
        assert components["speed"] == pytest.approx(0.01 * 100.0)

    def test_speed_bonus_at_zero(self):
        prev = _make_state()
        curr = _make_state(speed=0.0)
        _, components = compute_reward(prev, curr)
        assert components["speed"] == pytest.approx(0.0)

    def test_speed_bonus_uses_current_state(self):
        prev = _make_state(speed=200.0)
        curr = _make_state(speed=50.0)
        _, components = compute_reward(prev, curr)
        assert components["speed"] == pytest.approx(0.01 * 50.0)


# ── Finish bonus ────────────────────────────────────────────────────────────


class TestFinishBonus:
    def test_finish_bonus_when_finished(self):
        prev = _make_state(is_finished=False)
        curr = _make_state(is_finished=True)
        _, components = compute_reward(prev, curr)
        assert components["finish"] == 500.0

    def test_no_finish_bonus_when_not_finished(self):
        prev = _make_state(is_finished=False)
        curr = _make_state(is_finished=False)
        _, components = compute_reward(prev, curr)
        assert components["finish"] == 0.0

    def test_finish_bonus_included_in_raw_total(self):
        prev = _make_state(is_finished=False)
        curr = _make_state(is_finished=True)
        _, components = compute_reward(prev, curr)
        assert components["raw_total"] >= 500.0


# ── Backwards penalty ───────────────────────────────────────────────────────


class TestBackwardsPenalty:
    def test_backwards_penalty_when_going_backwards(self):
        prev = _make_state(progress_distance=100.0)
        curr = _make_state(progress_distance=90.0)
        _, components = compute_reward(prev, curr)
        assert components["backwards"] == -1.0

    def test_no_backwards_penalty_when_progressing(self):
        prev = _make_state(progress_distance=100.0)
        curr = _make_state(progress_distance=110.0)
        _, components = compute_reward(prev, curr)
        assert components["backwards"] == 0.0

    def test_no_backwards_penalty_when_stationary(self):
        prev = _make_state(progress_distance=100.0)
        curr = _make_state(progress_distance=100.0)
        _, components = compute_reward(prev, curr)
        assert components["backwards"] == 0.0


# ── Stuck penalty ───────────────────────────────────────────────────────────


class TestStuckPenalty:
    def test_stuck_penalty_when_stuck(self):
        prev = _make_state()
        curr = _make_state()
        _, components = compute_reward(prev, curr, is_stuck=True)
        assert components["stuck"] == -10.0

    def test_no_stuck_penalty_by_default(self):
        prev = _make_state()
        curr = _make_state()
        _, components = compute_reward(prev, curr)
        assert components["stuck"] == 0.0

    def test_no_stuck_penalty_when_not_stuck(self):
        prev = _make_state()
        curr = _make_state()
        _, components = compute_reward(prev, curr, is_stuck=False)
        assert components["stuck"] == 0.0


# ── Normalization ───────────────────────────────────────────────────────────


class TestNormalization:
    def test_reward_is_raw_total_divided_by_normalization_factor(self):
        prev = _make_state(progress_distance=0.0)
        curr = _make_state(progress_distance=100.0, speed=50.0)
        reward, components = compute_reward(prev, curr)
        assert reward == pytest.approx(components["raw_total"] / NORMALIZATION_FACTOR)

    def test_normalization_with_checkpoint(self):
        prev = _make_state(checkpoint_index=0)
        curr = _make_state(checkpoint_index=1)
        reward, components = compute_reward(prev, curr)
        assert reward == pytest.approx(components["raw_total"] / NORMALIZATION_FACTOR)

    def test_normalization_with_finish(self):
        prev = _make_state(is_finished=False)
        curr = _make_state(is_finished=True)
        reward, components = compute_reward(prev, curr)
        assert reward == pytest.approx(components["raw_total"] / NORMALIZATION_FACTOR)

    def test_normalization_with_stuck(self):
        prev = _make_state()
        curr = _make_state()
        reward, components = compute_reward(prev, curr, is_stuck=True)
        assert reward == pytest.approx(components["raw_total"] / NORMALIZATION_FACTOR)


# ── Raw total consistency ───────────────────────────────────────────────────


class TestRawTotal:
    def test_raw_total_is_sum_of_components(self):
        prev = _make_state(checkpoint_index=1, progress_distance=50.0)
        curr = _make_state(checkpoint_index=2, progress_distance=80.0, speed=60.0)
        _, components = compute_reward(prev, curr)
        expected_sum = (
            components["checkpoint"]
            + components["progress"]
            + components["speed"]
            + components["finish"]
            + components["backwards"]
            + components["stuck"]
        )
        assert components["raw_total"] == pytest.approx(expected_sum)

    def test_raw_total_is_sum_with_penalties(self):
        prev = _make_state(progress_distance=100.0)
        curr = _make_state(progress_distance=80.0, speed=5.0)
        _, components = compute_reward(prev, curr, is_stuck=True)
        expected_sum = (
            components["checkpoint"]
            + components["progress"]
            + components["speed"]
            + components["finish"]
            + components["backwards"]
            + components["stuck"]
        )
        assert components["raw_total"] == pytest.approx(expected_sum)


# ── Combined scenarios ──────────────────────────────────────────────────────


class TestCombinedScenarios:
    def test_checkpoint_with_progress_and_speed(self):
        prev = _make_state(checkpoint_index=2, progress_distance=200.0, speed=80.0)
        curr = _make_state(checkpoint_index=3, progress_distance=250.0, speed=120.0)
        reward, components = compute_reward(prev, curr)

        assert components["checkpoint"] == 50.0
        assert components["progress"] == pytest.approx(50.0 * 0.1)
        assert components["speed"] == pytest.approx(0.01 * 120.0)
        assert components["finish"] == 0.0
        assert components["backwards"] == 0.0
        assert components["stuck"] == 0.0

        raw = 50.0 + 5.0 + 1.2
        assert components["raw_total"] == pytest.approx(raw)
        assert reward == pytest.approx(raw / NORMALIZATION_FACTOR)

    def test_finish_with_checkpoint_and_progress(self):
        prev = _make_state(
            checkpoint_index=9, progress_distance=900.0, is_finished=False
        )
        curr = _make_state(
            checkpoint_index=10,
            progress_distance=1000.0,
            speed=150.0,
            is_finished=True,
        )
        reward, components = compute_reward(prev, curr)

        assert components["checkpoint"] == 50.0
        assert components["progress"] == pytest.approx(100.0 * 0.1)
        assert components["speed"] == pytest.approx(0.01 * 150.0)
        assert components["finish"] == 500.0
        assert reward > 0

    def test_backwards_and_stuck_combined(self):
        prev = _make_state(progress_distance=100.0)
        curr = _make_state(progress_distance=90.0, speed=0.5)
        reward, components = compute_reward(prev, curr, is_stuck=True)

        assert components["backwards"] == -1.0
        assert components["stuck"] == -10.0
        assert components["progress"] == pytest.approx(-10.0 * 0.1)
        assert reward < 0

    def test_no_change_yields_only_speed_bonus(self):
        prev = _make_state(
            speed=30.0, checkpoint_index=1, progress_distance=50.0, is_finished=False
        )
        curr = _make_state(
            speed=30.0, checkpoint_index=1, progress_distance=50.0, is_finished=False
        )
        _, components = compute_reward(prev, curr)

        assert components["checkpoint"] == 0.0
        assert components["progress"] == pytest.approx(0.0)
        assert components["speed"] == pytest.approx(0.01 * 30.0)
        assert components["finish"] == 0.0
        assert components["backwards"] == 0.0
        assert components["stuck"] == 0.0
        assert components["raw_total"] == pytest.approx(0.01 * 30.0)
