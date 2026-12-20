"""RewardNormalizer: partitions, invariants, rep exposure (Person 2)."""
import math
import pickle
import statistics

import pytest

from sumo_env import reward_utils
from sumo_env.reward_utils import RewardNormalizer


def fed(*rewards):
    normalizer = RewardNormalizer()
    for r in rewards:
        normalizer.update(r)
    return normalizer


# ---- n = 0, 1, 2+ ----
def test_new_normalizer_is_empty():
    assert tuple(RewardNormalizer().snapshot()) == (0, 0.0, 0.0)


def test_with_n_below_2_normalize_returns_the_reward_unchanged():
    assert RewardNormalizer().normalize(5.0) == 5.0
    assert fed(3.0).normalize(5.0) == 5.0


def test_with_n_2_normalize_uses_mean_and_std():
    normalizer = fed(1.0, 3.0)                      # mean 2, population std 1
    assert normalizer.normalize(4.0) == pytest.approx(2.0, abs=1e-6)


def test_matches_the_statistics_module():
    data = [0.1, 0.5, 0.2, 0.9, 0.4, 0.4]
    stats = fed(*data).snapshot()
    assert stats.n == 6
    assert stats.mean == pytest.approx(statistics.mean(data))
    assert stats.var == pytest.approx(statistics.pvariance(data))


def test_constant_rewards_do_not_divide_by_zero():
    assert fed(2.0, 2.0, 2.0).normalize(2.0) == 0.0


def test_negative_and_zero_rewards_are_accepted():
    fed(-1.0, 0.0, 0.0)


# ---- bad input ----
@pytest.mark.parametrize('bad', [float('nan'), float('inf'), -float('inf')])
def test_update_rejects_non_finite_rewards_and_stays_unchanged(bad):
    normalizer = fed(1.0, 2.0)
    with pytest.raises(ValueError):
        normalizer.update(bad)
    assert normalizer.snapshot().n == 2


# ---- rep exposure ----
@pytest.mark.parametrize('name', ['n', 'mean', 'var'])
def test_public_values_are_read_only(name):
    normalizer = fed(1.0, 2.0)
    with pytest.raises(AttributeError):
        setattr(normalizer, name, 99)


def test_snapshot_does_not_follow_later_updates():
    normalizer = fed(1.0, 2.0)
    before = normalizer.snapshot()
    normalizer.update(10.0)
    assert before.n == 2 and normalizer.snapshot().n == 3


def test_check_rep_catches_a_corrupted_normalizer():
    normalizer = fed(1.0)
    normalizer._n = -1                               # only a test may do this
    with pytest.raises(AssertionError):
        normalizer.update(1.0)


def test_survives_pickle():
    normalizer = fed(1.0, 2.0, 4.0)
    assert pickle.loads(pickle.dumps(normalizer)).snapshot() == normalizer.snapshot()

def test_unused_fixed_range_normalizer_is_gone_from_reward_utils():
    assert not hasattr(reward_utils, 'FixedRangeNormalizer')
