'''
@Author: WANG Maonan
@Date: 2024-03-23 19:15:53
@Description: 奖励归一化 & 固定范围标准化
@LastEditTime: 2024-03-24 19:03:24
'''

import math
from collections import namedtuple

NormalizerStats = namedtuple('NormalizerStats', 'n mean var')

class FixedRangeNormalizer:
    def __init__(self):
        self.env_extremes = {
            "train_four_3__2phases.net.xml": {'min': 0.09, 'max': 1},
            "train_four_3__4phases.net.xml": {'min': 0.043, 'max': 1},
            "train_four_3__4phases_s.net.xml": {'min': 0.043, 'max': 1},
            "train_four_345__4phases.net.xml": {'min': 0.043, 'max': 1},
            "train_four_345__4phases_s.net.xml": {'min': 0.042, 'max': 1},
            "train_four_345__6phases.net.xml": {'min': 0.037, 'max': 1},
            "train_three_3__3phases.net.xml": {'min': 0.05, 'max': 1},
            "train_three_3__3phases_s.net.xml": {'min': 0.05, 'max': 1},
        }  # Dictionary to store min and max rewards for each environment

    def update(self, key, reward) -> None:
        # If the environment is new, initialize its min and max with the first reward
        if key not in self.env_extremes:
            self.env_extremes[key] = {'min': reward, 'max': reward}
        else:
            # Update the min and max values for the environment if the new reward is outside the current range
            self.env_extremes[key]['min'] = min(self.env_extremes[key]['min'], reward)
            self.env_extremes[key]['max'] = max(self.env_extremes[key]['max'], reward)

    def normalize(self, key, reward):
        # Retrieve the min and max rewards for the environment
        min_reward = self.env_extremes[key]['min']
        max_reward = self.env_extremes[key]['max']
        
        # Avoid division by zero if min and max are the same
        if min_reward == max_reward:
            return 0
        
        # Normalize the reward to the range around [0, 1]
        normalized_reward = (reward - min_reward) / (max_reward - min_reward)
        return normalized_reward


class RewardNormalizer:
    """Running mean and variance of the rewards seen so far (Welford's method).

    AF: (n, mean, var) are the count, mean and variance of every reward given to update().
    RI: n is an int >= 0; with n == 0 the mean and the sum of squares are 0;
        the sum of squared differences is >= 0 (up to rounding); the mean is finite.
    """

    def __init__(self) -> None:
        self._n = 0
        self._mean = 0.0
        self._mean_diff = 0.0
        assert self._check_rep()

    def _check_rep(self):
        assert isinstance(self._n, int) and self._n >= 0, 'n must be an int >= 0'
        assert self._n > 0 or (self._mean == 0 and self._mean_diff == 0), 'empty normalizer must be all zero'
        assert self._mean_diff >= -1e-9, 'sum of squared differences cannot be negative'
        assert math.isfinite(self._mean), 'mean must be finite'
        return True

    @property
    def n(self):
        return self._n

    @property
    def mean(self):
        return self._mean

    @property
    def var(self):
        return self._mean_diff / self._n if self._n > 1 else 0.0

    def snapshot(self):
        assert self._check_rep()
        return NormalizerStats(self._n, self._mean, self.var)

    def update(self, reward) -> None:
        assert self._check_rep()
        if not math.isfinite(reward):
            raise ValueError(f'reward must be a finite number, got {reward!r}')
        self._n += 1
        last_mean = self._mean
        self._mean += (reward - last_mean) / self._n
        self._mean_diff += (reward - last_mean) * (reward - self._mean)
        assert self._check_rep()

    def normalize(self, reward):
        assert self._check_rep()
        if self._n < 2:
            return reward
        std = self.var ** 0.5
        return (reward - self._mean) / (std + 1e-8)
