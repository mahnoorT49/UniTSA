'''
@Author: WANG Maonan
@Date: 2024-03-23 19:15:53
@Description: Running reward normalization (Welford's algorithm)
@LastEditTime: 2024-03-24 19:03:24
'''

import math
from collections import namedtuple

MIN_SAMPLES_FOR_NORMALIZE = 2
REP_TOLERANCE = 1e-9
STD_EPSILON = 1e-8

NormalizerStats = namedtuple('NormalizerStats', 'n mean var')

class RewardNormalizer:
    """Running mean and variance of the rewards seen so far (Welford's method).

    AF: (n, mean, var) are the count, mean and variance of every reward given to update().
    RI: n is an int >= 0; with n == 0 the mean and the sum of squares are 0;
        the sum of squared differences is >= 0 (up to rounding); the mean is finite.
    """

    def __init__(self) -> None:
        """Requires: nothing.
        Effects: initializes an empty RewardNormalizer with n=0, mean=0.0, _mean_diff=0.0, and checks rep.
        Returns: a new RewardNormalizer instance.
        Raises: AssertionError if initial representation invariant fails.
        """
        self._n = 0
        self._mean = 0.0
        self._mean_diff = 0.0
        assert self._check_rep()

    def _check_rep(self):
        assert isinstance(self._n, int) and self._n >= 0, 'n must be an int >= 0'
        assert self._n > 0 or (self._mean == 0 and self._mean_diff == 0), 'empty normalizer must be all zero'
        assert self._mean_diff >= -REP_TOLERANCE, 'sum of squared differences cannot be negative'
        assert math.isfinite(self._mean), 'mean must be finite'
        return True

    @property
    def n(self):
        """Requires: nothing.
        Effects: none.
        Returns: int count of finite rewards passed to update() so far.
        Raises: nothing.
        """
        return self._n

    @property
    def mean(self):
        """Requires: nothing.
        Effects: none.
        Returns: float running mean of seen rewards (0.0 when n == 0).
        Raises: nothing.
        """
        return self._mean

    @property
    def var(self):
        """Requires: nothing.
        Effects: none.
        Returns: float population variance (_mean_diff / n for n > 1, else 0.0).
        Raises: nothing.
        """
        return self._mean_diff / self._n if self._n > 1 else 0.0

    def snapshot(self):
        """Requires: nothing.
        Effects: checks rep before and after reading stats.
        Returns: a NormalizerStats(n, mean, var) copy; later updates do not change it.
        Raises: AssertionError if the representation invariant is broken.
        """
        assert self._check_rep()
        stats = NormalizerStats(self._n, self._mean, self.var)
        assert self._check_rep()
        return stats

    def update(self, reward) -> None:
        """Requires: reward is a finite number.
        Effects: checks rep; increments n by 1 and updates running mean and sum of squared differences;
                 checks rep. A non-finite reward raises ValueError and leaves state unchanged.
        Returns: None.
        Raises: ValueError if reward is not finite; AssertionError if the rep invariant is broken.
        """
        assert self._check_rep()
        if not math.isfinite(reward):
            raise ValueError(f'reward must be a finite number, got {reward!r}')
        self._n += 1
        last_mean = self._mean
        self._mean += (reward - last_mean) / self._n
        self._mean_diff += (reward - last_mean) * (reward - self._mean)
        assert self._check_rep()

    def normalize(self, reward):
        """Requires: reward is a number.
        Effects: checks rep before and after computing the normalized reward; leaves state unchanged.
        Returns: reward unchanged while fewer than 2 rewards have been seen;
                 otherwise (reward - mean) / (std + 1e-8).
        Raises: AssertionError if the representation invariant is broken.
        """
        assert self._check_rep()
        if self._n < MIN_SAMPLES_FOR_NORMALIZE:
            result = reward
        else:
            result = (reward - self._mean) / (self.var ** 0.5 + STD_EPSILON)
        assert self._check_rep()
        return result
