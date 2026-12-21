"""Not used by any code. Kept for archival purposes only."""


class FixedRangeNormalizer:
    """Legacy min-max reward normalizer keyed by environment/network name."""

    def __init__(self):
        """Initialize preset reward extremes for known training networks.

        Requires: nothing.
        Effects: populates self.env_extremes with hardcoded min/max bounds.
        Returns: None.
        Raises: nothing.
        """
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
        """Expand the recorded [min, max] range for key to include reward.

        Requires: key is hashable; reward is a comparable finite number.
        Effects: initializes or updates self.env_extremes[key].
        Returns: None.
        Raises: nothing.
        """
        # If the environment is new, initialize its min and max with the first reward
        if key not in self.env_extremes:
            self.env_extremes[key] = {'min': reward, 'max': reward}
        else:
            # Update the min and max values for the environment if the new reward is outside the current range
            self.env_extremes[key]['min'] = min(self.env_extremes[key]['min'], reward)
            self.env_extremes[key]['max'] = max(self.env_extremes[key]['max'], reward)

    def normalize(self, key, reward):
        """Scale reward into [0, 1] using the recorded extremes for key.

        Requires: key exists in self.env_extremes; reward is numeric.
        Effects: none.
        Returns: 0 if min_reward == max_reward; otherwise (reward - min) / (max - min).
        Raises: KeyError if key has not been registered or seen by update().
        """
        # Retrieve the min and max rewards for the environment
        min_reward = self.env_extremes[key]['min']
        max_reward = self.env_extremes[key]['max']
        
        # Avoid division by zero if min and max are the same
        if min_reward == max_reward:
            return 0
        
        # Normalize the reward to the range around [0, 1]
        normalized_reward = (reward - min_reward) / (max_reward - min_reward)
        return normalized_reward
