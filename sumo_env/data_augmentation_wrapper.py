'''
@Author: WANG Maonan
@Date: 2022-06-16 21:51:03
@Description: Including five data augmentation methods:
- Intersection-specific:
  - row shuffle
  - change lane num
  - flow scale
- General data augmentation:
  - noise traffic
  - mask part movement info
@LastEditTime: 2024-03-25 08:35:42
'''
import logging
import numpy as np
import gymnasium as gym

EXPECTED_MOVEMENTS = 12
OCCUPANCY_COL = 0
LANE_NUM_COL = 4
NOW_PHASE_COL = 5
FLOW_SCALE_MIN = 0.8
FLOW_SCALE_SPAN = 0.4
NOISE_MIN = 0.9
NOISE_SPAN = 0.2
AUG_PROBABILITY = 0.5
LANE_NUM_CHOICES = (0.2, 0.4, 0.6, 0.8, 1.0)
LANE_NUM_PROBS = (0.4, 0.4, 0.1, 0.05, 0.05)


class data_augmentation_wrapper(gym.ObservationWrapper):
    """Observation wrapper applying configurable traffic-state augmentations on copied arrays."""

    def __init__(
        self,
        env: gym.Env,
        is_shuffle: bool = True,
        is_change_lane: bool = False,
        is_flow_scale: bool = True, 
        is_noise: bool = False,
        is_mask: bool = False,
    ):
        """Initialize the traffic-state augmentation wrapper.

        Requires: env is a gym.Env whose observation_space.shape[-2] == EXPECTED_MOVEMENTS (12).
        Effects: stores augmentation flags and initializes self._idx to range(12).
        Returns: None.
        Raises: AssertionError if observation_space does not have 12 movements along axis -2.
        """
        super().__init__(env)
        self.logger = logging.getLogger(__name__)
        self.is_shuffle = is_shuffle  # Whether to permute movement rows per episode
        self.is_change_lane = is_change_lane
        self.is_flow_scale = is_flow_scale
        self.is_noise = is_noise
        self.is_mask = is_mask
        self._phase_num = self.observation_space.shape[-2]
        assert self._phase_num == EXPECTED_MOVEMENTS, f'Expected {EXPECTED_MOVEMENTS} movements.'
        self._idx = list(range(self._phase_num))
        

    def _shuffle(self, observation):
        """Permute movement rows in every time slice using self._idx.

        Example:
            [[[0, 0, 0], [1, 1, 1], [2, 2, 2]]] -> [[[0, 0, 0], [2, 2, 2], [1, 1, 1]]]

        Requires: observation is a 3D numpy array with shape (T, 12, 7).
        Effects: none (advanced indexing returns a fresh copy without mutating observation).
        Returns: new numpy array with each time slice's 12 movements permuted by self._idx.
        Raises: IndexError if observation lacks 12 rows along axis 1.
        """
        self.logger.debug(f'Shuffle, {self.is_shuffle}, --> {self._idx}')
        
        # Apply the shuffle index to each 2D slice in the 3D array
        return observation[:, self._idx]
    

    def _change_lane_num(self, observation):
        """Replace normalized lane counts (column index 4) using self._new_lane_num.

        Lane counts 1..5 are normalized to 0.2, 0.4, 0.6, 0.8, 1.0 (zero-padding rows stay 0).

        Requires: observation is a mutable (T, 12, 7) numpy array; self._new_lane_num has shape (12,).
        Effects: mutates column 4 of observation in place (zero-lane padding rows stay 0).
        Returns: observation with updated lane-count column.
        Raises: AttributeError if self._new_lane_num has not been initialized.
        """
        _raw_lane_num = observation[0, :, LANE_NUM_COL]  # Original normalized lane counts

        # Compute the ratio of new to old lane numbers, with zero division handling
        _ratio = np.divide(
            self._new_lane_num, _raw_lane_num, 
            out=np.zeros_like(self._new_lane_num), 
            where=_raw_lane_num != 0
        )  # Scale ratio between new and original lane counts

        # Apply the ratio so rows originally equal to 0 remain 0
        final_new_lane_num = _raw_lane_num * _ratio

        # Update lane count column across all time slices
        observation[:, :, LANE_NUM_COL] = final_new_lane_num

        return observation
    
    def _flow_scale(self, observation):
        """Uniformly scale occupancy across all movements so the agent focuses on relative flow.

        Requires: observation is a mutable (T, 12, 7) float numpy array.
        Effects: mutates occupancy column (:, :, 0) of observation in place by a uniform factor in [0.8, 1.2).
        Returns: observation with scaled occupancy values.
        Raises: IndexError if observation is not 3D.
        """
        # Generate a random scaling factor in [FLOW_SCALE_MIN, FLOW_SCALE_MIN + FLOW_SCALE_SPAN)
        _ratio = FLOW_SCALE_MIN + FLOW_SCALE_SPAN * np.random.rand()

        # Apply the scaling factor to the occupancy column of each 2D slice
        observation[:, :, OCCUPANCY_COL] *= _ratio

        return observation

    def _noise(self, observation):
        """Multiply each movement's occupancy (column 0) by a per-movement random factor in [0.9, 1.1).

        Requires: observation is a mutable (T, 12, 7) float numpy array; self._phase_num == 12.
        Effects: with probability 0.5, mutates occupancy column (:, :, 0) in place by per-movement
                 random factors in [0.9, 1.1).
        Returns: observation with the same shape (T, 12, 7).
        Raises: ValueError if observation's movement axis size differs from self._phase_num.
        """
        if np.random.rand() > AUG_PROBABILITY:
            self.logger.debug('Add noise in traffic flow.')
            _noise = NOISE_MIN + NOISE_SPAN * np.random.rand(self._phase_num)
            observation[:, :, OCCUPANCY_COL] = observation[:, :, OCCUPANCY_COL] * _noise
        return observation

    def _mask(self, observation):
        """Randomly mask out the current-phase column in one time slice.

        Requires: observation is a mutable (T, 12, 7) numpy array with T >= 1.
        Effects: with probability 0.5, zeroes out column 5 (is_now_phase) in one randomly chosen time slice.
        Returns: observation with the same shape (T, 12, 7).
        Raises: ValueError if observation has 0 time slices.
        """
        if np.random.rand() > AUG_PROBABILITY:
            self.logger.debug('Add mask in movement info.')
            _slice = list(range(observation.shape[0]))
            _mask_index = np.random.choice(_slice)  # Pick a random time slice
            observation[_mask_index, :, [NOW_PHASE_COL]] = 0  # Zero out is_now_phase for that slice
        return observation

    def observation(self, observation):
        """Requires: observation is a (T, 12, 7) numpy array (with T >= 1 if is_mask is True).
        Effects: none on the caller's array; every augmentation runs on a fresh copy.
        Returns: copy of observation with enabled augmentations (shuffle, change_lane,
                 flow_scale, noise, mask) applied in that order.
        Raises: AttributeError if is_change_lane is True and reset() has not initialized _new_lane_num.
        """
        obs_wrapper = observation.copy()
        if self.is_shuffle:
            obs_wrapper = self._shuffle(obs_wrapper)
        if self.is_change_lane:
            obs_wrapper = self._change_lane_num(obs_wrapper)
        if self.is_flow_scale:
            obs_wrapper = self._flow_scale(obs_wrapper)
        if self.is_noise:
            obs_wrapper = self._noise(obs_wrapper)
        if self.is_mask:
            obs_wrapper = self._mask(obs_wrapper)
        return obs_wrapper


    def step(self, action):
        """Steps through the environment and augments the resulting observation.

        Requires: action is valid for the wrapped environment (and reset() was called if is_change_lane is True).
        Effects: steps self.env with action.
        Returns: (augmented_observation, reward, truncated, done, info).
        Raises: Exception if the wrapped environment step fails.
        """
        observation, reward, truncated, done, info = self.env.step(action)
        return self.observation(observation), reward, truncated, done, info


    def reset(self, **kwargs):
        """Reset the environment with kwargs and sample episode-level augmentation parameters.

        Requires: kwargs are accepted by self.env.reset.
        Effects: resets self.env; shuffles self._idx in place if is_shuffle is True;
                 samples self._new_lane_num if is_change_lane is True.
        Returns: (augmented_observation, info_dict) where info_dict is {}.
        Raises: Exception if the wrapped environment reset fails.
        """
        obs, _ = self.env.reset(**kwargs)

        if self.is_shuffle:
            # Shuffle movement order once per episode
            np.random.shuffle(self._idx)
        
        if self.is_change_lane:
            self._new_lane_num = np.random.choice(
                np.array(LANE_NUM_CHOICES, dtype=np.float32), 
                (self._phase_num,), 
                p=LANE_NUM_PROBS,
            )  # Resample normalized lane counts for all 12 movements

        return self.observation(obs), {}
