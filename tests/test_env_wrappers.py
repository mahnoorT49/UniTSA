"""Bugs B2, B3, B4 and partition tests for the two wrappers"""
import gymnasium as gym
import numpy as np
import pytest

from sumo_env.base_wrapper import base_wrapper
from sumo_env.data_augmentation_wrapper import data_augmentation_wrapper


class FakeEnv(gym.Env):
    """Stands in for the real environment. Only the observation shape matters."""
    observation_space = gym.spaces.Box(low=0, high=3, shape=(5, 12, 7))
    action_space = gym.spaces.Discrete(2)


def make_augmenter(**flags):
    settings = dict(is_shuffle=False, is_change_lane=False, is_flow_scale=False,
                    is_noise=False, is_mask=False)
    settings.update(flags)
    return data_augmentation_wrapper(FakeEnv(), **settings)


def make_obs():
    return np.full((5, 12, 7), 0.5, dtype=np.float32)


# ---------------- B2: _noise multiplies 12 movements by 8 random numbers ----------------
def test_b2_noise_keeps_the_shape_and_stays_within_ten_percent():
    wrapper = make_augmenter(is_noise=True)
    np.random.seed(0)                       # first rand() is 0.54, so the noise branch runs
    obs = make_obs()
    out = wrapper._noise(obs.copy())
    assert out.shape == (5, 12, 7)
    assert np.all(out[:, :, 0] >= 0.5 * 0.9 - 1e-6)
    assert np.all(out[:, :, 0] <= 0.5 * 1.1 + 1e-6)


def test_b2_noise_leaves_other_columns_alone():
    wrapper = make_augmenter(is_noise=True)
    np.random.seed(0)
    obs = make_obs()
    out = wrapper._noise(obs.copy())
    assert np.array_equal(out[:, :, 1:], obs[:, :, 1:])


# ---------------- B3: observation[:] is a view, so the caller's array changes ----------------
@pytest.mark.parametrize('flag', ['is_flow_scale', 'is_noise', 'is_mask'])
def test_b3_observation_does_not_change_the_callers_array(flag):
    wrapper = make_augmenter(**{flag: True})
    obs = make_obs()
    before = obs.copy()
    for seed in range(20):                  # random augmentations: try several draws
        np.random.seed(seed)
        wrapper.observation(obs)
    assert np.array_equal(obs, before)


def test_b3_change_lane_does_not_change_the_callers_array():
    wrapper = make_augmenter(is_change_lane=True)
    wrapper._new_lane_num = np.full(12, 1.0, dtype=np.float32)
    obs = make_obs()
    obs[:, :, 4] = 0.2
    before = obs.copy()
    wrapper.observation(obs)
    assert np.array_equal(obs, before)


# ---------------- augmentation partitions ----------------
def test_no_flag_returns_equal_values():
    wrapper = make_augmenter()
    obs = make_obs()
    assert np.array_equal(wrapper.observation(obs), obs)


def test_shuffle_is_a_permutation_of_the_movements():
    wrapper = make_augmenter(is_shuffle=True)
    wrapper._idx = list(range(11, -1, -1))
    obs = np.arange(5 * 12 * 7, dtype=np.float32).reshape(5, 12, 7)
    out = wrapper._shuffle(obs)
    assert np.array_equal(out, obs[:, ::-1])
    assert sorted(map(tuple, out[0])) == sorted(map(tuple, obs[0]))


@pytest.mark.parametrize('seed', range(10))
def test_flow_scale_ratio_is_between_0_8_and_1_2(seed):
    wrapper = make_augmenter(is_flow_scale=True)
    np.random.seed(seed)
    out = wrapper._flow_scale(make_obs())
    ratio = out[0, 0, 0] / 0.5
    assert 0.8 - 1e-6 <= ratio <= 1.2 + 1e-6
    assert np.allclose(out[:, :, 0], out[0, 0, 0])        # same ratio everywhere


def test_flow_scale_only_touches_the_occupancy_column():
    wrapper = make_augmenter(is_flow_scale=True)
    out = wrapper._flow_scale(make_obs())
    assert np.array_equal(out[:, :, 1:], make_obs()[:, :, 1:])


def test_mask_zeroes_exactly_one_time_slice_of_column_5():
    wrapper = make_augmenter(is_mask=True)
    np.random.seed(0)                       # first rand() is 0.54, so the mask branch runs
    out = wrapper._mask(make_obs())
    zero_slices = [t for t in range(5) if np.all(out[t, :, 5] == 0)]
    assert len(zero_slices) == 1
    assert np.all(out[:, :, :5] == 0.5)


# ---------------- base_wrapper helpers ----------------
class SpyNormalizer:
    def __init__(self):
        self.updates, self.normalizes = 0, 0

    def update(self, reward):
        self.updates += 1

    def normalize(self, reward):
        self.normalizes += 1
        return 12345.0


class OneStepEnv(gym.Env):
    """Returns one fixed traffic state, whose single vehicle has waited 10 seconds."""
    observation_space = gym.spaces.Box(low=0, high=3, shape=(5, 12, 7))
    action_space = gym.spaces.Discrete(2)

    def step(self, action):
        tls = dict(can_perform_action=True, last_step_occupancy=[50],
                   movement_directions={'m1': 's'}, movement_lane_numbers={'m1': 2},
                   this_phase=[1], next_phase=[0])
        observations = dict(tls={'J1': tls}, vehicle={'v1': {'waiting_time': 10}})
        return observations, 0.0, False, False, {}


def make_base(spy=None):
    wrapper = base_wrapper(OneStepEnv(), root_folder='unused', env_dict={})
    wrapper.tls_id, wrapper.movement_ids, wrapper.key = 'J1', ['m1'], 'k'
    wrapper.reward_normalizer = {'k': spy or SpyNormalizer()}
    return wrapper


# ---------------- B4: dead reward lines ----------------
def test_b4_step_returns_the_raw_mean_reward():
    _, reward, _, _, _ = make_base().step(0)
    assert reward == pytest.approx(0.1)               # 1 / 10 seconds


def test_b4_step_does_not_compute_a_normalised_reward_it_throws_away():
    spy = SpyNormalizer()
    make_base(spy).step(0)
    assert spy.normalizes == 0


def test_step_still_keeps_the_normalizer_statistics_up_to_date():
    spy = SpyNormalizer()
    make_base(spy).step(0)
    assert spy.updates == 1


# ---------------- _direction_to_flags: partitions ----------------
@pytest.mark.parametrize('direction, flags', [
    ('s', [1, 0, 0]), ('l', [0, 1, 0]), ('r', [0, 0, 1]),
    ('t', [0, 0, 0]), ('', [0, 0, 0]), ('S', [0, 0, 0])])      # other and wrong case
def test_direction_to_flags(direction, flags):
    assert make_base()._direction_to_flags(direction) == flags


# ---------------- _process_normalized_reward: partitions and boundaries ----------------
def info_and_reward(waits):
    wrapper = make_base()
    state = {f'v{i}': {'waiting_time': w} for i, w in enumerate(waits)}
    reward = wrapper._process_normalized_reward(state)
    return wrapper.info_avg_waiting_time, reward


@pytest.mark.parametrize('waits, average, reward', [
    ([], 0, 1),                      # no vehicles
    ([0], 0, 1),                     # one vehicle that has not waited
    ([10], 10, 0.1),                 # one vehicle
    ([10, 30], 20, 0.05),            # many vehicles
    ([59], 59, 1 / 59),              # just under the clip
    ([60], 60, 1 / 60),              # exactly at the clip
    ([61], 60, 1 / 60),              # just over: clipped to 60
    ([600], 60, 1 / 60),             # far over
])
def test_normalized_reward(waits, average, reward):
    wrapper = make_base()
    wrapper.info_avg_waiting_time = []
    state = {f'v{i}': {'waiting_time': w} for i, w in enumerate(waits)}
    assert wrapper._process_normalized_reward(state) == pytest.approx(reward)
    assert wrapper.info_avg_waiting_time == [pytest.approx(average)]


# ---------------- _process_obs: shape and padding ----------------
def test_process_obs_pads_to_12_rows_and_has_7_columns():
    rows = make_base()._process_obs(
        dict(last_step_occupancy=[50], movement_directions={'m1': 's'},
             movement_lane_numbers={'m1': 2}, this_phase=[1], next_phase=[0]))
    assert len(rows) == 12 and all(len(r) == 7 for r in rows)
    assert rows[0] == [0.5, 1, 0, 0, 0.4, 1, 0]
    assert all(r == [0] * 7 for r in rows[1:])
