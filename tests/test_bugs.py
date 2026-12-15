"""Bug registry: every bug has a regression test, and every fix still holds (Person 3)."""
import ast
import os

import gymnasium as gym
import numpy as np
import pytest

from sumo_env.data_augmentation_wrapper import data_augmentation_wrapper
from tsl import TSLError, compile_source

TESTS = os.path.dirname(os.path.abspath(__file__))

BUGS = {
    'B1': ('lexer hyphen', 'test_tsl_partitions.py', 'test_b1_'),
    'B2': ('noise shape', 'test_env_wrappers.py', 'test_b2_'),
    'B3': ('observation view', 'test_env_wrappers.py', 'test_b3_'),
    'B4': ('dead reward lines', 'test_env_wrappers.py', 'test_b4_'),
    'B5': ('deep nesting crash', 'test_tsl_partitions.py', 'test_depth_over_limit'),
}


def names_of_tests_in(filename):
    with open(os.path.join(TESTS, filename), encoding='utf-8') as handle:
        tree = ast.parse(handle.read())
    return [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]


@pytest.mark.parametrize('bug', sorted(BUGS))
def test_every_bug_has_at_least_one_regression_test(bug):
    title, filename, prefix = BUGS[bug]
    matches = [n for n in names_of_tests_in(filename) if n.startswith(prefix)]
    assert matches, f'{bug} ({title}): no test starting with {prefix} in {filename}'


def test_every_bug_prefixed_test_belongs_to_a_known_bug():
    known = {'b1', 'b2', 'b3', 'b4', 'b5'}
    for name in sorted(os.listdir(TESTS)):
        if name.endswith('.py'):
            for test in names_of_tests_in(name):
                if test.startswith('test_b') and test[6].isdigit():
                    assert test[5:7] in known, f'{name}: {test}'


# ---- the fixes still hold, checked through public interfaces ----
@pytest.mark.parametrize('parser', ['hand', 'antlr'])
def test_still_fixed_b1_subtraction_without_spaces(parser):
    source = 'rule a: when ns_occupancy-ew_occupancy > 0.05 then keep;'
    assert compile_source(source, parser=parser)['rules'][0].name == 'a'


@pytest.mark.parametrize('parser', ['hand', 'antlr'])
def test_still_fixed_b5_deep_nesting_is_a_tsl_error(parser):
    source = 'rule a: when ' + '(' * 5000 + 'ns_green' + ')' * 5000 + ' then keep;'
    with pytest.raises(TSLError):
        compile_source(source, parser=parser)


class FakeEnv(gym.Env):
    observation_space = gym.spaces.Box(low=0, high=3, shape=(5, 12, 7))
    action_space = gym.spaces.Discrete(2)


def augmenter(**flags):
    settings = dict(is_shuffle=False, is_change_lane=False, is_flow_scale=False,
                    is_noise=False, is_mask=False)
    settings.update(flags)
    return data_augmentation_wrapper(FakeEnv(), **settings)


def test_still_fixed_b2_noise_runs_and_keeps_the_shape():
    np.random.seed(0)
    out = augmenter(is_noise=True)._noise(np.full((5, 12, 7), 0.5, dtype=np.float32))
    assert out.shape == (5, 12, 7)


def test_still_fixed_b3_augmentation_leaves_the_input_alone():
    obs = np.full((5, 12, 7), 0.5, dtype=np.float32)
    np.random.seed(1)
    augmenter(is_flow_scale=True).observation(obs)
    assert np.all(obs == 0.5)
