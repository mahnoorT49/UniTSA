"""JunctionState: invariants, immutability, no rep exposure"""
import pickle

import numpy as np
import pytest

from sumo_env.junction_state import COLUMNS, ROWS, JunctionState

REAL = [0.5, 1, 0, 0, 0.4, 1, 0]        # occupancy 50%, straight, 2 lanes, green now
PAD = [0] * 7


def obs(real_rows=(REAL,)):
    rows = [list(r) for r in real_rows]
    return rows + [list(PAD) for _ in range(ROWS - len(rows))]


# ---- from_obs: partitions ----
def test_empty_junction_is_valid():
    assert JunctionState.from_obs(obs([])).n_real() == 0


@pytest.mark.parametrize('how_many', [1, 4, 11, 12])
def test_n_real_counts_rows_with_lanes(how_many):
    assert JunctionState.from_obs(obs([REAL] * how_many)).n_real() == how_many


def test_accepts_a_numpy_float32_array():
    JunctionState.from_obs(np.array(obs(), dtype=np.float32))


@pytest.mark.parametrize('shape', [(11, 7), (13, 7), (12, 6), (12, 8), (7,), (5, 12, 7)])
def test_from_obs_rejects_wrong_shapes(shape):
    with pytest.raises(ValueError, match='shape'):
        JunctionState.from_obs(np.zeros(shape))


# ---- one test per rule of the representation ----
def broken(column, value, row=0):
    data = obs()
    data[row][column] = value
    return data


@pytest.mark.parametrize('data, rule', [
    (broken(0, -0.01), 'RI2'), (broken(0, 1.01), 'RI2'), (broken(0, float('nan')), 'RI2'),
    (broken(1, 2), 'RI3'), (broken(1, 0.5), 'RI3'),
    (obs([[0.5, 1, 1, 0, 0.4, 0, 0]]), 'RI3'),                     # two directions at once
    (broken(4, 1.2), 'RI4'), (broken(4, -0.2), 'RI4'),
    (broken(5, 2), 'RI5'), (broken(6, -1), 'RI5'),
    (broken(0, 0.3, row=5), 'RI6'),                                # occupancy on a padding row
    (obs([PAD, REAL]), 'RI7'),                                     # real row after padding
])
def test_each_invariant_is_enforced(data, rule):
    with pytest.raises(ValueError, match=rule):
        JunctionState.from_obs(data)


@pytest.mark.parametrize('value', [0, 1])
def test_boundary_values_are_accepted(value):
    JunctionState.from_obs(broken(0, value))              # occupancy 0 and 1
    JunctionState.from_obs(broken(4, 1.0 if value else 0.2))


# ---- methods ----
def test_green_movements_lists_rows_in_the_current_phase():
    moving = [0.1, 0, 1, 0, 0.2, 0, 1]
    state = JunctionState.from_obs(obs([REAL, moving, REAL]))
    assert state.green_movements() == (0, 2)


def test_as_array_has_the_right_shape_and_values():
    array = JunctionState.from_obs(obs()).as_array()
    assert array.shape == (ROWS, COLUMNS) and array.dtype == np.float32
    assert list(array[0]) == pytest.approx(REAL)


def test_with_row_returns_a_new_state_and_leaves_the_old_one():
    old = JunctionState.from_obs(obs())
    new = old.with_row(0, [0.9, 0, 1, 0, 0.4, 0, 1])
    assert old.rows()[0][0] == 0.5 and new.rows()[0][0] == 0.9


def test_with_row_checks_the_invariants():
    with pytest.raises(ValueError, match='RI2'):
        JunctionState.from_obs(obs()).with_row(0, [5, 0, 0, 0, 0.4, 0, 0])


@pytest.mark.parametrize('index', [-1, 12])
def test_with_row_rejects_a_bad_index(index):
    with pytest.raises(IndexError):
        JunctionState.from_obs(obs()).with_row(index, REAL)


def test_equal_states_are_equal_and_hash_the_same():
    a, b = JunctionState.from_obs(obs()), JunctionState.from_obs(obs())
    assert a == b and hash(a) == hash(b)
    assert a != a.with_row(0, [0.9, 0, 1, 0, 0.4, 0, 1])


# ---- rep exposure ----
def test_changing_the_input_array_afterwards_does_not_change_the_state():
    source = np.array(obs(), dtype=np.float32)
    state = JunctionState.from_obs(source)
    source[0, 0] = 0.99
    assert state.rows()[0][0] == 0.5


def test_changing_the_array_from_as_array_does_not_change_the_state():
    state = JunctionState.from_obs(obs())
    state.as_array()[0, 0] = 0.99
    assert state.rows()[0][0] == 0.5


def test_as_array_gives_a_new_array_each_time():
    state = JunctionState.from_obs(obs())
    assert state.as_array() is not state.as_array()


def test_rows_cannot_be_changed():
    rows = JunctionState.from_obs(obs()).rows()
    assert isinstance(rows, tuple) and all(isinstance(r, tuple) for r in rows)
    with pytest.raises(TypeError):
        rows[0] = PAD


def test_attributes_cannot_be_reassigned():
    state = JunctionState.from_obs(obs())
    with pytest.raises(AttributeError):
        state._rows = ()
    with pytest.raises(AttributeError):
        state.anything = 1


def test_survives_pickle_for_subprocess_environments():
    state = JunctionState.from_obs(obs())
    assert pickle.loads(pickle.dumps(state)) == state
