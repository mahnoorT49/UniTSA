"""Rep exposure: no ADT leaks its inside through its inputs or its outputs (Person 3)."""
import copy
import dataclasses

import numpy as np
import pytest

from runtime.event_log import Event, EventLog
from runtime.metrics_store import MetricsStore
from runtime.telemetry import TelemetryRecord
from sumo_env.junction_state import JunctionState
from sumo_env.reward_utils import RewardNormalizer
from tsl import compile_source
from tsl.ast_nodes import Action, Block, Dataset, Metric, Program, Rule
from tsl.evaluator import decide

GOOD = dict(phase_time=10, avg_wait=5.5, green_occupancy=0.1, red_occupancy=0.2,
            ns_occupancy=0.1, ew_occupancy=0.2, ns_green=True,
            emergency_on_green=False, emergency_on_red=False)
REAL_ROW = [0.5, 1, 0, 0, 0.4, 1, 0]


def junction_rows():
    """Build a fresh 12x7 observation matrix with one real row and eleven zero rows.

    Requires: nothing.
    Effects: none.
    Returns: a new list of 12 lists of 7 numbers copying REAL_ROW for row 0.
    Raises: nothing.
    """
    return [list(REAL_ROW)] + [[0] * 7 for _ in range(11)]


def event(**changes):
    """Construct a valid Event with sensible defaults overridden by changes.

    Requires: changes are valid keyword arguments accepted by Event.
    Effects: none.
    Returns: a frozen Event instance.
    Raises: TypeError or ValueError if Event rejects the overridden fields.
    """
    args = dict(step=1, junction_id='J1', winner='a', actions=['change'], source='rules')
    args.update(changes)
    return Event(**args)


# ================= Rule and Program (Person 1) =================
def test_rule_does_not_share_the_actions_list_it_was_given():
    actions = [Action('keep')]
    rule = Rule('a', 0, Metric('ns_green', 1), actions, 1)
    actions.append(Action('change'))
    assert len(rule.actions) == 1


def test_rule_actions_cannot_be_changed_after_construction():
    rule = Rule('a', 0, Metric('ns_green', 1), [Action('keep')], 1)
    assert isinstance(rule.actions, tuple)
    with pytest.raises(AttributeError):
        rule.actions.append(Action('change'))


@pytest.mark.parametrize('field', ['name', 'priority', 'condition', 'actions', 'line'])
def test_rule_fields_cannot_be_reassigned(field):
    rule = Rule('a', 0, Metric('ns_green', 1), [Action('keep')], 1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(rule, field, None)


def test_expression_nodes_cannot_be_changed():
    condition = compile_source('rule a: when phase_time + 1 > 2 then keep;')['rules'][0].condition
    with pytest.raises(dataclasses.FrozenInstanceError):
        condition.op = '<'
    with pytest.raises(dataclasses.FrozenInstanceError):
        condition.left.op = '-'


def test_freeze_copies_the_lists_so_later_changes_do_not_reach_the_frozen_program():
    rule = Rule('a', 0, Metric('ns_green', 1), [Action('keep')], 1)
    program = Program(rules=[rule])
    frozen = program.freeze()
    program.rules.append(Rule('b', 0, Metric('ns_green', 1), [Action('keep')], 2))
    assert len(frozen.rules) == 1 and isinstance(frozen.rules, tuple)


def test_compile_source_returns_rules_that_cannot_be_replaced_in_place():
    rules = compile_source('rule a: when ns_green then keep;')['rules']
    assert isinstance(rules, tuple)
    with pytest.raises(TypeError):
        rules[0] = None


def test_two_compiles_do_not_share_rules_objects_through_hidden_state():
    source = 'rule a: when ns_green then keep;'
    first, second = compile_source(source)['rules'], compile_source(source)['rules']
    assert first == second and first is not second


def test_decide_does_not_change_its_input_or_the_rules():
    rules = compile_source('rule a: when phase_time > 5 then extend 3, alert "x";')['rules']
    metrics = dict(GOOD)
    before_metrics, before_rules = copy.deepcopy(metrics), copy.deepcopy(rules)
    outcome = decide(rules, metrics)
    outcome['actions'].append('tampered')
    outcome['matched'].clear()
    assert metrics == before_metrics and rules == before_rules
    assert decide(rules, metrics)['actions'] == ['extend 3', "alert 'x'"]


def test_known_limit_scenario_and_dataset_blocks_are_plain_mutable_build_time_data():
    block = Block('scenario', 's')
    dataset = Dataset('train', ['s'], 1)
    block.statements.append('x')
    dataset.scenarios.append('t')
    assert block.statements == ['x'] and dataset.scenarios == ['s', 't']


# ================= JunctionState (Person 2) =================
def test_junction_state_copies_its_input_array():
    source = np.array(junction_rows(), dtype=np.float32)
    state = JunctionState.from_obs(source)
    source[0, 0] = 0.99
    assert state.rows()[0][0] == 0.5


def test_junction_state_as_array_is_a_fresh_copy_each_time():
    state = JunctionState.from_obs(junction_rows())
    first = state.as_array()
    first[0, 0] = 0.99
    assert state.as_array()[0, 0] == pytest.approx(0.5) and state.as_array() is not first


def test_junction_state_rows_are_tuples_of_tuples():
    rows = JunctionState.from_obs(junction_rows()).rows()
    assert isinstance(rows, tuple) and all(isinstance(r, tuple) for r in rows)


def test_junction_state_with_row_leaves_the_original_alone():
    old = JunctionState.from_obs(junction_rows())
    new = old.with_row(0, [0.9, 0, 1, 0, 0.4, 0, 1])
    assert old.rows()[0][0] == 0.5 and new.rows()[0][0] == 0.9


def test_junction_state_attributes_cannot_be_reassigned():
    state = JunctionState.from_obs(junction_rows())
    with pytest.raises(AttributeError):
        state._rows = ()


# ================= RewardNormalizer (Person 2) =================
@pytest.mark.parametrize('name', ['n', 'mean', 'var'])
def test_normalizer_public_values_are_read_only(name):
    with pytest.raises(AttributeError):
        setattr(RewardNormalizer(), name, 5)


def test_normalizer_snapshot_is_a_value_not_a_live_view():
    normalizer = RewardNormalizer()
    normalizer.update(1.0)
    before = normalizer.snapshot()
    normalizer.update(3.0)
    assert before.n == 1 and normalizer.snapshot().n == 2


# ================= TelemetryRecord (Person 2) =================
def test_record_copies_the_metrics_dict_it_was_given():
    source = dict(GOOD)
    record = TelemetryRecord(1, 'J1', source)
    source['phase_time'] = 99
    assert record.metrics['phase_time'] == 10


def test_record_metrics_are_read_only():
    record = TelemetryRecord(1, 'J1', GOOD)
    with pytest.raises(TypeError):
        record.metrics['phase_time'] = 99
    with pytest.raises(TypeError):
        del record.metrics['phase_time']


def test_record_fields_cannot_be_reassigned():
    record = TelemetryRecord(1, 'J1', GOOD)
    with pytest.raises(dataclasses.FrozenInstanceError):
        record.metrics = {}


def test_decide_runs_on_a_record_without_changing_it():
    record = TelemetryRecord(1, 'J1', GOOD)
    rules = compile_source('rule a: when phase_time > 5 then keep;')['rules']
    decide(rules, record.metrics)
    assert dict(record.metrics) == GOOD


# ================= Event and EventLog (Person 2) =================
def test_event_does_not_share_the_actions_list_it_was_given():
    actions = ['change']
    made = event(actions=actions)
    actions.append('keep')
    assert made.actions == ('change',)


def test_event_fields_cannot_be_reassigned():
    with pytest.raises(dataclasses.FrozenInstanceError):
        event().winner = 'b'


def test_event_log_snapshot_is_a_tuple_and_not_a_live_view():
    log = EventLog()
    log.append(event(step=1))
    snapshot = log.snapshot()
    log.append(event(step=2))
    assert isinstance(snapshot, tuple) and len(snapshot) == 1


def test_event_log_has_no_public_list_to_reach_into():
    assert [name for name in vars(EventLog()) if not name.startswith('_')] == []


# ================= MetricsStore (Person 2) =================
def test_store_snapshot_counters_are_read_only():
    snapshot = MetricsStore().snapshot()
    with pytest.raises(TypeError):
        snapshot.counters['records'] = 5


def test_store_snapshot_does_not_follow_later_changes():
    store = MetricsStore()
    before = store.snapshot()
    store.record_telemetry()
    store.record_decision(event())
    assert before.counters['decisions'] == 0 and before.events == ()


def test_store_snapshot_events_are_a_tuple_of_frozen_events():
    store = MetricsStore()
    store.record_decision(event())
    events = store.snapshot().events
    assert isinstance(events, tuple)
    with pytest.raises(dataclasses.FrozenInstanceError):
        events[0].step = 99


def test_store_snapshot_object_cannot_be_reassigned():
    snapshot = MetricsStore().snapshot()
    with pytest.raises(dataclasses.FrozenInstanceError):
        snapshot.counters = {}


def test_store_has_no_public_attribute_that_exposes_the_counters_or_the_log():
    assert [name for name in vars(MetricsStore()) if not name.startswith('_')] == []
