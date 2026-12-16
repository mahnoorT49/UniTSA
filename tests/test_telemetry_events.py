"""TelemetryRecord and Event/EventLog: immutability and invariants"""
import dataclasses

import pytest

#from runtime.event_log import Event, EventLog
from runtime.telemetry import METRIC_TYPES, TelemetryRecord
from tsl import compile_source
from tsl.evaluator import decide
from tsl.semantics import METRICS

GOOD = dict(phase_time=10, avg_wait=5.5, green_occupancy=0.1, red_occupancy=0.2,
            ns_occupancy=0.1, ew_occupancy=0.2, ns_green=True,
            emergency_on_green=False, emergency_on_red=False)


def record(**changes):
    return TelemetryRecord(step=3, junction_id='J1', metrics={**GOOD, **changes})


# ---- the nine names must match what decide() expects ----
def test_metric_names_and_types_match_the_tsl_checker():
    assert METRIC_TYPES == METRICS


# ---- valid records ----
def test_good_record_keeps_its_values():
    r = record()
    assert (r.step, r.junction_id, dict(r.metrics)) == (3, 'J1', GOOD)


def test_step_zero_is_accepted():
    TelemetryRecord(0, 'J1', GOOD)


def test_two_records_with_the_same_values_are_equal():
    assert record() == record()


def test_decide_accepts_a_record_without_copying_it_to_a_dict():
    rules = compile_source('rule a: when phase_time >= 10 then change;')['rules']
    assert decide(rules, record().metrics)['winner'] == 'a'


# ---- invalid records ----
@pytest.mark.parametrize('kwargs, text', [
    (dict(step=-1), 'step'), (dict(step=1.5), 'step'), (dict(step=True), 'step'),
    (dict(junction_id=''), 'junction_id'), (dict(junction_id=5), 'junction_id'),
])
def test_bad_step_or_id(kwargs, text):
    args = dict(step=1, junction_id='J1', metrics=GOOD)
    args.update(kwargs)
    with pytest.raises(ValueError, match=text):
        TelemetryRecord(**args)


def test_missing_metric():
    metrics = {k: v for k, v in GOOD.items() if k != 'avg_wait'}
    with pytest.raises(ValueError, match='missing: avg_wait'):
        TelemetryRecord(1, 'J1', metrics)


def test_unknown_metric():
    with pytest.raises(ValueError, match='unknown names: speed'):
        TelemetryRecord(1, 'J1', {**GOOD, 'speed': 3})


@pytest.mark.parametrize('name, value', [
    ('ns_green', 1), ('ns_green', 'yes'), ('phase_time', True), ('phase_time', '5'),
    ('avg_wait', float('nan')), ('avg_wait', float('inf')), ('avg_wait', None)])
def test_wrong_metric_type(name, value):
    with pytest.raises(ValueError, match=name):
        record(**{name: value})


# ---- immutability and rep exposure ----
def test_record_fields_cannot_be_reassigned():
    with pytest.raises(dataclasses.FrozenInstanceError):
        record().step = 9


def test_metrics_cannot_be_changed_through_the_record():
    with pytest.raises(TypeError):
        record().metrics['phase_time'] = 99


def test_changing_the_callers_dict_afterwards_does_not_change_the_record():
    source = dict(GOOD)
    r = TelemetryRecord(1, 'J1', source)
    source['phase_time'] = 99
    assert r.metrics['phase_time'] == 10

