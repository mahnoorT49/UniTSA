"""MetricsStore: counters stay consistent, snapshots are isolated, threads cannot break it"""
import threading

import pytest

from runtime.event_log import Event
from runtime.metrics_store import COUNTERS, MetricsStore


def event(actions=('change',), source='rules', step=1):
    return Event(step, 'J1', 'a', actions, source)


def test_new_store_is_all_zero():
    snap = MetricsStore().snapshot()
    assert tuple(snap.counters) == COUNTERS
    assert all(v == 0 for v in snap.counters.values()) and snap.events == ()


def test_record_telemetry_counts_records_only():
    store = MetricsStore()
    store.record_telemetry()
    store.record_telemetry()
    snap = store.snapshot()
    assert snap.counters['records'] == 2 and snap.counters['decisions'] == 0


@pytest.mark.parametrize('actions, source, expected', [
    (('keep',), 'rules', dict(decisions=1, keep=1, by_rules=1)),
    (('change',), 'model', dict(decisions=1, change=1, by_model=1)),
    (('defer',), 'fixed', dict(decisions=1, defer=1, by_fixed=1)),
    (('extend 10',), 'rules', dict(decisions=1, extend=1, by_rules=1)),
    (('change', 'alert "x"'), 'rules', dict(decisions=1, change=1, alerts=1, by_rules=1)),
    (('keep', 'alert "a"', 'alert "b"'), 'rules', dict(decisions=1, keep=1, alerts=2, by_rules=1)),
])
def test_record_decision_updates_the_right_counters(actions, source, expected):
    store = MetricsStore()
    store.record_decision(event(actions, source))
    counters = store.snapshot().counters
    for name in COUNTERS:
        assert counters[name] == expected.get(name, 0), name


def test_record_decision_rejects_a_non_event():
    with pytest.raises(TypeError):
        MetricsStore().record_decision({'step': 1})


def test_events_are_kept_in_order():
    store = MetricsStore()
    for step in range(5):
        store.record_decision(event(step=step))
    assert [e.step for e in store.snapshot().events] == [0, 1, 2, 3, 4]


# ---- snapshots are isolated ----
def test_snapshot_counters_are_read_only():
    snap = MetricsStore().snapshot()
    with pytest.raises(TypeError):
        snap.counters['records'] = 5


def test_old_snapshot_does_not_follow_later_changes():
    store = MetricsStore()
    before = store.snapshot()
    store.record_telemetry()
    store.record_decision(event())
    assert before.counters['records'] == 0 and before.events == ()
    assert store.snapshot().counters['records'] == 1


def test_check_rep_catches_a_corrupted_store():
    store = MetricsStore()
    store._counters['keep'] = 3                   # only a test may do this
    with pytest.raises(AssertionError):
        store.record_telemetry()


# ---- threads ----
def test_many_threads_cannot_break_the_counts():
    store = MetricsStore()
    threads, per_thread = 8, 2000

    def work(worker):
        for i in range(per_thread):
            store.record_telemetry()
            kind = ('keep', 'change', 'defer', 'extend 5')[i % 4]
            store.record_decision(event((kind, 'alert "x"'), ('rules', 'model', 'fixed')[worker % 3], i))

    pool = [threading.Thread(target=work, args=(w,)) for w in range(threads)]
    for t in pool:
        t.start()
    for t in pool:
        t.join()
    snap = store.snapshot()
    total = threads * per_thread
    assert snap.counters['records'] == total
    assert snap.counters['decisions'] == total and len(snap.events) == total
    assert snap.counters['alerts'] == total
    assert all(snap.counters[k] == total // 4 for k in ('keep', 'change', 'defer', 'extend'))


def test_snapshots_taken_during_writes_are_always_consistent():
    store = MetricsStore()
    stop = threading.Event()
    problems = []

    def writer():
        for i in range(3000):
            store.record_decision(event(step=i))
        stop.set()

    def reader():
        while not stop.is_set():
            snap = store.snapshot()
            c = snap.counters
            if not (c['decisions'] == c['change'] + c['keep'] + c['defer'] + c['extend']
                    == c['by_rules'] + c['by_model'] + c['by_fixed'] == len(snap.events)):
                problems.append(dict(c))

    pool = [threading.Thread(target=writer)] + [threading.Thread(target=reader) for _ in range(3)]
    for t in pool:
        t.start()
    for t in pool:
        t.join()
    assert problems == []


# ---- the whole worker path: record -> decide -> event -> store ----
def test_rule_decisions_flow_from_records_to_the_store():
    import json
    import os

    from runtime.telemetry import TelemetryRecord
    from tsl import compile_file
    from tsl.evaluator import decide

    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tsl', 'examples')
    rules = compile_file(os.path.join(here, 'rules.tsl'))['rules']
    cases = json.load(open(os.path.join(here, 'cases.json'), encoding='utf-8'))
    store = MetricsStore()
    for step, case in enumerate(cases):
        record = TelemetryRecord(step, 'J1', case['input'])
        store.record_telemetry()
        outcome = decide(rules, record.metrics)
        store.record_decision(Event(record.step, record.junction_id, outcome['winner'],
                                    outcome['actions'], 'rules'))
    snap = store.snapshot()
    assert snap.counters['records'] == snap.counters['decisions'] == len(cases)
    assert [e.step for e in snap.events] == list(range(len(cases)))
