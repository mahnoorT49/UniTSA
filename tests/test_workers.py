"""Worker threads, the pipeline, failure handling and the 80,000-record stress test (Person 3)."""
import queue
import threading

import pytest

from runtime.metrics_store import MetricsStore
from runtime.streams import FakeSumo, QueueStream, simulated_stream
from runtime.workers import Feeder, IntersectionWorker, finish, run_pipeline, run_workers

JUNCTIONS = [f'J{i}' for i in range(1, 9)]


def sequential_counters(rules, junctions, count, seed=0, **options):
    """Run workers sequentially in the current thread and return final counters.

    Requires: rules, junctions, count, seed, and options satisfy simulated_stream
        and IntersectionWorker.__init__.
    Effects: creates a temporary MetricsStore and processes all junctions in order.
    Returns: a dict copy of the resulting MetricsStore snapshot counters.
    Raises: AssertionError if any worker records an error.
    """
    store = MetricsStore()
    for junction in junctions:
        worker = IntersectionWorker(junction, simulated_stream(junction, count, seed), rules, store, **options)
        worker.run()
        assert worker.error is None
    return dict(store.snapshot().counters)


# ---------------- the single-thread rule for SUMO ----------------
def test_pipeline_only_the_feeder_thread_touches_sumo(store, sample_rules):
    touched_by = set()

    class SpySumo(FakeSumo):
        def read_step(self):
            touched_by.add(threading.current_thread().name)
            return super().read_step()

    queues = {'J1': queue.Queue(), 'J2': queue.Queue()}
    workers = [IntersectionWorker(j, QueueStream(queues[j]), sample_rules, store) for j in queues]
    feeder = Feeder(SpySumo(list(queues), 100), queues)
    for thread in workers + [feeder]:
        thread.start()
    finish(workers + [feeder], timeout=30)
    assert touched_by == {'feeder'}


# ---------------- one worker ----------------
def test_worker_counts_every_record_it_is_given(store, sample_rules):
    worker = IntersectionWorker('J1', simulated_stream('J1', 300), sample_rules, store)
    worker.start()
    worker.join(30)
    snap = store.snapshot()
    assert worker.processed == 300 and worker.error is None
    assert snap.counters['records'] == snap.counters['decisions'] == 300


def test_worker_events_carry_its_junction_and_step_order(store, sample_rules):
    run_workers({'J7': simulated_stream('J7', 40)}, sample_rules, store)
    events = store.snapshot().events
    assert [e.step for e in events] == list(range(40)) and {e.junction_id for e in events} == {'J7'}


def test_worker_with_no_rules_defers_every_time(store):
    run_workers({'J1': simulated_stream('J1', 25)}, (), store)
    counters = store.snapshot().counters
    assert counters['defer'] == 25 and counters['by_rules'] == 25


def test_worker_uses_the_fallback_when_the_rules_defer(store):
    run_workers({'J1': simulated_stream('J1', 25)}, (), store, fallback=lambda record: 'change')
    counters = store.snapshot().counters
    assert counters['change'] == 25 and counters['by_model'] == 25 and counters['by_rules'] == 0


def test_fallback_is_only_used_for_defers(store, sample_rules):
    run_workers({'J1': simulated_stream('J1', 400)}, sample_rules, store, fallback=lambda record: 'keep')
    counters = store.snapshot().counters
    rule_defers = sequential_counters(sample_rules, ['J1'], 400)['defer']
    assert rule_defers > 0 and counters['by_rules'] > 0
    assert counters['by_model'] == rule_defers
    assert counters['by_model'] + counters['by_rules'] == counters['decisions'] == 400


def test_worker_source_can_be_set_to_fixed(store, sample_rules):
    run_workers({'J1': simulated_stream('J1', 10)}, sample_rules, store, source='fixed')
    assert store.snapshot().counters['by_fixed'] == 10


def test_a_failing_stream_is_reported_and_does_not_hang(store, sample_rules):
    def broken():
        yield from simulated_stream('J1', 3)
        raise ValueError('sensor broke')

    with pytest.raises(RuntimeError, match='sensor broke'):
        run_workers({'J1': broken()}, sample_rules, store, timeout=10)
    assert store.snapshot().counters['records'] == 3


def test_a_stuck_stream_ends_in_a_timeout_not_a_hang(store, sample_rules):
    never = threading.Event()

    def stuck():
        never.wait()
        yield

    with pytest.raises(TimeoutError, match='worker-J1'):
        run_workers({'J1': stuck()}, sample_rules, store, timeout=0.3)
    never.set()


# ---------------- the pipeline ----------------
def test_pipeline_counts_every_record_of_every_junction(store, sample_rules):
    workers = run_pipeline(['J1', 'J2', 'J3', 'J4'], 500, sample_rules, store)
    counters = store.snapshot().counters
    assert [w.processed for w in workers] == [500] * 4
    assert counters['records'] == counters['decisions'] == 2000


def test_pipeline_gives_the_same_totals_as_a_single_thread(store, sample_rules):
    run_pipeline(['J1', 'J2', 'J3'], 400, sample_rules, store)
    assert dict(store.snapshot().counters) == sequential_counters(sample_rules, ['J1', 'J2', 'J3'], 400)


def test_if_sumo_fails_the_feeder_still_releases_the_workers(store, sample_rules):
    class FailingSumo(FakeSumo):
        calls = 0

        def read_step(self):
            self.calls += 1
            if self.calls > 5:
                raise OSError('connection to SUMO lost')
            return super().read_step()

    queues = {'J1': queue.Queue(), 'J2': queue.Queue()}
    workers = [IntersectionWorker(j, QueueStream(queues[j]), sample_rules, store) for j in queues]
    feeder = Feeder(FailingSumo(list(queues), 100), queues)
    for thread in workers + [feeder]:
        thread.start()
    with pytest.raises(RuntimeError, match='connection to SUMO lost'):
        finish(workers + [feeder], timeout=10)
    assert [w.processed for w in workers] == [5, 5]


# ---------------- the stress test ----------------
@pytest.mark.slow
@pytest.mark.stress
def test_8_workers_times_10000_records_are_counted_exactly(sample_rules):
    store = MetricsStore()
    streams = {j: simulated_stream(j, 10_000, seed=1) for j in JUNCTIONS}
    workers = run_workers(streams, sample_rules, store, timeout=300)
    snap = store.snapshot()
    assert [w.processed for w in workers] == [10_000] * 8
    assert snap.counters['records'] == 80_000
    assert snap.counters['decisions'] == 80_000 and len(snap.events) == 80_000
    for junction in JUNCTIONS:
        steps = [e.step for e in snap.events if e.junction_id == junction]
        assert steps == list(range(10_000)), junction


@pytest.mark.slow
@pytest.mark.stress
def test_stress_totals_equal_a_single_threaded_run(sample_rules):
    store = MetricsStore()
    run_workers({j: simulated_stream(j, 10_000, seed=2) for j in JUNCTIONS}, sample_rules, store, timeout=300)
    assert dict(store.snapshot().counters) == sequential_counters(sample_rules, JUNCTIONS, 10_000, seed=2)
