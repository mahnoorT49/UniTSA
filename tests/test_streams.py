"""Simulated streams, queue streams and the single-thread rule for SUMO (Person 3)."""
import queue
import threading

from runtime.streams import END, FakeSumo, OwnerGuard, QueueStream, simulated_stream
from runtime.telemetry import TelemetryRecord


def test_stream_yields_valid_records_in_step_order():
    records = list(simulated_stream('J1', 50))
    assert [r.step for r in records] == list(range(50))
    assert all(isinstance(r, TelemetryRecord) and r.junction_id == 'J1' for r in records)


def test_same_seed_gives_the_same_stream_and_a_different_junction_differs():
    first = [dict(r.metrics) for r in simulated_stream('J1', 20, seed=5)]
    again = [dict(r.metrics) for r in simulated_stream('J1', 20, seed=5)]
    other = [dict(r.metrics) for r in simulated_stream('J2', 20, seed=5)]
    assert first == again and first != other


def test_stream_of_zero_records_is_empty():
    assert list(simulated_stream('J1', 0)) == []


def test_queue_stream_stops_at_the_end_marker_and_keeps_order():
    source = queue.Queue()
    for number in (1, 2, 3):
        source.put(number)
    source.put(END)
    source.put(99)
    assert list(QueueStream(source)) == [1, 2, 3]


# ---------------- the single-thread rule for SUMO ----------------
def test_guard_lets_the_first_thread_in_again_and_again():
    guard = OwnerGuard()
    guard.check()
    guard.check()


def test_guard_refuses_a_second_thread():
    guard = OwnerGuard()
    guard.check()
    outcome = []

    def other():
        try:
            guard.check()
        except RuntimeError as error:
            outcome.append(str(error))

    thread = threading.Thread(target=other)
    thread.start()
    thread.join()
    assert outcome == ['this object belongs to another thread']


def test_fake_sumo_gives_one_record_per_junction_per_step_then_none():
    sumo = FakeSumo(['J1', 'J2'], steps=2)
    first = sumo.read_step()
    assert [r.junction_id for r in first] == ['J1', 'J2'] and {r.step for r in first} == {0}
    assert len(sumo.read_step()) == 2
    assert sumo.read_step() is None
