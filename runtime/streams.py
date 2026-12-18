import queue
import random
import threading

from .telemetry import TelemetryRecord

END = object()


def random_metrics(rng):
    return dict(
        phase_time=rng.randint(0, 60),
        avg_wait=round(rng.uniform(0, 30), 2),
        green_occupancy=round(rng.random(), 3),
        red_occupancy=round(rng.random(), 3),
        ns_occupancy=round(rng.random(), 3),
        ew_occupancy=round(rng.random(), 3),
        ns_green=rng.random() < 0.5,
        emergency_on_green=rng.random() < 0.05,
        emergency_on_red=rng.random() < 0.05,
    )


def simulated_stream(junction_id, count, seed=0):
    rng = random.Random(f'{junction_id}-{seed}')
    for step in range(count):
        yield TelemetryRecord(step, junction_id, random_metrics(rng))


class QueueStream:
    def __init__(self, source_queue):
        self._queue = source_queue

    def __iter__(self):
        while True:
            item = self._queue.get()
            if item is END:
                return
            yield item


class OwnerGuard:
    def __init__(self):
        self._owner = None
        self._lock = threading.Lock()

    def check(self):
        me = threading.get_ident()
        with self._lock:
            if self._owner is None:
                self._owner = me
            elif self._owner != me:
                raise RuntimeError('this object belongs to another thread')


class FakeSumo:
    def __init__(self, junction_ids, steps, seed=0):
        self._guard = OwnerGuard()
        self._streams = [simulated_stream(j, steps, seed) for j in junction_ids]

    def read_step(self):
        self._guard.check()
        records = []
        for stream in self._streams:
            record = next(stream, None)
            if record is None:
                return None
            records.append(record)
        return records
