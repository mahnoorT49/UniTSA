import queue
import random
import threading

from .telemetry import TelemetryRecord

END = object()
PHASE_TIME_MAX = 60
AVG_WAIT_MAX = 30
AVG_WAIT_DECIMALS = 2
OCCUPANCY_DECIMALS = 3
NS_GREEN_PROB = 0.5
EMERGENCY_PROB = 0.05


def random_metrics(rng):
    """Generate one dictionary of synthetic traffic metrics.

    Requires: rng is a random.Random-compatible generator.
    Effects: advances rng's internal state.
    Returns: a new dict containing the nine TSL metrics (six numeric readings
        and three booleans; emergency flags are True with probability 0.05).
    Raises: nothing.
    """
    return dict(
        phase_time=rng.randint(0, PHASE_TIME_MAX),
        avg_wait=round(rng.uniform(0, AVG_WAIT_MAX), AVG_WAIT_DECIMALS),
        green_occupancy=round(rng.random(), OCCUPANCY_DECIMALS),
        red_occupancy=round(rng.random(), OCCUPANCY_DECIMALS),
        ns_occupancy=round(rng.random(), OCCUPANCY_DECIMALS),
        ew_occupancy=round(rng.random(), OCCUPANCY_DECIMALS),
        ns_green=rng.random() < NS_GREEN_PROB,
        emergency_on_green=rng.random() < EMERGENCY_PROB,
        emergency_on_red=rng.random() < EMERGENCY_PROB,
    )


def simulated_stream(junction_id, count, seed=0):
    """Yield a deterministic sequence of telemetry records for one junction.

    Requires: junction_id is a str; count is an int >= 0; seed is hashable/formattable.
    Effects: none.
    Returns: a generator yielding count frozen TelemetryRecord objects with
        step values 0 .. count - 1 for junction_id, seeded by f'{junction_id}-{seed}'.
    Raises: ValueError if TelemetryRecord rejects a generated record.
    """
    rng = random.Random(f'{junction_id}-{seed}')
    for step in range(count):
        yield TelemetryRecord(step, junction_id, random_metrics(rng))


class QueueStream:
    """Iterable view over a queue.Queue that terminates on the END sentinel."""

    def __init__(self, source_queue):
        """Wrap source_queue as a terminating stream.

        Requires: source_queue provides a thread-safe blocking get() method.
        Effects: stores a reference to source_queue.
        Returns: None.
        Raises: nothing.
        """
        self._queue = source_queue

    def __iter__(self):
        """Yield queued items in FIFO order until the END sentinel is received.

        Requires: a producer eventually enqueues END to stop iteration.
        Effects: removes items from the underlying queue (blocking while empty).
        Returns: a generator yielding each item placed before END; END itself
            is consumed and not yielded.
        Raises: nothing.
        """
        while True:
            item = self._queue.get()
            if item is END:
                return
            yield item


class OwnerGuard:
    """Lock-protected guard enforcing single-thread ownership of a resource."""

    def __init__(self):
        """Create an unclaimed single-thread ownership guard.

        Requires: nothing.
        Effects: initializes owner to None and creates an internal threading.Lock.
        Returns: None.
        Raises: nothing.
        """
        self._owner = None
        self._lock = threading.Lock()

    def check(self):
        """Claim ownership on the first call and reject any other thread afterwards.

        Requires: nothing.
        Effects: on the first call, records the calling thread's identifier as
            the owner under the internal lock.
        Returns: None.
        Raises: RuntimeError('this object belongs to another thread') if called
            from a thread other than the recorded owner.
        """
        me = threading.get_ident()
        with self._lock:
            if self._owner is None:
                self._owner = me
            elif self._owner != me:
                raise RuntimeError('this object belongs to another thread')


class FakeSumo:
    """Deterministic in-memory stand-in for SUMO enforcing single-thread access."""

    def __init__(self, junction_ids, steps, seed=0):
        """Initialize simulated per-junction streams for one run.

        Requires: junction_ids is an iterable of str; steps is an int >= 0;
            seed is formattable for random seeding.
        Effects: initializes an OwnerGuard and one simulated_stream per junction.
        Returns: None.
        Raises: nothing.
        """
        self._guard = OwnerGuard()
        self._streams = [simulated_stream(j, steps, seed) for j in junction_ids]

    def read_step(self):
        """Read one simulation step across all configured junctions.

        Requires: called only from the single owning thread (the feeder thread).
        Effects: claims ownership on first call and advances each junction stream
            by one record.
        Returns: a list of TelemetryRecord (one per junction in junction_ids
            order) for the current step, or None once any stream is exhausted.
        Raises: RuntimeError if called from a thread other than the owning thread.
        """
        self._guard.check()
        records = []
        for stream in self._streams:
            record = next(stream, None)
            if record is None:
                return None
            records.append(record)
        return records
