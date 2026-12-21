import queue
import threading

from tsl.evaluator import decide

from .event_log import Event
from .streams import END, FakeSumo, QueueStream

DEFAULT_TIMEOUT = 120


class IntersectionWorker(threading.Thread):
    """Daemon worker thread that evaluates TSL rules for one intersection.

    Thread safety: reads immutable rules and TelemetryRecord objects with no lock;
    writes only through MetricsStore's single-lock methods. self.processed and
    self.error are written only by this thread and read by the caller after join().
    """

    def __init__(self, junction_id, stream, rules, store, source='rules', fallback=None):
        """Configure a daemon worker thread for a single junction stream.

        Requires: junction_id is a str; stream yields TelemetryRecord objects;
            rules is an immutable sequence of Rule objects; store provides
            thread-safe record_telemetry() and record_decision(event) methods;
            source is a valid Event source str; fallback is None or callable(record) -> str.
        Effects: initializes Thread metadata (name=f'worker-{junction_id}', daemon=True),
            sets processed=0 and error=None, and stores references to arguments.
        Returns: None.
        Raises: nothing.
        """
        super().__init__(name=f'worker-{junction_id}', daemon=True)
        self.junction_id = junction_id
        self.processed = 0
        self.error = None
        self._stream = stream
        self._rules = rules
        self._store = store
        self._source = source
        self._fallback = fallback

    def run(self):
        """Consume all records from the stream and record each decision in the store.

        Requires: started at most once via start() (or called directly in a test).
        Effects: for each record, calls store.record_telemetry(), evaluates rules,
            calls store.record_decision(event), and increments self.processed.
            On Exception, stores the exception in self.error and exits cleanly.
        Returns: None.
        Raises: nothing (exceptions are captured on self.error for finish() to re-raise).
        """
        try:
            for record in self._stream:
                self._store.record_telemetry()
                self._store.record_decision(self._decide(record))
                self.processed += 1
        except Exception as error:
            self.error = error

    def _decide(self, record):
        outcome = decide(self._rules, record.metrics)
        actions = outcome['actions']
        if 'defer' in actions and 'change' not in actions and self._fallback is not None:
            action = self._fallback(record)
            return Event(record.step, record.junction_id, outcome['winner'], [action], 'model')
        return Event(record.step, record.junction_id, outcome['winner'], outcome['actions'], self._source)


class Feeder(threading.Thread):
    """Single daemon thread allowed to read SUMO and dispatch records to worker queues."""

    def __init__(self, sumo, queues):
        """Configure a feeder thread routing simulation records into junction queues.

        Requires: sumo provides read_step() returning a list of TelemetryRecord or None;
            queues maps each junction_id to a queue.Queue.
        Effects: initializes Thread metadata (name='feeder', daemon=True), sets
            error=None, and stores references to sumo and queues.
        Returns: None.
        Raises: nothing.
        """
        super().__init__(name='feeder', daemon=True)
        self.error = None
        self._sumo = sumo
        self._queues = queues

    def run(self):
        """Step SUMO until exhausted and route each record to its junction's queue.

        Requires: no other thread calls sumo.read_step(); every record.junction_id
            exists in queues.
        Effects: enqueues records onto their junction queues, records any Exception
            in self.error, and always enqueues END on every queue in finally so
            blocked workers terminate.
        Returns: None.
        Raises: nothing (exceptions are captured on self.error for finish() to re-raise).
        """
        try:
            while True:
                records = self._sumo.read_step()
                if records is None:
                    break
                for record in records:
                    self._queues[record.junction_id].put(record)
        except Exception as error:
            self.error = error
        finally:
            for waiting in self._queues.values():
                waiting.put(END)


def finish(threads, timeout):
    """Wait for threads to finish and surface any timeout or captured error.

    Requires: threads is an iterable of started worker/feeder threads exposing
        .name, .is_alive(), .join(timeout), and .error; timeout is a number >= 0.
    Effects: blocks up to timeout seconds per thread in threads.
    Returns: None.
    Raises: TimeoutError naming any thread still alive after joining;
        RuntimeError wrapping the first non-None thread.error via `from`.
    """
    for thread in threads:
        thread.join(timeout)
    stuck = [t.name for t in threads if t.is_alive()]
    if stuck:
        raise TimeoutError(f'still running after {timeout} seconds: {", ".join(stuck)}')
    for thread in threads:
        if thread.error is not None:
            raise RuntimeError(f'{thread.name} failed: {thread.error!r}') from thread.error


def run_workers(streams, rules, store, timeout=DEFAULT_TIMEOUT, **options):
    """Run one IntersectionWorker per entry in streams concurrently until done.

    Requires: streams maps junction_id to an iterable of TelemetryRecord;
        rules, store, and options satisfy IntersectionWorker.__init__;
        timeout is a number >= 0.
    Effects: spawns and starts one daemon thread per stream, records telemetry
        and decisions into store, and waits for all workers via finish().
    Returns: the list of finished IntersectionWorker objects in streams order.
    Raises: TimeoutError or RuntimeError as raised by finish().
    """
    workers = [IntersectionWorker(junction_id, stream, rules, store, **options)
               for junction_id, stream in streams.items()]
    for worker in workers:
        worker.start()
    finish(workers, timeout)
    return workers


def run_pipeline(junction_ids, steps, rules, store, seed=0, timeout=DEFAULT_TIMEOUT, **options):
    """Run a single Feeder and one IntersectionWorker per junction using FakeSumo.

    Requires: junction_ids is a sequence of unique str; steps is an int >= 0;
        rules, store, and options satisfy IntersectionWorker.__init__;
        seed is formattable for FakeSumo; timeout is a number >= 0.
    Effects: creates one queue per junction, starts workers before the feeder,
        streams steps records per junction into store, and waits via finish().
    Returns: the list of finished IntersectionWorker objects in junction_ids order.
    Raises: TimeoutError or RuntimeError as raised by finish().
    """
    queues = {junction_id: queue.Queue() for junction_id in junction_ids}
    workers = [IntersectionWorker(j, QueueStream(queues[j]), rules, store, **options)
               for j in junction_ids]
    feeder = Feeder(FakeSumo(junction_ids, steps, seed), queues)
    for worker in workers:
        worker.start()
    feeder.start()
    finish(workers + [feeder], timeout)
    return workers
