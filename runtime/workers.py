import queue
import threading

from tsl.evaluator import decide

from .event_log import Event
from .streams import END, FakeSumo, QueueStream


class IntersectionWorker(threading.Thread):
    def __init__(self, junction_id, stream, rules, store, source='rules', fallback=None):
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
    def __init__(self, sumo, queues):
        super().__init__(name='feeder', daemon=True)
        self.error = None
        self._sumo = sumo
        self._queues = queues

    def run(self):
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
    for thread in threads:
        thread.join(timeout)
    stuck = [t.name for t in threads if t.is_alive()]
    if stuck:
        raise TimeoutError(f'still running after {timeout} seconds: {", ".join(stuck)}')
    for thread in threads:
        if thread.error is not None:
            raise RuntimeError(f'{thread.name} failed: {thread.error!r}') from thread.error


def run_workers(streams, rules, store, timeout=120, **options):
    workers = [IntersectionWorker(junction_id, stream, rules, store, **options)
               for junction_id, stream in streams.items()]
    for worker in workers:
        worker.start()
    finish(workers, timeout)
    return workers


def run_pipeline(junction_ids, steps, rules, store, seed=0, timeout=120, **options):
    queues = {junction_id: queue.Queue() for junction_id in junction_ids}
    workers = [IntersectionWorker(j, QueueStream(queues[j]), rules, store, **options)
               for j in junction_ids]
    feeder = Feeder(FakeSumo(junction_ids, steps, seed), queues)
    for worker in workers:
        worker.start()
    feeder.start()
    finish(workers + [feeder], timeout)
    return workers
