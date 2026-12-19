# Read before editing this file
# 1. There is exactly one lock, self._lock. No other lock exists in the runtime package.
# 2. Every public method takes the lock once, at the top, with a "with" block, and
#    does all its work inside it.
# 3. Private methods (names starting with _) never take the lock. They are only
#    called from code that already holds it. That is what makes nested locking impossible.
# 4. Nothing that can change leaves this class. snapshot() returns a read-only
#    mapping and a tuple of frozen events, both copies.
# 5. A decision updates its counters and the event log in the same locked block, so
#    no thread can ever see a half-finished update.
import threading
from dataclasses import dataclass
from types import MappingProxyType

from .event_log import DECISIONS, Event, EventLog

SOURCE_COUNTERS = {'rules': 'by_rules', 'model': 'by_model', 'fixed': 'by_fixed'}
COUNTERS = ('records', 'decisions', *DECISIONS, 'alerts', *SOURCE_COUNTERS.values())


@dataclass(frozen=True)
class Snapshot:
    counters: object        # read-only mapping of counter name -> int
    events: tuple           # every Event so far, oldest first


class MetricsStore:
    """Shared counters and event log for all worker threads.

    AF: counters[name] is how many times that thing has happened; events lists every
        decision in the order it was recorded.
    RI: the counter names are exactly COUNTERS; every value is an int >= 0;
        decisions == keep + change + defer + extend == by_rules + by_model + by_fixed;
        decisions == the number of events.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._counters = {name: 0 for name in COUNTERS}
        self._log = EventLog()
        with self._lock:
            assert self._check_rep()

    def _check_rep(self):
        c = self._counters
        assert tuple(c) == COUNTERS, 'counter names changed'
        assert all(isinstance(v, int) and v >= 0 for v in c.values()), 'counters must be ints >= 0'
        assert c['decisions'] == sum(c[d] for d in DECISIONS), 'decisions != sum of decision kinds'
        assert c['decisions'] == sum(c[s] for s in SOURCE_COUNTERS.values()), 'decisions != sum of sources'
        assert c['decisions'] == len(self._log), 'decisions != number of events'
        return True

    def record_telemetry(self):
        with self._lock:
            assert self._check_rep()
            self._counters['records'] += 1
            assert self._check_rep()

    def record_decision(self, event):
        if not isinstance(event, Event):
            raise TypeError('record_decision needs an Event')
        with self._lock:
            assert self._check_rep()
            self._log.append(event)
            self._counters['decisions'] += 1
            self._counters[SOURCE_COUNTERS[event.source]] += 1
            for action in event.actions:
                name = action.split()[0]
                if name in DECISIONS:
                    self._counters[name] += 1
                elif name == 'alert':
                    self._counters['alerts'] += 1
            assert self._check_rep()

    def snapshot(self):
        with self._lock:
            assert self._check_rep()
            result = Snapshot(MappingProxyType(dict(self._counters)), self._log.snapshot())
            assert self._check_rep()
            return result
