from dataclasses import dataclass

DECISIONS = ('keep', 'change', 'defer', 'extend')
SOURCES = ('rules', 'model', 'fixed')


@dataclass(frozen=True)
class Event:
    """One decision. actions has exactly one of keep, change, defer, extend, plus any alerts,
    written the way decide() writes them: 'keep', 'extend 10', 'alert \"text\"'."""
    step: int
    junction_id: str
    winner: object          # name of the rule that won, or None
    actions: tuple
    source: str             # 'rules', 'model' or 'fixed'

    def __post_init__(self):
        object.__setattr__(self, 'actions', tuple(self.actions))
        if not isinstance(self.step, int) or isinstance(self.step, bool) or self.step < 0:
            raise ValueError(f'step must be an int >= 0, got {self.step!r}')
        if not isinstance(self.junction_id, str) or not self.junction_id:
            raise ValueError('junction_id must be a non-empty string')
        if self.winner is not None and (not isinstance(self.winner, str) or not self.winner):
            raise ValueError('winner must be None or a non-empty string')
        if self.source not in SOURCES:
            raise ValueError(f'source must be one of {", ".join(SOURCES)}')
        if not all(isinstance(a, str) and a for a in self.actions):
            raise ValueError('every action must be a non-empty string')
        if sum(a.split()[0] in DECISIONS for a in self.actions) != 1:
            raise ValueError('actions need exactly one of keep, change, defer, extend')


class EventLog:
    """Append-only list of events.

    Not thread-safe on its own: it has no lock, on purpose. MetricsStore owns the one
    lock and is the only code that calls append() while other threads are running.
    """

    def __init__(self):
        self._events = []

    def append(self, event):
        if not isinstance(event, Event):
            raise TypeError('only Event objects can be logged')
        self._events.append(event)

    def snapshot(self):
        return tuple(self._events)

    def __len__(self):
        return len(self._events)
