from dataclasses import dataclass

DECISIONS = ('keep', 'change', 'defer', 'extend')
SOURCES = ('rules', 'model', 'fixed')


@dataclass(frozen=True)
class Event:
    """One decision. actions has exactly one of keep, change, defer, extend, plus any alerts,
    written the way decide() writes them: 'keep', 'extend 10', 'alert \"text\"'.

    Requires: step is a non-bool int >= 0; junction_id is a non-empty str;
              winner is None or a non-empty str; source is in SOURCES;
              actions is an iterable of non-empty strings containing exactly one decision keyword.
    Effects: none (defensively copies actions into a tuple).
    Returns: an immutable Event instance.
    Raises: ValueError if any invariant fails.
    """
    step: int
    junction_id: str
    winner: object          # name of the rule that won, or None
    actions: tuple
    source: str             # 'rules', 'model' or 'fixed'

    def __post_init__(self):
        """Requires: dataclass fields were populated on construction.
        Effects: converts self.actions to a tuple and enforces all Event invariants.
        Returns: None.
        Raises: ValueError if step, junction_id, winner, source, or actions is invalid.
        """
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
        """Requires: nothing.
        Effects: initializes an empty internal list of logged Event objects.
        Returns: None.
        Raises: nothing.
        """
        self._events = []

    def append(self, event):
        """Requires: event is an Event instance.
        Effects: appends event to the end of this log.
        Returns: None.
        Raises: TypeError if event is not an Event.
        """
        if not isinstance(event, Event):
            raise TypeError('only Event objects can be logged')
        self._events.append(event)

    def snapshot(self):
        """Requires: nothing (caller must hold MetricsStore's lock if shared across threads).
        Effects: none.
        Returns: an immutable tuple copy of all logged Event objects in insertion order.
        Raises: nothing.
        """
        return tuple(self._events)

    def __len__(self):
        """Requires: nothing.
        Effects: none.
        Returns: the number of Event objects currently in this log.
        Raises: nothing.
        """
        return len(self._events)
