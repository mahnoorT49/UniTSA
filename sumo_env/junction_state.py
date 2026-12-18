import numpy as np

ROWS = 12
COLUMNS = 7
OCCUPANCY, STRAIGHT, LEFT, RIGHT, LANES, NOW_PHASE, NEXT_PHASE = range(COLUMNS)


def _problem(rows):
    """Say which rule of the representation is broken, or return None if all hold."""
    if len(rows) != ROWS:
        return f'RI1: need {ROWS} rows, got {len(rows)}'
    padding_started = False
    for i, row in enumerate(rows):
        if len(row) != COLUMNS:
            return f'RI1: row {i} needs {COLUMNS} columns, got {len(row)}'
        if not 0 <= row[OCCUPANCY] <= 1:
            return f'RI2: row {i} occupancy {row[OCCUPANCY]} is outside [0, 1]'
        flags = row[STRAIGHT:RIGHT + 1]
        if any(f not in (0, 1) for f in flags) or sum(flags) > 1:
            return f'RI3: row {i} direction flags {flags} must each be 0 or 1, at most one set'
        if not 0 <= row[LANES] <= 1:
            return f'RI4: row {i} lanes/5 value {row[LANES]} is outside [0, 1]'
        if row[NOW_PHASE] not in (0, 1) or row[NEXT_PHASE] not in (0, 1):
            return f'RI5: row {i} phase flags must be 0 or 1'
        is_padding = row[LANES] == 0
        if is_padding and any(v != 0 for v in row):
            return f'RI6: row {i} has no lanes, so every value in it must be 0'
        if is_padding:
            padding_started = True
        elif padding_started:
            return f'RI7: real row {i} comes after a padding row'
    return None


class JunctionState:
    """One junction at one moment: 12 rows (movements) by 7 columns.

    Columns: occupancy, straight, left, right, lanes/5, in current phase, in next phase.
    AF: row i is movement i of the junction. A row with 0 lanes is padding for a
        junction that has fewer than 12 movements.
    RI: see _problem (RI1 to RI7). RI4 assumes a movement never has more than 5 lanes.
    Immutable: every change returns a new JunctionState.
    """

    def __init__(self, rows):
        """Requires: rows is a 12x7 sequence of numbers satisfying invariants RI1 through RI7.
        Effects: defensively converts rows to a nested tuple of floats and validates _check_rep.
        Returns: an immutable JunctionState instance.
        Raises: ValueError if any invariant RI1..RI7 is violated.
        """
        rows = tuple(tuple(float(v) for v in row) for row in rows)
        problem = _problem(rows)
        if problem:
            raise ValueError(problem)
        object.__setattr__(self, '_rows', rows)
        assert self._check_rep()

    def __setattr__(self, name, value):
        raise AttributeError('JunctionState is immutable')

    @classmethod
    def from_obs(cls, obs):
        """Requires: obs is array-like with numeric entries and shape (ROWS, COLUMNS) == (12, 7).
        Effects: converts obs into a new float array and constructs a JunctionState.
        Returns: a new immutable JunctionState instance.
        Raises: ValueError if obs cannot be converted to shape (12, 7) or violates RI1..RI7.
        """
        array = np.asarray(obs, dtype=float)
        if array.shape != (ROWS, COLUMNS):
            raise ValueError(f'need shape ({ROWS}, {COLUMNS}), got {array.shape}')
        return cls(array)

    def _check_rep(self):
        problem = _problem(self._rows)
        assert problem is None, problem
        return True

    def rows(self):
        """Requires: nothing.
        Effects: verifies rep invariant before and after access.
        Returns: the immutable 12x7 tuple of tuples backing this state.
        Raises: AssertionError if the representation invariant is broken.
        """
        assert self._check_rep()
        result = self._rows
        assert self._check_rep()
        return result

    def n_real(self):
        """Requires: nothing.
        Effects: verifies rep invariant before and after counting.
        Returns: int count of non-padding movement rows (rows with LANES > 0).
        Raises: AssertionError if the representation invariant is broken.
        """
        assert self._check_rep()
        count = sum(1 for row in self._rows if row[LANES] > 0)
        assert self._check_rep()
        return count

    def green_movements(self):
        """Requires: nothing.
        Effects: verifies rep invariant before and after scanning.
        Returns: tuple of row indices (0..11) currently in the active green phase (NOW_PHASE == 1).
        Raises: AssertionError if the representation invariant is broken.
        """
        assert self._check_rep()
        indexes = tuple(i for i, row in enumerate(self._rows) if row[NOW_PHASE] == 1)
        assert self._check_rep()
        return indexes

    def as_array(self):
        """Requires: nothing.
        Effects: allocates a fresh numpy float32 array copy; verifies rep invariant before and after.
        Returns: a new (12, 7) np.float32 array equal to this state's rows.
        Raises: AssertionError if the representation invariant is broken.
        """
        assert self._check_rep()
        array = np.array(self._rows, dtype=np.float32)
        assert self._check_rep()
        return array

    def with_row(self, index, row):
        """Requires: index is an int in [0, 11]; row is a 7-element sequence keeping RI1..RI7 valid.
        Effects: verifies rep invariant on self before and after; leaves self unchanged.
        Returns: a new JunctionState with row index replaced by row.
        Raises: IndexError if index is outside [0, 11]; ValueError if the resulting state violates RI1..RI7.
        """
        assert self._check_rep()
        if not 0 <= index < ROWS:
            raise IndexError(f'row index must be 0 to {ROWS - 1}, got {index}')
        new_rows = self._rows[:index] + (tuple(row),) + self._rows[index + 1:]
        result = JunctionState(new_rows)
        assert self._check_rep()
        return result

    def __eq__(self, other):
        """Requires: other is any Python object.
        Effects: none.
        Returns: True iff other is a JunctionState with identical rows.
        Raises: nothing.
        """
        return isinstance(other, JunctionState) and self._rows == other._rows

    def __hash__(self):
        """Requires: nothing.
        Effects: none.
        Returns: hash value consistent with __eq__.
        Raises: nothing.
        """
        return hash(self._rows)
