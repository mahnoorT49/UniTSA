"""The race condition demo: the same counter with and without a lock (Person 3)."""
from runtime.race_demo import SafeCounter, UnsafeCounter, hammer


def test_without_a_lock_increments_are_lost():
    assert hammer(UnsafeCounter(), threads=8, per_thread=500) < 4000


def test_with_a_lock_no_increment_is_lost():
    assert hammer(SafeCounter(), threads=8, per_thread=500) == 4000


def test_a_single_thread_never_loses_an_increment_even_without_a_lock():
    assert hammer(UnsafeCounter(), threads=1, per_thread=500) == 500
