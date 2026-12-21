import threading
import time

DEFAULT_THREADS = 8
DEFAULT_PER_THREAD = 500


class UnsafeCounter:
    """Deliberately unsynchronized counter used to demonstrate a lost-update race."""

    def __init__(self):
        """Initialize the counter value to zero without a lock.

        Requires: nothing.
        Effects: sets self.value to 0.
        Returns: None.
        Raises: nothing.
        """
        self.value = 0

    def increment(self):
        """Increment value using an unprotected read-yield-write sequence.

        Requires: nothing.
        Effects: reads self.value, calls time.sleep(0) to expose interleaving,
            and writes back current + 1 without locking (updates may be lost
            under concurrent calls).
        Returns: None.
        Raises: nothing.
        """
        current = self.value
        time.sleep(0)
        self.value = current + 1


class SafeCounter:
    """Lock-protected twin of UnsafeCounter preventing lost updates."""

    def __init__(self):
        """Initialize the counter value to zero with a private threading.Lock.

        Requires: nothing.
        Effects: sets self.value to 0 and creates self._lock.
        Returns: None.
        Raises: nothing.
        """
        self.value = 0
        self._lock = threading.Lock()

    def increment(self):
        """Atomically increment value while holding the internal lock.

        Requires: nothing.
        Effects: acquires self._lock, reads self.value, calls time.sleep(0),
            writes back current + 1, and releases self._lock.
        Returns: None.
        Raises: nothing.
        """
        with self._lock:
            current = self.value
            time.sleep(0)
            self.value = current + 1


def hammer(counter, threads=DEFAULT_THREADS, per_thread=DEFAULT_PER_THREAD):
    """Increment counter concurrently from multiple threads and return its value.

    Requires: counter exposes increment() and a numeric .value attribute;
        threads is an int >= 1; per_thread is an int >= 0.
    Effects: spawns threads worker threads, each calling counter.increment()
        per_thread times, and joins all of them.
    Returns: the final counter.value after all threads finish.
    Raises: nothing.
    """
    def work():
        for _ in range(per_thread):
            counter.increment()

    pool = [threading.Thread(target=work) for _ in range(threads)]
    for thread in pool:
        thread.start()
    for thread in pool:
        thread.join()
    return counter.value


def demo(threads=DEFAULT_THREADS, per_thread=DEFAULT_PER_THREAD):
    """Print a side-by-side comparison of UnsafeCounter and SafeCounter.

    Requires: threads is an int >= 1; per_thread is an int >= 0.
    Effects: runs hammer() on both counter classes and prints expected, actual,
        and lost increment counts to stdout.
    Returns: None.
    Raises: nothing.
    """
    expected = threads * per_thread
    for label, counter in (('without lock', UnsafeCounter()), ('with lock   ', SafeCounter())):
        got = hammer(counter, threads, per_thread)
        print(f'{label}: expected {expected}, got {got}, lost {expected - got}')


if __name__ == '__main__':
    demo()
