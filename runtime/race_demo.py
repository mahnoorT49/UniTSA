import threading
import time


class UnsafeCounter:
    def __init__(self):
        self.value = 0

    def increment(self):
        current = self.value
        time.sleep(0)
        self.value = current + 1


class SafeCounter:
    def __init__(self):
        self.value = 0
        self._lock = threading.Lock()

    def increment(self):
        with self._lock:
            current = self.value
            time.sleep(0)
            self.value = current + 1


def hammer(counter, threads=8, per_thread=500):
    def work():
        for _ in range(per_thread):
            counter.increment()

    pool = [threading.Thread(target=work) for _ in range(threads)]
    for thread in pool:
        thread.start()
    for thread in pool:
        thread.join()
    return counter.value


def demo(threads=8, per_thread=500):
    expected = threads * per_thread
    for label, counter in (('without lock', UnsafeCounter()), ('with lock   ', SafeCounter())):
        got = hammer(counter, threads, per_thread)
        print(f'{label}: expected {expected}, got {got}, lost {expected - got}')


if __name__ == '__main__':
    demo()
