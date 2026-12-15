import threading

import pytest

GOOD_METRICS = dict(phase_time=10, avg_wait=5.5, green_occupancy=0.1, red_occupancy=0.2,
                    ns_occupancy=0.1, ew_occupancy=0.2, ns_green=True,
                    emergency_on_green=False, emergency_on_red=False)

RULES_SOURCE = '''
rule emergency priority 10: when emergency_on_red then change, alert "emergency waiting";
rule long_green priority 5: when ns_green and phase_time > 40 then change;
rule busy_cross priority 3: when ew_occupancy - ns_occupancy > 0.3 then extend 5;
rule quiet priority 1: when avg_wait < 2 then keep;
'''


@pytest.fixture
def good_metrics():
    """Return a fresh copy of the default valid nine-metric dictionary.

    Requires: nothing.
    Effects: none.
    Returns: a new dict copying GOOD_METRICS so tests cannot share mutations.
    Raises: nothing.
    """
    return dict(GOOD_METRICS)


@pytest.fixture(scope='session')
def sample_rules():
    """Compile and return the shared immutable sample TSL rules tuple.

    Requires: tsl.compile_source is importable.
    Effects: none (compiled once per pytest session).
    Returns: the tuple of frozen Rule objects compiled from RULES_SOURCE.
    Raises: TSLError if RULES_SOURCE fails to compile.
    """
    from tsl import compile_source
    return compile_source(RULES_SOURCE)['rules']


@pytest.fixture
def store():
    """Return a new, empty MetricsStore for one test.

    Requires: runtime.metrics_store.MetricsStore is importable.
    Effects: none.
    Returns: a fresh MetricsStore instance isolated to the requesting test.
    Raises: nothing.
    """
    from runtime.metrics_store import MetricsStore
    return MetricsStore()


@pytest.fixture
def run_with_timeout():
    """Provide a helper that executes a zero-arg callable with a hard time limit.

    Requires: nothing.
    Effects: none (the returned helper spawns a daemon thread when invoked).
    Returns: a callable run(function, seconds=10) that returns function's result,
        re-raises any exception it raised, or fails with AssertionError if it is
        still running after seconds.
    Raises: nothing.
    """
    def run(function, seconds=10):
        outcome = {}

        def target():
            try:
                outcome['value'] = function()
            except BaseException as error:
                outcome['error'] = error

        thread = threading.Thread(target=target, daemon=True)
        thread.start()
        thread.join(seconds)
        assert not thread.is_alive(), f'still running after {seconds} seconds'
        if 'error' in outcome:
            raise outcome['error']
        return outcome.get('value')
    return run
