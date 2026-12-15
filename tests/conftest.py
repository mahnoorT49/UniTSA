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
    return dict(GOOD_METRICS)


@pytest.fixture(scope='session')
def sample_rules():
    from tsl import compile_source
    return compile_source(RULES_SOURCE)['rules']


@pytest.fixture
def store():
    from runtime.metrics_store import MetricsStore
    return MetricsStore()


@pytest.fixture
def run_with_timeout():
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
