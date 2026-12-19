import time

from runtime.metrics_store import MetricsStore
from runtime.race_demo import demo
from runtime.workers import run_pipeline
from tsl import compile_file

JUNCTIONS = ['J1', 'J2', 'J3', 'J4']
STEPS = 2000


def main():
    """Run the concurrent pipeline demo and the locked vs. unlocked counter demo.

    Requires: 'tsl/examples/rules.tsl' exists relative to the current working directory.
    Effects: compiles the rules file, executes run_pipeline across JUNCTIONS for
        STEPS steps, prints elapsed time, counters, event count, and runs demo().
    Returns: None.
    Raises: OSError if the rules file cannot be read; TSLError if compilation fails;
        TimeoutError or RuntimeError if the pipeline fails.
    """
    rules = compile_file('tsl/examples/rules.tsl')['rules']
    store = MetricsStore()
    started = time.time()
    run_pipeline(JUNCTIONS, STEPS, rules, store, fallback=lambda record: 'keep')
    snap = store.snapshot()
    print(f'{len(JUNCTIONS)} junctions x {STEPS} steps in {time.time() - started:.1f} s')
    for name, value in snap.counters.items():
        print(f'  {name:10} {value}')
    print(f'  events     {len(snap.events)}')
    print()
    demo()


if __name__ == '__main__':
    main()
