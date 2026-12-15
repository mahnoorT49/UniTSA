"""The original tests in tsl/ must never shrink (Person 3)."""
import os
import subprocess
import sys
from collections import Counter

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')

BASELINE = {'tsl/test_agent.py': 5, 'tsl/test_rules.py': 23, 'tsl/test_tsl.py': 24}


def collected_per_file():
    result = subprocess.run([sys.executable, '-m', 'pytest', 'tsl', '--collect-only', '-q'],
                            capture_output=True, text=True, cwd=ROOT)
    counts = Counter()
    for line in result.stdout.splitlines():
        if '::' in line:
            counts[line.split('::')[0].replace('\\', '/')] += 1
    return counts


def test_baseline_total_is_52():
    assert sum(BASELINE.values()) == 52


def test_no_original_test_file_lost_tests():
    counts = collected_per_file()
    for path, wanted in BASELINE.items():
        assert counts[path] >= wanted, f'{path}: {counts[path]} tests, baseline was {wanted}'
