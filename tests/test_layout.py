"""Shared layout and naming rules for every test file, enforced by code (Person 3)."""
import ast
import os
import re
from collections import Counter

TESTS = os.path.dirname(os.path.abspath(__file__))


def problems_in(source):
    """Inspect Python test source text for layout and naming violations.

    Requires: source is a valid Python source string.
    Effects: none.
    Returns: a list of human-readable problem strings flagging duplicate top-level
        function names, functions starting with 'test' but not 'test_', and any
        print() call; empty list if no problems are found.
    Raises: SyntaxError if source cannot be parsed by ast.parse.
    """
    tree = ast.parse(source)
    found = []
    names = Counter(n.name for n in tree.body if isinstance(n, ast.FunctionDef))
    for name, times in names.items():
        if times > 1:
            found.append(f'{name} is defined {times} times, so only the last one runs')
        if name.startswith('test') and not name.startswith('test_'):
            found.append(f'{name} starts with "test" but pytest will not collect it')
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'print':
            found.append(f'print() on line {node.lineno}')
    return found


def test_checker_finds_a_duplicate_name():
    assert problems_in('def test_a():\n    pass\n\ndef test_a():\n    pass\n') != []


def test_checker_finds_a_name_pytest_will_not_collect():
    assert problems_in('def testfoo():\n    pass\n') != []


def test_checker_finds_a_print():
    assert problems_in('def test_a():\n    print(1)\n') != []


def test_checker_accepts_a_clean_file():
    assert problems_in('def test_a():\n    assert 1\n\ndef test_b():\n    assert 2\n') == []


def test_every_python_file_in_tests_is_conftest_or_test_star():
    for name in os.listdir(TESTS):
        if name.endswith('.py'):
            assert name == 'conftest.py' or re.fullmatch(r'test_[a-z0-9_]+\.py', name), name


def test_no_test_file_has_a_layout_problem():
    for name in sorted(os.listdir(TESTS)):
        if name.endswith('.py'):
            with open(os.path.join(TESTS, name), encoding='utf-8') as handle:
                assert problems_in(handle.read()) == [], name
