"""The ANTLR runtime pinned in requirements.txt must match the generated parser (Person 3)."""
import os
import re
from importlib.metadata import version

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')


def pinned(package):
    with open(os.path.join(ROOT, 'requirements.txt'), encoding='utf-8') as handle:
        for line in handle:
            match = re.fullmatch(rf'{re.escape(package)}==(\S+)\s*', line)
            if match:
                return match.group(1)
    return None


def generated_version():
    with open(os.path.join(ROOT, 'tsl', 'gen', 'TSLParser.py'), encoding='utf-8') as handle:
        return re.search(r'by ANTLR (\d+\.\d+(?:\.\d+)?)', handle.read()).group(1)


def test_runtime_and_tools_are_pinned_exactly():
    assert pinned('antlr4-python3-runtime') is not None
    assert pinned('antlr4-tools') is not None


def test_installed_runtime_is_the_pinned_version():
    assert version('antlr4-python3-runtime') == pinned('antlr4-python3-runtime')


def test_generated_parser_has_the_same_major_and_minor_version_as_the_pin():
    assert generated_version().split('.')[:2] == pinned('antlr4-python3-runtime').split('.')[:2]
