"""Error messages, line numbers and recovery through Person 1's public interface (Person 3)."""
import random

import pytest

from tsl import TSLError, TSLErrors, compile_source

PARSERS = ['hand', 'antlr']


def error_lines(error):
    """Extract the line number of each error in a TSLError or TSLErrors instance.

    Requires: error is a TSLError (or TSLErrors with an .errors list).
    Effects: none.
    Returns: a list of line numbers (int or None) in error order.
    Raises: nothing.
    """
    return [e.line for e in getattr(error, 'errors', [error])]


def first_message(source, parser):
    """Compile invalid TSL source and return the text of its first reported error.

    Requires: source is a str that causes compile_source(..., parser=parser) to fail;
        parser is 'hand' or 'antlr'.
    Effects: none.
    Returns: str representation of the first TSLError reported.
    Raises: AssertionError (via pytest.raises) if source compiles without error.
    """
    with pytest.raises(TSLError) as caught:
        compile_source(source, parser=parser)
    return str(getattr(caught.value, 'errors', [caught.value])[0])


# ---- the plain wording the original tests rely on, from both parsers ----
@pytest.mark.parametrize('source, text', [
    ('rule a: when ns_green then fly;', "unknown action 'fly'"),
    ('rule a: when ns_green then keep', "expected ';'"),
    ('training t { speed 5 }', "unknown rule 'speed' in training block"),
    ('scenario s { speed 5 }', "unknown rule 'speed' in scenario block"),
    ('training t { augment shuffle maybe }', "expected 'on' or 'off', found 'maybe'"),
    ('rule a: when ns_green then keep; @', "unexpected character '@'"),
    ('training t { learning_rate cosine(1) }', 'linear(x) or constant(x)'),
    ('scenario s { routes 5..2 }', 'range 5..2 is backwards'),
    ('rule a: when xyz > 1 then keep;', "unknown metric 'xyz'"),
    ('rule a: when phase_time then keep;', 'the condition must be true or false'),
    ('rule a: when ns_green then keep, change;', 'needs exactly one of keep, change, defer, extend'),
    ('rule a: when ns_green then extend 0;', 'extend needs more than 0 seconds'),
])
@pytest.mark.parametrize('parser', PARSERS)
def test_message_wording(parser, source, text):
    assert text in first_message(source, parser)


@pytest.mark.parametrize('source', [
    'rule a: when ns_green then fly;',
    'rule a: when ns_green then keep',
    'training t { speed 5 }',
    'training t { augment shuffle maybe }',
    'rule a: when ns_green then keep; @',
    'scenario s { routes 5..2 }',
    'rule a: when xyz > 1 then keep;',
    'rule a: when phase_time then keep;',
    'rule a: when ns_green then extend 0;',
])
def test_both_parsers_give_the_same_first_message(source):
    assert first_message(source, 'hand') == first_message(source, 'antlr')


# ---- every message names a line, and it is the right one ----
@pytest.mark.parametrize('source, line', [
    ('\n\n\nrule a: when ns_green then fly;', 4),
    ('rule ok: when ns_green then keep;\nrule a: when ns_green then fly;', 2),
    ('# comment\n\nrule a: when ns_green then keep\n\n', None),
    ('scenario s {\n  routes 5..2\n}', 2),
    ('training t {\n  augment shuffle maybe\n}', 2),
    ('rule ok: when ns_green then keep;\n\n\nrule a: when xyz > 1 then keep;', 4),
])
@pytest.mark.parametrize('parser', PARSERS)
def test_error_line_numbers(parser, source, line):
    with pytest.raises(TSLError) as caught:
        compile_source(source, parser=parser)
    lines = error_lines(caught.value)
    assert lines[0] is not None and (line is None or lines[0] == line)


@pytest.mark.parametrize('parser', PARSERS)
def test_every_message_text_starts_with_its_line(parser):
    with pytest.raises(TSLError) as caught:
        compile_source('\n\nrule a: when ns_green then fly;', parser=parser)
    assert str(caught.value).startswith('line 3: ')


# ---- several mistakes in one run (the ANTLR front end collects them) ----
THREE_MISTAKES = '''rule ok: when ns_green then keep;
rule a: when then keep;
rule good: when ns_green then change;
rule b when ns_green then keep;
rule fine: when ns_green then defer;
rule c: when ns_green then fly;
rule last: when ns_green then keep;
'''


def test_three_syntax_mistakes_are_all_reported_in_line_order():
    with pytest.raises(TSLErrors) as caught:
        compile_source(THREE_MISTAKES, parser='antlr')
    assert error_lines(caught.value) == [2, 4, 6]


def test_the_message_of_the_group_contains_every_line():
    with pytest.raises(TSLErrors) as caught:
        compile_source(THREE_MISTAKES, parser='antlr')
    text = str(caught.value)
    assert all(f'line {n}:' in text for n in (2, 4, 6))


def test_the_group_error_is_still_a_tsl_error():
    with pytest.raises(TSLError):
        compile_source(THREE_MISTAKES, parser='antlr')


def test_a_duplicate_rule_name_is_reported_on_its_own_line_only():
    source = ('rule a: when ns_green then keep;\n'
              'rule b: when ns_green then keep;\n'
              'rule b: when ns_green then keep;\n')
    with pytest.raises(TSLErrors) as caught:
        compile_source(source, parser='antlr')
    assert error_lines(caught.value) == [3]


# ---- nothing crashes and nothing hangs ----
TOKENS = ['rule', 'when', 'then', 'priority', 'scenario', 'training', 'dataset', 'extends', 'keep',
          'change', 'defer', 'extend', 'alert', 'and', 'or', 'not', 'on', 'off', 'use', 'augment',
          'intersection', 'connection', 'edges', 'nets', 'routes', '..', '{', '}', '(', ')', ',',
          ':', ';', '=', '+', '-', '*', '/', '<', '>', '<=', '>=', '==', '!=', 'ns_green',
          'phase_time', 'avg_wait', 'a', 'b', 'train', 'J1', 'WE-EW', '5', '0', '3.5', '1e3',
          '"text"', '"a b"', '@', '$', '#c\n', '\n', '\t']


def random_source(rng):
    """Generate a random sequence of 0 to 30 TSL tokens joined by spaces.

    Requires: rng is a random.Random-compatible generator.
    Effects: advances rng's internal state.
    Returns: a str made of randomly chosen entries from TOKENS.
    Raises: nothing.
    """
    return ' '.join(rng.choice(TOKENS) for _ in range(rng.randint(0, 30)))


@pytest.mark.parametrize('parser', PARSERS)
def test_600_random_token_soups_end_in_a_result_or_a_tsl_error(parser, run_with_timeout):
    rng = random.Random(2026)

    def everything():
        for _ in range(600):
            try:
                compile_source(random_source(rng), parser=parser)
            except TSLError:
                pass
        return 'done'

    assert run_with_timeout(everything, seconds=60) == 'done'


@pytest.mark.parametrize('parser', PARSERS)
@pytest.mark.parametrize('source', ['', ')))) ((((', 'rule a: when ns_green and', '"unterminated',
                                     '{' * 50, 'rule ' * 200, ';' * 100])
def test_awkward_inputs_end_cleanly(parser, source, run_with_timeout):
    def attempt():
        try:
            compile_source(source, parser=parser)
        except TSLError:
            pass
        return 'done'

    assert run_with_timeout(attempt, seconds=10) == 'done'
