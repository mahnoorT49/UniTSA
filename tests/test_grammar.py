"""Black-box tests of the TSL grammar through Person 1's public interface (Person 3)."""
import pytest

from tsl import TSLError, compile_source
from tsl.ast_builder import build_ast
from tsl.evaluator import decide
from tsl.parser import parse

PARSERS = ['hand', 'antlr']
BUILD = {'hand': parse, 'antlr': build_ast}

GOOD = dict(phase_time=10, avg_wait=5.5, green_occupancy=0.1, red_occupancy=0.2,
            ns_occupancy=0.1, ew_occupancy=0.2, ns_green=True,
            emergency_on_green=False, emergency_on_red=False)

ALL_TRAINING_STATEMENTS = '''training t extends base {
    use train
    duration 100
    workers 2
    timesteps 1000
    batch_size 64
    rollout_steps 32
    epochs 4
    learning_rate linear(0.001)
    extractor SCNN
    features 8
    augment shuffle on
}'''

ALL_SCENARIO_STATEMENTS = '''scenario s extends base {
    intersection J1
    sumocfg "a.sumocfg"
    nets "a.net.xml", "b.net.xml"
    routes 0..4
    start_time 10
    edges "E1", "E2"
    connection WE-EW: "E1 E2", "E3 E4"
}'''


def counts(program):
    """Summarize the top-level item counts of a parsed Program.

    Requires: program exposes .blocks, .datasets, and .rules sequences.
    Effects: none.
    Returns: a 3-tuple (len(blocks), len(datasets), len(rules)).
    Raises: nothing.
    """
    return len(program.blocks), len(program.datasets), len(program.rules)


# ---- what each production accepts ----
@pytest.mark.parametrize('source, expected', [
    ('', (0, 0, 0)),
    ('# nothing but a comment', (0, 0, 0)),
    ('\n\n  \t\n', (0, 0, 0)),
    ('scenario s { }', (1, 0, 0)),
    ('scenario s extends t { }', (1, 0, 0)),
    ('training t { }', (1, 0, 0)),
    ('dataset train = a', (0, 1, 0)),
    ('dataset test = a, b, c', (0, 1, 0)),
    ('rule a: when ns_green then keep;', (0, 0, 1)),
    ('rule a priority 7: when ns_green then keep;', (0, 0, 1)),
    ('scenario s { }\ndataset train = s\nrule a: when ns_green then keep;', (1, 1, 1)),
    ('rule a: when ns_green then keep;\r\nrule b: when ns_green then change;\r\n', (0, 0, 2)),
    ('rule a: when ns_green then keep; # trailing comment', (0, 0, 1)),
])
@pytest.mark.parametrize('parser', PARSERS)
def test_program_shapes(parser, source, expected):
    assert counts(BUILD[parser](source)) == expected


def test_every_scenario_statement_is_accepted():
    block = build_ast(ALL_SCENARIO_STATEMENTS).blocks[0]
    assert [s.keyword for s in block.statements] == [
        'intersection', 'sumocfg', 'nets', 'routes', 'start_time', 'edges', 'connection']
    assert block.parent == 'base'


def test_every_training_statement_is_accepted():
    block = build_ast(ALL_TRAINING_STATEMENTS).blocks[0]
    assert [s.keyword for s in block.statements] == [
        'use', 'duration', 'workers', 'timesteps', 'batch_size', 'rollout_steps', 'epochs',
        'learning_rate', 'extractor', 'features', 'augment']


def test_range_expands_to_numbered_route_files():
    block = build_ast('scenario s { routes 0..2 }').blocks[0]
    assert block.statements[0].value == ['0.rou.xml', '1.rou.xml', '2.rou.xml']


def test_connection_label_with_a_hyphen_is_one_label():
    block = build_ast('scenario s { connection NS-SN: "a b" }').blocks[0]
    assert block.statements[0].value[0] == 'NS-SN'


@pytest.mark.parametrize('actions', [
    'keep', 'change', 'defer', 'extend 8', 'keep, alert "text"', 'change, alert "a", alert "b"'])
@pytest.mark.parametrize('parser', PARSERS)
def test_every_action_form_compiles(parser, actions):
    assert compile_source(f'rule a: when ns_green then {actions};', parser=parser)['rules'][0].name == 'a'


@pytest.mark.parametrize('operator', ['<', '>', '<=', '>=', '==', '!='])
@pytest.mark.parametrize('parser', PARSERS)
def test_every_comparison_operator_compiles(parser, operator):
    compile_source(f'rule a: when phase_time {operator} 5 then keep;', parser=parser)


# ---- precedence and grouping, checked by what the rule decides ----
@pytest.mark.parametrize('condition, expected', [
    ('phase_time + 2 * 3 == 16', True),
    ('(phase_time + 2) * 3 == 36', True),
    ('phase_time - 2 - 3 == 5', True),
    ('8 / 4 / 2 == 1', True),
    ('phase_time - (2 - 3) == 11', True),
    ('not phase_time > 5', False),
    ('not ns_green or ns_green', True),
    ('ns_green or emergency_on_red and emergency_on_green', True),
    ('not emergency_on_red and ns_green', True),
    ('not (ns_green and not emergency_on_red)', False),
    ('((ns_green))', True),
    ('1e1 == phase_time', True),
    ('0.5 + 0.5 == 1', True),
])
@pytest.mark.parametrize('parser', PARSERS)
def test_precedence(parser, condition, expected):
    rules = compile_source(f'rule r: when {condition} then keep;', parser=parser)['rules']
    assert (decide(rules, GOOD)['winner'] == 'r') is expected


# ---- what the grammar must reject, with the line of the first problem ----
@pytest.mark.parametrize('source, line', [
    ('rule a when ns_green then keep;', 1),
    ('rule a: ns_green then keep;', 1),
    ('rule a: when ns_green keep;', 1),
    ('rule a: when ns_green then keep', 1),
    ('rule a: when ns_green then;', 1),
    ('rule a: when then keep;', 1),
    ('rule a: when ns_green then keep,;', 1),
    ('rule a: when (ns_green then keep;', 1),
    ('rule a: when ns_green) then keep;', 1),
    ('rule a: when 1 + then keep;', 1),
    ('rule a: when ns_green then extend;', 1),
    ('rule a: when ns_green then alert 5;', 1),
    ('rule: when ns_green then keep;', 1),
    ('\n\nrule a when ns_green then keep;', 3),
    ('scenario { }', 1),
    ('scenario s { intersection }', 1),
    ('scenario s { routes 1.. }', 1),
    ('scenario s { connection WE-EW "a b" }', 1),
    ('scenario s { ', 1),
    ('training t { learning_rate linear 0.1 }', 1),
    ('training t { augment shuffle }', 1),
    ('dataset train a', 1),
    ('dataset train =', 1),
    ('colour red', 1),
])
@pytest.mark.parametrize('parser', PARSERS)
def test_rejected_with_the_right_line(parser, source, line):
    with pytest.raises(TSLError) as caught:
        compile_source(source, parser=parser)
    errors = getattr(caught.value, 'errors', [caught.value])
    assert errors[0].line == line
