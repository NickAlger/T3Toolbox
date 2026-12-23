"""A static check of the sampling engine's steps against the legs the engine declares.

Every array of the engine has legs: a leg is ``(edge, offset, basis, sign)``, declared in ``_CORE_LEGS``, ``_leg`` and
``_block_legs`` of :py:mod:`t3toolbox.backend.sampling.sampling_variables` (``docs/sampling_variables.md``, "Types").
A row of a graph runs a step at site ``i``; each term of the step is a contraction string. The row is well typed when,
in every term,

- each summed letter joins a ``-`` leg with a ``+`` leg of one edge in one basis;
- the free letters are the legs declared for the variable the row makes;
- the operands' grades add up to the result's: a tilde (linear in the seed) and a dot (linear in the direction) are
  each counted once, since each term of a recurrence is linear in the seed and in the direction.

Rows are typed at a site ``i`` inside the chain. The end site differs only through ``G[d-1] = Hc[d-1]`` and the
sweeps' starts, which have no declared legs at bond ``d``.

The module has three parts, kept apart: the reader of the step strings (``read_steps``, ``leg_letters``), which is
all that knows how a step is written; the legs of a name, read from the engine's tables (``legs_of``); and the
check (``row_errors``).
"""
import ast
import collections
import inspect
import typing as typ

import t3toolbox.backend.sampling.sampling_steps as sampling_steps
import t3toolbox.backend.sampling.sampling_variables as sv

STEPS_SOURCE = inspect.getsource(sampling_steps)

# ---- the reader: a step's terms, each a contraction string and which of the step's arrays it reads -------------

Term = collections.namedtuple('Term', 'inputs output operands')  # subscripts per operand; the output's; the operands'
                                                                 #   positions among the step's arrays (carry first)


def read_steps(
        source:  str = STEPS_SOURCE,        # the source of the steps module
) -> dict:                                  # {step name: (number of arrays, (Term, ...))}; no terms: not a contraction
    """Every top-level function of the steps module, with the ``jet_contract`` terms of its body."""
    steps = {}
    for node in ast.parse(source).body:
        if not isinstance(node, ast.FunctionDef):
            continue
        params = [a.arg for a in node.args.args]
        terms = []
        for call in ast.walk(node):
            if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                    and call.func.attr == 'jet_contract' and isinstance(call.args[0], ast.Constant)):
                # a '~' before a group says the operand may have size 1 there: sizes, not legs, so it is dropped
                inputs, output = call.args[0].value.replace('~', '').split('->')
                operands = tuple(params.index(a.id) for a in call.args[1:])
                terms.append(Term(tuple(inputs.split(',')), output, operands))
        steps[node.name] = (len(params), tuple(terms))
    return steps


def leg_letters(subscript: str) -> str:
    """The letters of a subscript that are legs: the lowercase ones (an uppercase letter is a group of axes)."""
    return ''.join(c for c in subscript if c.islower())


# ---- the legs of a name, from the engine's tables --------------------------------------------------------------

DIRECTIONS = frozenset({'V', 'H', 'D_dot', 'G_dot'})    # the arguments that are a direction, in either form


def offset_of(
        name:    str,
        role:    str,                       # 'carry' | 'read' | 'out'
        driver:  str,                       # 'site' | 'left' | 'right' | 'last' | 'first'
) -> int:                                   # 0: bond i; 1: bond i + 1
    """Which bond a variable sits on at site ``i``: a sweep's carry and result by the sweep's direction, any other read
    by its letter (``_BOND_OFFSET``)."""
    if role == 'carry':
        return {'left': 0, 'last': 0, 'right': 1, 'first': 1}[driver]
    if role == 'out':
        return {'left': 1, 'last': 1}.get(driver, 0)
    return sv._BOND_OFFSET.get(sv._letter(name), 0)


def legs_of(
        name:             str,
        kind:             str,              # 'probe' | 'apply' | 'entries'
        call:             str,              # '_manifold' | '_corewise': the graph's names
        offset:           int,
        corewise_blocks:  bool,             # the blocks stand for a corewise point's cores
) -> typ.Optional[tuple]:                  # one leg per axis; None when nothing declares them
    """The declared legs of the array ``name`` at site ``i``."""
    if name in sv._CORE_LEGS:
        return sv._CORE_LEGS[name]
    base = sv._base(name)
    if base in sv._BLOCK_CORES:
        return sv._block_legs(name, corewise_blocks)
    if base in sv._KIND_SHAPES.get(kind, {}):           # apply, entries: a value or a seed has no mode edge
        return ()
    try:
        edge, basis, sign = sv._leg(name, call == '_corewise')
    except KeyError:                                    # no letter of _USUAL_BASIS: index, b_right, the weights
        return None
    return ((edge, offset if edge == 'bond' else 0, basis, sign),)


def grade_of(
        name:   str,
        graph:  tuple,                      # the rows of the graph the name is read in
) -> tuple:                                 # (linear in the seed, linear in the direction), each 0 or 1
    """A tilde is linear in the seed; a variable made with ``K`` (``carries_K``) or a direction, in the direction."""
    base = sv._base(name)
    rows = [rule for rule in graph if rule.name == name]
    direction = any(rule.carries_K for rule in rows) if rows else name in DIRECTIONS
    return int('tilde' in base or base == 'JtJp_seed'), int(direction)


# ---- the check -------------------------------------------------------------------------------------------------

def show(leg: tuple) -> str:
    edge, offset, basis, sign = leg
    where = {'bond': 'bond i+1' if offset else 'bond i', 'tucker': 'Tucker edge i', 'mode': 'mode edge i'}[edge]
    return '%s in %s %s' % (where, basis, sign)


def term_errors(
        term:   Term,
        names:  tuple,                      # the name each operand is read as
        legs:   tuple,                      # the legs of each operand
        out:    tuple,                      # the legs declared for the result
) -> list:
    """What is wrong with one term's legs: [] when it is well typed."""
    ends = collections.defaultdict(list)                # letter -> [(leg, name)]
    for subscript, name, operand_legs in zip(term.inputs, names, legs):
        letters = leg_letters(subscript)
        if operand_legs is None:
            return ['%s has no declared legs' % name]
        if len(letters) != len(operand_legs):
            return ['%s is written %r, %d legs; %d are declared' % (name, subscript, len(letters), len(operand_legs))]
        for letter, leg in zip(letters, operand_legs):
            ends[letter].append((leg, name))
    errors, free = [], leg_letters(term.output)
    for letter in free:
        if len(ends[letter]) != 1:
            errors.append('letter %s of the result is on %d operands' % (letter, len(ends[letter])))
    for letter, pair in sorted(ends.items()):
        if letter in free:
            continue
        if len(pair) != 2:
            errors.append('letter %s is summed over %d operand(s)' % (letter, len(pair)))
        elif pair[0][0][:3] != pair[1][0][:3] or pair[0][0][3] == pair[1][0][3]:
            errors.append('letter %s joins %s (%s) with %s (%s)'
                          % (letter, show(pair[0][0]), pair[0][1], show(pair[1][0]), pair[1][1]))
    made = tuple(ends[letter][0][0] for letter in free if len(ends[letter]) == 1)
    if not errors and made != tuple(out):
        errors.append('the result has legs [%s]; [%s] are declared'
                      % (', '.join(map(show, made)), ', '.join(map(show, out))))
    return errors


def row_errors(
        kind:   str,
        call:   str,
        rule:   sv.Rule,                    # a row of the graph _GRAPHS[kind, call], or a seeded mistake in one
        steps:  dict,                       # read_steps()
) -> list:                                  # one message per error, naming the row, the term and the letter
    """What is wrong with one row whose step is a contraction: [] when every term is well typed."""
    graph = sv._GRAPHS[kind, call]
    driver, step = rule.step
    n_arrays, terms = steps[step]
    sweep = driver in ('left', 'right')
    names = ((rule.name,) if sweep else ()) + tuple(rule.reads)
    beyond = driver in ('last', 'first')                # one step beyond a chain, which is its first read
    roles = ('carry',) * (sweep or beyond) + ('read',) * (len(rule.reads) - beyond)
    where = '%s/%s row %s (%s)' % (kind, call, rule.name, step)
    if len(names) != n_arrays:
        return ['%s: the step takes %d arrays, the row gives %d' % (where, n_arrays, len(names))]
    blocks = call == '_corewise' or '_corewise' in rule.needs
    legs = [legs_of(n, kind, call, offset_of(n, role, driver), blocks) for n, role in zip(names, roles)]
    out = legs_of(rule.name, kind, call, offset_of(rule.name, 'out', driver), blocks)
    out_grade = grade_of(rule.name, (rule,))
    errors = []
    for term in terms:
        term_names = tuple(names[k] for k in term.operands)
        string = ','.join(term.inputs) + '->' + term.output
        for error in term_errors(term, term_names, tuple(legs[k] for k in term.operands), out):
            errors.append('%s, %r: %s' % (where, string, error))
        grades = [grade_of(n, graph) for n in term_names]
        grade = tuple(map(sum, zip(*grades)))
        if grade != out_grade:
            errors.append('%s, %r: the operands (%s) are %d tilde and %d dot; %s is %d and %d'
                          % (where, string, ', '.join(term_names), grade[0], grade[1], rule.name, *out_grade))
    return errors
