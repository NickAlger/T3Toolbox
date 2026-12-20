"""Level (a): a static arrow lint of the sampling engine, over the library's own code.

What it reads (nothing is run but an import of ``sampling_variables``, for its declared graph, which is plain data):

- the graph rows ``Rule(name, (driver, step), reads, ...)`` of every kind and call type (``_GRAPHS``: 3 kinds x
  {manifold, corewise}, the Jp twins included), each read a name of the naming grammar, a store or an argument;
- the step functions of ``backend/sampling_steps.py``, by AST: each step's positional parameters and each
  ``jet_contract('<literal>', operand, ...)`` term in its body (a nested ``def`` is reported, not followed);
- ``arrows.py``: the hand declarations (ten core rows, the naming rule, the exterior, the hand-typed steps below).

For each row: bind the reads (and a sweep's carry) to the step's parameters, type each by its name, and check every
term: a summed leg joins the two ends of one arrow (same edge, same offset, same basis, opposite signs); an operand
that carries the jet group ``P`` points 'in' on the order leg (an exterior z / r / y / Jp never enters a product);
a term has at most one dual-jet (tilde) operand and at most one dotted operand (the grade algebra), and a readout
(no ``P`` in the output) has exactly one tilde; all terms of a step have one type (a sum of like types); and that type
is the declared type of the row's name.

    python lint_engine.py            # the tree as it is; writes lint_engine.out.txt
"""
import ast
import collections
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

import arrows as A                                              # noqa: E402
from arrows import T                                            # noqa: E402
import t3toolbox.backend.sampling_variables as sv               # noqa: E402

STEPS_FILE = os.path.join(REPO, 't3toolbox', 'backend', 'sampling_steps.py')
CONTRACT_FUNCS = ('jet_contract', 'contract')


class ArrowError(Exception):
    pass


# ---- the steps, by AST ------------------------------------------------------------------------------------------
Term = collections.namedtuple('Term', 'string operands line')
Step = collections.namedtuple('Step', 'name params terms nested line')


class _Calls(ast.NodeVisitor):
    '''The contract calls of one function body, not descending into a nested def or lambda.'''
    def __init__(self):
        self.terms, self.nested = [], []

    def visit_FunctionDef(self, node):
        inner = _Calls()
        for stmt in node.body:
            inner.visit(stmt)
        self.nested.append((node.name, node.lineno, len(inner.terms)))

    def visit_Lambda(self, node):
        pass

    def visit_Call(self, node):
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else None)
        if name in CONTRACT_FUNCS and node.args and isinstance(node.args[0], ast.Constant):
            ops = tuple(a.id if isinstance(a, ast.Name) else ast.unparse(a) for a in node.args[1:])
            self.terms.append(Term(node.args[0].value, ops, node.lineno))
        self.generic_visit(node)


def read_steps(path=STEPS_FILE, source=None):
    tree = ast.parse(source if source is not None else open(path, encoding='utf-8').read())
    steps = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            v = _Calls()
            for stmt in node.body:
                v.visit(stmt)
            params = tuple(a.arg for a in node.args.args)
            steps[node.name] = Step(node.name, params, tuple(v.terms), tuple(v.nested), node.lineno)
    return steps


# ---- typing a name ----------------------------------------------------------------------------------------------
_INVERSE_COREWISE = {v: k for k, v in sv._COREWISE_RENAME.items()}


def manifold_name(name, call):
    '''A corewise graph's name, written in the manifold names (its nu is nu_L, its eta is eta_D, ...).'''
    if call != '_corewise':
        return name
    prefix, _, base = name.rpartition('.')
    lead = '_' if base.startswith('_') else ''
    plain = base.lstrip('_')
    for candidate in (base, '_' + plain, plain):
        if candidate in _INVERSE_COREWISE:
            return (prefix + '.' if prefix else '') + _INVERSE_COREWISE[candidate]
    return name


def type_of(name, kind, call, role, driver, needs=frozenset()):
    '''The declared type of ``name`` as the row's output (role 'out'), a sweep's carry ('carry') or a read.'''
    twin = name.startswith('_Jp.')
    m = manifold_name(name, call)
    base = m.split('.', 1)[-1].lstrip('_')
    if name in A.CORES:
        return T(A.CORES[name], 'real', dot=name in ('V', 'H', 'D_dot', 'L_dot'), name=name)
    if base in ('V_tilde', 'H_tilde', 'V_tilde_dot', 'H_tilde_dot'):
        corewise = call == '_corewise' or '_corewise' in needs
        legs = (A.BLOCKS_COREWISE if corewise else A.BLOCKS_MANIFOLD)[base]
        return T(legs, 'real', tilde=False, dot=base.endswith('_dot') or twin, name=name)
    if base in A.EXTERIOR:
        legs, order = A.EXTERIOR[base]
        if kind in A.EXTERIOR_NO_EDGE and base in ('z', 'r', 'y', 'Jp', 'w_tilde'):
            legs = ()
        return T(legs, order, tilde=base == 'w_tilde', dot=(base == 'Jp') or twin, name=name)
    if base in ('block_weight', 'full_weight'):
        return T((), 'weight', name=name)
    letter = base.split('_')[0]
    if letter in A.LETTERS:
        if driver == 'left':
            offset = {'out': 1, 'carry': 0}.get(role, sv._BOND_OFFSET.get(letter, 0))
        elif driver == 'right':
            offset = {'out': 0, 'carry': 1}.get(role, sv._BOND_OFFSET.get(letter, 0))
        else:
            offset = sv._BOND_OFFSET.get(letter, 0)
        t = A.variable_type(m, offset)
        if t is None:
            raise ArrowError('%s: not a name of the grammar' % name)
        t.dot = t.dot or twin
        t.tilde = t.tilde or twin          # a twin is the adjoint seeded by Jp: tilde in the seed, dot in the direction
        t.name = name
        return t
    raise ArrowError('%s: no declared type' % name)


# ---- checking one term ------------------------------------------------------------------------------------------
def _split(string):
    ins, out = string.split('->')
    return ins.split(','), out


def check_term(string, types, out_is_top=False):
    '''The type of one contraction term, or an ArrowError. ``types`` are the operands' types, in order.'''
    ins, out = _split(string)
    if len(ins) != len(types):
        raise ArrowError('%r has %d operands, %d given' % (string, len(ins), len(types)))
    where = collections.defaultdict(list)                    # lowercase letter -> [(operand, leg)]
    for k, (sub, t) in enumerate(zip(ins, types)):
        letters = [c for c in sub if c.islower() and c != 'd']
        if t.legs and len(letters) != len(t.legs):
            raise ArrowError('%r: operand %d (%s) has %d legs in the string, %d declared'
                             % (string, k, t.name, len(letters), len(t.legs)))
        for c, leg in zip(letters, t.legs):
            where[c].append((k, leg))
        if 'P' in sub and t.order not in ('in',):
            raise ArrowError('%r: %s carries the jet group P, but its order leg is %r: an exterior jet in forward '
                             'order cannot enter the product (the residual put back without the Riesz map)'
                             % (string, t.name, t.order))
    out_letters = [c for c in out if c.islower() and c != 'd']
    legs_out = []
    for c in out_letters:
        if len(where[c]) != 1:
            raise ArrowError('%r: output leg %s is on %d operands' % (string, c, len(where[c])))
        legs_out.append(where[c][0][1])
    for c, ends in where.items():
        if c in out_letters:
            continue
        if len(ends) != 2:
            raise ArrowError('%r: leg %s summed on %d operand(s), not joined' % (string, c, len(ends)))
        (k1, l1), (k2, l2) = ends
        if l1[:3] != l2[:3]:
            raise ArrowError('%r: leg %s joins two different edges, %s (%s) and %s (%s)'
                             % (string, c, A.show(l1), types[k1].name, A.show(l2), types[k2].name))
        if l1[3] == l2[3]:
            raise ArrowError('%r: leg %s on %s: both ends have sign %s (%s, %s): the arrow points the wrong way'
                             % (string, c, A.show(l1)[:-1], l1[3], types[k1].name, types[k2].name))
    n_tilde = sum(t.tilde for t in types)
    n_dot = sum(t.dot for t in types)
    if n_tilde > 1 or n_dot > 1:
        raise ArrowError('%r: %d tilde and %d dotted operands in one term (%s): not linear in the seed / the '
                         'direction' % (string, n_tilde, n_dot, ', '.join(t.name for t in types)))
    readout = 'P' in ''.join(ins) and 'P' not in out
    if readout and n_tilde != 1:
        raise ArrowError('%r: a readout (the corner coefficient) pairs ONE dual jet with jets; %d tilde operands'
                         % (string, n_tilde))
    order = 'in' if 'P' in out else ('in' if out_is_top else 'real')
    tilde = n_tilde == 1 and (not readout or out_is_top)
    return T(legs_out, order, tilde=tilde, dot=n_dot == 1, name='term')


# Steps with no contraction, typed by hand (the sanctioned maps): each takes the operand types, returns a type.
def _riesz(ts):                             # w_tilde_step: the data Riesz map and the turn, Y* -> Y (turned)
    r = ts[0]
    if r.order != 'out':
        raise ArrowError('w_tilde_step: its input %s is not an exterior jet' % r.name)
    return T(A.flip(r.legs), 'in', tilde=True, dot=r.dot, name='w_tilde')


def _pairing(ts):                           # f, r_block_sumsq, Jp_norm_sq: <x, M x>, an inner product of Y*
    if ts[0].order != 'out':
        raise ArrowError('a misfit sum reads %s, which is not of the type of z' % ts[0].name)
    return T((), 'scalar', name='sum')


def _residual(ts):
    z, y = ts
    if z.order != 'out' or y.order != 'out' or z.legs != y.legs:
        raise ArrowError('r_step: z - y of unlike types (%r, %r)' % (z, y))
    return T(z.legs, 'out', dot=z.dot, name='r')


def _readout(t, ts):                        # the entries block: a readout (order ()), exactly one tilde operand
    if sum(x.tilde for x in ts[:1]) != 1:
        raise ArrowError('V_scatter_step: a block reads one tilde trunk; %s is not one' % ts[0].name)
    return T(t.legs, 'real', tilde=False, dot=t.dot, name='block')


def _close(ts):                             # apply: bond d closed by the ones (a boundary, untyped by design)
    (b,) = ts
    if len(b.legs) != 1 or b.legs[0][0] != 'bond':
        raise ArrowError('close_step: %s is not a bond variable' % b.name)
    return T((), 'out', dot=b.dot, name='closed')


WHOLE_OUTPUTS = frozenset({'f', 'r_block_sumsq', 'Jp_norm_sq', 'g', 'JtJp', 'Kp', 'y_block_sumsq'})

HAND = {
    'identity_step': lambda ts: ts[0],
    'r_step': _residual,
    'w_tilde_step': _riesz,
    'f_step': _pairing, 'r_block_sumsq_step': _pairing, 'Jp_norm_sq_step': _pairing,
    'g_step': lambda ts: T((), 'pair', dot=any(t.dot for t in ts), name='blocks'),
    'close_step': _close,
    'w_one_hot_step': lambda ts: T((A.W_LEG,), 'in', name='w'),
    'xi_gather_step': lambda ts: check_term('io,o->i', [ts[0], T((A.W_LEG,), 'in', name=ts[1].name)]),
    'V_scatter_step': lambda ts: _readout(check_term('i,o->io', [T(ts[0].legs, 'in', ts[0].tilde, ts[0].dot,
                                                                   ts[0].name), T((A.W_LEG,), 'in', name=ts[1].name)]),
                                          ts),
}


def same(t1, t2):
    return t1.legs == t2.legs and t1.tilde == t2.tilde and t1.dot == t2.dot


def check_rule(kind, call, rule, steps):
    '''Check one graph row. Returns (number of terms checked, number of summed legs checked).'''
    driver, step_name = rule.step
    out_is_top = rule.name.split('.', 1)[-1].lstrip('_').endswith('_top')
    whole_out = rule.name in WHOLE_OUTPUTS             # a number or a pair of blocks: no leg to declare
    declared = None if whole_out else type_of(rule.name, kind, call, 'out', driver, rule.needs)
    reads = [type_of(r, kind, call, 'read', driver, rule.needs) for r in rule.reads]
    if driver in ('left', 'right'):
        reads = [type_of(rule.name, kind, call, 'carry', driver, rule.needs)] + reads
    if step_name in HAND:
        got = HAND[step_name](reads)
        if step_name in ('xi_gather_step', 'V_scatter_step') and not same(got, declared):
            raise ArrowError('%s: makes %r, declared %r' % (step_name, got, declared))
        if declared is not None and step_name in ('identity_step', 'r_step', 'w_tilde_step') and not same(got, declared):
            raise ArrowError('%s: makes %r, declared %r' % (step_name, got, declared))
        return 1, 0
    step = steps[step_name]
    if len(step.params) != len(reads):
        raise ArrowError('%s takes %d arrays, the row gives %d' % (step_name, len(step.params), len(reads)))
    bind = dict(zip(step.params, reads))
    results, joined = [], 0
    for term in step.terms:
        missing = [o for o in term.operands if o not in bind]
        if missing:
            raise ArrowError('%s line %d: operand(s) %s are not parameters of the step' % (step_name, term.line,
                                                                                         missing))
        got = check_term(term.string, [bind[o] for o in term.operands], out_is_top)
        joined += sum(1 for c in set(term.string.split('->')[0]) if c.islower() and c != 'd'
                      and c not in term.string.split('->')[1])
        results.append((term, got))
    for term, got in results[1:]:
        if not same(got, results[0][1]):
            raise ArrowError('%s: a sum of unlike types: line %d makes %r, line %d makes %r'
                             % (step_name, results[0][0].line, results[0][1], term.line, got))
    got = results[0][1]
    if not same(got, declared):
        raise ArrowError('%s makes %r, but %s is declared %r' % (step_name, got, rule.name, declared))
    return len(results), joined


def run(graphs, steps, out=print):
    n_rows = n_terms = n_joins = 0
    errors = []
    for (kind, call), graph in graphs.items():
        for rule in graph:
            try:
                t, j = check_rule(kind, call, rule, steps)
                n_rows, n_terms, n_joins = n_rows + 1, n_terms + t, n_joins + j
            except ArrowError as e:
                errors.append((kind, call, rule.name, rule.step[1], str(e)))
    return n_rows, n_terms, n_joins, errors


def main():
    buf = io.StringIO()
    w = lambda *a: print(*a, file=buf)
    steps = read_steps()
    w('# lint_engine.py: the arrow lint of the sampling engine, on the tree as it is\n')
    n_calls = sum(len(s.terms) for s in steps.values())
    w('step functions: %d top-level, %d contract terms in their bodies (nested defs not followed)' %
      (len(steps), n_calls))
    for s in steps.values():
        for name, line, n in s.nested:
            if name in steps:
                w('  NOTE: %s (line %d) contains a nested def %s (line %d, %d contract calls) after its keep_W branch: '
                  'never called, a stray copy of the module-level %s (line %d)'
                  % (s.name, s.line, name, line, n, name, steps[name].line))
    rows, terms, joins, errors = run(sv._GRAPHS, steps)
    w('\n## the real graph: %d rows over %d graphs (3 kinds x manifold/corewise, twins included)' % (rows + len(errors),
                                                                                                   len(sv._GRAPHS)))
    w('checked: %d rows, %d term instances, %d summed legs; violations: %d' % (rows, terms, joins, len(errors)))
    for e in errors:
        w('  VIOLATION %s/%s row %s (%s): %s' % e)
    used = {r.step[1] for g in sv._GRAPHS.values() for r in g}
    w('steps used by the graphs: %d; steps typed by hand (no contraction): %s' %
      (len(used), ', '.join(sorted(used & set(HAND)))))
    w('steps never bound by a row (not checked by this pass): %s' % (', '.join(sorted(set(steps) - used)) or 'none'))

    # ---- seeded mistakes, in COPIES (the library is not touched) ----------------------------------------------
    w('\n## seeded mistakes (copies of rows and of step source; the library is not modified)')
    R = sv.Rule
    seeds = [
        ('nu_L where nu is wanted', 'probe', '_manifold',
         R('eta', ('site', 'eta_step'), ('mu', 'U', 'nu_L'), frozenset(), False)),
        ('mu swept through an R core', 'probe', '_manifold',
         R('mu_tilde', ('left', 'mu_tilde_step'), ('R', 'mu', 'xi', 'xi_tilde'), frozenset(), False, 'zeros')),
        ('the residual put back without the Riesz map', 'probe', '_manifold',
         R('xi_tilde', ('site', 'xi_tilde_step'), ('D', 'r'), frozenset(), False)),
        ('L and R swapped in the frame dot of eta_D', 'probe', '_manifold',
         R('_frame.eta_D_dot', ('site', 'eta_dot_step'), ('mu_R_dot', 'L', 'mu', 'H', 'R', '_frame.nu_L_dot', 'nu'),
           frozenset({'variations'}), True)),
        ('the frame\'s eta (U basis) read for z through D', 'probe', '_manifold',
         R('z', ('site', 'z_step'), ('eta', 'D'), frozenset(), False)),
        ('a tilde where the plain variable belongs (H_tilde)', 'probe', '_manifold',
         R('H_tilde', ('site', 'H_tilde_step'), ('mu_tilde', 'mu_tilde', 'xi_tilde', 'xi', 'nu_tilde', 'nu'),
           frozenset(), False)),
        ('a trunk swept where the leaf belongs (sign only)', 'probe', '_manifold',
         R('mu', ('left', 'mu_step'), ('L', 'eta_D'), frozenset(), False, 'ones')),
        ('the frame leaf made from D instead of V', 'probe', '_manifold',
         R('xi_U_dot', ('site', 'xi_dot_step'), ('D', 'w'), frozenset({'variations'}), True)),
        ('EXPECTED MISS: the raw dot read in the frame\'s Jp', 'probe', '_manifold',
         R('Jp', ('site', 'Jp_step'), ('_raw.eta_D_dot', 'D', 'eta', 'V'), frozenset({'variations'}), True)),
    ]
    caught = 0
    for label, kind, call, rule in seeds:
        try:
            check_rule(kind, call, rule, steps)
            w('  MISSED  %-52s%s' % (label, '  (one variable, two provenances: same type by design, see I_duality_lint.md)'
                                    if label.startswith('EXPECTED') else ''))
        except ArrowError as e:
            caught += 1
            w('  caught  %-52s %s' % (label, e))
    src = open(STEPS_FILE, encoding='utf-8').read()
    string_seeds = [
        ('mu_step joins the carry on its output leg', 'mu_step',
         "'PWCa,Caib,PWCi->PWCb', mu_PWCa", "'PWCb,Caib,PWCi->PWCa', mu_PWCa"),
        ('mu_dot_step: the direction term through G (R) not G_up (U)', 'mu_dot_step',
         "'PWCa,Caib,PWKCi->PWKCb', mu_PWCa, G_up_Caib", "'PWCa,Caib,PWKCi->PWKCb', mu_PWCa, G_Caib"),
        ('nu_tilde_step: the seed term joins xi_tilde on the wrong core leg', 'nu_tilde_step',
         "'Caib,PWKCi,PWCb->PWKCa', G_Caib, xi_tilde_PWCi, nu_PWCb",
         "'Caib,PWKCa,PWCb->PWKCi', G_Caib, xi_tilde_PWCi, nu_PWCb"),
    ]
    for label, step_name, old, new in string_seeds:
        if src.count(old) < 1:
            w('  SKIPPED %-52s (the text to mutate is not in the source)' % label)
            continue
        mutated = read_steps(source=src.replace(old, new, 1))
        rows2, _, _, errs2 = run({k: v for k, v in sv._GRAPHS.items()}, mutated)
        hit = [e for e in errs2 if e[3] == step_name]
        if hit:
            caught += 1
            w('  caught  %-52s %d rows refused, e.g. %s/%s %s: %s' % (label, len(hit), *hit[0][:3], hit[0][4]))
        else:
            w('  MISSED  %-52s' % label)
    w('seeded: %d of %d caught (one miss expected: a provenance error, invisible to types)'
      % (caught, len(seeds) + len(string_seeds)))
    text = buf.getvalue()
    open(os.path.join(HERE, 'lint_engine.out.txt'), 'w').write(text)
    print(text)


if __name__ == '__main__':
    main()
