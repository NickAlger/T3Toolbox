#!/usr/bin/env python3
"""Reviewer 9: the red since part 2 turned green by part 4, node by node, and what moved in each red test's text.

    python3 r9_red_textdiff.py --red k1/part3_EXPECTED_RED.txt --log PART4_LOG(.gz) \\
        --before ROOT_282b46a9 --part3 ROOT_part3 --new ROOT_part4 [--detail] [--node SUBSTRING]
    python3 r9_red_textdiff.py --files tests/test_x.py ... (every test of the files part 4 touches, green ones too)

Standard library only (`ast`, `difflib`); never imports the library. For each of the red list's nodes:
- (a) its outcome in part 4's `-v` log: PASSED; or FAILED with the failing subtest labels; or ABSENT (renamed or
  deleted: the tally must map it);
- (b) its test's text, against the test before K1 (`--before`, 282b46a9) and against part 3's (`--part3`): the test
  function, its class's `setUp`/`setUpClass`, the class's own methods it calls (`self.<name>(...)`, one level), the
  module-level functions it calls by name (one level) and the module-level names it reads (case lists, constants).
  Each unit is parsed, NORMALIZED (below), unparsed, and compared statement by statement:
    SAME          no difference after the normalization;
    CONVERTED     differences only in constructions (a statement holding a LeastSquaresBatch / LeastSquaresOracle /
                  replace / a harness call, with no assertion, tolerance or literal of its own changed);
    CHANGED       anything else: the statements that differ are printed, each flagged:
                  ASSERT (an assert* call or a tolerance keyword changed), LITERAL (a number or a string in the
                  statement changed: an input, a seed, a shape, a tolerance), CASES (a for-loop's or a list's
                  elements changed: a case dropped or added), RAISES (assertRaises added), GONE / NEW (a statement
                  only on one side).
  The normalization makes K1's intended renames invisible: `weight=` / `block_weight=` / `full_weight=` keywords and
  `.weight` / `.block_weight` / `.full_weight` reads become `W8`; `blocks_to_weight(k, o, b, y)` becomes `b`;
  `prepare_derivative_data(kind, ...)` and `prepare_{probe,apply}_derivative_data(...)` become `PREP(...)` without the
  kind; `LeastSquaresOracle(kind, order)` becomes `LeastSquaresOracle()`; `oracle.take(batch, i)` becomes `batch.take(i)`;
  `oracle.check_batch(batch, ...)` becomes `batch.check(...)`; `oracle.n_measurements(batch)` becomes
  `batch.n_measurements`; `flat_draw(oracle, batch, n)` becomes `flat_draw(batch, n)`; `pack_batch(kind, order, b, N)`
  becomes `pack_batch(b, N)`; `pack_data(kind, order, v, N)` becomes `PACK(v, N)`.
Expected CHANGED nodes are those of the design note's section 6.2 and prose 8.11 (a) items 2 and 3 (EXPECTED below):
their assertions move to refusals on purpose; every other CHANGED node is a finding to read.
"""
import argparse
import ast
import collections
import difflib
import gzip
import pathlib
import re

LINE = re.compile(r'^(?:\[gw\d+\] \[\s*\d+%\] )?(SUBFAILED|SUBPASSED|FAILED|PASSED|ERROR|SKIPPED|XFAIL)(\(.*?\)|\[.*?\])? '
                  r'(tests/\S+)', re.M)
NODE = re.compile(r'^(tests/\S+::\S+)', re.M)

# Tests whose assertions part 4 changes on purpose (note §6.2; prose §8.11 (a) 2 and 3): a size-1 W, jet or edge
# axis of y, or of an old full-form weight, written out, and the old form asserted refused.
EXPECTED = (
    'test_block_sums.py::TestAgainstDenseSums::test_engine_and_oracle',
    'test_block_sums.py::TestSharedData',
    'test_block_sums.py::TestTheScale',
    'test_block_sums.py::TestNoWeight',
    'test_oracle_data_space.py::TestFResolution',
    'test_oracle_data_space.py::TestUnbiasedOverEverySubset',
    'test_oracle_data_space.py::TestTake',
    'test_oracle_data_space.py::TestPacking',
    'test_oracle_data_space.py::TestCheckBatch',
    'test_data_metric.py::TestBatchMethod',
    'test_jets.py::TestCheckers',
    'test_optimizers_frontend.py::TestTheTranslation::test_each_old_form_is_the_new_form',
    'test_optimizers_frontend.py::TestReview4aChecks::test_the_old_plain_probe_weight_of_length_one_broadcasts',
    'test_data_preparation.py',
)


def test_nodes(root, rel):
    '''Every test of a file (Class::test_x, test_x), read with ast.'''
    path = pathlib.Path(root) / rel
    if not path.exists():
        return set()
    out = set()
    for n in ast.parse(path.read_text()).body:
        if isinstance(n, ast.ClassDef):
            for m in n.body:
                if isinstance(m, ast.FunctionDef) and m.name.startswith('test'):
                    out.add('%s::%s::%s' % (rel, n.name, m.name))
        elif isinstance(n, ast.FunctionDef) and n.name.startswith('test'):
            out.add('%s::%s' % (rel, n.name))
    return out

CONSTRUCTORS = {'LeastSquaresBatch', 'LeastSquaresOracle', 'replace', 'fit', 'derivative_fit', 'shared_over',
                'at_element', 'uniform', 'old_vocabulary', 'pack_batch', 'PREP', 'PACK', 'local_model'}
ASSERT_KW = {'rtol', 'atol', 'places', 'delta', 'msg'}


class Normalize(ast.NodeTransformer):
    '''K1's intended renames made invisible (module docstring). `old`: the tree before K1, whose batch is
    LeastSquaresBatch(sample, y, weight, minibatch_scale, drawn_indices) positionally; else the kind and the order
    lead (part 0 on) and are dropped (the part-0 audit paired them).'''
    def __init__(self, old=False):
        self.old = old

    def visit_keyword(self, node):
        self.generic_visit(node)
        if node.arg in ('weight', 'block_weight', 'full_weight'):
            node.arg = 'W8'
        return node

    def visit_Name(self, node):
        if node.id in ('weight', 'block_weight', 'full_weight'):
            node.id = 'W8'
        return node

    def visit_arg(self, node):
        if node.arg in ('weight', 'block_weight', 'full_weight'):
            node.arg = 'W8'
        return node

    def visit_Expr(self, node):                    # docstrings and bare strings: prose, read in the text check
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return None
        self.generic_visit(node)
        return node

    def visit_Attribute(self, node):
        self.generic_visit(node)
        if node.attr in ('weight', 'block_weight', 'full_weight'):
            node.attr = 'W8'
        if self.old and node.attr in ('kind', 'order') and isinstance(node.value, ast.Attribute) \
                and node.value.attr == 'oracle':
            node.value.attr = 'batch'                       # fit.oracle.kind -> fit.batch.kind (part 0)
        return node

    def visit_Call(self, node):
        self.generic_visit(node)
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else getattr(f, 'id', None)
        if name == 'blocks_to_weight' and len(node.args) >= 3:
            return node.args[2]
        if name in ('prepare_derivative_data',):
            node.func = ast.Name('PREP', ast.Load())
            node.args = node.args[1:]
            return node
        if name in ('prepare_probe_derivative_data', 'prepare_apply_derivative_data'):
            node.func = ast.Name('PREP', ast.Load())
            return node
        if name == 'LeastSquaresOracle' or (self.old and name and name.endswith('Oracle') and len(node.args) >= 2):
            node.args = [] if name == 'LeastSquaresOracle' else node.args[2:]
            node.keywords = [] if name == 'LeastSquaresOracle' else node.keywords
            return node
        if name == 'LeastSquaresBatch':
            args = list(node.args)
            if self.old:
                extra = args[2:]
                args = args[:2]
                node.keywords = node.keywords + [ast.keyword(k, v) for k, v in
                                                 zip(('W8', 'minibatch_scale', 'drawn_indices'), extra)]
            else:
                args = args[2:]
            node.args = args
            node.keywords = sorted(node.keywords, key=lambda k: k.arg or '')
            return node
        if name == 'pack_data' and len(node.args) >= 3:
            node.func = ast.Name('PACK', ast.Load())
            node.args = node.args[2:]
            return node
        if name == 'pack_batch' and len(node.args) >= 3:
            node.args = node.args[2:]
            return node
        if self.old and isinstance(f, ast.Attribute) and name in ('take', 'check_batch') and node.args:
            node.func = ast.Attribute(node.args[0], 'take' if name == 'take' else 'check', ast.Load())
            node.args = node.args[1:]
            return node
        if self.old and isinstance(f, ast.Attribute) and name == 'n_measurements' and node.args:
            return ast.Attribute(node.args[0], 'n_measurements', ast.Load())
        if name == 'flat_draw' and len(node.args) == 3:
            node.args = node.args[1:]
            return node
        return node


def units(root, rel, cls, fn, old=False):
    '''{unit name: normalized statements (list of str)} of a test and what it reaches one level down.'''
    path = pathlib.Path(root) / rel
    if not path.exists():
        return None
    tree = ast.parse(path.read_text())
    top = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    assigns = {}
    for n in tree.body:
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    assigns[t.id] = n
    out = {}
    klass = top.get(cls) if cls else None
    if cls and not isinstance(klass, ast.ClassDef):
        return None
    methods = {n.name: n for n in klass.body if isinstance(n, ast.FunctionDef)} if klass else {}
    target = methods.get(fn) if klass else top.get(fn)
    if target is None:
        return None
    todo = [('test ' + fn, target)]
    for name in ('setUp', 'setUpClass'):
        if name in methods:
            todo.append(('class ' + name, methods[name]))
    seen = set()
    calls_self, calls_mod, names = set(), set(), set()
    for unit in [t[1] for t in todo]:
        for node in ast.walk(unit):
            if isinstance(node, ast.Call):
                f = node.func
                if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in ('self', 'cls'):
                    calls_self.add(f.attr)
                elif isinstance(f, ast.Name):
                    calls_mod.add(f.id)
            elif isinstance(node, ast.Name):
                names.add(node.id)
    for name in sorted(calls_self):
        if name in methods and name != fn:
            todo.append(('method ' + name, methods[name]))
    for name in sorted(calls_mod):
        if name in top and isinstance(top[name], ast.FunctionDef):
            todo.append(('helper ' + name, top[name]))
    for name in sorted(names - calls_mod):
        if name in assigns:
            todo.append(('module ' + name, assigns[name]))
    for label, node in todo:
        if label in seen:
            continue
        seen.add(label)
        norm = Normalize(old).visit(ast.parse(ast.unparse(node)))
        body = norm.body[0].body if isinstance(norm.body[0], ast.FunctionDef) else norm.body
        stmts = []
        for st in body:
            stmts.extend(_flatten(st))
        out[label] = stmts
    return out


def _flatten(st, depth=0):
    '''Statements one per entry, compound statements opened (the header, then the body), for a statement diff.'''
    if isinstance(st, (ast.For, ast.While, ast.If, ast.With, ast.Try)):
        head = ast.unparse(st).splitlines()[0]
        out = ['  ' * depth + head]
        for field in ('body', 'orelse', 'finalbody'):
            for s in getattr(st, field, []) or []:
                out.extend(_flatten(s, depth + 1))
        for h in getattr(st, 'handlers', []) or []:
            out.append('  ' * depth + 'except ' + (ast.unparse(h.type) if h.type else '') + ':')
            for s in h.body:
                out.extend(_flatten(s, depth + 1))
        return out
    if isinstance(st, (ast.FunctionDef, ast.ClassDef)):
        out = ['  ' * depth + 'def %s(%s):' % (st.name, ast.unparse(st.args) if hasattr(st, 'args') else '')]
        for s in st.body:
            out.extend(_flatten(s, depth + 1))
        return out
    return ['  ' * depth + ' '.join(ast.unparse(st).split())]


def _literals(text):
    try:
        tree = ast.parse(text.strip().rstrip(':') + ('' if not text.strip().endswith(':') else ' pass'))
    except SyntaxError:
        return collections.Counter(re.findall(r"\d+\.?\d*(?:e-?\d+)?|'[^']*'", text))
    return collections.Counter(repr(n.value) for n in ast.walk(tree) if isinstance(n, ast.Constant))


def flags(old, new):
    f = set()
    both = (old or '') + ' ' + (new or '')
    if old is None:
        f.add('NEW')
    if new is None:
        f.add('GONE')
    if re.search(r'\bassert\w*\(|\bself\.assert', both):
        f.add('ASSERT')
    if re.search(r'\b(%s)\s*=' % '|'.join(ASSERT_KW), both):
        f.add('ASSERT')
    if 'assertRaises' in (new or '') and 'assertRaises' not in (old or ''):
        f.add('RAISES')
    if old is not None and new is not None and _literals(old) != _literals(new):
        f.add('LITERAL')
    if re.match(r'\s*for .* in [\[(]', both) or re.search(r'=\s*[\[(]\s*\(', both):
        f.add('CASES')
    called = set(re.findall(r'(\w+)\(', both))
    if called & CONSTRUCTORS and not (f & {'ASSERT', 'LITERAL', 'RAISES'}):
        f.add('construction')
    return f


def compare_units(a, b):
    '''(verdict, [(unit, old, new, flags)])'''
    if a is None or b is None:
        return ('ABSENT-BEFORE' if a is None else 'ABSENT-NOW'), []
    diffs = []
    for unit in sorted(set(a) | set(b)):
        sa, sb = a.get(unit, []), b.get(unit, [])
        sm = difflib.SequenceMatcher(a=sa, b=sb, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == 'equal':
                continue
            olds, news = sa[i1:i2], sb[j1:j2]
            for k in range(max(len(olds), len(news))):
                o = olds[k] if k < len(olds) else None
                n = news[k] if k < len(news) else None
                diffs.append((unit, o, n, flags(o, n)))
    if not diffs:
        return 'SAME', []
    if all('construction' in fl and not fl & {'ASSERT', 'LITERAL', 'RAISES', 'GONE', 'NEW'} for _, _, _, fl in diffs):
        return 'CONVERTED', diffs
    return 'CHANGED', diffs


def read_log(path):
    opener = gzip.open if path.endswith('.gz') else open
    with opener(path, 'rt', errors='replace') as fh:
        text = fh.read()
    outcome, subfail = {}, collections.defaultdict(set)
    for kind, labels, node in LINE.findall(text):
        if kind in ('SUBFAILED',):
            subfail[node].add(labels)
            outcome.setdefault(node, 'FAILED')
        elif kind in ('FAILED', 'ERROR'):
            outcome[node] = 'FAILED'
        elif kind == 'PASSED':
            outcome.setdefault(node, 'PASSED')
        elif kind in ('SKIPPED', 'XFAIL'):
            outcome.setdefault(node, kind)
    return outcome, subfail


def split(node):
    rel, rest = node.split('::', 1)
    parts = rest.split('::')
    return rel, (parts[0] if len(parts) > 1 else None), parts[-1].split('[')[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--red', help='the expected-red list (its nodes); or use --files')
    ap.add_argument('--files', nargs='*', default=[], help='every test of these files (e.g. all part 4 touches), the '
                    'tests of the base tree included: a test gone is listed ABSENT-NOW')
    ap.add_argument('--log')
    ap.add_argument('--before', required=True)
    ap.add_argument('--part3')
    ap.add_argument('--new', required=True)
    ap.add_argument('--detail', action='store_true')
    ap.add_argument('--node')
    a = ap.parse_args()
    nodes = set(NODE.findall(open(a.red).read())) if a.red else set()
    for rel in a.files:
        nodes |= test_nodes(a.new, rel) | test_nodes(a.before, rel) | (test_nodes(a.part3, rel) if a.part3 else set())
    nodes = sorted(nodes)
    if a.node:
        nodes = [n for n in nodes if a.node in n]
    outcome, subfail = read_log(a.log) if a.log else ({}, {})
    tally = collections.Counter()
    for node in nodes:
        rel, cls, fn = split(node)
        new = units(a.new, rel, cls, fn)
        v_before, d_before = compare_units(units(a.before, rel, cls, fn, old=True), new)
        v_p3, d_p3 = (compare_units(units(a.part3, rel, cls, fn), new) if a.part3 else ('-', []))
        out = outcome.get(node, 'ABSENT' if a.log else '-')
        if out == 'FAILED' and subfail.get(node):
            out = 'FAILED %d subtests' % len(subfail[node])
        expected = any(e in node for e in EXPECTED)
        verdict = v_before if v_before != 'CHANGED' else ('CHANGED (expected, §6.2)' if expected else 'CHANGED (READ)')
        tally[(out.split()[0], verdict)] += 1
        print('%-8s | vs 282b46a9 %-26s | vs part 3 %-10s | %s' % (out, verdict, v_p3, node))
        if a.detail and v_before == 'CHANGED':
            for unit, o, n, fl in d_before:
                if fl == {'construction'}:
                    continue
                print('      [%s] %s' % (','.join(sorted(fl)), unit))
                print('         - %s' % (o if o is not None else '(none)')[:220])
                print('         + %s' % (n if n is not None else '(none)')[:220])
    print()
    for (out, verdict), n in sorted(tally.items()):
        print('%5d  %-8s %s' % (n, out, verdict))


if __name__ == '__main__':
    main()
