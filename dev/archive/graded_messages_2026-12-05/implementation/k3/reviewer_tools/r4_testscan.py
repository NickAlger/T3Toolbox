#!/usr/bin/env python3
"""K3, fourth reviewer: part A's new and changed tests, read as tests (a reading aid, not a verdict).

    python3 r4_testscan.py OLD_TESTS_ROOT NEW_TESTS_ROOT [--only FILE,FILE]

OLD is part T's committed tree (its tests/), NEW the build's. For every test function (a `test_*` method or function)
that is new or whose source changed, prints:
  - its assertions: assertRaises without a message match (BARE: a refusal row must match type AND words), and
    assertRaisesRegex / assertRaises(...) as a context whose message is then checked; the exception types used;
  - the library names it calls, split into the ORACLE side (to_dense, numpy indexing, np.eye, the dense reference,
    dense_*, written-out tables) and the UNDER-TEST side; a flag CIRCULAR? when the same library function appears on
    both sides of an assertEqual/allclose, or when a one-hot oracle comes from the library's own index_to_one_hot
    (the plan: the oracle is `np.eye(N_i)[idx[i]]` written in the test);
  - its subTest count and its literal-loop cases (for the counts against part T's log).
Exit 0.
"""
import ast
import os
import sys

OLD, NEW = sys.argv[1], sys.argv[2]
ONLY = set(sys.argv[sys.argv.index('--only') + 1].split(',')) if '--only' in sys.argv else None
ORACLE_NAMES = {'to_dense', 'eye', 'dense_entries', 'dense_probe', 'dense_apply', 'unravel_index', 'nonzero', 'ndindex',
                'einsum'}
ORACLE_MODULES = {'sdef', 'sampling_definitions'}
SUSPECT_ORACLES = {'index_to_one_hot', 'pack_index', 'unpack_index', 'pack_vectors', 'unpack_vectors'}


def funcs(path):
    out = {}
    if not os.path.exists(path):
        return out
    src = open(path, encoding='utf-8').read()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef) and sub.name.startswith('test'):
                    out['%s.%s' % (node.name, sub.name)] = (sub, ast.get_source_segment(src, sub))
        elif isinstance(node, ast.FunctionDef) and node.name.startswith('test') and node.col_offset == 0:
            out[node.name] = (node, ast.get_source_segment(src, node))
    return out


def called(node):
    names = []
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Attribute):
                base = f.value.id if isinstance(f.value, ast.Name) else ''
                names.append((base, f.attr))
            elif isinstance(f, ast.Name):
                names.append(('', f.id))
    return names


def scan(name, node):
    bare, regex, types, subtests, loops, circ = 0, 0, set(), 0, 0, []
    for n in ast.walk(node):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            a = n.func.attr
            if a == 'assertRaises':
                is_ctx = False
                types.add(ast.unparse(n.args[0]) if n.args else '?')
                bare += 1
            elif a == 'assertRaisesRegex':
                regex += 1
                types.add(ast.unparse(n.args[0]) if n.args else '?')
            elif a == 'subTest':
                subtests += 1
            elif a in ('assertEqual', 'assertTrue', 'assert_allclose', 'assert_array_equal', 'allclose',
                       'array_equal') and len(n.args) >= 2:
                sides = [{c[1] for c in called(arg)} for arg in n.args[:2]]
                both = (sides[0] & sides[1]) - {'asarray', 'array', 'tuple', 'shape', 'reshape', 'moveaxis', 'stack',
                                                'transpose', 'ravel', 'float', 'abs', 'norm', 'sum', 'list'}
                if both:
                    circ.append('same function on both sides: %s' % sorted(both))
        if isinstance(n, ast.For) and isinstance(n.iter, (ast.Tuple, ast.List)):
            loops += len(n.iter.elts)
    calls = called(node)
    oracle = sorted({c for b, c in calls if c in ORACLE_NAMES or b in ORACLE_MODULES})
    suspect = sorted({c for b, c in calls if c in SUSPECT_ORACLES})
    under = sorted({c for b, c in calls if c not in ORACLE_NAMES and b not in ORACLE_MODULES and not b.startswith(
        ('np', 'self', 'jnp', 'math')) and c not in ('tuple', 'list', 'range', 'len', 'zip', 'enumerate', 'print')})
    # a bare assertRaises used as a context whose message is then checked counts as matched
    src = ast.unparse(node)
    ctx_checked = src.count('.exception)') + src.count('str(cm.exception') + src.count('str(ctx.exception')
    print('  %s' % name)
    print('     raises: %d bare (%d message checks after a context), %d regex; types %s' % (
        bare, ctx_checked, regex, sorted(types)))
    print('     subTest calls %d, literal-loop cases %d' % (subtests, loops))
    print('     oracle side: %s' % oracle)
    if suspect:
        print('     LIBRARY HELPERS (an oracle only if not the path under test): %s' % suspect)
    print('     under test: %s' % under[:14])
    for c in circ:
        print('     CIRCULAR? %s' % c)


for dp, _, fs in sorted(os.walk(os.path.join(NEW, 'tests'))):
    for f in sorted(fs):
        if not f.endswith('.py'):
            continue
        rel = os.path.relpath(os.path.join(dp, f), NEW)
        if ONLY and rel not in ONLY:
            continue
        old, new = funcs(os.path.join(OLD, rel)), funcs(os.path.join(NEW, rel))
        changed = [k for k in new if k not in old or old[k][1] != new[k][1]]
        gone = [k for k in old if k not in new]
        if not changed and not gone:
            continue
        print('%s: %d new or changed, %d gone %s' % (rel, len(changed), len(gone), gone))
        for k in changed:
            print('   %s %s' % ('NEW' if k not in old else 'CHANGED', ''), end='')
            scan(k, new[k][0])
