#!/usr/bin/env python3
"""Reviewer 10: every test function (and test helper) that names one of the four one-weight functions part 5 deletes,
and what else it names, so that a test using an old function as the ORACLE of a new one is told apart from a test of
the old function itself.

    python3 r10_old_name_users.py TREE            # standard library only; reads TREE/tests and TREE/t3toolbox

For each module-level function, method or class body in `tests/` that references one of the four names (as a name, an
attribute or a string), it prints: the file, the scope, the old names it uses, and the NEW names of K1 it uses too
(the three metrics, the four converters, derivative_block_weight_to_taylor, prepare_{probe,apply}_derivative_data, the
batch's data_metric, the engine with block_weight= / full_weight=). A scope that uses both is where an old function
may be the reference of a new one: read it. It also lists library modules naming the four (code, not prose).
"""
import ast
import pathlib
import sys

OLD = ('data_metric', 'blocks_to_weight', 'derivative_weight_to_taylor_weight', 'prepare_derivative_data')
NEW = ('probe_data_metric', 'apply_data_metric', 'entries_data_metric', 'probe_jet_to_dual_jet',
       'apply_jet_to_dual_jet', 'probe_dual_jet_to_jet', 'apply_dual_jet_to_jet', 'derivative_block_weight_to_taylor',
       'prepare_probe_derivative_data', 'prepare_apply_derivative_data', 'block_weight', 'full_weight')


def names_in(node):
    found = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            found.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            found.add(sub.attr)
        elif isinstance(sub, ast.keyword) and sub.arg:
            found.add(sub.arg)
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            for word in OLD:
                if word in sub.value:
                    found.add('str:' + word)
    return found


def scopes(tree):
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node.name, node
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    yield '%s.%s' % (node.name, item.name), item
            rest = [n for n in node.body if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            if rest:
                yield '%s.<body>' % node.name, ast.Module(body=rest, type_ignores=[])
        else:
            yield '<module>', node


def main(tree):
    root = pathlib.Path(tree)
    total = 0
    for path in sorted((root / 'tests').rglob('*.py')):
        mod = ast.parse(path.read_text())
        for scope, node in scopes(mod):
            found = names_in(node)
            old = sorted(w for w in OLD if w in found)
            old_str = sorted(w[4:] for w in found if w.startswith('str:'))
            # `data_metric` as an attribute is also the batch's method: count it as old only when called on jets
            if old == ['data_metric']:
                calls = [s for s in ast.walk(node) if isinstance(s, ast.Call) and isinstance(s.func, ast.Attribute)
                         and s.func.attr == 'data_metric']
                bare = [s for s in ast.walk(node) if isinstance(s, ast.Call) and isinstance(s.func, ast.Name)
                        and s.func.id == 'data_metric']
                on_jets = [c for c in calls if isinstance(c.func.value, ast.Name) and c.func.value.id in
                           ('jets', 'fitting', 'fit', 'bjets')]
                if not on_jets and not bare:
                    old = []
            if not old and not old_str:
                continue
            new = sorted(w for w in NEW if w in found)
            total += 1
            flag = 'BOTH' if old and new else '    '
            print('%s %s:%d %s  old=%s%s  new=%s' % (flag, path.relative_to(root), getattr(node, 'lineno', 0), scope,
                                                     old, (' (in strings: %s)' % old_str) if old_str else '', new))
    print('%d scopes' % total)
    print('-- library code naming them (not prose):')
    for path in sorted((root / 't3toolbox').rglob('*.py')):
        mod = ast.parse(path.read_text())
        for scope, node in scopes(mod):
            found = {n for n in names_in(node) if not n.startswith('str:')}
            hit = sorted(w for w in OLD if w in found)
            if hit:
                print('   %s %s %s' % (path.relative_to(root), scope, hit))


if __name__ == '__main__':
    main(sys.argv[1])
