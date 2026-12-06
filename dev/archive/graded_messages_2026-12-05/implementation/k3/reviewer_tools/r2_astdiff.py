#!/usr/bin/env python3
"""K3, second reviewer: the test files of two trees compared unit by unit (every function, method, class body
statement and module-level statement, by qualified name), on the AST with the index's CONTAINER normalized away and
nothing else: a unit is

  EQUAL        the same AST
  MECHANICAL   the same AST once `tuple(x)`, `list(x)`, `np.array(x)`, `np.asarray(x)`, `np.stack(x)`, `jnp.*` of one
               positional argument are replaced by `x`, and tuple and list displays are read as one kind of display
  OTHER        anything else: printed (both sides, unparsed) to be read by hand. Exception types are NOT normalized:
               on part T (the unchanged library) no expected exception may change.
  GONE / NEW   a unit on one side only (a deleted or renamed test is GONE)
plus, for every OTHER test unit, the counts of the first reviewer's audit (assertions, subTests, literal loop cases,
assertRaises types and regexes) before and after, and the string constants that changed (scripts inside strings).
Unlike a line diff it sees a statement split over several lines, and a fixture or helper changed once (a shared
`setUp`, a module-level table) is its own unit, listed with the tests that use it (by name reference).

    python3 r2_astdiff.py OLDROOT NEWROOT [--files tests/a.py ...] [--show MECHANICAL]
"""
import argparse
import ast
import collections
import copy
import filecmp
import os

CONTAINERS = {'tuple', 'list', 'array', 'asarray', 'stack'}


class Normalize(ast.NodeTransformer):
    def visit_Call(self, node):
        self.generic_visit(node)
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else getattr(f, 'id', None)
        if name in CONTAINERS and len(node.args) == 1 and not node.keywords:
            return node.args[0]
        return node

    def visit_Tuple(self, node):
        self.generic_visit(node)
        return ast.List(elts=node.elts, ctx=ast.Load())


def units(path):
    if not os.path.exists(path):
        return {}
    tree = ast.parse(open(path, encoding='utf-8').read())
    out = {}

    def add(prefix, body):
        counter = collections.Counter()
        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out[prefix + stmt.name] = stmt
            elif isinstance(stmt, ast.ClassDef):
                add(prefix + stmt.name + '::', stmt.body)
            else:
                key = ast.unparse(stmt).split('\n')[0][:50]
                if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                    targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                    key = 'assign ' + ','.join(ast.unparse(t) for t in targets)
                counter[key] += 1
                out['%s<%s #%d>' % (prefix, key, counter[key])] = stmt
    add('', tree.body)
    return out


def norm(node):
    return ast.dump(Normalize().visit(copy.deepcopy(node)), annotate_fields=False, include_attributes=False)


def profile(fn):
    p = collections.Counter()
    raises = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Assert):
            p['assert'] += 1
        elif isinstance(node, ast.Call):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, 'id', '')
            if name.startswith('assert') or ast.unparse(node.func).startswith('np.testing'):
                p['assert'] += 1
            if name in ('assertRaises', 'assertRaisesRegex'):
                raises.append((ast.unparse(node.args[0]) if node.args else '?',
                               ast.unparse(node.args[1]) if name == 'assertRaisesRegex' and len(node.args) > 1
                               else None))
            if name == 'subTest':
                p['subTest'] += 1
        elif isinstance(node, ast.For) and isinstance(node.iter, (ast.Tuple, ast.List)):
            p['literal cases'] += len(node.iter.elts)
    return p, raises


def strings(node):
    return collections.Counter(n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str))


def names_used(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} | \
           {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('old')
    ap.add_argument('new')
    ap.add_argument('--files', nargs='*')
    ap.add_argument('--show', default='OTHER')
    args = ap.parse_args()
    files = args.files
    if not files:
        files = set()
        for root in (args.old, args.new):
            for dp, _, fs in os.walk(os.path.join(root, 'tests')):
                files |= {os.path.relpath(os.path.join(dp, f), root) for f in fs if f.endswith('.py')}
        files = sorted(f for f in files
                       if not (os.path.exists(os.path.join(args.old, f)) and os.path.exists(os.path.join(args.new, f))
                               and filecmp.cmp(os.path.join(args.old, f), os.path.join(args.new, f), shallow=False)))
    totals = collections.Counter()
    for rel in files:
        A, B = units(os.path.join(args.old, rel)), units(os.path.join(args.new, rel))
        print('==== %s' % rel)
        changed_helpers = []
        for key in sorted(set(A) | set(B)):
            if key not in B:
                totals['GONE'] += 1
                print('GONE   %s' % key)
                continue
            if key not in A:
                totals['NEW'] += 1
                print('NEW    %s' % key)
                continue
            a, b = A[key], B[key]
            if ast.dump(a) == ast.dump(b):
                totals['EQUAL'] += 1
                continue
            if norm(a) == norm(b):
                totals['MECHANICAL'] += 1
                if args.show == 'MECHANICAL':
                    print('MECH   %s' % key)
                continue
            totals['OTHER'] += 1
            leaf = key.split('::')[-1]
            if not leaf.startswith('test'):
                changed_helpers.append(leaf.split(' ')[0].strip('<'))
            print('OTHER  %s' % key)
            if isinstance(a, ast.FunctionDef):
                (pa, ra), (pb, rb) = profile(a), profile(b)
                for what in ('assert', 'subTest', 'literal cases'):
                    if pa[what] != pb[what]:
                        print('         %s %d -> %d%s' % (what, pa[what], pb[what], '   <-- FEWER' if pb[what] < pa[what]
                                                         else ''))
                if ra != rb:
                    print('         raises %s -> %s' % (ra, rb))
            sa, sb = strings(a), strings(b)
            if sa != sb:
                print('         strings changed: -%d +%d' % (sum((sa - sb).values()), sum((sb - sa).values())))
            la, lb = ast.unparse(a).split('\n'), ast.unparse(b).split('\n')
            import difflib
            for line in list(difflib.unified_diff(la, lb, lineterm='', n=0))[2:]:
                if not line.startswith('@@'):
                    print('         ' + line[:150])
        if changed_helpers:
            users = sorted(k for k, u in B.items() if k.split('::')[-1].startswith('test')
                           and names_used(u) & set(changed_helpers))
            print('   helpers/fixtures changed: %s; used by %d tests' % (sorted(set(changed_helpers)), len(users)))
    print('== totals', dict(totals))


if __name__ == '__main__':
    main()
