#!/usr/bin/env python3
"""K3, fifth reviewer: part T's value records against part A's, node by node, split by whether the node's TEST is
unchanged between the two trees (the part T reviewer's method, decision 111: "compare the values node by node against
R1 on every node whose test is unchanged between T and A").

    python3 r5_compare.py PREFIX_T PREFIX_A ROOT_T ROOT_A [--show-changed]

PREFIX_*: r2_witness.py record prefixes (K3W=<prefix>, K3W_VALUES=1; the part T reviewer's R1 is
scratchpad/k3_reviewer5/runs/R1, copied from scratchpad/k3_reviewer2/runs/). ROOT_*: trees holding tests/ (part T:
`git archive c63e7886`; part A: the build). A node's test is UNCHANGED when its test function's source (by ast, the
decorators included), its class's other code (setUp, class attributes, helpers defined in the class) and its module's
top-level code outside test classes (helpers, fixtures, imports) are all identical on both trees; else CHANGED.
Helpers in other test modules (tests/_derivative_data.py, oracle_sweeps/) are compared as whole files: a node of a
module that imports a changed helper module is CHANGED.

Sites compared: the r2_witness value sites, the multiset of hashes per site (engine-in/out, reference-in,
one_hot-in/out, dense_entries-in/out, take-out, ambient-in/out, ...); a site present on one side only is a
difference. Bar: every UNCHANGED node with values on both sides identical (0 differ); ONLY-T among UNCHANGED nodes is a
finding unless the node was deleted; CHANGED nodes are listed with their differing sites, to read against the
handover's EXPECT list.
"""
import ast
import collections
import glob
import json
import os
import re
import sys


def load(prefix):
    rows = {}
    for path in sorted(glob.glob(prefix + '.gw*') + glob.glob(prefix + '.main')):
        with open(path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    rows[r['node']] = r
    return rows


def units(path):
    '''{('Class', 'method') | (None, 'func'): source}, {'Class': class-level source minus test methods},
    module-level source minus classes.'''
    if not os.path.exists(path):
        return None
    src = open(path).read()
    tree = ast.parse(src)
    lines = src.splitlines(True)
    seg = lambda n: ''.join(lines[(n.decorator_list[0].lineno if getattr(n, 'decorator_list', None) else n.lineno)
                                  - 1:n.end_lineno])
    tests, classes, module = {}, {}, []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            rest = []
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name.startswith('test'):
                    tests[(node.name, item.name)] = seg(item)
                else:
                    rest.append(seg(item))
            classes[node.name] = ''.join(rest) + repr([ast.dump(b) for b in node.bases])
        elif isinstance(node, ast.FunctionDef) and node.name.startswith('test'):
            tests[(None, node.name)] = seg(node)
        else:
            module.append(seg(node))
    return tests, classes, ''.join(module)


def helper_modules_changed(root_t, root_a):
    changed = set()
    for rel in ('tests/_derivative_data.py', 'tests/conftest.py'):
        a, b = (os.path.join(r, rel) for r in (root_t, root_a))
        if os.path.exists(a) != os.path.exists(b) or (os.path.exists(a) and open(a).read() != open(b).read()):
            changed.add(rel)
    for path in glob.glob(os.path.join(root_a, 'tests', 'oracle_sweeps', '*.py')):
        rel = os.path.relpath(path, root_a)
        a = os.path.join(root_t, rel)
        if not os.path.exists(a) or open(a).read() != open(path).read():
            changed.add(rel)
    return changed


def classify(node, root_t, root_a, cache, helpers):
    file, *rest = node.split('::')
    if file not in cache:
        cache[file] = (units(os.path.join(root_t, file)), units(os.path.join(root_a, file)))
        src = open(os.path.join(root_a, file)).read() if os.path.exists(os.path.join(root_a, file)) else ''
        cache[file + '#imports'] = {h for h in helpers
                                    if re.search(r'\b%s\b' % re.escape(os.path.splitext(os.path.basename(h))[0]), src)}
    ut, ua = cache[file]
    if ut is None or ua is None:
        return 'CHANGED'
    if cache[file + '#imports']:
        return 'CHANGED'
    key = (rest[0], rest[1]) if len(rest) == 2 else (None, rest[0])
    key = (key[0], re.sub(r'\[.*$', '', key[1]))
    if ut[0].get(key) is None or ut[0].get(key) != ua[0].get(key):
        return 'CHANGED'
    if key[0] is not None and ut[1].get(key[0]) != ua[1].get(key[0]):
        return 'CHANGED'
    if ut[2] != ua[2]:
        return 'CHANGED'
    return 'UNCHANGED'


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    pt, pa, root_t, root_a = args
    t, a = load(pt), load(pa)
    helpers = helper_modules_changed(root_t, root_a)
    print('helper modules changed between the trees: %s' % sorted(helpers))
    cache = {}
    stats = collections.Counter()
    differ = collections.defaultdict(list)
    for n in sorted(set(t) | set(a)):
        cls = classify(n, root_t, root_a, cache, helpers)
        if n not in a:
            stats[cls, 'ONLY-T'] += 1
            differ[cls].append((n, ['ONLY-T']))
            continue
        if n not in t:
            stats[cls, 'ONLY-A'] += 1
            differ[cls].append((n, ['ONLY-A']))
            continue
        vt, va = t[n]['values'], a[n]['values']
        if vt == va:
            stats[cls, 'SAME'] += 1
            continue
        stats[cls, 'DIFFER'] += 1
        detail = []
        for s in sorted(set(vt) | set(va)):
            ct, ca = collections.Counter(vt.get(s, [])), collections.Counter(va.get(s, []))
            if ct != ca:
                detail.append('%s: %d vs %d calls, %d hashes differ'
                              % (s, sum(ct.values()), sum(ca.values()), sum(((ct - ca) + (ca - ct)).values())))
        differ[cls].append((n, detail))
    for k in sorted(stats):
        print('%-10s %-7s %d' % (k[0], k[1], stats[k]))
    for n, detail in differ['UNCHANGED']:
        print('   UNCHANGED-DIFFERS', n)
        for dl in detail:
            print('          ', dl)
    if '--show-changed' in sys.argv:
        for n, detail in differ['CHANGED']:
            print('   CHANGED', n)
            for dl in detail:
                print('          ', dl)
    bad = [n for n, dl in differ['UNCHANGED'] if dl != ['ONLY-A']]
    print('RESULT:', 'PASS' if not bad else 'REVIEW (%d unchanged nodes differ or are gone)' % len(bad))


if __name__ == '__main__':
    main()
