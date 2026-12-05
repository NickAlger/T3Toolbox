#!/usr/bin/env python3
"""K3, second reviewer: the tally of two `pytest -v` logs by node AND by subtest label (not by count only).

    python3 r2_tally.py OLD.log[.gz] NEW.log[.gz] [--files tests/a.py,tests/b.py | --trees OLDROOT NEWROOT]
                        [--expect EXPECT.txt] [--show-same]

For every node: its outcome on each side, and the multiset of its subtest labels with their outcomes. Classes:
  SAME            outcome and labelled subtests identical
  RELABELLED      the same number of subtests per outcome, but labels differ that are equal once a container is
                  normalized away (array(...)/tuple/list brackets, dtype words): read each
  CASES-DIFFER    the same count but different cases (a label gone, another come): the tally matches by count and
                  not by case -- a finding unless explained
  FEWER / MORE    fewer or more passed subtests (FEWER is a finding unless the node is an EXPECT one)
  OUTCOME         the node's own outcome changed (passed <-> failed/skipped/...)
  GONE / NEW      a node on one side only
--trees limits the report to test files that differ between the two roots (the files a part changed); --files to the
given ones. --expect: a file of node ids (one per line, '#' comments) allowed to differ; they are listed apart.
Exit 0; the printed record is the result.
"""
import argparse
import collections
import filecmp
import gzip
import os
import re

LINE = re.compile(r'^(?:\[gw\d+\] \[\s*\d+%\] )?(PASSED|FAILED|SKIPPED|XFAIL|XPASS|ERROR|'
                  r'SUBPASSED|SUBFAILED|SUBSKIPPED|SUBXFAIL)(?:\((.*)\))? (\S+::\S+)\s*(?:- .*)?$')


def read(path):
    opener = gzip.open if path.endswith('.gz') else open
    outcome, subs = {}, collections.defaultdict(collections.Counter)
    with opener(path, 'rt', errors='replace') as f:
        for line in f:
            m = LINE.match(line.rstrip('\n'))
            if not m:
                continue
            word, label, node = m.groups()
            if word.startswith('SUB'):
                subs[node][(label or '', word[3:])] += 1
            else:
                outcome[node] = word
    return outcome, subs


def norm_label(label):
    s = re.sub(r'\b(array|tuple|list|np\.array|jnp\.asarray|asarray)\(', '(', label)
    s = re.sub(r',?\s*dtype=\w+', '', s)
    s = s.replace('[', '(').replace(']', ')').replace(' ', '')
    return s


def changed_files(a_root, b_root):
    out = set()
    for root in (a_root, b_root):
        for dp, _, fs in os.walk(os.path.join(root, 'tests')):
            for f in fs:
                if f.endswith('.py'):
                    rel = os.path.relpath(os.path.join(dp, f), root)
                    pa, pb = os.path.join(a_root, rel), os.path.join(b_root, rel)
                    if not (os.path.exists(pa) and os.path.exists(pb) and filecmp.cmp(pa, pb, shallow=False)):
                        out.add(rel)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('old')
    ap.add_argument('new')
    ap.add_argument('--files')
    ap.add_argument('--trees', nargs=2)
    ap.add_argument('--expect')
    ap.add_argument('--show-same', action='store_true')
    args = ap.parse_args()
    (oa, sa), (ob, sb) = read(args.old), read(args.new)
    files = None
    if args.files:
        files = set(args.files.split(','))
    elif args.trees:
        files = changed_files(*args.trees)
        print('test files that differ between the trees: %d' % len(files))
        for f in sorted(files):
            print('   ', f)
    expect = set()
    if args.expect:
        expect = {l.split()[0] for l in open(args.expect) if l.strip() and not l.startswith('#')}
    nodes = sorted(set(oa) | set(ob))
    if files is not None:
        nodes = [n for n in nodes if n.split('::')[0] in files]
    classes = collections.defaultdict(list)
    for n in nodes:
        if n not in ob:
            classes['GONE'].append((n, '%s, %d subtests' % (oa[n], sum(sa[n].values()))))
            continue
        if n not in oa:
            classes['NEW'].append((n, '%s, %d subtests' % (ob[n], sum(sb[n].values()))))
            continue
        a, b = sa[n], sb[n]
        if oa[n] != ob[n]:
            classes['OUTCOME'].append((n, '%s -> %s' % (oa[n], ob[n])))
        if a == b:
            if oa[n] == ob[n]:
                classes['SAME'].append((n, '%d subtests' % sum(a.values())))
            continue
        pa = sum(v for (l, w), v in a.items() if w == 'PASSED')
        pb = sum(v for (l, w), v in b.items() if w == 'PASSED')
        if pb < pa:
            classes['FEWER'].append((n, 'passed subtests %d -> %d' % (pa, pb)))
        elif pb > pa:
            classes['MORE'].append((n, 'passed subtests %d -> %d' % (pa, pb)))
        else:
            na = collections.Counter({(norm_label(l), w): v for (l, w), v in a.items()})
            nb = collections.Counter({(norm_label(l), w): v for (l, w), v in b.items()})
            gone, come = a - b, b - a
            detail = 'labels gone %s; come %s' % (sorted(gone)[:3], sorted(come)[:3])
            classes['RELABELLED' if na == nb else 'CASES-DIFFER'].append((n, detail))
    for cls in ('OUTCOME', 'FEWER', 'CASES-DIFFER', 'GONE', 'RELABELLED', 'MORE', 'NEW', 'SAME'):
        items = classes.get(cls, [])
        print('== %s: %d' % (cls, len(items)))
        if cls == 'SAME' and not args.show_same:
            continue
        for n, detail in items:
            print('   %s%s  %s' % ('[expected] ' if n in expect else '', n, detail))
    findings = sum(1 for cls in ('OUTCOME', 'FEWER', 'CASES-DIFFER', 'GONE') for n, _ in classes.get(cls, [])
                   if n not in expect)
    print('RESULT: %s' % ('PASS' if not findings else 'REVIEW (%d unexpected)' % findings))


if __name__ == '__main__':
    main()
