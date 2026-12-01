#!/usr/bin/env python3
"""The tally of the whole of K1: every test node of K0's `-v` log followed through the per-part logs of K1.

    python3 tally_chain.py PART5_LOG [--planted]

Walks the kept `-v` logs in order (K0's, then parts 0, 1, 2, 3, 3 after its review fixes, 4, and the given part-5
log), applying at each step that part's own renames (`tally.py`'s `RENAMED_BY_PART`; parts 3 and 3-fixed renamed
nothing), so that a rename of a renamed node is followed by construction, not by a hand-composed table. For every
node of K0's log: its fate (kept under its name; renamed to X at part p; deleted at part p) and its subtest counts
at K0 and at the end; every node added in K1 with the part that added it; every node not passing in the last log.
`--planted` runs the walk on a planted chain first (a rename, a rename of the renamed node, a deletion, an addition).
"""
import collections
import gzip
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
LINE = re.compile(r'^(?:\[gw\d+\] \[\s*\d+%\] )?(SUBPASSED|SUBFAILED|SUBSKIPPED|PASSED|FAILED|SKIPPED|XFAIL|XPASS|ERROR)'
                  r'(?:\[.*?\])?(?: ?\(.*?\))? (tests/\S+)')
LINE_NOXDIST = re.compile(r'^(tests/\S+) (?:\(.*?\) |\[.*?\] )?(SUBPASSED|SUBFAILED|SUBSKIPPED|PASSED|FAILED|SKIPPED|XFAIL'
                          r'|XPASS|ERROR)')


def tally_lines(lines):
    per = collections.defaultdict(collections.Counter)
    for line in lines:
        m = LINE.match(line)
        if m:
            per[m.group(2)][m.group(1)] += 1
            continue
        m = LINE_NOXDIST.match(line)
        if m:
            per[m.group(1)][m.group(2)] += 1
    return per


def read(path):
    path = pathlib.Path(path)
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', errors='replace') as f:
        return tally_lines(f)


def renames_by_part():
    '''tally.py's RENAMED_BY_PART, read without running its comparison (the module runs on import).'''
    text = (HERE / 'tally.py').read_text()
    namespace = {}
    exec(text[:text.index('PART = next(')], namespace)
    return namespace['RENAMED_BY_PART']


def rename(node, table):
    for old, new in table.items():
        if node.endswith('::' + old) or ('::' + old + '[') in node:
            return node.replace('::' + old, '::' + new)
    return node


def walk(steps):
    '''steps: [(label, per-node counts, renames)], the first the base. Returns (fates, added, last).'''
    base_label, base, _ = steps[0]
    current = {node: node for node in base}             # K0 node -> its name at the current step (None: deleted)
    fate = {node: ['kept'] for node in base}
    added = {}
    previous = set(base)
    for label, log, table in steps[1:]:
        for origin, name in current.items():
            if name is None:
                continue
            new = rename(name, table)
            if new != name:
                fate[origin].append('renamed to %s at %s' % (new.split('::', 1)[1], label))
            if new in log:
                current[origin] = new
            else:
                current[origin] = None
                fate[origin].append('deleted at %s' % label)
        mapped = {rename(n, table) for n in previous}
        for node in log:
            if node not in mapped and node not in added and node not in current.values():
                added[node] = label
        previous = set(log)
    return current, fate, added


def planted():
    c = lambda n=1: collections.Counter({'PASSED': 1, 'SUBPASSED': n})
    steps = [('K0', {'t::A::a': c(), 't::A::b': c(), 't::A::c': c()}, {}),
             ('0', {'t::A::a2': c(), 't::A::b': c(), 't::A::c': c()}, {'A::a': 'A::a2'}),
             ('1', {'t::B::a3': c(), 't::A::c': c(2), 't::A::d': c()}, {'A::a2': 'B::a3'})]
    current, fate, added = walk(steps)
    assert current == {'t::A::a': 't::B::a3', 't::A::b': None, 't::A::c': 't::A::c'}, current
    assert fate['t::A::a'] == ['kept', 'renamed to A::a2 at 0', 'renamed to B::a3 at 1'], fate
    assert fate['t::A::b'] == ['kept', 'deleted at 1'], fate
    assert added == {'t::A::d': '1'}, added
    print('planted chain: a rename of a renamed node, a deletion, an addition: as planted')


def main():
    if '--planted' in sys.argv:
        planted()
    part5 = [a for a in sys.argv[1:] if not a.startswith('--')][0]
    table = renames_by_part()
    logs = [('K0', HERE.parent / 'k0' / 'k0_suite_v.log.gz', {}),
            ('part 0', HERE / 'part0_suite_v.log.gz', table['0']),
            ('part 1', HERE / 'part1_suite_v.log.gz', table['1']),
            ('part 2', HERE / 'part2_suite_v.log.gz', table['2']),
            ('part 3', HERE / 'part3_suite_v.log.gz', {}),
            ('part 3 fixed', HERE / 'part3_fixed_suite_v.log.gz', {}),
            ('part 4', HERE / 'part4_suite_v.log.gz', table['4']),
            ('part 5', part5, table['5'])]
    steps = [(label, read(path), renames) for label, path, renames in logs]
    for label, log, _ in steps:
        totals = collections.Counter()
        for counts in log.values():
            totals.update(counts)
        print('%-13s %5d nodes  %s' % (label, len(log), dict(sorted(totals.items()))))
    current, fate, added = walk(steps)
    k0, last = steps[0][1], steps[-1][1]
    kept = [o for o in current if current[o] == o]
    renamed = [o for o in current if current[o] not in (None, o)]
    deleted = [o for o in current if current[o] is None]
    print('\nK0 nodes: %d; at the end of K1 kept under their name %d, renamed %d, deleted %d; added in K1 %d'
          % (len(k0), len(kept), len(renamed), len(deleted), len(added)))
    print('\nRenamed (K0 node -> its name at the end, with each step):')
    for o in sorted(renamed):
        print('  %s\n      %s' % (o, '; '.join(fate[o][1:])))
    print('\nDeleted (K0 node, with the part):')
    for o in sorted(deleted):
        print('  %s: %s' % (o, '; '.join(fate[o][1:])))
    print('\nAdded in K1 (node, the part that added it; a node added and later renamed is listed under its last name '
          'only if it survives):')
    for node in sorted(added):
        status = 'present at the end' if node in last or any(
            rename(node, t) in last for t in (table.get('5', {}),)) else 'gone before the end'
        print('  %s: %s (%s)' % (node, added[node], status))
    changed = [o for o in kept + renamed if k0[o] != last[current[o]]]
    print('\nKept or renamed nodes whose counts changed (K0 -> end): %d' % len(changed))
    for o in sorted(changed):
        print('  %s: %s -> %s' % (current[o], dict(k0[o]), dict(last[current[o]])))
    bad = sorted(n for n, c in last.items() if c.get('FAILED') or c.get('ERROR') or c.get('SUBFAILED'))
    print('\nNot passing in the last log: %d %s' % (len(bad), bad))


if __name__ == '__main__':
    main()
