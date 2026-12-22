"""K7 reviewer: the failing nodes of a k7_run.sh log, against a control log.

Usage: python -B k7_tally.py CONTROL.log RUN.log [--by-file]
Prints the nodes that fail (FAILED, or SUBFAILED with the count of failing subtests) in RUN and not in CONTROL.
"""
import collections
import re
import sys


def failing(path):
    nodes = collections.Counter()
    for line in open(path, errors='replace'):
        m = re.match(r'^(FAILED|SUBFAILED|ERROR).*? (tests/\S+)', line)
        if m:
            nodes[m.group(2)] += 1
    return nodes


def summary(path):
    for line in open(path, errors='replace'):
        if re.search(r'\d+ (passed|failed)', line) and ' in ' in line:
            last = line.strip()
    return last


if __name__ == '__main__':
    control, run = failing(sys.argv[1]), failing(sys.argv[2])
    new = {n: k for n, k in run.items() if n not in control}
    print('control: %s' % summary(sys.argv[1]))
    print('run:     %s' % summary(sys.argv[2]))
    print('nodes failing in run, not in control: %d (in control too: %d)' % (len(new), len(set(run) & set(control))))
    if '--by-file' in sys.argv:
        c = collections.Counter(n.split('::')[0] for n in new)
        for f, k in c.most_common():
            print('  %4d %s' % (k, f))
    else:
        for n in sorted(new):
            print('  %s  (%d lines)' % (n, new[n]))
