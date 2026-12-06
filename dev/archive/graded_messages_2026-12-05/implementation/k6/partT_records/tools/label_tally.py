"""K6 part T: two `pytest -v` logs (xdist), node by node: the outcome and the multiset of subtest labels with their
outcomes. Prints the totals and every node that differs (outcome, a label missing or added, a count).

    python label_tally.py BEFORE_LOG[.gz] AFTER_LOG[.gz]
"""
import collections
import gzip
import re
import sys

LINE = re.compile(r'^(?:\[gw\d+\] \[\s*\d+%\] )?(SUBPASSED|SUBFAILED|SUBSKIPPED|PASSED|FAILED|SKIPPED|XFAIL|XPASS|ERROR)'
                  r'(.*?) (tests/\S+)\s*$')


def read(path):
    opener = gzip.open if path.endswith('.gz') else open
    out = collections.defaultdict(lambda: [collections.Counter(), collections.Counter()])
    with opener(path, 'rt', errors='replace') as f:
        for line in f:
            m = LINE.match(line.rstrip('\n'))
            if not m:
                continue
            what, label, node = m.groups()
            if what.startswith('SUB'):
                out[node][1][(what, label or '')] += 1
            else:
                out[node][0][what] += 1
    return out


def main(a_path, b_path):
    a, b = read(a_path), read(b_path)
    for name, d in (('before', a), ('after', b)):
        t = collections.Counter()
        for o, s in d.values():
            t.update(o)
            for k, n in s.items():
                t[k[0]] += n
        print('%s: %d nodes; %s' % (name, len(d), dict(sorted(t.items()))))
    differ = 0
    for node in sorted(set(a) | set(b)):
        if node not in a or node not in b:
            differ += 1
            print('ONLY IN %s: %s' % ('after' if node in b else 'before', node))
            continue
        (oa, sa), (ob, sb) = a[node], b[node]
        if oa != ob or sa != sb:
            differ += 1
            print('DIFFERS: %s outcome %s -> %s; subtests %d -> %d' % (node, dict(oa), dict(ob), sum(sa.values()),
                                                                       sum(sb.values())))
            for k in sorted(set(sa) | set(sb)):
                if sa[k] != sb[k]:
                    print('    %s %s: %d -> %d' % (k[0], k[1][:150], sa[k], sb[k]))
    print('nodes differing: %d' % differ)
    return differ


if __name__ == '__main__':
    sys.exit(1 if main(sys.argv[1], sys.argv[2]) else 0)
