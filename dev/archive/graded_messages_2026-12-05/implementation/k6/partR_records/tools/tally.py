"""Per node, the multiset of subtest labels from a -v log ('node SUBPASSED(label) [ n%]', or a bare 'SUBPASSED(...)'
continuing the node of the last line naming one), T vs R; and the nodes only on one side."""
import collections, re, sys
def read(p):
    out, node = collections.defaultdict(collections.Counter), None
    for l in open(p, errors='replace'):
        l = l.rstrip()
        h = re.match(r'^_+ (\w+)\.(\w+) _+$', l)
        if h:
            node = [n for n in out if n.endswith('::%s::%s' % h.groups())]
            node = node[0] if node else None; continue
        m = re.match(r'^(tests/\S+) (SUBPASSED|SUBFAILED|PASSED|FAILED|SKIPPED)(\(.*\))?\s*\[', l)
        if m:
            node = m.group(1); out[node][(m.group(2), m.group(3) or '')] += 1; continue
        m = re.match(r'^(SUBPASSED|SUBFAILED)(\(.*\))?\s*\[', l)
        if m and node:
            out[node][(m.group(1), m.group(2) or '')] += 1
    return out
a, b = read(sys.argv[1]), read(sys.argv[2])
for n in sorted(set(a) - set(b)): print('only before: %s (%d subtests)' % (n.split('::', 1)[1], sum(a[n].values()) - 1))
for n in sorted(set(b) - set(a)): print('only after:  %s (%d subtests)' % (n.split('::', 1)[1], sum(b[n].values()) - 1))
for n in sorted(set(a) & set(b)):
    if a[n] != b[n]:
        print('labels differ: %s (%d -> %d subtests; %d labels only before, %d only after)' % (
            n.split('::', 1)[1], sum(a[n].values()) - 1, sum(b[n].values()) - 1, len(a[n] - b[n]), len(b[n] - a[n])))
print('nodes before %d, after %d, subtests before %d, after %d' % (len(a), len(b), sum(sum(c.values()) - 1 for c in a.values()),
                                                                 sum(sum(c.values()) - 1 for c in b.values())))
