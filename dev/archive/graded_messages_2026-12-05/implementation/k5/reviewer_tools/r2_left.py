"""K5, second reviewer: the nodes that still hand the uniform backend what K5 refuses or deletes, node by node.

    python3 r2_left.py K5W_PREFIX R4W_PREFIX --tree TREE [--left FILE]

From k5_ragged_witness's records (RAGGED, CROSS, DELETED; an inner call of a deleted name by the library itself is not
the test's, so only `outer` records and inner RAGGED records whose caller is test code count) and r2_witness's
`pack_batch` forms (a member already packed: B1). FILE: node ids left for part R (one per line, `#` comments, text
after a `|` ignored). Prints each node with what it does, LISTED or UNLISTED, and the listed nodes not seen.
"""
import collections
import glob
import json
import sys

_USER = ('tests/', 'examples/', '<doctest')


def _line(tree, caller):
    import linecache
    import os
    path, _, no = caller.rpartition(':')
    return linecache.getline(os.path.join(tree, path), int(no)) if no.isdigit() else ''


def main(k5w, r4w, tree, left=None):
    hits = collections.defaultdict(set)
    for p in sorted(glob.glob(k5w + '.*.jsonl')):
        for line in open(p):
            r = json.loads(line)
            user = r['caller'].startswith(_USER) or '/tests/' in r['caller']
            if r['kind'] == 'DELETED' and not r['outer']:
                continue                                     # the library's own use (the twins' is_packed, ...)
            if not user:
                continue
            if r['kind'] == 'DELETED' and r['fn'] not in _line(tree, r['caller']):
                continue                                     # reached inside a library call made on that line
            hits[r['node']].add('%s %s %s @%s' % (r['kind'], r['fn'], r['arg'], r['caller']))
    for p in sorted(glob.glob(r4w + '.gw*') + glob.glob(r4w + '.main')):
        for line in open(p):
            r = json.loads(line)
            for rec in r['forms']:
                if rec[0] == 'pack_batch' and rec[1] != '-' and rec[2] == 'test':
                    hits[r['node']].add('B1 pack_batch given packed: %s' % rec[1])
    listed = set()
    if left:
        listed = {l.split('|')[0].strip() for l in open(left) if l.strip() and not l.lstrip().startswith('#')}
    print('nodes: %d' % len(hits))
    for n in sorted(hits):
        print('   %-8s %s' % ('LISTED' if n in listed else 'UNLISTED', n))
        for h in sorted(hits[n])[:6]:
            print('             ', h)
        if len(hits[n]) > 6:
            print('              ... %d more' % (len(hits[n]) - 6))
    for n in sorted(listed - set(hits)):
        print('   LISTED-NOT-SEEN', n)


if __name__ == '__main__':
    a = sys.argv[1:]
    main(a[0], a[1], a[a.index('--tree') + 1], a[a.index('--left') + 1] if '--left' in a else None)
