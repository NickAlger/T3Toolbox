#!/usr/bin/env python3
"""K4, third reviewer: two records of `k4_released_rows.py --json`, row by row (entry, form): outcome and detail.

    python3 r3_reldiff.py BASE.json BUILD.json

Part A's bar: every row of the base the same on part A's tree (nothing of part R is in A, so no refusal is added and
no accepted form changes its result or its result's form); rows only in the build (the PackedVectors forms) listed.
"""
import json
import sys

a, b = ({(r['entry'], r['form']): r for r in json.load(open(p))} for p in sys.argv[1:3])
same = diff = 0
for k in sorted(set(a) | set(b)):
    ra, rb = a.get(k), b.get(k)
    if ra is None or rb is None:
        print('%-8s %-46s %-30s %s' % ('ONLY-A' if rb is None else 'ONLY-B', k[0], k[1], (ra or rb)['outcome']))
    elif (ra['outcome'], ra['detail']) == (rb['outcome'], rb['detail']):
        same += 1
    else:
        diff += 1
        print('%-8s %-46s %-30s %s %s -> %s %s' % ('CHANGED', k[0], k[1], ra['outcome'], ra['detail'][:40],
                                                   rb['outcome'], rb['detail'][:40]))
print('same %d, changed %d' % (same, diff))
