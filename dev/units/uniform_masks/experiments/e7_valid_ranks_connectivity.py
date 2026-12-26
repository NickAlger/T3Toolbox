"""Is the set of valid (minimal) ranks of a T3 connected in the grid of rank tuples?

A rank tuple (n_0..n_{d-1}; r_0..r_d) of a T3 of shape (N_0..N_{d-1}) is valid (the ranks can all be attained at once) iff
at every site   n_i <= N_i,   n_i <= r_i r_{i+1},   r_i <= n_i r_{i+1},   r_{i+1} <= r_i n_i.
Checked against the library's ranks.has_minimal_ranks. Components are counted under three notions of a step:
  axis   : one coordinate changes by one;
  tied   : as axis, but where a leg has size 1 the pair it ties (n_0 with r_1, n_{d-1} with r_{d-1}) moves as one coordinate;
  king   : any set of coordinates changes by one each (up or down).

Run: PYTHONPATH=<repo root> <env python> e7_valid_ranks_connectivity.py
"""
import itertools
import numpy as np
import t3toolbox.backend.algebra.ranks as ranks


def valid(shape, n, r):
    d = len(shape)
    return all(n[i] <= shape[i] and n[i] <= r[i] * r[i + 1] and r[i] <= n[i] * r[i + 1] and r[i + 1] <= r[i] * n[i]
               for i in range(d))


def components(points, neighbours):
    points = set(points)
    seen, comps = set(), []
    for p in points:
        if p in seen:
            continue
        comp, stack = [], [p]
        seen.add(p)
        while stack:
            q = stack.pop()
            comp.append(q)
            for s in neighbours(q):
                if s in points and s not in seen:
                    seen.add(s)
                    stack.append(s)
        comps.append(comp)
    return comps


def study(shape, r0, rd, cap):
    d = len(shape)
    free = [range(1, min(N, cap) + 1) for N in shape] + [range(1, cap + 1)] * (d - 1)     # n_0..n_{d-1}, r_1..r_{d-1}
    full = lambda p: (p[:d], (r0,) + p[d:] + (rd,))
    V = [p for p in itertools.product(*free) if valid(shape, *full(p))]
    for p in V[:40]:                                                                       # the library agrees
        assert ranks.has_minimal_ranks(shape, *full(p))
    k = len(free)
    axis = lambda p: [p[:i] + (p[i] + s,) + p[i + 1:] for i in range(k) for s in (-1, 1)]
    groups = [[i] for i in range(k)]
    if r0 == 1 and d > 1:
        groups = [g for g in groups if g not in ([0], [d])] + [[0, d]]                     # n_0 with r_1
    if rd == 1 and d > 1:
        groups = [g for g in groups if g not in ([d - 1], [k - 1])] + [sorted({d - 1, k - 1})]   # n_{d-1} with r_{d-1}
    def tied(p):
        out = []
        for g in groups:
            for s in (-1, 1):
                q = list(p)
                for i in g:
                    q[i] += s
                out.append(tuple(q))
        return out
    king = lambda p: [tuple(a + b for a, b in zip(p, step)) for step in itertools.product((-1, 0, 1), repeat=k) if any(step)]
    ca, ct, ck = (components(V, f) for f in (axis, tied, king))
    sizes = sorted((len(c) for c in ca), reverse=True)
    print('%-14s legs (%d, %d)  ranks up to %d: %5d valid | axis: %4d components (largest %d, isolated %d) | tied: %3d | king: %d'
          % (shape, r0, rd, cap, len(V), len(ca), sizes[0], sum(s == 1 for s in sizes), len(ct), len(ck)))
    return ca, ct


print(__doc__.split('\n\n')[1].replace('\n', ' ') if False else '')
study((4, 4, 4), 1, 1, 4)
ca, ct = study((5, 5, 5, 5), 1, 1, 5)
study((6, 6, 6, 6), 1, 1, 4)
study((4, 4, 4), 2, 2, 4)
study((4, 4, 4, 4), 2, 3, 4)
study((4, 4, 4, 4), 1, 2, 4)
# what the tied components of the closed order-4 case look like
print('\nclosed order 4, tied steps: the components and a member of each small one')
for c in sorted(ct, key=len, reverse=True)[:6]:
    print('  size %4d, e.g. n=%s r=(1,%s,1)' % (len(c), min(c)[:4], ','.join(map(str, min(c)[4:]))))
ends = {(p[0], p[3]) for c in ca for p in c}
by_ends = {}
for c in ca:
    by_ends.setdefault((c[0][0], c[0][3]), 0)
    by_ends[(c[0][0], c[0][3])] += 1
print('closed order 4, axis steps: every component has one value of (n_0, n_3); components for each value:', dict(sorted(by_ends.items())))
