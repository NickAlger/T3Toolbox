"""Counts the multiply-adds of every contraction, by wrapping numpy.einsum (the only route the library's contract takes in
numpy). Import it before the library is called. Strings with "..." (the orthogonalizations) are not counted."""
import numpy as np

_einsum, count = np.einsum, [0]
def counted(s, *ops, optimize=False, **kw):
    if '...' in s: return _einsum(s, *ops, optimize=optimize, **kw)          # orthogonalizations: not counted
    terms, out = s.split('->'); terms = terms.split(','); size = {}
    for t, x in zip(terms, ops):
        for c, n in zip(t, np.shape(x)): size[c] = max(size.get(c, 1), n)     # an axis of 1 broadcasts
    cost = lambda *ts: int(np.prod([size[c] for c in set(''.join(ts))], dtype=float))
    path = [p for p in optimize if p != 'einsum_path'] if isinstance(optimize, (list, tuple)) else []
    left = list(terms)
    for p in path:
        taken = [left[k] for k in p]; left = [t for k, t in enumerate(left) if k not in p]
        keep = ''.join(sorted(set(''.join(taken)) & set(''.join(left) + out)))
        count[0] += cost(*taken); left.append(keep)
    if not path: count[0] += cost(*terms)
    return _einsum(s, *ops, optimize=optimize, **kw)
np.einsum = counted
def cost(fn):
    count[0] = 0; v = fn(); return v, count[0]
