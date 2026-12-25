"""Ranks each example tensor needs. python survey.py PART OF [WORD]: one line of json per tensor, for every OF-th of them;
only those with WORD in the name. The whole survey takes under a minute on one core (run it under nice).
Tucker rank i and TT rank i at tolerance e: the least k whose tail of singular values of that unfolding is below e times the norm."""
import json, sys, time, numpy as np, scipy.linalg as sl
from tensors import TENSORS
part, of = int(sys.argv[1]), int(sys.argv[2])
def ranks(M, tols):
    if M.shape[0] > M.shape[1]: M = M.T
    if M.shape[1] > 2 * M.shape[0]: M = sl.qr(M.T, mode='r', check_finite=False)[0][:M.shape[0]]
    s = sl.svdvals(M, check_finite=False); tail = np.sqrt(np.append(np.cumsum(s[::-1] ** 2)[::-1], 0)) / np.sqrt(np.sum(s ** 2))
    return [int(np.argmax(tail <= e)) for e in tols]
for name, (family, source, make) in list(TENSORS.items())[part::of]:
    if len(sys.argv) > 3 and sys.argv[3] not in name: continue
    t = time.perf_counter(); x = make(); made = time.perf_counter() - t; assert np.all(np.isfinite(x)), name
    d, tols = x.ndim, (1e-2, 1e-4, 1e-8)
    n = np.array([ranks(np.moveaxis(x, i, 0).reshape(x.shape[i], -1), tols) for i in range(d)])
    r = np.array([[1] * 3] + [ranks(x.reshape(int(np.prod(x.shape[:i])), -1), tols) for i in range(1, d)] + [[1] * 3])
    dim = [int(sum(n[i, k] * (x.shape[i] - n[i, k]) + r[i, k] * n[i, k] * r[i + 1, k] for i in range(d)) - sum(r[1:-1, k] ** 2)) for k in range(3)]
    y2 = x.ravel() ** 2
    print(json.dumps(dict(name=name, family=family, source=source, shape=x.shape, n=n.max(0).tolist(), r=r.max(0).tolist(), dim=dim, size=x.size,
                          effective=float(y2.sum() ** 2 / (y2 ** 2).sum() / y2.size), made=made, seconds=time.perf_counter() - t)), flush=True)
