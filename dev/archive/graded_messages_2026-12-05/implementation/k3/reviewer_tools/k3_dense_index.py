#!/usr/bin/env python3
"""K3 reviewer: "x.entries(idx) and x.to_dense()[idx] take the same object" (plan §7 K3, notes §4), tested at the
edges. For each index case, three things are computed independently:

  LOOP   the dense truth by an explicit Python loop over the samples (no fancy indexing): T[i0[w], i1[w], ...] for
         every w in W, members read with np.asarray, negatives wrapped by hand, an out-of-range one refused;
  NUMPY  numpy's own reading of the SAME object, T[idx] (what "the same object" promises);
  LIB    the library: x.entries, v.entries, and the transposes through their adjoint identities against LOOP.

    PYTHONPATH=<tree> python -B k3_dense_index.py [--api old|new] [--jax] [-v]

--api old   the library is called with today's form, np.asarray(idx) (one (d,)+W array), wherever the index is an
            acceptable one: validates the loops and the cases on today's tree.
--api new   the library is called with idx itself (the tuple / list): the check of K3's build.
Each case is classed:
  SAME       LIB == LOOP == NUMPY
  CAVEAT     LIB == LOOP, NUMPY reads the object otherwise (a list: numpy's fancy index on axis 0; a stacked tensor:
             the C axes lead in T): to be documented, not a defect
  SUBSET     LIB refuses where numpy accepts (broadcast members, an int beside arrays, bools): by design (no
             broadcasting, integer only)
  BOTH-REFUSE
  WRONG      LIB accepts and differs from LOOP: a silent wrong answer (exit 1)
  LIB-REFUSES-GOOD  LIB refuses a case LOOP can compute and numpy reads the same (exit 1 in --api new: K3 owes it)
"""
import argparse
import sys

import numpy as np

import t3toolbox as t3
import t3toolbox.manifold as t3m
import t3toolbox.frame_variations_format as bvf
import t3toolbox.corewise as cw

ap = argparse.ArgumentParser()
ap.add_argument('--api', default='old', choices=('old', 'new'))
ap.add_argument('--jax', action='store_true')
ap.add_argument('-v', action='store_true')
args = ap.parse_args()


def loop_entries(T, idx, C=()):
    '''T: C + shape. The entries at idx by a loop over W: W + C. Raises IndexError out of range; refuses (ValueError)
    what is not d integer members of one shape W.'''
    d = T.ndim - len(C)
    members = [np.asarray(m) for m in idx]
    if len(members) != d:
        raise ValueError('count')
    if any(m.dtype == bool or not np.issubdtype(m.dtype, np.integer) for m in members):
        raise ValueError('dtype')
    W = members[0].shape
    if any(m.shape != W for m in members):
        raise ValueError('W')
    out = np.zeros(W + C, dtype=T.dtype)
    for w in np.ndindex(*W):
        point = []
        for i, m in enumerate(members):
            k = int(m[w])
            N = T.shape[len(C) + i]
            if not -N <= k < N:
                raise IndexError('out of range')
            point.append(k + N if k < 0 else k)
        for c in np.ndindex(*C):
            out[w + c] = T[c + tuple(point)]
    return out


def loop_scatter(shape, idx, c):
    '''The dense ambient transpose of entries: sum_w c[w] e_{idx[w]}, by a loop.'''
    members = [np.asarray(m) for m in idx]
    out = np.zeros(shape)
    for w in np.ndindex(*members[0].shape):
        point = tuple(int(m[w]) % N for m, N in zip(members, shape))
        out[point] += c[w]
    return out


def to_lib(idx):
    return np.asarray(idx) if args.api == 'old' else idx


def run(fn):
    try:
        return 'ok', fn()
    except Exception as e:                                       # noqa: BLE001
        return type(e).__name__, str(e)[:90]


def close(a, b, rtol=1e-10):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=rtol, atol=1e-12))


np.random.seed(0)
SHAPE = (4, 5, 6)
x = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))
T = x.to_dense()
frame, variations = bvf.t3_orthogonal_representations(x)
v = t3m.T3Tangent(frame, variations)
Tv = v.to_dense()
xs = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,))
Ts = xs.to_dense()                                               # C + shape
x1 = t3.TuckerTensorTrain.randn((6,), (2,), (1, 1))
T1 = x1.to_dense()
r = np.random.randint
CASES = [
    ('tuple of arrays W=(7,)', tuple(r(0, N, 7) for N in SHAPE)),
    ('list of arrays', [r(0, N, 7) for N in SHAPE]),
    ('tuple of ints W=()', (1, 2, 3)),
    ('list of ints', [1, 2, 3]),
    ('numpy int scalars', (np.int64(1), np.int32(2), np.uint8(3))),
    ('0-d arrays', (np.array(1), np.array(2), np.array(3))),
    ('nested lists W=(2,)', [[1, 2], [0, 4], [5, 5]]),
    ('tuple of tuples W=(2,)', ((1, 2), (0, 4), (5, 5))),
    ('W=(2,3)', tuple(r(0, N, (2, 3)) for N in SHAPE)),
    ('W=(0,)', tuple(np.zeros((0,), int) for _ in SHAPE)),
    ('negatives (wrap)', (-1, -5, np.array(-6) + 6)),
    ('negative arrays', tuple(-r(1, N + 1, 7) for N in SHAPE)),
    ('uint8 members', tuple(r(0, N, 7).astype(np.uint8) for N in SHAPE)),
    ('int8 members', tuple(r(0, N, 7).astype(np.int8) for N in SHAPE)),
    ('np.nonzero', np.nonzero(np.abs(T) > 1.5)),
    ('np.unravel_index', np.unravel_index([0, 7, 119], SHAPE)),
    ('np.indices (every point)', tuple(np.indices(SHAPE))),
    ('duplicates', ((1, 1, 1), (2, 2, 2), (3, 3, 3))),
    ('int beside arrays (numpy broadcasts)', (1, r(0, 5, 7), 2)),
    ('W (7,) beside (1,) (numpy broadcasts)', (r(0, 4, 7), r(0, 5, 1), r(0, 6, 7))),
    ('Python bools (True, 0, 1)', (True, 0, 1)),
    ('bool arrays', tuple(np.ones(4, dtype=bool) for _ in SHAPE)),
    ('float members', (1.0, 2.0, 3.0)),
    ('out of range', (4, 0, 0)),
    ('below range', (-5, 0, 0)),
    ('d-1 members', (1, 2)),
    ('points layout, M = d (np.argwhere rows as a list)', [list(p) for p in np.argwhere(np.abs(T) > 2.0)[:3]]),
]


def classify(name, idx):
    lp = run(lambda: loop_entries(T, idx))
    npy = run(lambda: T[idx])
    if args.api == 'old':                                        # today's form needs a homogeneous array
        conv = run(lambda: np.asarray(idx))
        if conv[0] != 'ok' or conv[1].dtype == object:
            lib = conv if conv[0] != 'ok' else ('ValueError', 'object')
        else:
            lib = run(lambda: x.entries(conv[1]))
    else:
        lib = run(lambda: x.entries(idx))
    if lib[0] == 'ok':
        if lp[0] != 'ok' or not close(lib[1], lp[1]):
            return 'WRONG', lp, npy, lib
        if npy[0] == 'ok' and close(npy[1], lp[1]):
            return 'SAME', lp, npy, lib
        return 'CAVEAT', lp, npy, lib
    if lp[0] == 'ok':
        if npy[0] == 'ok' and close(npy[1], lp[1]):
            return 'LIB-REFUSES-GOOD', lp, npy, lib
        return 'SUBSET', lp, npy, lib
    if npy[0] == 'ok':
        return 'SUBSET', lp, npy, lib
    return 'BOTH-REFUSE', lp, npy, lib


bad = 0
counts = {}
for name, idx in CASES:
    label, lp, npy, lib = classify(name, idx)
    counts[label] = counts.get(label, 0) + 1
    if label == 'WRONG' or (label == 'LIB-REFUSES-GOOD' and args.api == 'new'):
        bad += 1
    if args.v or label not in ('SAME',):
        print('%-17s %-50s loop=%-10s numpy=%-10s lib=%s' % (
            label, name, lp[0], npy[0] + ('' if npy[0] != 'ok' else str(np.shape(npy[1]))),
            lib[0] if lib[0] != 'ok' else 'ok' + str(np.shape(lib[1])) + ('' if lib[0] == 'ok' else ' ' + lib[1])))

# --- the other entries methods, against the loop (only the acceptable cases)
GOOD = [c for c in CASES if c[0] in ('tuple of arrays W=(7,)', 'list of arrays', 'tuple of ints W=()',
                                     'nested lists W=(2,)', 'W=(2,3)', 'negative arrays', 'duplicates',
                                     'np.nonzero', 'uint8 members', 'W=(0,)')]
checks = 0
for name, idx in GOOD:
    W = np.shape(np.asarray(idx[0]))
    c = np.asarray(np.random.randn(*W))
    # T3Tangent.entries against the loop on the dense tangent
    got = v.entries(to_lib(idx))
    assert close(got, loop_entries(Tv, idx)), ('v.entries', name)
    # the ambient transpose: its dense CP sum against the loop's scatter
    factors = t3.TuckerTensorTrain.entries_ambient_transpose(to_lib(idx), SHAPE, c, sum_over_samples=True)
    dense = np.einsum('ra,rb,rc->abc', *[np.reshape(f, (-1, f.shape[-1])) for f in factors])
    assert close(dense, loop_scatter(SHAPE, idx, c)), ('ambient', name)
    # the corewise transpose against the corewise tangent (adjoint), and the tangent's transpose against v.entries
    xdot = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1)).data
    lhs = float(np.sum(x.entries_corewise_tangent(to_lib(idx), xdot) * c))
    g = x.entries_corewise_transpose(to_lib(idx), c)
    rhs = float(cw.corewise_dot(xdot, g))
    assert np.isclose(lhs, rhs, rtol=1e-9, atol=1e-12), ('corewise adjoint', name, lhs, rhs)
    vt = t3m.T3Tangent.entries_transpose(frame, to_lib(idx), c)
    assert np.isclose(float(np.sum(v.entries(to_lib(idx)) * c)), float(cw.corewise_dot(variations.data, vt.variations.data)),
                      rtol=1e-9, atol=1e-12), ('tangent adjoint', name)
    # a stacked tensor: W + C, against the loop (numpy's T[idx] would need the C axes first: CAVEAT)
    assert close(xs.entries(to_lib(idx)), loop_entries(Ts, idx, C=(2,))), ('stacked', name)
    checks += 5
# d = 1
for idx in ((3,), [3], ([1, 5, 0],), (np.array([2, 4]),)):
    assert close(x1.entries(to_lib(idx)), loop_entries(T1, idx)), ('d=1', idx)
    checks += 1
print('d = 1: x1.entries([3]) vs numpy T1[[3]]: lib %s, numpy %s (a list is a fancy index to numpy: CAVEAT)'
      % (np.shape(x1.entries(to_lib([3]))), np.shape(T1[[3]])))

if args.jax:
    import jax
    import jax.numpy as jnp
    xj = x.to_jax()
    for name, idx in GOOD:
        jidx = tuple(jnp.asarray(m) for m in idx)
        if args.api == 'old':
            jidx = jnp.stack(jidx)
        for how, fn in (('eager', lambda a, i: a.entries(i)), ('jit', jax.jit(lambda a, i: a.entries(i)))):
            out = run(lambda: fn(xj, jidx))
            ok = out[0] == 'ok' and close(out[1], loop_entries(T, idx), rtol=1e-5)
            checks += 1
            if not ok:
                bad += 1
                print('JAX-FAIL %-6s %-30s %s' % (how, name, out[0] if out[0] != 'ok' else 'WRONG VALUE'))
    # out of range under jax: today's documented caveat (clamps on ragged; reads padding on uniform)
    oor = (jnp.array([4, 1]), jnp.array([0, 5]), jnp.array([2, 3]))
    rag = run(lambda: xj.entries(oor if args.api == 'new' else jnp.stack(oor)))
    print('jax out of range, ragged:', rag[0], np.asarray(rag[1]) if rag[0] == 'ok' else rag[1],
          '| numpy-on-jax T[idx] clamps:', np.asarray(jnp.asarray(T)[tuple(oor)]))
print('cases: %s; method checks: %d; RESULT: %s' % (counts, checks, 'PASS' if not bad else 'FAIL (%d)' % bad))
sys.exit(1 if bad else 0)
