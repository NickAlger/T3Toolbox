"""Reviewer 6: my own checks of the mathematics K1 part 3's texts state (not `k1/part3_check_math.py`).

    PYTHONPATH=<tree at a6167bdb or later> python -B part3_math.py

Dense loops over every index; coinciding sizes (d = 3 = n + 1 at order (2,), W = 3, N_i = 3) and asymmetric block
tables, so that a misplaced axis fails by value. Uses the library only for `jets._metric` (the divisor question) and
`jets.derivatives_to_taylor` / `taylor_to_derivatives` (K6's, unchanged), each against its own definition first.
"""
import itertools
import math

import numpy as np

import t3toolbox.backend.jets as jets

FAILED = []


def check(label, ok):
    print('%-4s %s' % ('ok' if ok else 'FAIL', label))
    if not ok:
        FAILED.append(label)


rng = np.random.default_rng(7)
fact = lambda k: math.prod(math.factorial(t) for t in k)

# ------------------------------------------------------------------ 1. the dual jet, the pairing, the inverse
for order in ((2,), (1, 2)):
    F = tuple(n + 1 for n in order)
    m = len(order)
    W, K, C = (3,), (2,), (3,)
    d, Ns = 3, (3, 3, 3)
    block = rng.random((d,) + F) + 0.5                         # asymmetric on every axis
    full = [rng.random(F + (1,) + (1,) + C + (N,)) + 0.5 for N in Ns]   # W of 1, K of 1 (placed), C full
    jet = [rng.standard_normal(F + W + K + C + (N,)) for N in Ns]
    a = [rng.standard_normal(F + W + K + C + (N,)) for N in Ns]
    box = list(itertools.product(*[range(f) for f in F]))
    flip = lambda k: tuple(n - t for n, t in zip(order, k))
    # the dual jet by its definition, entry by entry
    dual = [np.zeros_like(j) for j in jet]
    for i in range(d):
        for k in box:
            src = flip(k)
            dual[i][k] = block[i][src] ** 2 * np.broadcast_to(full[i][src], jet[i][src].shape) ** 2 * jet[i][src]
    # it is the metric then the flip, with _metric per mode (what the texts commit the build to)
    via = [np.flip(jets._metric(jet[i], block[i], full[i], None, np), axis=tuple(range(m))) for i in range(d)]
    check('dual jet = flip(metric) %s' % (order,), all(np.allclose(x, y, rtol=1e-14, atol=0) for x, y in zip(dual, via)))
    # flip-then-weigh differs (the asymmetric table tells them apart)
    wrong = [jets._metric(np.flip(jet[i], axis=tuple(range(m))), block[i], full[i], None, np) for i in range(d)]
    check('flip-then-weigh differs %s' % (order,), not all(np.allclose(x, y) for x, y in zip(dual, wrong)))
    # the pairing: the corner coefficient of the product = the weighted inner product, keeping K + C
    corner = sum(np.sum(dual[i][flip(k)] * a[i][k], axis=(0, -1)) for i in range(d) for k in box)
    weighted = sum(np.sum(block[i][k] ** 2 * full[i][k] ** 2 * jet[i][k] * a[i][k], axis=(0, -1))
                   for i in range(d) for k in box)
    check('pairing law %s (keeps K + C, shape %s)' % (order, np.shape(corner)), np.allclose(corner, weighted))
    # the inverse: flip back, divide by the diagonal at the unflipped slot
    back = []
    for i in range(d):
        x = np.flip(dual[i], axis=tuple(range(m)))
        diag = jets._metric(np.ones((1,) * x.ndim, x.dtype), block[i], full[i], None, np)
        back.append(x / diag)
    check('inverse round trip %s' % (order,), all(np.allclose(x, y) for x, y in zip(back, jet)))

# ------------------------------------------------------------------ 2. the divisor _metric(ones) is the diagonal of M
dtypes = (np.float32, np.float64, np.int64, None)
ok_bits, ok_dtype, n = True, True, 0
for rt, bt, ft in itertools.product((np.float32, np.float64, np.int64), dtypes, dtypes):
    r = rng.standard_normal((3, 4, 5))
    if rt is np.int64:
        r = (10 * r).astype(np.int64)
    r = r.astype(rt)
    b = None if bt is None else (np.array([1.0, 2.0, 3.0]) if bt is np.int64 else rng.random(3) + 0.5).astype(bt)
    f = None if ft is None else (np.full((3, 1, 5), 2.0) if ft is np.int64 else rng.random((3, 1, 5)) + 0.5).astype(ft)
    diag = jets._metric(np.ones((1, 1, 1), r.dtype), b, f, None, np)
    forward = jets._metric(r, b, f, None, np)
    dt = forward.dtype
    want = np.ones((1, 1, 1), dt)
    if b is not None:
        bb = np.asarray(b, dt).reshape(3, 1, 1)
        want = bb * bb
    if f is not None:
        ff = np.asarray(f, dt)
        want = ff * ff if b is None else want * (ff * ff)
    n += 1
    ok_bits &= np.broadcast_to(diag, np.broadcast_shapes(diag.shape, want.shape)).tobytes() == \
        np.broadcast_to(want, np.broadcast_shapes(diag.shape, want.shape)).astype(dt).tobytes()
    ok_dtype &= diag.dtype == forward.dtype
    # forward = diag * r, bitwise (the same product, then * r)
    ok_bits &= (np.asarray(diag * np.asarray(r, dt), dt).tobytes() == forward.tobytes()) or b is None and f is None
check('divisor = b*b * f*f bitwise, %d dtype pairings' % n, bool(ok_bits))
check('divisor dtype = the forward metric\'s dtype, every pairing', bool(ok_dtype))
# a zero weight: the forward kills the slot; the inverse gives inf (nonzero) or nan (0/0)
b = np.array([1.0, 0.0, 2.0])
r = rng.standard_normal((3, 4))
fwd = jets._metric(r, b, None, None, np)
with np.errstate(divide='ignore', invalid='ignore'):
    inv = fwd / jets._metric(np.ones((1, 1)), b, None, None, np)
check('zero weight: forward slot zero, inverse nan (0/0) there', bool(np.all(fwd[1] == 0) and np.all(np.isnan(inv[1]))))
with np.errstate(divide='ignore', invalid='ignore'):
    inv2 = np.flip(np.flip(fwd, 0), 0) / jets._metric(np.ones((1, 1)), np.array([1.0, 0.0, 2.0]) * 0 + [1, 1e-200, 2],
                                                      None, None, np)
check('underflow: (1e-200)**2 = 0 in float64 -> division by zero', bool(np.all(~np.isfinite(inv2[1]))))
f32 = np.float32(1e-23)
check('float32: (1e-23)**2 underflows to 0', bool(np.float32(f32 * f32) == 0))

# ------------------------------------------------------------------ 3. the k! in the block weight only, once
for order in ((3,), (1, 2), (2, 1)):
    F = tuple(n + 1 for n in order)
    m = len(order)
    box = list(itertools.product(*[range(f) for f in F]))
    W = (5,)
    y_d = rng.standard_normal(F + W)                            # apply, derivatives
    z_t = rng.standard_normal(F + W)                            # a model's Taylor coefficients
    b_d = rng.random(F) + 0.5                                   # chosen for derivatives
    f = rng.random((1,) * m + W) + 0.5                          # a full weight chosen for derivatives, per sample
    # the definition of the conversion
    y_t = np.array(y_d)
    z_d = np.array(z_t)
    for k in box:
        y_t[k] = y_d[k] / fact(k)
        z_d[k] = z_t[k] * fact(k)
    check('derivatives_to_taylor is /k! %s' % (order,), np.allclose(jets.derivatives_to_taylor('apply', order, y_d), y_t))
    table = np.array([[fact(k)] for k in box]).reshape(F)
    b_t = b_d * table
    # the misfit in derivatives = the misfit in Taylor with k! b in the block weight only, f unchanged
    mis_d = 0.5 * np.sum((b_d.reshape(F + (1,)) * f * (z_d - y_d)) ** 2)
    mis_t = 0.5 * np.sum((b_t.reshape(F + (1,)) * f * (z_t - y_t)) ** 2)
    check('k! in the block weight only, once, full weight unchanged %s' % (order,), np.isclose(mis_d, mis_t))
    # k! applied twice (block and full) is wrong
    mis_twice = 0.5 * np.sum((b_t.reshape(F + (1,)) * table.reshape(F + (1,)) * f * (z_t - y_t)) ** 2)
    check('k! twice differs %s' % (order,), not np.isclose(mis_d, mis_twice))
    # no weight: the Taylor block weight is the k! table
    mis_d0 = 0.5 * np.sum((z_d - y_d) ** 2)
    mis_t0 = 0.5 * np.sum((table.reshape(F + (1,)) * (z_t - y_t)) ** 2)
    check('no weight: the Taylor block weight is the k! table %s' % (order,), np.isclose(mis_d0, mis_t0))
    # the relative-weight caution: which y the weight is computed from matters
    rel_t = 1.0 / np.abs(y_t)                                   # computed on the Taylor data
    rel_d = 1.0 / np.abs(y_d)                                   # computed on the derivative data
    same = np.allclose(rel_t, rel_d)
    check('a relative weight 1/|y| is NOT the same array in both coordinates %s' % (order,), not same)
    relmis_d = 0.5 * np.sum((rel_d * (z_d - y_d)) ** 2)        # the relative misfit, in derivatives
    with_table_from_t = 0.5 * np.sum((table.reshape(F + (1,)) * rel_t * (z_t - y_t)) ** 2)
    with_table_from_d = 0.5 * np.sum((table.reshape(F + (1,)) * rel_d * (z_t - y_t)) ** 2)
    check('rel. weight from Taylor y + k! table = relative misfit with slot k weighed k! more %s' % (order,),
          np.isclose(with_table_from_t, 0.5 * np.sum((table.reshape(F + (1,)) * rel_d * (z_d - y_d)) ** 2)))
    check('rel. weight from derivative y + k! table = the relative misfit in derivatives, exactly %s' % (order,),
          np.isclose(with_table_from_d, relmis_d))

print('%d failed' % len(FAILED))
