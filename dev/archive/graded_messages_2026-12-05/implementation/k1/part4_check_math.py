"""K1 part 4: the dense checks behind part 4's prose (k1/prose_edits.md §8), before the build.

Run from anywhere, on the working tree with part 3 built (part 4 not built):
    PYTHONPATH=<repo> python -B part4_check_math.py [PROTO_DIR]
PROTO_DIR, if given, holds the sixth implementer's throwaway prototype `proto_fitting.py` of the oracle's new data
sums (scratch, not the library); checks 1 and 2 then also compare it with the loops. Every expectation here is
written by loops over dense arrays (np.ndindex), never by the library.

1. <y, M y> per element of C and y_block_sumsq when y's C axes are 1 and the full weight's W and C axes are 1: the
   product is counted over z's shape (each element of C once); summed over y's own shape the block sums are |C|
   times too small (the trap the broadcast avoids). Probe ragged and packed (inf and nan in the padding of y and of
   the full weight, masked by selection: finite and equal to the ragged), apply, entries.
2. take: the block weight passes through, the full weight is gathered like y or kept when its W axes are 1; the
   drawn batch's metric is the full batch's at the drawn samples times gamma = n / b; y_block_sumsq of the draws is
   unbiased by exact enumeration (a block weight per slot, a full weight per sample).
3. The old omega matrix as a block weight (the translation and the harness): today's one-weight path
   (blocks_to_weight, prepare_derivative_data, data_metric, the oracle's _y_block_metric_y / _y_metric_y) against
   the two-weight path (the block weight straight in, prepare_{probe,apply}_derivative_data, the kind's metric):
   bitwise, dtype included, on the ragged layer; and the translation's own batch (t3toolbox.optimizers._old_fit,
   today) carries blocks_to_weight of exactly the block weight part 4 will pass.
"""
import itertools
import math
import sys

import numpy as np

import t3toolbox.backend.jets as jets
import t3toolbox.backend.fitting as bfit
import t3toolbox.backend.ut3_operations as ut3o
import t3toolbox.optimizers as topt

PROTO = None
if len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])
    import proto_fitting as PROTO

failures = []


def check(label, ok):
    print(('PASS ' if ok else 'FAIL ') + label)
    if not ok:
        failures.append(label)


def close(a, b, rtol=1e-13):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.all(np.abs(a - b) <= rtol * max(1.0, float(np.max(np.abs(b))))))


def same_bits(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


rng = np.random.default_rng(4)

# ---------------------------------------------------------------- 1. the two data sums, by loops
order, F, W, C, Ns = (2,), (3,), (4,), (3,), (5, 6)
d, m = len(Ns), len(order)
block = rng.uniform(0.5, 2.0, (d,) + F)                                   # asymmetric on every jet axis
y = [rng.standard_normal(F + W + (1,) + (N,)) for N in Ns]                # C of 1: shared by the stack
full = [rng.uniform(0.5, 2.0, F + (1,) + (1,) + (N,)) for N in Ns]         # W and C of 1: a weight per coordinate

yMy = np.zeros(C)
blocks = np.zeros((d,) + F)
for i, N in enumerate(Ns):
    for k, w, c, n in itertools.product(range(F[0]), range(W[0]), range(C[0]), range(N)):
        term = block[i, k] ** 2 * full[i][k, 0, 0, n] ** 2 * y[i][k, w, 0, n] ** 2
        yMy[c] += term
        blocks[i, k] += term
own = np.zeros((d,) + F)                                                  # the trap: summed over y's own shape
for i, N in enumerate(Ns):
    for k, w, n in itertools.product(range(F[0]), range(W[0]), range(N)):
        own[i, k] += block[i, k] ** 2 * full[i][k, 0, 0, n] ** 2 * y[i][k, w, 0, n] ** 2
check('1a  the block sums counted over z\'s shape are |C| times those over y\'s own shape',
      close(blocks, C[0] * own))
check('1b  <y, M y> per element of C is the same for each element (y and the weights shared by the stack)',
      close(yMy, np.full(C, yMy[0])) and close(yMy.sum(), blocks.sum()))

if PROTO is not None:
    ts = PROTO.terms('probe', order, y, block, full, W, C, Ns)
    check('1c  prototype, ragged: <y, M y> and y_block_sumsq against the loops',
          close(PROTO.y_metric_y('probe', order, ts, W, C, False), yMy)
          and close(PROTO.y_block_sumsq('probe', order, ts, False), blocks))
    N = 7
    yp, fp = ut3o.pack_vectors(y, N), ut3o.pack_vectors(full, N)
    for i, Ni in enumerate(Ns):                                           # junk in every padded slot
        yp[i, ..., Ni:] = np.inf if i == 0 else np.nan
        fp[i, ..., Ni:] = np.nan if i == 0 else np.inf
    ts = PROTO.terms('probe', order, yp, block, fp, W, C, Ns, uniform_N=N)
    got_y, got_b = PROTO.y_metric_y('probe', order, ts, W, C, True), PROTO.y_block_sumsq('probe', order, ts, True)
    check('1d  prototype, packed with inf and nan in the padding of y and the full weight, masked by selection: '
          'finite, and the loops\' to rounding',
          bool(np.all(np.isfinite(got_y)) and np.all(np.isfinite(got_b))) and close(got_y, yMy)
          and close(got_b, blocks))
    yp_ok = ut3o.pack_vectors(y, N)
    try:
        PROTO.terms('probe', order, [a[:, :1] for a in y], block, full, W, C, Ns)
        check('1e  prototype: a y with a W of 1 is refused (no silent count per sample)', False)
    except ValueError:
        check('1e  prototype: a y with a W of 1 is refused (no silent count per sample)', True)

# apply and entries, by loops
ya = rng.standard_normal(F + W + (1,))
fa = rng.uniform(0.5, 2.0, F + (1,) + (1,))
ba = rng.uniform(0.5, 2.0, F)
la, lb = np.zeros(C), np.zeros(F)
for k, w, c in itertools.product(range(F[0]), range(W[0]), range(C[0])):
    t = ba[k] ** 2 * fa[k, 0, 0] ** 2 * ya[k, w, 0] ** 2
    la[c] += t
    lb[k] += t
ye = rng.standard_normal(W + (1,))
fe = rng.uniform(0.5, 2.0, W + (1,))
be = 1.7
le, leb = np.zeros(C), 0.0
for w, c in itertools.product(range(W[0]), range(C[0])):
    t = be ** 2 * fe[w, 0] ** 2 * ye[w, 0] ** 2
    le[c] += t
    leb += t
if PROTO is not None:
    ts = PROTO.terms('apply', order, ya, ba, fa, W, C, Ns)
    check('1f  prototype, apply: both sums against the loops',
          close(PROTO.y_metric_y('apply', order, ts, W, C, False), la)
          and close(PROTO.y_block_sumsq('apply', order, ts, False), lb))
    ts = PROTO.terms('entries', (), ye, be, fe, W, C, Ns)
    check('1g  prototype, entries: both sums against the loops',
          close(PROTO.y_metric_y('entries', (), ts, W, C, False), le)
          and close(PROTO.y_block_sumsq('entries', (), ts, False), leb))

# ---------------------------------------------------------------- 2. take, by loops
n, b = 5, 2
order2, F2 = (1,), (2,)
yy = [rng.standard_normal(F2 + (n,) + (N,)) for N in Ns]                  # W = (n,)
per_sample = [rng.uniform(0.5, 2.0, (1,) + (n,) + (1,)) * np.ones(F2 + (n,) + (N,)) for N in Ns]
per_coord = [rng.uniform(0.5, 2.0, F2 + (1,) + (N,)) for N in Ns]          # W of 1: kept by a draw
blk = rng.uniform(0.5, 2.0, (d,) + F2)


def gather(a, idx):                                                       # a ragged probe array: W at axis m
    return a[:, idx] if a.shape[1] != 1 else a


subsets = list(itertools.combinations(range(n), b))
for name, fw in (('per sample', per_sample), ('per coordinate (W of 1)', per_coord), ('none', None)):
    full_bs = np.zeros((d,) + F2)
    for i in range(d):
        for k, w, nn in itertools.product(range(F2[0]), range(n), range(Ns[i])):
            f = 1.0 if fw is None else fw[i][k, w if fw[i].shape[1] > 1 else 0, nn]
            full_bs[i, k] += blk[i, k] ** 2 * f ** 2 * yy[i][k, w, nn] ** 2
    mean = np.zeros((d,) + F2)
    metric_ok = True
    for idx in subsets:
        idx = np.array(idx)
        gamma = n / b
        y_d = [gather(a, idx) for a in yy]
        f_d = None if fw is None else [gather(a, idx) for a in fw]
        bs = np.zeros((d,) + F2)
        for i in range(d):
            for k, w, nn in itertools.product(range(F2[0]), range(b), range(Ns[i])):
                f = 1.0 if f_d is None else f_d[i][k, w if f_d[i].shape[1] > 1 else 0, nn]
                bs[i, k] += blk[i, k] ** 2 * f ** 2 * y_d[i][k, w, nn] ** 2
        mean += gamma * bs / len(subsets)
        M_d = jets.probe_data_metric(order2, y_d, blk, f_d, gamma)        # the drawn batch's metric, on its y
        for i in range(d):                                                # against the full batch's, by loops
            for k, w, nn in itertools.product(range(F2[0]), range(b), range(Ns[i])):
                f = 1.0 if fw is None else fw[i][k, idx[w] if fw[i].shape[1] > 1 else 0, nn]
                want = gamma * blk[i, k] ** 2 * f ** 2 * yy[i][k, idx[w], nn]
                metric_ok &= abs(M_d[i][k, w, nn] - want) <= 1e-13 * max(1.0, abs(want))
    check('2a  take, full weight %s: the drawn metric is gamma times the full metric at the drawn samples' % name,
          bool(metric_ok))
    check('2b  take, full weight %s: y_block_sumsq of the draws is unbiased (exact enumeration)' % name,
          close(mean, full_bs))
check('2c  a full weight with W of 1 keeps its axis of 1 (no gather), the block weight passes unchanged',
      gather(per_coord[0], np.array([0, 3])).shape == per_coord[0].shape)

# ---------------------------------------------------------------- 3. the old omega as a block weight, bitwise
r = [rng.standard_normal(() + (7,) + (N,)) for N in Ns]                    # plain probe: F = (), W = (7,)
omega = rng.uniform(0.5, 2.0, (d,))
old = jets.data_metric(r, jets.blocks_to_weight('probe', (), omega, r), 0.5)
new = jets.probe_data_metric((), r, omega, None, 0.5)
check('3a  plain probe, one value per mode: data_metric(blocks_to_weight(omega)) is probe_data_metric(omega), '
      'bitwise', all(same_bits(a, c) for a, c in zip(old, new)))
for o in ((1,), (2,), (3,)):
    nF = (o[0] + 1,)
    yd = [rng.standard_normal(nF + (6,) + (N,)) for N in Ns]
    for wname, w_pm in (('per (mode, order)', rng.uniform(0.5, 2.0, (d,) + nF)), ('none', None)):
        y_old, w_old, _ = jets.prepare_derivative_data(
            'probe', o, yd, None if w_pm is None else jets.blocks_to_weight('probe', o, w_pm, yd))
        y_new, b_new, _ = jets.prepare_probe_derivative_data(o, yd, w_pm)
        rr = [rng.standard_normal(a.shape) for a in y_new]
        check('3b  probe derivatives at %s, weight %s: the data, the placed weight and the metric, bitwise'
              % (o, wname),
              all(same_bits(a, c) for a, c in zip(y_old, y_new))
              and same_bits(w_old, jets.blocks_to_weight('probe', o, b_new, y_new))
              and all(same_bits(a, c) for a, c in zip(jets.data_metric(rr, w_old, None),
                                                      jets.probe_data_metric(o, rr, b_new, None, None))))
        W_ = (6,)
        old_bs = bfit._y_block_metric_y('probe', o, y_new, w_old, W_, (), Ns)
        old_yy = bfit._y_metric_y('probe', o, y_new, w_old, W_, (), Ns)
        if PROTO is not None:
            ts = PROTO.terms('probe', o, y_new, b_new, None, W_, (), Ns)
            check('3c  probe derivatives at %s, weight %s: the oracle\'s two sums, today\'s against the block '
                  'weight\'s, bitwise on the ragged layer' % (o, wname),
                  same_bits(old_bs, PROTO.y_block_sumsq('probe', o, ts, False))
                  and same_bits(old_yy, PROTO.y_metric_y('probe', o, ts, W_, (), False)))
    ya_ = rng.standard_normal(nF + (6,))
    for wname, w_o in (('per order', rng.uniform(0.5, 2.0, nF)), ('none', None)):
        y_old, w_old, _ = jets.prepare_derivative_data(
            'apply', o, ya_, None if w_o is None else jets.blocks_to_weight('apply', o, w_o, ya_))
        y_new, b_new, _ = jets.prepare_apply_derivative_data(o, ya_, w_o)
        ra = rng.standard_normal(y_new.shape)
        check('3d  apply (and entries) derivatives at %s, weight %s: the data, the placed weight, the metric, bitwise'
              % (o, wname),
              same_bits(y_old, y_new) and same_bits(w_old, jets.blocks_to_weight('apply', o, b_new, y_new))
              and same_bits(jets.data_metric(ra, w_old, None), jets.apply_data_metric(o, ra, b_new, None, None)))

# the translation's own batch today (part 0's _old_fit): its weight is blocks_to_weight of the block weight part 4
# passes (plain probe: the canonical row broadcast to (d,); derivatives: (d, n+1) or (n+1,), times k!)
shape = Ns + (4,)
dd = len(shape)
ww = [rng.standard_normal((9, N)) for N in shape]
pp = [rng.standard_normal((9, N)) for N in shape]
y_plain = [rng.standard_normal((9, N)) for N in shape]
for wt in ([2.0], [1.0, 2.0, 0.5], [1.0, 2.0, 0.5, 7.0]):
    _, batch = topt._old_fit('probe', ww, y_plain, shape, None, wt, 'check')
    want_block = np.ascontiguousarray(np.broadcast_to(np.asarray(wt, dtype=float)[:dd], (dd,)))
    check('3e  translation, plain probe weight %s: today\'s batch weight is blocks_to_weight(block), block = %s'
          % (wt, want_block.tolist()),
          same_bits(batch.weight, jets.blocks_to_weight('probe', (), want_block, y_plain)))
n_ = 2
fact = np.array([math.factorial(t) for t in range(n_ + 1)], dtype=float)
y_der = [rng.standard_normal((n_ + 1, 9, N)) for N in shape]
for wt, want in (([1.0, 0.5, 0.25], np.tile([1.0, 0.5, 0.25], (dd, 1))),
                 ([[1.0], [2.0], [0.7]], np.tile([[1.0], [2.0], [0.7]], (1, n_ + 1))),     # a column: per mode
                 ([[1.0], [2.0]], None),                                   # fewer rows than modes: refused
                 (np.arange(12.).reshape(4, 3) + 1, np.arange(9.).reshape(3, 3) + 1),      # extra rows dropped
                 (None, np.ones((dd, n_ + 1)))):
    try:
        _, batch = topt._old_fit('probe_derivatives', (ww, pp), y_der, shape, n_, wt, 'check')
    except ValueError:
        check('3f  translation, probe derivatives, weight %s: refused today (and after part 4)'
              % (np.shape(wt),), want is None)
        continue
    block_new = want * fact
    _, b_new, _ = jets.prepare_probe_derivative_data((n_,), y_der, None if wt is None else want)
    check('3f  translation, probe derivatives, weight %s: today\'s batch weight is blocks_to_weight(k! omega), '
          'and prepare_probe_derivative_data gives that block weight bitwise' % (np.shape(wt),),
          same_bits(batch.weight, jets.blocks_to_weight('probe', (n_,), b_new, batch.y))
          and close(b_new, block_new, 0))

print('\n%d failed' % len(failures))
sys.exit(1 if failures else 0)
