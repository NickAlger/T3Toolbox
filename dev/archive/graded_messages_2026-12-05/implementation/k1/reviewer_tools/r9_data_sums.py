#!/usr/bin/env python3
"""Reviewer 9: a dense model of the oracle's two sums of the data, and the refusals of its helper (K1 part 4).

    PYTHONPATH=<tree> python -B r9_data_sums.py --api old     # the tree before K1 (282b46a9): the model against the
                                                               #   old oracle, single weights, finite padding only
    PYTHONPATH=<tree> python -B r9_data_sums.py --api new     # part 4's tree: values, junk, refusals

The model (loops over np.ndindex, no library code): z from `to_dense()` and einsum (the probe and apply kinds along the
line w + s p by expanding the multilinear form, entries by indexing), and, at every index of z's shape,
M = gamma * b[block]^2 * f[index, size-1 axes at 0]^2 with block = (mode, slot) | slot | ():
    <y, M y>[c]        = sum over z's indices with stack index c of y^2 M     (gamma = 1 inside f_resolution)
    y_block_sumsq[blk] = gamma * sum over z's indices in the block of y^2 M
    f[c]               = 1/2 sum r^2 M, r = z - y;  f_resolution[c] = gamma eps (sqrt(<y,My>_1) sqrt(2 f_1) + |f_1|)
`y` is read at 0 on its size-1 C axes, so a y shared by the stack counts in every element's sum.

Checked (new): kinds probe (), (2,), apply (), (2,), entries (); C = () and (2,) with y shared (C of 1) and separate;
the weights none, block, full per entry, full with W of 1, both; a scale; ragged manifold and corewise frames, a uniform
frame with a ragged y, and with a packed y and full weight whose padding holds 1e3, 1e300, inf, nan (the oracle masks
its own sums by selection: y_block_sumsq finite and equal; f_resolution's <y, M y> isolated by a held r, since the
engine's f still masks by a product until K5); the two sums asked together equal to each alone.
Refusals, each through a query that wants ONLY y_block_sumsq (it never reaches the engine), each input good in every
respect but one (the good one is run first and must pass): y with a W axis of 1, an edge of 1, a jet axis of 1, a C axis
of the wrong size, no C on a stack; the full weight with an edge, a jet axis or a packed mode axis of 1, an extra axis
(rank + 1), modes whose size-1 W patterns differ; the block weight of another shape (the coincidence d = n + 1: a per-slot
(n+1,) table on a probe batch at order (n,) with d = n + 1), with a trailing 1, as a tuple (a TypeError), apply and
entries likewise; a ragged y beside a packed sample on a uniform frame whose mode is wider than its N_i but within N; a
packed y of another N. And the same refusals through ('f_resolution',) alone.
"""
import itertools
import sys

import numpy as np

API = sys.argv[sys.argv.index('--api') + 1] if '--api' in sys.argv else 'new'
SHAPE, TUCKER, TT, NPAD = (4, 5, 6), (2, 3, 2), (1, 2, 2, 1), 8
W = (4,)
FAIL, PASS = [], [0]


def check(cond, what):
    if cond:
        PASS[0] += 1
    else:
        FAIL.append(what)
        print('FAIL', what)


# ---------------------------------------------------------------------------------------------------------------------
# z by hand
# ---------------------------------------------------------------------------------------------------------------------
def _contract(T, vecs, keep, C):
    letters, cs = 'abc', 'pq'[:C]
    ops, subs = [T], [cs + letters]
    for i in range(3):
        if i != keep:
            ops.append(vecs[i])
            subs.append('...' + letters[i])
    return np.einsum(','.join(subs) + '->...' + cs + (letters[keep] if keep is not None else ''), *ops)


def dense_z(T, kind, n, ww, pp, index, C):
    '''probe: d arrays F+W+C+(N_i,); apply F+W+C; entries W+C. n = None: no jets; else the line w + s p to order n.'''
    keeps = range(3) if kind == 'probe' else [None]
    out = []
    for keep in keeps:
        if n is None:
            out.append(_contract(T, ww, keep, C))
            continue
        modes = [i for i in range(3) if i != keep]
        coeffs = []
        for k in range(n + 1):
            terms = [_contract(T, [pp[i] if i in ch else ww[i] for i in range(3)], keep, C)
                     for ch in itertools.combinations(modes, k)]
            coeffs.append(sum(terms) if terms else 0.0 * _contract(T, ww, keep, C))
        out.append(np.stack(coeffs))
    return out if kind == 'probe' else out[0]


def entries_z(T, index, C):
    vals = T[(slice(None),) * C + tuple(index)]                 # C + W
    return np.moveaxis(vals, list(range(C)), list(range(vals.ndim - C, vals.ndim))) if C else vals


# ---------------------------------------------------------------------------------------------------------------------
# The sums by loops
# ---------------------------------------------------------------------------------------------------------------------
def _at(a, idx):
    '''a read at idx, its size-1 axes at 0 (a broadcast by hand); a None is 1.'''
    if a is None:
        return 1.0
    a = np.asarray(a)
    return a[tuple(0 if s == 1 else i for s, i in zip(a.shape, idx))]


def loop_sums(kind, m, z, y, block, full, Cn, scale):
    '''(yMy per C, y_block_sumsq per block, f per C, r_block_sumsq) by loops; gamma applied as the oracle does.'''
    zs = z if kind == 'probe' else [z]
    ys = y if kind == 'probe' else [y]
    fs = full if (kind == 'probe' and full is not None) else [full] * len(zs)
    nb = len(zs)
    F = zs[0].shape[:m]
    C = zs[0].shape[m + len(W):m + len(W) + Cn]
    yMy, f = np.zeros(C), np.zeros(C)
    yb = np.zeros(((nb,) if kind == 'probe' else ()) + F)
    rb = np.zeros_like(yb)
    for i, (zi, yi, fi) in enumerate(zip(zs, ys, fs)):
        for idx in np.ndindex(zi.shape):
            slot = idx[:m]
            c = idx[m + len(W):m + len(W) + Cn]
            bw = 1.0 if block is None else float(np.asarray(block)[((i,) if kind == 'probe' else ()) + slot])
            M = bw * bw * _at(fi, idx) ** 2
            yv = _at(yi, idx)
            rv = zi[idx] - yv
            yMy[c] += yv * yv * M
            f[c] += 0.5 * rv * rv * M
            bidx = ((i,) if kind == 'probe' else ()) + slot
            yb[bidx] += yv * yv * M
            rb[bidx] += rv * rv * M
    g = 1.0 if scale is None else scale
    eps = np.finfo(np.float64).eps
    fres = g * eps * (np.sqrt(yMy) * np.sqrt(2.0 * f) + np.abs(f))
    return yMy, g * yb, g * f, g * rb, fres


# ---------------------------------------------------------------------------------------------------------------------
# Problems
# ---------------------------------------------------------------------------------------------------------------------
def problem(seed, kind, order, C=(), y_sep=False):
    import t3toolbox.tucker_tensor_train as t3
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT, stack_shape=C)
    T = np.asarray(x.to_dense())
    n = order[0] if order else None
    F = (n + 1,) if order else ()
    ww = [rng.standard_normal(W + (N,)) for N in SHAPE]
    pp = [rng.standard_normal(W + (N,)) for N in SHAPE]
    index = np.stack([rng.integers(0, N, size=W) for N in SHAPE])
    if kind == 'entries':
        z, sample = entries_z(T, index, len(C)), index
    else:
        z = dense_z(T, kind, n, ww, pp, None, len(C))
        sample = [np.stack([w, p]) for w, p in zip(ww, pp)] if order else ww   # the input jets (2,)+W+(N,)
    yC = C if y_sep else (1,) * len(C)
    lead = F if kind != 'entries' else ()
    if kind == 'probe':
        y = [rng.standard_normal(F + W + yC + (N,)) for N in SHAPE]
        full = {'entry': [0.5 + rng.random(F + W + yC + (N,)) for N in SHAPE],
                'W1': [0.5 + rng.random(F + (1,) + yC + (N,)) for N in SHAPE]}
        block = 0.5 + rng.random((3,) + F)
    else:
        y = rng.standard_normal(lead + W + yC)
        full = {'entry': 0.5 + rng.random(lead + W + yC), 'W1': 0.5 + rng.random(lead + (1,) + yC)}
        block = 0.5 + rng.random(F) if kind == 'apply' else np.asarray(0.5 + rng.random())
    return x, z, sample, y, block, full


def frames(x, which):
    import t3toolbox.manifold as t3m
    import t3toolbox.uniform_frame_variations_format as ubv
    if which == 'manifold':
        return t3m.MANIFOLD.frame(x).data
    if which == 'corewise':
        return x.data
    return ubv.UT3Frame.from_t3frame(t3m.MANIFOLD.frame(x), N=NPAD).data      # every mode padded (N = 8 > 6)


def make_batch(kind, order, sample, y, block, full, scale=None):
    import t3toolbox.backend.fitting as bfit
    if API == 'new':
        return bfit.LeastSquaresBatch(kind, order, sample, y, block_weight=block, full_weight=full,
                                      minibatch_scale=scale)
    import t3toolbox.backend.jets as jets
    w = None if block is None else jets.blocks_to_weight(kind, order, np.asarray(block), y)
    if full is not None:
        w = full if w is None else ([w[i] * full[i] for i in range(3)] if kind == 'probe' else w * full)
    return bfit.LeastSquaresBatch(sample, y, w, scale)


def oracle(kind, order):
    import t3toolbox.backend.fitting as bfit
    return bfit.LeastSquaresOracle() if API == 'new' else bfit.LeastSquaresOracle(kind, order)


def pad(arrs, N, junk):
    '''packed (d,)+lead+(N,), the padding of mode i (from N_i on) holding junk.'''
    lead = arrs[0].shape[:-1]
    out = np.zeros((3,) + lead + (N,))
    for i, a in enumerate(arrs):
        a = np.broadcast_to(a, a.shape)
        out[i, ..., :a.shape[-1]] = a
        out[i, ..., a.shape[-1]:] = junk
    return out


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


# ---------------------------------------------------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------------------------------------------------
def values():
    import t3toolbox.backend.sampling_variables as sv
    cases = [('probe', ()), ('probe', (2,)), ('apply', ()), ('apply', (2,)), ('entries', ())]
    for kind, order in cases:
        m = len(order)
        for C, y_sep in (((), False), ((2,), False), ((2,), True)):
            for wl in ('none', 'block', 'full_entry', 'full_W1', 'both'):
                if API == 'old' and wl == 'both':
                    continue
                for scale in (None, 2.5):
                    x, z, sample, y, block, full = problem(5, kind, order, C, y_sep)
                    b = block if wl in ('block', 'both') else None
                    f = {'none': None, 'block': None, 'full_entry': full['entry'], 'full_W1': full['W1'],
                         'both': full['W1']}[wl]
                    yMy, yb, fv, rb, fres = loop_sums(kind, m, z, y, b, f, len(C), scale)
                    layouts = ['manifold', 'corewise', 'uniform']   # uniform stacked too
                    for which in layouts:
                        label = '%s%s C%s%s %s scale=%s %s' % (kind, order, C, 'sep' if y_sep else '', wl, scale,
                                                               which)
                        try:
                            frame = frames(x, which)
                            batch = make_batch(kind, order, sample, y, b, f, scale)
                            if which == 'uniform':
                                batch = pack(kind, order, batch)
                            o = oracle(kind, order)
                            (yb_alone,), _ = o.query(frame, batch, ('y_block_sumsq',))
                            (fres_alone,), _ = o.query(frame, batch, ('f_resolution',))
                            (f_e, rb_e, yb_t, fres_t), _ = o.query(frame, batch, ('f', 'r_block_sumsq',
                                                                                  'y_block_sumsq', 'f_resolution'))
                            check(rel(yb_alone, yb) < 1e-12, label + ' y_block_sumsq alone')
                            check(np.shape(yb_alone) == np.shape(yb), label + ' y_block_sumsq shape')
                            check(rel(fres_alone, fres) < 1e-10, label + ' f_resolution alone')
                            check(np.shape(fres_alone) == np.shape(fres), label + ' f_resolution shape (C)')
                            check(rel(f_e, fv) < 1e-12 and rel(rb_e, rb) < 1e-12, label + ' f, r_block_sumsq')
                            check(np.array_equal(yb_t, yb_alone) and np.array_equal(fres_t, fres_alone),
                                  label + ' the sums together equal each alone')
                        except Exception as exc:                 # noqa: BLE001
                            check(False, '%s raised %s: %s' % (label, type(exc).__name__, str(exc)[:200]))
                    _ = sv


def pack(kind, order, batch):
    import t3toolbox.backend.uniform_fitting as uf
    return uf.pack_batch(batch, NPAD) if API == 'new' else uf.pack_batch(kind, order, batch, NPAD)


def junk_padding():
    '''A packed y and full weight with junk in their padding, the sample packed or ragged: y_block_sumsq finite and the
    ragged one's; f_resolution with a held r (computed on the clean batch) isolates <y, M y>; with finite junk the
    plain f_resolution too.'''
    import t3toolbox.backend.ut3_operations as ut3o
    for order in ((), (2,)):
        m = len(order)
        x, z, sample, y, block, full = problem(9, 'probe', order)
        frame = frames(x, 'uniform')
        fw = full['W1']
        yMy, yb, fv, rb, fres = loop_sums('probe', m, z, y, block, fw, 0, None)
        o = oracle('probe', order)
        clean = make_batch('probe', order, sample, y, block, fw)
        (rr,), held = o.query(frame, pack('probe', order, clean), ('r',))
        for junk in (1e3, 1e300, np.inf, -np.inf, np.nan):
            for sample_form in ('ragged', 'packed'):
                s = sample if sample_form == 'ragged' else ut3o.pack_vectors(sample, NPAD, len_P=m)
                yp = pad(y, NPAD, junk)
                fp = pad([np.broadcast_to(a, a.shape) for a in fw], NPAD, junk)
                fclean = pad([np.broadcast_to(a, a.shape) for a in fw], NPAD, 0.0)
                label = 'junk %r probe%s sample %s' % (junk, order, sample_form)
                try:
                    with np.errstate(all='ignore'):
                        (got,), _ = o.query(frame, make_batch('probe', order, s, yp, block, fp), ('y_block_sumsq',))
                        check(np.all(np.isfinite(got)) and rel(got, yb) < 1e-12,
                              label + ' y_block_sumsq finite, equal (junk in y and the full weight)')
                        # f_resolution: f from a held r (clean), so <y, M y> is isolated; the full weight's padding
                        # clean, since the engine's f reads it and masks by a product until K5
                        (fr,), _ = o.query(frame, make_batch('probe', order, s, yp, block, fclean), ('f_resolution',),
                                           held=held)
                        check(np.isfinite(fr) and rel(fr, fres) < 1e-10, label + ' f_resolution, junk in y, held r')
                        if np.isfinite(junk) and abs(junk) < 1e200:
                            (fr2,), _ = o.query(frame, make_batch('probe', order, s, yp, block, fp), ('f_resolution',))
                            check(rel(fr2, fres) < 1e-10, label + ' f_resolution (finite junk in both)')
                except Exception as exc:                         # noqa: BLE001
                    check(False, '%s raised %s: %s' % (label, type(exc).__name__, str(exc)[:200]))
        # float32 data beside a float64 full weight whose padding holds 1e200 (finite in float64, inf in float32): the
        # sums are in float32 (the lowest precision); the selection must come before any product of the cast values
        y32 = [np.asarray(a, np.float32) for a in y]
        _, yb32, _, _, _ = loop_sums('probe', m, z, [a.astype(np.float64) for a in y32], block, fw, 0, None)
        label = 'float32 y, float64 full weight with 1e200 padding, probe%s' % (order,)
        try:
            with np.errstate(all='ignore'):
                b32 = make_batch('probe', order, sample, pad(y32, NPAD, 0.0).astype(np.float32), block,
                                 pad([np.broadcast_to(a, a.shape) for a in fw], NPAD, 1e200))
                (got,), _ = o.query(frame, b32, ('y_block_sumsq',))
            check(np.all(np.isfinite(got)) and rel(got, yb32) < 1e-5, label + ' y_block_sumsq finite, equal')
            check(np.dtype(got.dtype) == np.float32, label + ' y_block_sumsq in float32 (got %s)' % got.dtype)
        except Exception as exc:                                 # noqa: BLE001
            check(False, '%s raised %s: %s' % (label, type(exc).__name__, str(exc)[:200]))
        _ = rr


# ---------------------------------------------------------------------------------------------------------------------
# Refusals (new only)
# ---------------------------------------------------------------------------------------------------------------------
def refusals():
    import t3toolbox.backend.ut3_operations as ut3o

    def expect(label, frame, kind, order, batch_args, err=ValueError, wants=(('y_block_sumsq',), ('f_resolution',))):
        for want in wants:
            try:
                oracle(kind, order).query(frame, make_batch(kind, order, *batch_args), want)
                check(False, '%s %s: accepted' % (label, want))
            except err:
                check(True, label)
            except Exception as exc:                             # noqa: BLE001
                check(False, '%s %s: %s instead of %s: %s' % (label, want, type(exc).__name__, err.__name__,
                                                             str(exc)[:150]))

    def good(label, frame, kind, order, batch_args):
        for want in (('y_block_sumsq',), ('f_resolution',)):
            try:
                oracle(kind, order).query(frame, make_batch(kind, order, *batch_args), want)
                check(True, label)
            except Exception as exc:                             # noqa: BLE001
                check(False, '%s %s (the good input) raised %s: %s' % (label, want, type(exc).__name__,
                                                                       str(exc)[:150]))

    for kind, order in (('probe', ()), ('probe', (2,)), ('apply', ()), ('apply', (2,)), ('entries', ())):
        m = len(order)
        for C in ((), (2,)):
            x, z, sample, y, block, full = problem(13, kind, order, C)
            for which in ('manifold', 'corewise') + (('uniform',) if not C else ()):
                frame = frames(x, which)
                tag = '%s%s C%s %s' % (kind, order, C, which)
                fw = full['W1']
                good(tag + ' good', frame, kind, order, (sample, y, block, fw))
                probe = kind == 'probe'
                each = (lambda g: [g(a) for a in y]) if probe else (lambda g: g(y))
                # y with a W axis of 1
                expect(tag + ' y W of 1', frame, kind, order,
                       (sample, each(lambda a: a[(slice(None),) * m + (slice(0, 1),)]), None, None))
                if probe:
                    expect(tag + ' y edge of 1', frame, kind, order,
                           (sample, [a[..., :1] for a in y], None, None))
                    expect(tag + ' full weight edge of 1', frame, kind, order,
                           (sample, y, None, [a[..., :1] for a in fw]))
                    mixed = [fw[0]] + [np.broadcast_to(a, a.shape[:m] + W + a.shape[m + 1:]).copy() for a in fw[1:]]
                    expect(tag + ' full weight modes of two W patterns', frame, kind, order,
                           (sample, y, None, mixed))
                if m:
                    expect(tag + ' y jet axis of 1', frame, kind, order,
                           (sample, each(lambda a: a[:1]), None, None))
                    fj = [a[:1] for a in fw] if probe else fw[:1]
                    expect(tag + ' full weight jet axis of 1', frame, kind, order, (sample, y, None, fj))
                if C:
                    expect(tag + ' y C of 3', frame, kind, order,
                           (sample, each(lambda a: np.repeat(a, 3, axis=m + len(W))), None, None))
                    expect(tag + ' y without C', frame, kind, order,
                           (sample, each(lambda a: np.take(a, 0, axis=m + len(W))), None, None))
                fx = [a[None] for a in fw] if probe else fw[None]
                expect(tag + ' full weight rank + 1', frame, kind, order, (sample, y, None, fx))
                # the block weight of another shape
                if kind == 'probe':
                    F = (m + 1,) if m else ()
                    wrong = [np.ones(F) if F else np.ones(1), np.ones((3,) + F + (1,)), np.ones((2,) + F)]
                    if order == (2,):                           # d = n + 1: the per-slot table (3,)
                        wrong.append(np.ones(3))
                elif kind == 'apply':
                    Fa = (order[0] + 1,) if m else ()
                    wrong = [np.ones(Fa + (1,)), np.ones((3,) + Fa), np.ones((Fa[0] + 1,)) if m else np.ones(3)]
                else:
                    wrong = [np.ones(1), np.ones((1, 1))]
                for k, bw in enumerate(wrong):
                    expect(tag + ' block weight wrong shape %s' % (np.shape(bw),), frame, kind, order,
                           (sample, y, bw, None))
                tb = tuple(np.asarray(block)) if np.ndim(block) else (float(block),)
                expect(tag + ' block weight a tuple', frame, kind, order, (sample, y, tb, None), err=TypeError)
                if which == 'uniform' and probe:
                    yp = ut3o.pack_vectors(y, NPAD)
                    good(tag + ' packed y', frame, kind, order, (sample, yp, block, None))
                    expect(tag + ' packed y of another N', frame, kind, order,
                           (sample, ut3o.pack_vectors(y, NPAD + 1), None, None))
                    expect(tag + ' packed full weight mode axis of 1', frame, kind, order,
                           (sample, yp, None, ut3o.pack_vectors(fw, NPAD)[:1]))
                    # a ragged y whose mode 0 is wider than N_0 (4) but within N (8), beside a packed sample
                    wide = [np.concatenate([y[0], y[0][..., :2]], axis=-1)] + list(y[1:])
                    for s, sl in ((sample, 'ragged'), (ut3o.pack_vectors(sample, NPAD, len_P=m), 'packed')):
                        expect(tag + ' ragged y mode 0 of 6 within N, sample %s' % sl, frame, kind, order,
                               (s, wide, None, None))
                        widef = [np.concatenate([fw[0], fw[0][..., :2]], axis=-1)] + list(fw[1:])
                        expect(tag + ' ragged full weight mode 0 of 6 within N, sample %s' % sl, frame, kind,
                               order, (s, y, None, widef))


if __name__ == '__main__':
    values()
    if API == 'new':
        junk_padding()
        refusals()
    else:                                                       # the old tree masks by a product: finite junk only
        pass
    print('r9_data_sums (--api %s): %d passed, %d failed' % (API, PASS[0], len(FAIL)))
    sys.exit(1 if FAIL else 0)
