"""Reviewer 7: my own dense model of every public function K1 part 3 adds to `backend/jets.py`, written from the
signed-off texts (`k1/prose_edits.md` §2.2 to §2.5, §2.9) and the mathematics, not from the build.

    PYTHONPATH=<tree> python -B part3_pins.py --api old      # any tree before part 3 (e.g. 367f3e3e): the loops
                                                             # against today's one-weight functions (data_metric
                                                             # through blocks_to_weight, jet_to_dual_jet,
                                                             # dual_jet_to_jet, prepare_derivative_data,
                                                             # derivative_weight_to_taylor_weight): validates the model
    PYTHONPATH=<tree> python -B part3_pins.py --api new      # part 3's tree: the built functions by their signed-off
                                                             # signatures against the same loops, plus the laws
    ... --api new --old-jets <old tree>/t3toolbox/backend/jets.py   # P3-1: the new data_metric bitwise the old one

Every expected value is an explicit loop over `np.ndindex` in float64 (no broadcasting in the oracle): the metric
`gamma * b[i][k]**2 * f[i][idx, size-1 axes read at 0]**2 * r[i][idx]`; the dual jet `dual[k, rest] = M[order - k,
rest] * jet[order - k, rest]`; the inverse `jet[k, rest] = dual[order - k, rest] / M[k, rest]`; the Taylor block
weight `b[..., k] * k_1! ... k_m!`; the Taylor data `y[k, ...] / k!`. Sizes coincide on purpose (d = n + 1 = F, W = F,
every N_i equal; K equal to a jet size) and every block table is drawn at random (asymmetric on every axis).
The refusals, the dtypes and jax are in part3_refusals.py.
"""
import argparse
import importlib.util
import itertools
import math
import sys

import numpy as np

import t3toolbox.backend.jets as jets

FAILS = []
COUNT = [0]


def report(label, ok, detail=''):
    COUNT[0] += 1
    if not ok:
        FAILS.append(label)
        print('FAIL', label, detail)


rng = np.random.default_rng(11)
fact = lambda k: float(math.prod(math.factorial(t) for t in k))


# ----------------------------------------------------------------------------------------------- the loops
def at(arr, idx):
    '''arr read at idx with its size-1 axes read at 0 (a weight's "1 or the size"), by hand.'''
    return arr[tuple(0 if s == 1 else i for s, i in zip(arr.shape, idx))]


def loop_metric(r, b, f, gamma, nb):
    '''gamma * b[idx[:nb]]**2 * f[idx]**2 * r[idx], every index, float64. nb: the block's leading axes.'''
    r = np.asarray(r)
    out = np.empty(r.shape)
    g = 1.0 if gamma is None else float(gamma)
    for idx in np.ndindex(r.shape):
        bb = 1.0 if b is None else float(np.asarray(b)[idx[:nb]]) ** 2
        ff = 1.0 if f is None else float(at(np.asarray(f), idx)) ** 2
        out[idx] = g * bb * ff * float(r[idx])
    return out


def loop_diag(shape, b, f, nb):
    out = np.empty(shape)
    for idx in np.ndindex(shape):
        bb = 1.0 if b is None else float(np.asarray(b)[idx[:nb]]) ** 2
        ff = 1.0 if f is None else float(at(np.asarray(f), idx)) ** 2
        out[idx] = bb * ff
    return out


def flip_index(idx, order, lead=0):
    return idx[:lead] + tuple(n - t for n, t in zip(order, idx[lead:lead + len(order)])) + idx[lead + len(order):]


def loop_dual(jet, b, f, order, nb):
    '''dual[k, rest] = M[order - k, rest] * jet[order - k, rest].'''
    Mr = loop_metric(jet, b, f, None, nb)
    out = np.empty(np.shape(jet))
    for idx in np.ndindex(out.shape):
        out[idx] = Mr[flip_index(idx, order)]
    return out


def loop_inverse(dual, b, f, order, nb):
    '''jet[k, rest] = dual[order - k, rest] / M[k, rest].'''
    dual = np.asarray(dual)
    D = loop_diag(dual.shape, b, f, nb)
    out = np.empty(dual.shape)
    for idx in np.ndindex(out.shape):
        out[idx] = float(dual[flip_index(idx, order)]) / D[idx]
    return out


def loop_taylor_block(b, order):
    '''slot k of the trailing m axes times k_1! ... k_m!.'''
    b = np.asarray(b, float)
    m = len(order)
    out = np.empty(b.shape)
    for idx in np.ndindex(b.shape):
        out[idx] = b[idx] * fact(idx[len(idx) - m:]) if m else b[idx]
    return out


def loop_to_taylor(y, order):
    '''slot k of the leading m axes divided by k!.'''
    y = np.asarray(y, float)
    m = len(order)
    out = np.empty(y.shape)
    for idx in np.ndindex(y.shape):
        out[idx] = y[idx] / fact(idx[:m])
    return out


def close(label, got, want, tight=False):
    got = np.asarray(got)
    rtol = 1e-5 if got.dtype == np.float32 else 1e-12
    ok = got.shape == np.shape(want) and np.allclose(np.asarray(got, float), want, rtol=rtol, atol=0, equal_nan=True)
    detail = '' if ok else 'shape %s vs %s; max abs diff %s' % (
        got.shape, np.shape(want), np.max(np.abs(np.asarray(got, float) - want)) if got.shape == np.shape(want) else '-')
    report(label, ok, detail)


def pack(arrays, N=None):
    '''My own packer: (d,) + shape + (N,), zero padding (no library code).'''
    N = max(a.shape[-1] for a in arrays) if N is None else N
    out = np.zeros((len(arrays),) + arrays[0].shape[:-1] + (N,), dtype=np.result_type(*arrays))
    for i, a in enumerate(arrays):
        out[i, ..., :a.shape[-1]] = a
    return out


# ----------------------------------------------------------------------------------------------- the configurations
# (name, d, order, W, K, C, Ns): coinciding sizes on purpose
CONFIGS = [
    ('coincide d=F=W=N, (2,)', 3, (2,), (3,), (), (), (3, 3, 3)),
    ('K and C, ragged N, (2,)', 3, (2,), (4,), (2,), (3,), (3, 4, 5)),
    ('two variables (2, 1), K = F[0]', 2, (2, 1), (2,), (3,), (2,), (2, 3)),
    ('no jets, C', 3, (), (3,), (), (3,), (3, 3, 2)),
]


def mid_shape(W, K, C, ones):
    '''The axes between F and the edge, with the groups in `ones` of size 1.'''
    return tuple(1 if 'W' in ones else s for s in W) + tuple(1 if 'K' in ones else s for s in K) + \
        tuple(1 if 'C' in ones else s for s in C)


PATTERNS = ('', 'W', 'K', 'C', 'WKC')       # which groups of the full weight are 1


def draw(shape):
    return rng.standard_normal(shape)


def positive(shape):
    return 0.5 + rng.random(shape)


# ----------------------------------------------------------------------------------------------- the metrics
def metrics(api, old_jets=None):
    for name, d, order, W, K, C, Ns in CONFIGS:
        F = tuple(n + 1 for n in order)
        m = len(order)
        r = [draw(F + W + K + C + (N,)) for N in Ns]
        r_packed = pack(r)
        r_apply = draw(F + W + K + C)
        r_entries = draw(W + K + C)
        for pattern, with_block, gamma in itertools.product(PATTERNS, (False, True), (None, 2.5, np.float64(0.5))):
            groups = {'W': W, 'K': K, 'C': C}
            if pattern and not any(groups[g] for g in pattern):
                continue                            # nothing of size 1 to make in this configuration
            mid = mid_shape(W, K, C, pattern)
            for full_given in (False, True):
                if not full_given and pattern:
                    continue
                b = positive((d,) + F) if with_block else None
                f = [positive(F + mid + (N,)) for N in Ns] if full_given else None
                f_packed = pack(f) if full_given else None
                label = '%s | block %s full %s gamma %s' % (name, with_block, (pattern or 'exact') if full_given
                                                           else None, gamma)
                # ---------------------------------------------- probe, ragged
                want = [loop_metric(r[i], None if b is None else b[i], None if f is None else f[i], gamma, m)
                        for i in range(d)]
                if api == 'new':
                    got = jets.probe_data_metric(order, r, b, f, gamma)
                    report('probe ragged returns a tuple ' + label, isinstance(got, tuple) and len(got) == d)
                    for i in range(d):
                        close('probe ragged mode %d %s' % (i, label), got[i], want[i])
                    got_list = jets.probe_data_metric(order, list(r), b, None if f is None else list(f), gamma)
                    report('probe ragged, lists in, a tuple out ' + label, isinstance(got_list, tuple))
                else:
                    weight = old_weight('probe', order, b, f, r)
                    got = jets.data_metric(r, weight, gamma)
                    for i in range(d):
                        close('[old] probe ragged mode %d %s' % (i, label), got[i], want[i])
                # ---------------------------------------------- probe, packed
                want_p = loop_metric(r_packed, b, f_packed, gamma, 1 + m)
                for i in range(d):          # the model packed is the model ragged on the real entries
                    report('model: packed = ragged on mode %d %s' % (i, label),
                           np.array_equal(want_p[i, ..., :Ns[i]], want[i]))
                if api == 'new':
                    got_p = jets.probe_data_metric(order, r_packed, b, f_packed, gamma)
                    report('probe packed returns one array ' + label, isinstance(got_p, np.ndarray))
                    close('probe packed ' + label, got_p, want_p)
                    for i in range(d):
                        report('probe packed = ragged bitwise, mode %d %s' % (i, label),
                               np.array_equal(np.asarray(got_p)[i, ..., :Ns[i]], np.asarray(got[i])))
                        report('probe packed padding zero, mode %d %s' % (i, label),
                               not np.any(np.asarray(got_p)[i, ..., Ns[i]:]))
                else:
                    weight = old_weight('probe', order, b, f_packed, r_packed, packed=True)
                    close('[old] probe packed ' + label, jets.data_metric(r_packed, weight, gamma), want_p)
                # ---------------------------------------------- apply
                fa = positive(F + mid) if full_given else None
                want_a = loop_metric(r_apply, None if b is None else b[0], fa, gamma, m)
                if api == 'new':
                    got_a = jets.apply_data_metric(order, r_apply, None if b is None else b[0], fa, gamma)
                    report('apply returns one array ' + label, isinstance(got_a, np.ndarray))
                    close('apply ' + label, got_a, want_a)
                else:
                    weight = old_weight('apply', order, None if b is None else b[0], fa, r_apply)
                    close('[old] apply ' + label, jets.data_metric(r_apply, weight, gamma), want_a)
                # ---------------------------------------------- entries (block: a number, a 0-d array)
                fe = positive(mid) if full_given else None
                be = None if b is None else float(b[0].flat[0])
                want_e = loop_metric(r_entries, be, fe, gamma, 0)
                if api == 'new':
                    close('entries, block a Python float ' + label, jets.entries_data_metric(r_entries, be, fe, gamma),
                          want_e)
                    if be is not None:
                        close('entries, block 0-d ' + label,
                              jets.entries_data_metric(r_entries, np.asarray(be), fe, gamma), want_e)
                else:
                    weight = old_weight('entries', (), be, fe, r_entries)
                    close('[old] entries ' + label, jets.data_metric(r_entries, weight, gamma), want_e)
        # modes whose full weights have different size-1 patterns: the metric accepts them (only the engine and the
        # batch know W from K and C), and reads each by position
        if api == 'new' and (W or K or C):
            f = [positive(F + mid_shape(W, K, C, 'WKC' if i % 2 else '') + (N,)) for i, N in enumerate(Ns)]
            want = [loop_metric(r[i], None, f[i], None, m) for i in range(d)]
            got = jets.probe_data_metric(order, r, None, f, None)
            for i in range(d):
                close('%s | modes of different size-1 patterns, mode %d' % (name, i), got[i], want[i])
    if api == 'new':
        # a 0-d entries r: an array back, not a numpy scalar
        out = jets.entries_data_metric(np.asarray(2.0), 3.0, None, None)
        report('entries 0-d r: an ndarray back', isinstance(out, np.ndarray) and float(out) == 18.0, repr(out))


def old_weight(kind, order, b, f, like, packed=False):
    '''The one weight of today's tree for (b, f): blocks_to_weight(b) times f, in r's form.'''
    if b is None and f is None:
        return None
    if b is None:
        return f
    if kind == 'entries':
        bw = np.asarray(b).reshape((1,) * np.ndim(like))
    else:
        bw = jets.blocks_to_weight(kind, order, np.asarray(b), like if not packed else list(like))
        if packed:      # blocks_to_weight read a ragged y; the same table against a packed r has one more axis there
            bw = np.asarray(bw)
    if f is None:
        return bw
    if kind == 'probe' and not packed:
        return [bw[i] * f[i] for i in range(len(f))]
    return bw * f


# ----------------------------------------------------------------------------------------------- the converters
def converters(api):
    for name, d, order, W, K, C, Ns in CONFIGS:
        F = tuple(n + 1 for n in order)
        m = len(order)
        jet = [draw(F + W + K + C + (N,)) for N in Ns]
        a = [draw(F + W + K + C + (N,)) for N in Ns]
        jet_a, a_a = draw(F + W + K + C), draw(F + W + K + C)
        for pattern, with_block, full_given in itertools.product(('', 'WKC', 'K'), (False, True), (False, True)):
            if pattern and not full_given:
                continue
            mid = mid_shape(W, K, C, pattern)
            b = positive((d,) + F) if with_block else None
            f = [positive(F + mid + (N,)) for N in Ns] if full_given else None
            fa = positive(F + mid) if full_given else None
            label = '%s | block %s full %s' % (name, with_block, (pattern or 'exact') if full_given else None)
            want = [loop_dual(jet[i], None if b is None else b[i], None if f is None else f[i], order, m)
                    for i in range(d)]
            want_a = loop_dual(jet_a, None if b is None else b[0], fa, order, m)
            if api == 'new':
                dual = jets.probe_jet_to_dual_jet(order, jet, b, f)
                dual_a = jets.apply_jet_to_dual_jet(order, jet_a, None if b is None else b[0], fa)
                report('probe forward returns a tuple ' + label, isinstance(dual, tuple) and len(dual) == d)
            else:
                dual = jets.jet_to_dual_jet('probe', order, jet, old_weight('probe', order, b, f, jet))
                dual_a = jets.jet_to_dual_jet('apply', order, jet_a,
                                              old_weight('apply', order, None if b is None else b[0], fa, jet_a))
            for i in range(d):
                close('%sprobe forward mode %d %s' % ('[old] ' if api == 'old' else '', i, label), dual[i], want[i])
            close('%sapply forward %s' % ('[old] ' if api == 'old' else '', label), dual_a, want_a)
            # the pairing law: the corner coefficient of the product = the weighted inner product, keeping K + C
            box = list(itertools.product(*[range(n) for n in F]))
            sum_axes = tuple(range(len(W))) + (len(W) + len(K) + len(C),)
            corner = sum(np.sum(np.asarray(dual[i])[flip_index(k, order)] * a[i][k], axis=sum_axes)
                         for i in range(d) for k in box)
            weighted = sum(np.sum(loop_metric(jet[i], None if b is None else b[i], None if f is None else f[i],
                                              None, m)[k] * a[i][k], axis=sum_axes) for i in range(d) for k in box)
            close('probe pairing law (keeps K + C) %s' % label, corner, weighted)
            # the inverse: loops on the dual jet, and the round trip
            back_want = [loop_inverse(dual[i], None if b is None else b[i], None if f is None else f[i], order, m)
                         for i in range(d)]
            back_want_a = loop_inverse(dual_a, None if b is None else b[0], fa, order, m)
            if api == 'new':
                back = jets.probe_dual_jet_to_jet(order, dual, b, f)
                back_a = jets.apply_dual_jet_to_jet(order, dual_a, None if b is None else b[0], fa)
                report('probe inverse returns a tuple ' + label, isinstance(back, tuple) and len(back) == d)
            else:
                back = jets.dual_jet_to_jet('probe', order, dual, old_weight('probe', order, b, f, jet))
                back_a = jets.dual_jet_to_jet('apply', order, dual_a,
                                              old_weight('apply', order, None if b is None else b[0], fa, jet_a))
            for i in range(d):
                close('%sprobe inverse mode %d %s' % ('[old] ' if api == 'old' else '', i, label), back[i],
                      back_want[i])
                close('probe round trip mode %d %s' % (i, label), back[i], jet[i])
            close('%sapply inverse %s' % ('[old] ' if api == 'old' else '', label), back_a, back_want_a)
            close('apply round trip %s' % label, back_a, jet_a)
        # weigh-then-flip against flip-then-weigh: the asymmetric table tells them apart (else the test is blind)
        if order:
            b = positive((d,) + F)
            flip_first = [loop_metric(np.flip(jet[i], axis=tuple(range(m))), b[i], None, None, m) for i in range(d)]
            right = [loop_dual(jet[i], b[i], None, order, m) for i in range(d)]
            report('%s | the table tells weigh-then-flip from flip-then-weigh' % name,
                   not all(np.allclose(x, y) for x, y in zip(flip_first, right)))
    # zero and underflowing weights in the inverse: nan for 0/0, inf for a nonzero dual, silently
    if api == 'new':
        order, F = (2,), (3,)
        jet = [draw(F + (4, N)) for N in (5, 6)]
        b = positive((2,) + F)
        b[1, 1] = 0.0
        dual = jets.probe_jet_to_dual_jet(order, jet, b, None)
        report('zero weight: the dual jet is zero at the flipped slot', not np.any(dual[1][1]))
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            with np.errstate(divide='raise', invalid='raise'):     # numpy's defaults warn; underflow stays ignored
                try:
                    back = jets.probe_dual_jet_to_jet(order, dual, b, None)
                    report('zero weight: the inverse raises and warns nothing (errstate raise, warnings error)', True)
                    report('zero weight: nan where 0/0', bool(np.all(np.isnan(back[1][1]))))
                    other = tuple(np.ones_like(x) for x in dual)
                    back2 = jets.probe_dual_jet_to_jet(order, other, b, None)
                    report('zero weight: inf for a nonzero dual jet', bool(np.all(np.isinf(back2[1][1]))))
                    b32 = b.astype(np.float32)
                    b32[1, 1] = np.float32(1e-23)
                    back3 = jets.probe_dual_jet_to_jet(order, tuple(x.astype(np.float32) for x in other), b32, None)
                    report('float32 underflow: (1e-23)**2 divides by zero, silently',
                           bool(np.all(np.isinf(back3[1][1]))) and back3[1].dtype == np.float32)
                except Exception as e:                  # noqa: BLE001
                    report('zero weight: the inverse raises and warns nothing', False, '%s: %s' % (type(e).__name__, e))


# ----------------------------------------------------------------------------------------------- derivative data
def derivative_data(api):
    for order in ((2,), (2, 1), (1, 2), ()):
        F = tuple(n + 1 for n in order)
        m = len(order)
        d = 3                                   # = n + 1 at (2,): the mode axis and the slot axis coincide in size
        W, C, Ns = (3,), (2,), (3, 3, 4)
        b_probe, b_apply = positive((d,) + F), positive(F)
        y = [draw(F + W + C + (N,)) for N in Ns]
        v = [draw(F + W + C + (N,)) for N in Ns]
        ya, va = draw(F + W + C), draw(F + W + C)
        table = loop_taylor_block(np.ones(F), order)
        label = 'order %s' % (order,)
        # derivative_block_weight_to_taylor, rank m + 1 and m
        if api == 'new':
            keep = b_probe.copy()
            close('derivative_block_weight_to_taylor probe ' + label,
                  jets.derivative_block_weight_to_taylor(order, b_probe), loop_taylor_block(b_probe, order))
            report('derivative_block_weight_to_taylor leaves its input ' + label, np.array_equal(keep, b_probe))
            close('derivative_block_weight_to_taylor apply ' + label,
                  jets.derivative_block_weight_to_taylor(order, b_apply), loop_taylor_block(b_apply, order))
        else:
            old = jets.derivative_weight_to_taylor_weight('apply', order, b_apply.reshape(F + (1,) * 2))
            close('[old] derivative_weight_to_taylor_weight apply ' + label, np.asarray(old).reshape(F),
                  loop_taylor_block(b_apply, order))
        for with_block, with_validation in itertools.product((False, True), (False, True)):
            sub = '%s, block %s, validation %s' % (label, with_block, with_validation)
            bp = b_probe if with_block else None
            ba = b_apply if with_block else None
            want_block_p = loop_taylor_block(b_probe, order) if with_block else np.broadcast_to(table, (d,) + F)
            want_block_a = loop_taylor_block(b_apply, order) if with_block else table
            if api == 'new':
                yt, bt, vt = jets.prepare_probe_derivative_data(order, y, bp, v if with_validation else None)
                yta, bta, vta = jets.prepare_apply_derivative_data(order, ya, ba, va if with_validation else None)
                report('prepare probe: y a tuple ' + sub, isinstance(yt, tuple) and len(yt) == d)
                report('prepare probe: block shape (d,)+F ' + sub, np.shape(bt) == (d,) + F, str(np.shape(bt)))
                report('prepare apply: block shape F ' + sub, np.shape(bta) == F, str(np.shape(bta)))
                if not with_block:
                    report('P3-4: the k! table is writable (probe) ' + sub, np.asarray(bt).flags.writeable)
                    report('P3-4: the k! table is writable (apply) ' + sub, np.asarray(bta).flags.writeable)
                    report('prepare probe: no block weight, a float64 table for float64 y ' + sub,
                           np.asarray(bt).dtype == np.float64)
            else:
                yt, wt, vt = jets.prepare_derivative_data('probe', order, y, None if bp is None else
                                                          jets.blocks_to_weight('probe', order, bp, y),
                                                          v if with_validation else None)
                bt = np.asarray(wt).reshape((d,) + F)
                yta, wta, vta = jets.prepare_derivative_data('apply', order, ya, None if ba is None else
                                                             jets.blocks_to_weight('apply', order, ba, ya),
                                                             va if with_validation else None)
                bta = np.asarray(wta).reshape(F)
            tag = '[old] ' if api == 'old' else ''
            for i in range(d):
                close('%sprepare probe y mode %d %s' % (tag, i, sub), yt[i], loop_to_taylor(y[i], order))
            close('%sprepare probe block %s' % (tag, sub), bt, want_block_p)
            close('%sprepare apply y %s' % (tag, sub), yta, loop_to_taylor(ya, order))
            close('%sprepare apply block %s' % (tag, sub), bta, want_block_a)
            if with_validation:
                for i in range(d):
                    close('%sprepare probe validation mode %d %s' % (tag, i, sub), vt[i], loop_to_taylor(v[i], order))
                close('%sprepare apply validation %s' % (tag, sub), vta, loop_to_taylor(va, order))
            else:
                report('%sprepare: validation None back %s' % (tag, sub), vt is None and vta is None)
            # the objective on derivatives, reproduced (with a full weight chosen for derivatives passed unchanged)
            full_a = positive((1,) * m + W + C)
            z_t = draw(F + W + C)
            z_d = np.array(z_t)
            y_d = ya
            for idx in np.ndindex(z_t.shape):
                z_d[idx] = z_t[idx] * fact(idx[:m])
            bd = b_apply if with_block else np.ones(F)
            on_derivatives = 0.0
            on_taylor = 0.0
            for idx in np.ndindex(z_t.shape):
                on_derivatives += (bd[idx[:m]] * at(full_a, idx) * (z_d[idx] - y_d[idx])) ** 2
                on_taylor += (np.asarray(bta)[idx[:m]] * at(full_a, idx) * (z_t[idx] - np.asarray(yta)[idx])) ** 2
            report('%sthe objective on derivatives reproduced, the full weight passed unchanged %s' % (tag, sub),
                   bool(np.isclose(on_derivatives, on_taylor, rtol=1e-12)))
    if api == 'new':
        # with no jets: probe ones (d,), apply a 0-d one
        _, bt0, _ = jets.prepare_probe_derivative_data((), [draw((3, N)) for N in (2, 3)])
        report('prepare probe at (): ones of shape (d,)', np.shape(bt0) == (2,) and np.all(np.asarray(bt0) == 1))
        _, bta0, _ = jets.prepare_apply_derivative_data((), draw((3,)))
        report('prepare apply at (): a 0-d one', np.shape(bta0) == () and float(bta0) == 1.0)
        # P3-5: modes of different precision: the lowest among them (today: mode 0's)
        y = [draw((3, 4, 5)), draw((3, 4, 6)).astype(np.float32)]
        _, bt, _ = jets.prepare_probe_derivative_data((2,), y)
        report('P3-5: the k! table in the lowest precision of y\'s arrays', np.asarray(bt).dtype == np.float32,
               str(np.asarray(bt).dtype))
        y32 = [draw((3, 4, 5)).astype(np.float32), draw((3, 4, 6)).astype(np.float32)]
        yt32, bt32_, _ = jets.prepare_probe_derivative_data((2,), y32)
        report('float32 y, no block: a float32 table (no float64 ones in its broadcast), float32 data',
               np.asarray(bt32_).dtype == np.float32 and all(a.dtype == np.float32 for a in yt32),
               '%s %s' % (np.asarray(bt32_).dtype, [a.dtype for a in yt32]))
        # P3-4: fresh: writing into one returned table does not change the next one
        _, bt1, _ = jets.prepare_probe_derivative_data((2,), [draw((3, 4, 5))] * 2)
        bt1[0, 0] = 0.0
        _, bt2, _ = jets.prepare_probe_derivative_data((2,), [draw((3, 4, 5))] * 2)
        report('P3-4: a fresh table each call', float(bt2[0, 0]) == 1.0)
        # an integer y and no block: the default float; a block given: its own floating precision
        _, bti, _ = jets.prepare_apply_derivative_data((2,), np.ones((3, 4), dtype=np.int64))
        report('prepare: integer y, no block: the default float', np.asarray(bti).dtype == np.float64)
        _, bt32, _ = jets.prepare_apply_derivative_data((2,), draw((3, 4)), positive((3,)).astype(np.float32))
        report('prepare: a float32 block beside float64 y: float32 back', np.asarray(bt32).dtype == np.float32)
        # the coincidence derivative_block_weight_to_taylor cannot see (named in its text): apply F + W, W = n + 1
        coinc = positive((3, 3))
        got = jets.derivative_block_weight_to_taylor((2,), coinc)
        close('derivative_block_weight_to_taylor: an apply F + W with W = n + 1 is read as a probe table (named)',
              got, loop_taylor_block(coinc, (2,)))


# ----------------------------------------------------------------------------------------------- P3-1
def p31(old_path):
    '''The new data_metric (through _metric) bitwise the old one, dtype included, on every single-weight pairing,
    ragged (tuple weight, mode-leading weight), packed, apply, entries, every scale; jax too.'''
    spec = importlib.util.spec_from_file_location('old_jets', old_path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    DT = {'int64': np.int64, 'float32': np.float32, 'float64': np.float64}
    mk = lambda t, s: None if t is None else ((rng.integers(1, 4, s) if t == 'int64' else positive(s)).astype(DT[t]))
    same = lambda x, y: (type(x) is type(y) and all(np.asarray(p).dtype == np.asarray(q).dtype and
                                                    np.asarray(p).shape == np.asarray(q).shape and
                                                    np.asarray(p).tobytes() == np.asarray(q).tobytes()
                                                    for p, q in zip(x if isinstance(x, tuple) else (x,),
                                                                    y if isinstance(y, tuple) else (y,))))
    n = 0
    for rt, wt, gm in itertools.product(('int64', 'float32', 'float64'), (None, 'int64', 'float32', 'float64'),
                                        (None, 'py', 'f64', 'f32', 'i64')):
        gamma = {None: None, 'py': 2.5, 'f64': np.float64(0.3), 'f32': np.asarray(0.3, np.float32),
                 'i64': np.int64(3)}[gm]
        r = [mk(rt, (3, 4, N)) for N in (5, 6)]
        cases = {
            'probe tuple weight': (tuple(r), None if wt is None else tuple(mk(wt, (3, 1, N)) for N in (5, 6))),
            'probe mode-leading weight': (tuple(r), mk(wt, (2, 3, 1, 1))),
            'probe packed': (pack(r) if rt else None, mk(wt, (2, 3, 4, 6))),
            'apply': (mk(rt, (3, 4)), mk(wt, (3, 1))),
            'entries': (mk(rt, (4,)), mk(wt, (4,))),
        }
        for case, (rr, ww) in cases.items():
            a, b = old.data_metric(rr, ww, gamma), jets.data_metric(rr, ww, gamma)
            n += 1
            report('P3-1 data_metric bitwise old %s r %s w %s gamma %s' % (case, rt, wt, gm), same(a, b),
                   '%s vs %s' % (type(a).__name__, type(b).__name__))
    print('P3-1: %d data_metric pairings compared with the old module' % n)
    try:
        import jax.numpy as jnp
    except ImportError:
        return
    r = draw((3, 4))
    for w in (jnp.asarray(positive((3, 1))), positive((3, 1)).astype(np.float32)):
        a, b = old.data_metric(jnp.asarray(r) if isinstance(w, np.ndarray) else r, w, 2.0), \
            jets.data_metric(jnp.asarray(r) if isinstance(w, np.ndarray) else r, w, 2.0)
        report('P3-1 data_metric on jax: same dtype and type', type(a) is type(b) and a.dtype == b.dtype)
        report('P3-1 data_metric on jax: same values', bool(np.array_equal(np.asarray(a), np.asarray(b))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--api', choices=('old', 'new'), required=True)
    ap.add_argument('--old-jets', help='the old tree\'s t3toolbox/backend/jets.py, for P3-1 (with --api new)')
    ap.add_argument('--only', help='metrics,converters,derivatives,p31')
    args = ap.parse_args()
    only = set(args.only.split(',')) if args.only else {'metrics', 'converters', 'derivatives', 'p31'}
    if 'metrics' in only:
        metrics(args.api)
    if 'converters' in only:
        converters(args.api)
    if 'derivatives' in only:
        derivative_data(args.api)
    if 'p31' in only and args.api == 'new' and args.old_jets:
        p31(args.old_jets)
    print('%d checks, %d failed' % (COUNT[0], len(FAILS)))
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
