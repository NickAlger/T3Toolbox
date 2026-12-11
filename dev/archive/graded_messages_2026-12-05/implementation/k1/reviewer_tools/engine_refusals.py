"""Reviewer 5's refusal table of the engine's structural rule for y and the two weights (K1 part 2; note §4.2).

    PYTHONPATH=<tree> python -B engine_refusals.py --api new     # part 2 on: every row must behave as its column says
    PYTHONPATH=<tree> python -B engine_refusals.py --api old     # before part 2: what today's engine does (full_weight
                                                                 # passed as weight=, block rows skipped); informational

Each row: an object of one shape (y, a full weight, a block weight) handed to the engine on a call that reads it, and
the expected behaviour: 'ok' (accepted, no raise), 'ValueError' or 'TypeError' (raised at the engine's entry), and for
the rows of disagreeing probe modes the message must name ``np.broadcast_to``. Sizes coincide (d = 3 = n + 1 at order
(2,); F = W = (3,); every N_i = 3; C = (2,); K = (2,)), so that a check written by broadcast compatibility, or one that
reads the wrong axis, cannot pass by luck of the sizes. Each row is run with want ('f',) (or ('Jp_norm_sq',) for a
full weight against K) and once with want ('z',), which reads neither: the note says the check is on entry; the
second column records whether it is made when nothing reads the object (informational, not a finding by itself).

The 'uniform' rows put the same objects to a uniform frame: packed (one array, edge N padded by one) or ragged (D1:
a tuple is checked against the real N_i, then packed by the engine). The ragged form with disagreeing modes must be
refused by the engine's own check (naming np.broadcast_to), not by pack_vectors' message: the check must come before
the packing.
"""
import argparse
import sys

import numpy as np

import t3toolbox.backend.sampling_variables as sv

ROWS_RUN = []
BAD = []


def problem(kind, layout, W=(3,), C=(2,), K=(2,), order=(2,), seed=0):
    rng = np.random.default_rng(seed)
    d, N = 3, (3, 3, 3)
    nD, nU, rL, rR = (2, 3, 2), (3, 2, 2), (2, 2, 3, 1), (1, 3, 2, 2)
    g = lambda s: rng.standard_normal(s)
    D = [g(C + (nD[i], N[i])) for i in range(d)]
    U = [g(C + (rL[i], nU[i], rR[i + 1])) for i in range(d)]
    L = [g(C + (rL[i], nD[i], rL[i + 1])) for i in range(d)]
    R = [g(C + (rR[i], nD[i], rR[i + 1])) for i in range(d)]
    V = [g(K + C + (nU[i], N[i])) for i in range(d)]
    H = [g(K + C + (rL[i], nD[i], rR[i + 1])) for i in range(d)]
    m = len(order)
    F = tuple(n + 1 for n in order)
    if kind == 'entries':
        smp = np.stack([rng.integers(0, n, size=W) for n in N])
    else:
        smp = [g(F + W + (N[i],)) for i in range(d)]
    frame = (D, U, L, R)
    variations = (V, H)
    Np = None
    if layout == 'uniform':
        Np = 4

        def pack(arrs, pad):
            lead = arrs[0].shape[:arrs[0].ndim - len(pad)]
            out = np.zeros((d,) + lead + pad)
            for i, a in enumerate(arrs):
                out[(i,) + (slice(None),) * len(lead) + tuple(slice(0, s) for s in a.shape[len(lead):])] = a
            return out

        def mask(sizes, pad):
            out = np.zeros((len(sizes),) + C + (pad,), dtype=bool)
            for b, s in enumerate(sizes):
                out[b, ..., :s] = True
            return out
        frame = (pack(D, (3, Np)), pack(U, (3, 3, 3)), pack(L, (3, 3, 3)), pack(R, (3, 3, 3)), N,
                 (mask(nD, 3), mask(nU, 3), mask(rL, 3), mask(rR, 3)))
        variations = (pack(V, (3, Np)), pack(H, (3, 3, 3)))
        if kind != 'entries':
            smp = pack(smp, (Np,)) if False else np.stack([np.concatenate([w, np.zeros(w.shape[:-1] + (1,))], -1)
                                                           for w in smp])
    zshape = {'probe': [F + W + C + (n,) for n in N], 'apply': F + W + C, 'entries': W + C}[kind]
    return dict(kind=kind, layout=layout, frame=frame, smp=smp, variations=variations, order=order, F=F, W=W, C=C,
                K=K, d=d, N=N, Np=Np, m=m, zshape=zshape, rng=rng)


def ones_like_z(P, one_axes=(), extra=None, modes_axes=None):
    """An object of the type of z of ones, with size 1 on `one_axes` (axis numbers within a mode's array); probe a
    list of d arrays (modes_axes: per-mode one_axes, for disagreeing modes)."""
    def arr(sh, axes):
        return np.ones(tuple(1 if a in axes else n for a, n in enumerate(sh)))
    if P['kind'] == 'probe':
        return [arr(sh, (modes_axes[i] if modes_axes else one_axes)) for i, sh in enumerate(P['zshape'])]
    return arr(P['zshape'], one_axes)


def packed(P, value, edge=None):
    """A probe object packed to the uniform frame's N (edge padded with zeros), or with its own edge `edge`."""
    lead = value[0].shape[:-1]
    e = P['Np'] if edge is None else edge
    out = np.zeros((P['d'],) + lead + (e,))
    for i, a in enumerate(value):
        out[i, ..., :min(a.shape[-1], e)] = a[..., :e]
    return out


def call(P, api, want, y=None, block_weight=None, full_weight=None):
    kw = dict(order=P['order'], variations=P['variations'])
    if y is not None:
        kw['y'] = y
    else:
        kw['y'] = ones_like_z(P) if P['layout'] == 'ragged' or P['kind'] != 'probe' else packed(P, ones_like_z(P))
    if api == 'new':
        if block_weight is not None:
            kw['block_weight'] = block_weight
        if full_weight is not None:
            kw['full_weight'] = full_weight
    else:
        if full_weight is not None:
            kw['weight'] = full_weight
    return sv.sampling_variables(P['kind'], P['frame'], P['smp'], want, **kw)


def outcome(fn):
    try:
        fn()
    except (ValueError, TypeError) as e:
        return type(e).__name__, str(e)
    except Exception as e:                      # noqa: BLE001
        return 'OTHER ' + type(e).__name__, str(e)
    return 'ok', ''


def row(api, P, label, expect, obj, which, need_broadcast_to=False):
    if api == 'old' and which == 'block_weight':
        return
    want_read = ('Jp_norm_sq',) if which == 'full_weight' and 'K' in label else ('f',)
    got, msg = outcome(lambda: call(P, api, want_read, **{which: obj}))
    got_z, _ = outcome(lambda: call(P, api, ('z',), **{which: obj}))
    ok = got == expect and (not need_broadcast_to or 'broadcast_to' in msg)
    where = '%s %s' % (P['kind'], P['layout'])
    status = 'ok  ' if ok else ('DIFF' if api == 'old' else 'FAIL')
    ROWS_RUN.append(1)
    if not ok:
        BAD.append(label)
    print('%s %-16s %-12s %-58s expect %-10s got %-10s (want z: %-10s)%s' % (
        status, where, which, label, expect, got, got_z,
        ('  msg: ' + msg[:150]) if (got != 'ok' and (not ok or need_broadcast_to)) else ''))


def table(api, kind, layout):
    P = problem(kind, layout, order=() if kind == 'entries' else (2,))
    m, W, C, d, F = P['m'], P['W'], P['C'], P['d'], P['F']
    Wax = tuple(range(m, m + len(W)))
    Cax = tuple(range(m + len(W), m + len(W) + len(C)))
    edge = (len(P['zshape'][0]) - 1,) if kind == 'probe' else ()
    jet0 = (0,) if m else ()
    pk = (lambda v: packed(P, v)) if (layout == 'uniform' and kind == 'probe') else (lambda v: v)
    # ---- y
    row(api, P, 'y exact', 'ok', pk(ones_like_z(P)), 'y')
    row(api, P, 'y C of 1', 'ok', pk(ones_like_z(P, Cax)), 'y')
    row(api, P, 'y W of 1', 'ValueError', pk(ones_like_z(P, Wax)), 'y')
    row(api, P, 'y W and C of 1', 'ValueError', pk(ones_like_z(P, Wax + Cax)), 'y')
    if m:
        row(api, P, 'y first jet axis of 1', 'ValueError', pk(ones_like_z(P, jet0)), 'y')
    if kind == 'probe':
        if layout == 'ragged':
            row(api, P, 'y edge of 1', 'ValueError', ones_like_z(P, edge), 'y')
        else:
            row(api, P, 'y packed, edge of 1', 'ValueError', packed(P, ones_like_z(P), edge=1), 'y')
            row(api, P, 'y ragged (D1: packed by the engine)', 'ok', ones_like_z(P), 'y')
            row(api, P, 'y ragged, modes disagree in C', 'ValueError',
                ones_like_z(P, modes_axes=[Cax, (), ()]), 'y', need_broadcast_to=True)
        row(api, P, 'y d-1 arrays', 'ValueError', ones_like_z(P)[:d - 1], 'y')
        row(api, P, 'y mode-leading, mode axis of 1', 'ValueError', np.ones((1,) + P['zshape'][0]), 'y')
        if layout == 'ragged':
            row(api, P, 'y modes disagree in C pattern', 'ValueError', ones_like_z(P, modes_axes=[Cax, (), ()]), 'y',
                need_broadcast_to=True)
            row(api, P, 'y mode-leading array, all N_i equal (D1)', 'ok', np.ones((d,) + P['zshape'][0]), 'y')
    else:
        row(api, P, 'y as a tuple', 'ValueError', (ones_like_z(P),), 'y')
    row(api, P, 'y without C (rank low)', 'ValueError',
        pk([np.ones(sh[:m + len(W)] + sh[m + len(W) + len(C):]) for sh in P['zshape']] if kind == 'probe'
           else np.ones(P['zshape'][:m + len(W)])), 'y')
    # ---- the full weight
    fw = lambda axes=(), **kw: pk(ones_like_z(P, axes, **kw))
    row(api, P, 'full exact', 'ok', fw(), 'full_weight')
    row(api, P, 'full W of 1', 'ok', fw(Wax), 'full_weight')
    row(api, P, 'full C of 1', 'ok', fw(Cax), 'full_weight')
    row(api, P, 'full W and C of 1', 'ok', fw(Wax + Cax), 'full_weight')
    row(api, P, 'full W and C of 1, read against K', 'ok', fw(Wax + Cax), 'full_weight')
    if m:
        row(api, P, 'full first jet axis of 1', 'ValueError', fw(jet0), 'full_weight')
    if kind == 'probe':
        if layout == 'ragged':
            row(api, P, 'full edge of 1', 'ValueError', ones_like_z(P, edge), 'full_weight')
            row(api, P, 'full modes disagree in W pattern', 'ValueError',
                ones_like_z(P, modes_axes=[Wax, (), ()]), 'full_weight', need_broadcast_to=True)
            row(api, P, 'full modes disagree in C pattern', 'ValueError',
                ones_like_z(P, modes_axes=[(), Cax, Cax]), 'full_weight', need_broadcast_to=True)
        else:
            row(api, P, 'full packed, edge of 1', 'ValueError', packed(P, ones_like_z(P), edge=1), 'full_weight')
            row(api, P, 'full ragged (D1: packed by the engine)', 'ok', ones_like_z(P), 'full_weight')
            row(api, P, 'full ragged, modes disagree in W', 'ValueError',
                ones_like_z(P, modes_axes=[Wax, (), ()]), 'full_weight', need_broadcast_to=True)
        row(api, P, 'full d-1 arrays', 'ValueError', ones_like_z(P)[:d - 1], 'full_weight')
        row(api, P, 'full mode-leading, mode axis of 1', 'ValueError', np.ones((1,) + P['zshape'][0]), 'full_weight')
        row(api, P, 'full the old blocks_to_weight form', 'ValueError',
            np.ones((d,) + F + (1,) * (len(W) + len(C)) + (1,)), 'full_weight')
    else:
        row(api, P, 'full as a tuple', 'ValueError', (ones_like_z(P),), 'full_weight')
    kshape = lambda sh: sh[:m + len(W)] + P['K'] + sh[m + len(W):]
    row(api, P, 'full with K placed by the caller, against K', 'ValueError',
        pk([np.ones(kshape(sh)) for sh in P['zshape']] if kind == 'probe' else np.ones(kshape(P['zshape']))),
        'full_weight')
    # ---- the block weight
    if kind == 'probe':
        row(api, P, 'block (d,)+F', 'ok', np.ones((d,) + F), 'block_weight')
        row(api, P, 'block (d,) at order (n,), d = n + 1 (E3b)', 'ValueError', np.ones((d,)), 'block_weight')
        row(api, P, 'block F alone', 'ValueError', np.ones(F), 'block_weight')
        row(api, P, 'block (1,)+F (mode axis of 1)', 'ValueError', np.ones((1,) + F), 'block_weight')
        row(api, P, 'block (d,)+(1,) (jet axis of 1)', 'ValueError', np.ones((d, 1)), 'block_weight')
        row(api, P, 'block (d,)+F+(1,)', 'ValueError', np.ones((d,) + F + (1,)), 'block_weight')
        row(api, P, 'block the old blocks_to_weight form', 'ValueError',
            np.ones((d,) + F + (1,) * (len(W) + len(C)) + (1,)), 'block_weight')
        row(api, P, 'block a tuple of rows', 'TypeError', tuple(np.ones((d,) + F)), 'block_weight')
        row(api, P, 'block a list of rows', 'TypeError', list(np.ones((d,) + F)), 'block_weight')
        row(api, P, 'block a nested Python list', 'TypeError', np.ones((d,) + F).tolist(), 'block_weight')
    elif kind == 'apply':
        row(api, P, 'block F', 'ok', np.ones(F), 'block_weight')
        row(api, P, 'block (d,)+F', 'ValueError', np.ones((d,) + F), 'block_weight')
        row(api, P, 'block F+(1,)', 'ValueError', np.ones(F + (1,)), 'block_weight')
        row(api, P, 'block (1,) at order (2,)', 'ValueError', np.ones((1,)), 'block_weight')
        row(api, P, 'block a tuple', 'TypeError', tuple(np.ones(F)), 'block_weight')
    else:
        row(api, P, 'block ()', 'ok', np.ones(()), 'block_weight')
        row(api, P, 'block a Python float', 'ok', 2.0, 'block_weight')
        row(api, P, 'block (1,)', 'ValueError', np.ones((1,)), 'block_weight')
        row(api, P, 'block W', 'ValueError', np.ones(W), 'block_weight')
        row(api, P, 'block a tuple (1.0,)', 'TypeError', (1.0,), 'block_weight')


def two_variables(api, layout):
    """order (2, 1), F = W = (3, 2): one W axis of 1 in y is refused, in a full weight accepted; a block table of the
    transposed shape (2, 3) refused."""
    for kind in ('probe', 'apply'):
        P = problem(kind, layout, W=(3, 2), order=(2, 1))
        m, W, C = P['m'], P['W'], P['C']
        pk = (lambda v: packed(P, v)) if (layout == 'uniform' and kind == 'probe') else (lambda v: v)
        row(api, P, '(2,1) y one W axis of 1', 'ValueError', pk(ones_like_z(P, (m + 1,))), 'y')
        row(api, P, '(2,1) full one W axis of 1', 'ok', pk(ones_like_z(P, (m,))), 'full_weight')
        row(api, P, '(2,1) full second jet axis of 1', 'ValueError', pk(ones_like_z(P, (1,))), 'full_weight')
        bt = (P['d'],) + (2, 3) if kind == 'probe' else (2, 3)
        row(api, P, '(2,1) block of the transposed shape', 'ValueError', np.ones(bt), 'block_weight')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--api', choices=('old', 'new'), required=True)
    args = ap.parse_args()
    for kind in ('probe', 'apply', 'entries'):
        for layout in ('ragged', 'uniform'):
            table(args.api, kind, layout)
    for layout in ('ragged', 'uniform'):
        two_variables(args.api, layout)
    print('%d rows, %d %s' % (len(ROWS_RUN), len(BAD), 'differ from the new rule (informational)'
                              if args.api == 'old' else 'failed'))
    sys.exit(1 if (BAD and args.api == 'new') else 0)


if __name__ == '__main__':
    main()
