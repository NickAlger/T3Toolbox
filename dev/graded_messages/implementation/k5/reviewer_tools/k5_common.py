# K5 reviewer (Claude), 2026-12-03: shared builders for the K5 reviewer's tools.
#
# Everything uniform is built from a RAGGED object by this file's own zero padding (np.pad + np.stack), never by the
# library's packers, so the real region of every uniform input and output is known independently of the engine's
# masks: the prefix of each trailing axis, of the ragged array's size.  The comparison of a uniform output with the
# ragged one is per element on that prefix; the rest is the padding.
#
# Works on today's tree (K4, 614676f9) and is meant to work on K5's (the uniform calls pass packed arrays only).
import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.manifold as t3m
import t3toolbox.uniform_tucker_tensor_train as ut3
from t3toolbox.backend import ufv_conversions


SHAPE, TUCKER, TT = (4, 5, 6), (2, 3, 2), (1, 2, 2, 1)
NPAD, RPAD = 7, 4                       # the padded mode width and every padded rank
W, ORDER = (3,), (1,)                   # the sample stack; jets along a line (F = (2,), F_in = (2,))


def pad_stack(arrays, target):
    '''Zero-pad each array of a ragged list on its trailing len(target) axes to target, and stack: my own packer.'''
    out = []
    for a in arrays:
        a = np.asarray(a)
        lead = a.ndim - len(target)
        widths = [(0, 0)] * lead + [(0, t - s) for s, t in zip(a.shape[lead:], target)]
        assert all(w[1] >= 0 for w in widths), (a.shape, target)
        out.append(np.pad(a, widths))
    return np.stack(out)


def real_parts(u, r):
    '''Pairs (real, padding-values) of a uniform value u against its ragged twin r: per index the prefix of r's shape.
    r a tuple/list of arrays and u one array with the index leading; or a pair of such (blocks); or both arrays.'''
    if isinstance(r, (tuple, list)) and r and isinstance(r[0], (tuple, list)):
        out = []
        for uu, rr in zip(u, r):
            out += real_parts(uu, rr)
        return out
    if isinstance(r, (tuple, list)):
        u = np.asarray(u)
        out = []
        for i, ri in enumerate(r):
            ri = np.asarray(ri)
            ui = u[i]
            assert ui.ndim == ri.ndim, (ui.shape, ri.shape)
            sl = tuple(slice(0, s) for s in ri.shape)
            pad = np.ones(ui.shape, bool)
            pad[sl] = False
            out.append((ui[sl], ri, ui[pad]))
        return out
    u = np.asarray(u)
    return [(u, np.asarray(r), np.zeros((0,), u.dtype))]


def junked(u, r, value, axis=None):
    '''A copy of the uniform array u (index leading) with `value` in its padding against the ragged list r (per index
    the prefix of r[i].shape).  axis: only the slots beyond the real size on that trailing axis (counted from the end,
    -1 the last); None: every padded slot.'''
    u = np.array(u, dtype=np.result_type(u, np.float64) if np.issubdtype(np.asarray(u).dtype, np.floating) else None,
                 copy=True)
    for i, ri in enumerate(r):
        ri = np.asarray(ri)
        ui = u[i]
        if axis is None:
            pad = np.ones(ui.shape, bool)
            pad[tuple(slice(0, s) for s in ri.shape)] = False
        else:
            ax = ui.ndim + axis
            idx = np.arange(ui.shape[ax]).reshape((-1,) + (1,) * (ui.ndim - ax - 1))
            pad = np.broadcast_to(idx >= ri.shape[ax], ui.shape)
        ui[pad] = value
    return u


def n_padded(u, r, axis=None):
    '''How many padded slots `junked` would fill (0: nothing to junk on that axis).'''
    probe = junked(np.zeros(np.shape(u)), r, 1.0, axis)
    return int(probe.sum())


def random_ragged(rng, shapes):
    return [rng.standard_normal(s) for s in shapes]


def build(seed=0, C=()):
    '''The ragged and uniform objects of one case.  Returns a dict of named pairs (ragged, uniform).'''
    assert C == (), 'C stacks not built here'
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT)
    d = len(SHAPE)
    ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=NPAD, n=RPAD, r=RPAD)
    frame = t3m.MANIFOLD.frame(x).data
    uframe = ufv_conversions.t3frame_to_ut3frame(frame, N=NPAD, nD=RPAD, nU=RPAD, rL=RPAD, rR=RPAD)
    D, U, L, R = frame
    # my own padding agrees with the library's on the real region and pads with zero
    for rag, uni in zip(frame, uframe[:4]):
        target = uni.shape[1:]
        assert np.array_equal(pad_stack(rag, target), uni), 'frame padding'
    B, G = x.data
    assert np.array_equal(pad_stack(B, ux.data[0].shape[1:]), ux.data[0])
    assert np.array_equal(pad_stack(G, ux.data[1].shape[1:]), ux.data[1])
    nD = [np.shape(c)[-2] for c in D]
    nU = [np.shape(c)[-2] for c in U]
    rL = [np.shape(c)[-3] for c in L] + [np.shape(L[-1])[-1]]
    rR = [np.shape(c)[-3] for c in R] + [np.shape(R[-1])[-1]]
    F = tuple(n + 1 for n in ORDER)
    ww = random_ragged(rng, [(2,) + W + (n,) for n in SHAPE])            # F_in = (2,): a line, order (1,)
    V = random_ragged(rng, [(nU[i], SHAPE[i]) for i in range(d)])
    H = random_ragged(rng, [(rL[i], nD[i], rR[i + 1]) for i in range(d)])
    Vc = random_ragged(rng, [(nU[i], SHAPE[i]) for i in range(d)])
    Ddot = random_ragged(rng, [np.shape(c) for c in D])
    Ldot = random_ragged(rng, [np.shape(c) for c in L])
    Bdot = random_ragged(rng, [np.shape(c) for c in B])
    Gdot = random_ragged(rng, [np.shape(c) for c in G])
    y_probe = random_ragged(rng, [F + W + (n,) for n in SHAPE])
    fw_probe = [np.abs(a) + 0.5 for a in random_ragged(rng, [F + W + (n,) for n in SHAPE])]
    c_probe = random_ragged(rng, [F + W + (n,) for n in SHAPE])
    bw_probe = np.abs(rng.standard_normal((d,) + F)) + 0.5
    y_apply = rng.standard_normal(F + W)
    fw_apply = np.abs(rng.standard_normal(F + W)) + 0.5
    bw_apply = np.abs(rng.standard_normal(F)) + 0.5
    index = tuple(rng.integers(0, n, size=W) for n in SHAPE)
    y_entries = rng.standard_normal(W)
    fw_entries = np.abs(rng.standard_normal(W)) + 0.5
    bw_entries = np.asarray(1.5)
    scales = [10.0 ** rng.standard_normal(n) for n in SHAPE]

    def P(lst):
        return pad_stack(lst, (NPAD,)) if np.ndim(lst[0]) >= 1 else np.stack(lst)

    def Pj(lst):                                                          # the sample: jet axes equal here
        return pad_stack(lst, (NPAD,))

    return dict(
        x=x, ux=ux, frame=frame, uframe=uframe, d=d, F=F,
        D=(D, uframe[0]), U=(U, uframe[1]), L=(L, uframe[2]), R=(R, uframe[3]),
        B=(B, ux.data[0]), G=(G, ux.data[1]),
        w=(ww, Pj(ww)),
        V=(V, pad_stack(V, (RPAD, NPAD))),
        H=(H, pad_stack(H, (RPAD, RPAD, RPAD))),
        Vc=(Vc, pad_stack(Vc, (RPAD, NPAD))),
        D_dot=(Ddot, pad_stack(Ddot, uframe[0].shape[1:])), L_dot=(Ldot, pad_stack(Ldot, uframe[2].shape[1:])),
        B_dot=(Bdot, pad_stack(Bdot, ux.data[0].shape[1:])), G_dot=(Gdot, pad_stack(Gdot, ux.data[1].shape[1:])),
        y_probe=(y_probe, P(y_probe)), fw_probe=(fw_probe, P(fw_probe)), c_probe=(c_probe, P(c_probe)),
        bw_probe=bw_probe, y_apply=y_apply, fw_apply=fw_apply, bw_apply=bw_apply,
        index=(index, np.stack(index)), y_entries=y_entries, fw_entries=fw_entries, bw_entries=bw_entries,
        scales=(scales, P(scales)),
    )


def classify(u_out, r_ref, u_clean=None):
    '''One output: (real verdict, padding verdict).  real: 'ok' (value-equal to u_clean, or allclose to the ragged
    reference when u_clean is None), 'rnd' (allclose to u_clean, not value-equal), 'CHG' (finite, not close), 'NF'
    (non-finite); padding: 'z' (exactly zero), 'NZ' (finite, not zero), 'NF' (non-finite).'''
    parts = real_parts(u_out, r_ref)
    clean = real_parts(u_clean, r_ref) if u_clean is not None else None
    real_v, pad_v = 'ok', 'z'
    for k, (ureal, rreal, upad) in enumerate(parts):
        if not np.all(np.isfinite(ureal)):
            real_v = 'NF'
        elif real_v != 'NF':
            ref = clean[k][0] if clean is not None else rreal
            if clean is not None and np.array_equal(ureal, ref):
                pass
            elif np.allclose(ureal, ref, rtol=1e-11, atol=1e-12 * max(1.0, float(np.max(np.abs(ref))) if ref.size else 1.0)):
                if clean is not None and real_v == 'ok':
                    real_v = 'rnd'
            else:
                real_v = 'CHG'
        if upad.size:
            if not np.all(np.isfinite(upad)):
                pad_v = 'NF'
            elif np.any(upad != 0) and pad_v != 'NF':
                pad_v = 'NZ'
    return real_v, pad_v
