"""K4 reviewer: each uniform frontend sampling method against the ragged layer on the unpacked operands and against a
dense einsum, with junk in the padding of every packed operand (and of the point's cores).

    PYTHONPATH=<tree> python -B k4_frontend_check.py [--mode today|k4] [--junk finite|inf|nan] [-v]

--mode today   hands the uniform methods bare packed arrays (today's accepted form);
--mode k4      wraps them as PackedVectors(array, ux.shape) (the class must exist), and requires a probe-type output
               to be a PackedVectors with mode_sizes == ux.shape.
Junk: `finite` (1e3, also written into the padding of the point's supercores: cores must be finite), `inf`, `nan`
(data only: the contract for data from K5 on; expected to fail before K5, where the engine masks by a product).
Per row: the largest relative error of the real slots against the ragged method on the unpacked operands, the
largest against the dense reference, and whether the output's padding is exactly zero (a probe-type output, the
supercore gradients and Hessian blocks). Stacks: W = (3,), and a frame stack C = (2,) for the forward probe and apply.
"""
import sys
import warnings

import numpy as np

import t3toolbox
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m
import t3toolbox.uniform_manifold as ut3m

warnings.simplefilter('ignore')
MODE = sys.argv[sys.argv.index('--mode') + 1] if '--mode' in sys.argv else 'today'
JUNK = sys.argv[sys.argv.index('--junk') + 1] if '--junk' in sys.argv else 'finite'
VERBOSE = '-v' in sys.argv
PV = getattr(t3toolbox, 'PackedVectors', None) or getattr(ut3, 'PackedVectors', None)
J = {'finite': 1e3, 'inf': np.inf, 'nan': np.nan}[JUNK]
SHAPE, TUCKER, TT = (4, 5, 6), (2, 3, 2), (1, 2, 2, 1)
TOL = 1e-10
results = []


def junk_pad(vs, N):
    '''packed, every padded slot (the edge beyond N_i) junk'''
    lead = np.shape(vs[0])[:-1]
    out = np.full((len(vs),) + lead + (N,), J)
    for i, v in enumerate(vs):
        out[i, ..., :v.shape[-1]] = v
    return out


def wrap(arr):
    return PV(arr, SHAPE) if MODE == 'k4' else arr


def unwrap(out, what):
    if MODE == 'k4' and what == 'probe-type':
        assert isinstance(out, PV) and out.mode_sizes == SHAPE, 'not a PackedVectors of the mode sizes: %r' % (out,)
        return np.asarray(out.array)
    return out


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / (1e-300 + max(1.0, float(np.max(np.abs(b))))))


def modes_of(packed):
    return [packed[i, ..., :n] for i, n in enumerate(SHAPE)]


def pad_zero(packed):
    return all(not np.any(packed[i, ..., n:]) for i, n in enumerate(SHAPE))


def core_blocks(gB, gG, x):
    '''the real blocks of supercore-shaped arrays (d,)+lead+(n,N) / (r,n,r), per core, against x's ranks'''
    n, r = x.tucker_ranks, x.tt_ranks
    B = [gB[i, ..., :n[i], :SHAPE[i]] for i in range(3)]
    G = [gG[i, ..., :r[i], :n[i], :r[i + 1]] for i in range(3)]
    zero = True
    for i in range(3):
        m = np.zeros(gB.shape[-2:], bool); m[:n[i], :SHAPE[i]] = True
        zero &= not np.any(gB[i][..., ~m])
        m = np.zeros(gG.shape[-3:], bool); m[:r[i], :n[i], :r[i + 1]] = True
        zero &= not np.any(gG[i][..., ~m])
    return B, G, zero


def record(name, fn, compare):
    try:
        out = fn()
        errs = compare(out)
        results.append((name, 'ok', errs))
    except Exception as e:                       # noqa: BLE001
        results.append((name, 'RAISE', '%s: %s' % (type(e).__name__, str(e)[:120])))


np.random.seed(0)
x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT)
ux_clean = ut3.UniformTuckerTensorTrain.from_t3(x, N=7)          # N above every width
N = ux_clean.N
tkm, ttm = ux_clean.masks.data
modem = np.arange(N) < np.array(SHAPE)[:, None]
coremask = tkm[..., :, None] & modem[:, None, :]
ttmask = ttm[:-1][..., :, None, None] & tkm[..., None, :, None] & ttm[1:][..., None, None, :]
cj = 1e3                                                          # cores: finite junk only (the contract)
ux = ut3.UniformTuckerTensorTrain(np.where(coremask, ux_clean.tucker_supercore, cj),
                                  np.where(ttmask, ux_clean.tt_supercore, cj), ux_clean.shape, ux_clean.masks)
X = x.to_dense()
ww = tuple(np.random.randn(3, n) for n in SHAPE)
cc = tuple(np.random.randn(3, n) for n in SHAPE)
ca = np.random.randn(3)
idx = np.stack([np.random.randint(0, n, 3) for n in SHAPE])
d_x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT)
d_u = ut3.UniformTuckerTensorTrain.from_t3(d_x, N=N)
dirs_u = (np.where(coremask, d_u.tucker_supercore, cj), np.where(ttmask, d_u.tt_supercore, cj))
dirs_r = d_x.data
WW, CC = wrap(junk_pad(ww, N)), wrap(junk_pad(cc, N))


def dense_probe(T, w):
    return [np.einsum('abc,wb,wc->wa', T, w[1], w[2]), np.einsum('abc,wa,wc->wb', T, w[0], w[2]),
            np.einsum('abc,wa,wb->wc', T, w[0], w[1])]


def cmp_probe(ragged, dense):
    def c(out):
        a = unwrap(out, 'probe-type')
        return (max(rel(m, r) for m, r in zip(modes_of(a), ragged)), max(rel(m, r) for m, r in zip(modes_of(a), dense)),
                pad_zero(a))
    return c


def cmp_scalar(ragged, dense):
    return lambda out: (rel(out, ragged), rel(out, dense), True)


def cmp_blocks(ragged_pair):
    def c(out):
        B, G, zero = core_blocks(np.asarray(out[0]), np.asarray(out[1]), x)
        e = max([rel(a, b) for a, b in zip(B, ragged_pair[0])] + [rel(a, b) for a, b in zip(G, ragged_pair[1])])
        return (e, float('nan'), zero)
    return c


# ---- the point
record('UT3.probe', lambda: ux.probe(WW), cmp_probe(x.probe(ww), dense_probe(X, ww)))
record('UT3.apply', lambda: ux.apply(WW), cmp_scalar(x.apply(ww), np.einsum('abc,wa,wb,wc->w', X, *ww)))
record('UT3.entries', lambda: ux.entries(idx), cmp_scalar(x.entries(tuple(idx)), X[tuple(idx)]))
dX = sum(np.einsum('abc->abc', np.zeros_like(X)) for _ in ())        # placeholder: tangents compare with ragged
record('UT3.probe_corewise_tangent', lambda: ux.probe_corewise_tangent(WW, dirs_u),
       cmp_probe(x.probe_corewise_tangent(ww, dirs_r), x.probe_corewise_tangent(ww, dirs_r)))
record('UT3.apply_corewise_tangent', lambda: ux.apply_corewise_tangent(WW, dirs_u),
       cmp_scalar(x.apply_corewise_tangent(ww, dirs_r), x.apply_corewise_tangent(ww, dirs_r)))
record('UT3.entries_corewise_tangent', lambda: ux.entries_corewise_tangent(idx, dirs_u),
       cmp_scalar(x.entries_corewise_tangent(tuple(idx), dirs_r), x.entries_corewise_tangent(tuple(idx), dirs_r)))
record('UT3.probe_corewise_transpose', lambda: ux.probe_corewise_transpose(WW, CC),
       cmp_blocks(x.probe_corewise_transpose(ww, cc)))
record('UT3.apply_corewise_transpose', lambda: ux.apply_corewise_transpose(WW, ca),
       cmp_blocks(x.apply_corewise_transpose(ww, ca)))
record('UT3.entries_corewise_transpose', lambda: ux.entries_corewise_transpose(idx, ca),
       cmp_blocks(x.entries_corewise_transpose(tuple(idx), ca)))
record('UT3.probe_corewise_hessian', lambda: ux.probe_corewise_hessian(WW, CC, dirs_u),
       cmp_blocks(x.probe_corewise_hessian(ww, cc, dirs_r)))
record('UT3.apply_corewise_hessian', lambda: ux.apply_corewise_hessian(WW, ca, dirs_u),
       cmp_blocks(x.apply_corewise_hessian(ww, ca, dirs_r)))
record('UT3.entries_corewise_hessian', lambda: ux.entries_corewise_hessian(idx, ca, dirs_u),
       cmp_blocks(x.entries_corewise_hessian(tuple(idx), ca, dirs_r)))
# ---- a frame stack C = (2,): the forward probe and apply
xs = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT, stack_shape=(2,))
uxs = ut3.UniformTuckerTensorTrain.from_t3(xs, N=N)
Xs = xs.to_dense()
record('UT3.probe C=(2,)', lambda: uxs.probe(WW),
       cmp_probe(xs.probe(ww), [np.einsum('sabc,wb,wc->wsa', Xs, ww[1], ww[2]),
                                np.einsum('sabc,wa,wc->wsb', Xs, ww[0], ww[2]),
                                np.einsum('sabc,wa,wb->wsc', Xs, ww[0], ww[1])]))
record('UT3.apply C=(2,)', lambda: uxs.apply(WW), cmp_scalar(xs.apply(ww), np.einsum('sabc,wa,wb,wc->ws', Xs, *ww)))
# ---- the tangent
frame = ut3m.UNIFORM_MANIFOLD.frame(ux_clean)
v = ut3m.UNIFORM_MANIFOLD.randn(frame)
rv = v.to_t3tangent()
V = v.to_dense()
record('UT3Tangent.probe', lambda: v.probe(WW), cmp_probe(rv.probe(ww), dense_probe(V, ww)))
record('UT3Tangent.apply', lambda: v.apply(WW), cmp_scalar(rv.apply(ww), np.einsum('abc,wa,wb,wc->w', V, *ww)))
record('UT3Tangent.entries', lambda: v.entries(idx), cmp_scalar(rv.entries(tuple(idx)), V[tuple(idx)]))


def cmp_tangent(ragged_tangent):
    dense = ragged_tangent.to_dense()
    return lambda out: (rel(out.to_dense(), dense), float('nan'),
                        all(np.all(np.isfinite(np.asarray(a))) for a in out.variations.supercores))


record('UT3Tangent.probe_transpose', lambda: ut3m.UT3Tangent.probe_transpose(frame, WW, CC),
       cmp_tangent(t3m.T3Tangent.probe_transpose(rv.frame, ww, cc)))
record('UT3Tangent.apply_transpose', lambda: ut3m.UT3Tangent.apply_transpose(frame, WW, ca),
       cmp_tangent(t3m.T3Tangent.apply_transpose(rv.frame, ww, ca)))
record('UT3Tangent.entries_transpose', lambda: ut3m.UT3Tangent.entries_transpose(frame, idx, ca),
       cmp_tangent(t3m.T3Tangent.entries_transpose(rv.frame, tuple(idx), ca)))
# ---- unscale_coordinates: scales packed with junk padding
scales = tuple(10.0 ** np.random.randn(n) for n in SHAPE)
record('UT3.unscale_coordinates', lambda: ux_clean.unscale_coordinates(wrap(junk_pad(scales, N))),
       lambda out: (rel(out.to_dense(), x.unscale_coordinates(scales).to_dense()), float('nan'),
                    bool(np.all(np.isfinite(out.tucker_supercore)))))

bad = 0
print('mode %s, junk %s (%r) in the data padding, finite junk (1e3) in the cores\' padding; N = %d' % (MODE, JUNK, J, N))
for name, status, errs in results:
    if status != 'ok':
        bad += 1
        print('RAISE %-34s %s' % (name, errs))
        continue
    e_r, e_d, zero = errs
    ok = e_r <= TOL and (np.isnan(e_d) or e_d <= 1e-9) and zero
    bad += not ok
    if VERBOSE or not ok:
        print('%-5s %-34s vs ragged %.1e  vs dense %s  padding zero/finite %s'
              % ('ok' if ok else 'FAIL', name, e_r, 'n/a' if np.isnan(e_d) else '%.1e' % e_d, zero))
print('rows %d, failing %d' % (len(results), bad))
