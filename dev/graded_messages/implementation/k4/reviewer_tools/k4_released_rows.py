"""K4 reviewer: what a user of the uniform layer meets, entry point by form, on whatever library is on PYTHONPATH.

    PYTHONPATH=<tree> python -B k4_released_rows.py LABEL [--json OUT]

Run it on `git archive v2026.5.0 t3toolbox` and on the tree; the two tables side by side are the released rows K4 is
held to. Every row is one call: an entry point of the uniform frontend (the six sampling methods of
UniformTuckerTensorTrain and of UT3Tangent that 2026.5.0 has, called by keyword so that both argument orders work;
the old call form of newton_cg on a uniform start) given one form of its per-mode argument. Its outcome:

  OK          accepted, the value right: forward against a dense einsum of to_dense(); a corewise transpose against
              a central difference of <c, z> along a random direction (dense); a tangent transpose by the adjoint
              identity <c, v.probe(ww)> = <probe_transpose(c), v>; an old-form fit against the same fit with the
              ragged arguments (its losses)
  WRONG       accepted, the value wrong: a SILENT REINTERPRETATION
  RAISE       refused (exception type, the message's start)
The output's form is shown (tuple / array / PackedVectors). Forms: `tuple`, `list` (ragged); `packed` (one array at the
point's N); `packedN+2` (padded wider than the point's N); `packed-widths` (packed from other mode sizes (6, 5, 4) at
the same N: the case only the widths can catch); `PV` / `PV-widths` (a PackedVectors, where the tree has the class);
for the index: `tuple`, `ints` (a tuple of ints), `list`, `lists`, `array` ((d,)+W, the 2026.5.0 form), `bool-mix`.
"""
import inspect
import json
import sys
import traceback

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.uniform_manifold as ut3m
import t3toolbox.optimizers as optimizers

try:
    from t3toolbox import PackedVectors
except ImportError:
    PackedVectors = getattr(ut3, 'PackedVectors', None)

LABEL = sys.argv[1] if len(sys.argv) > 1 else 'tree'
SHAPE, TUCKER, TT = (4, 5, 6), (2, 3, 2), (1, 2, 2, 1)
W = 3
rows = []


def pad(vs, N, len_P=0):
    lead = np.broadcast_shapes(*[np.shape(v)[:-1] for v in vs])
    return np.stack([np.concatenate([np.broadcast_to(v, lead + v.shape[-1:]),
                                     np.zeros(lead + (N - v.shape[-1],))], axis=-1) for v in vs])


def form_of_output(out):
    if PackedVectors is not None and isinstance(out, PackedVectors):
        return 'PackedVectors'
    if isinstance(out, (tuple, list)):
        if len(out) == 2 and all(hasattr(o, 'ndim') and o.ndim >= 3 for o in out):
            return 'blocks'
        return 'tuple'
    if hasattr(out, 'frame'):
        return 'UT3Tangent'
    return 'array' + str(tuple(np.shape(out)))


def real_modes(out, sizes):
    '''the d real arrays of a probe-type output, whatever its form; and whether the padding is zero.'''
    if PackedVectors is not None and isinstance(out, PackedVectors):
        out = out.array
    if isinstance(out, (tuple, list)):
        return [np.asarray(o) for o in out], True
    out = np.asarray(out)
    return [out[i, ..., :n] for i, n in enumerate(sizes)], all(not np.any(out[i, ..., n:])
                                                                for i, n in enumerate(sizes))


def record(entry, form, fn, check):
    try:
        out = fn()
    except Exception as e:
        rows.append(dict(entry=entry, form=form, outcome='RAISE', detail='%s: %s' % (type(e).__name__,
                                                                                   str(e)[:110].replace('\n', ' '))))
        return
    try:
        ok, note = check(out)
    except Exception as e:
        ok, note = False, 'check failed: %s %s' % (type(e).__name__, str(e)[:80])
    rows.append(dict(entry=entry, form=form, outcome='OK' if ok else 'WRONG', detail=form_of_output(out)
                     + ('' if not note else ' ' + note)))


def call(fn, **named):
    '''by keyword: the parameter names of 2026.5.0 and of the tree both map here.'''
    kw = {}
    for p in inspect.signature(fn).parameters:
        if p in ('ww', 'vecs', 'index', 'scales'):
            kw[p] = named['sample']
        elif p in ('c', 'ztildes', 'ztilde', 'r', 'residual'):
            kw[p] = named['c']
        elif p == 'frame':
            kw[p] = named['frame']
        elif p in ('sum_over_probes', 'sum_over_samples'):
            kw[p] = True
    return fn(**kw)


np.random.seed(0)
x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT)
X = x.to_dense()
ux = ut3.UniformTuckerTensorTrain.from_t3(x)
N = ux.N
ww = tuple(np.random.randn(W, n) for n in SHAPE)
ww_w = tuple(np.random.randn(W, n) for n in (6, 5, 4))           # other mode sizes, same N
cc = tuple(np.random.randn(W, n) for n in SHAPE)                 # probe c: W + (Ni,)
ca = np.random.randn(W)                                           # apply / entries c: W
index_t = (np.array([0, 3, 1]), np.array([4, 1, 2]), np.array([5, 0, 3]))
samples = {'tuple': ww, 'list': list(ww), 'packed': pad(ww, N), 'packedN+2': pad(ww, N + 2),
           'packed-widths': pad(ww_w, N)}
cs = {'tuple': cc, 'list': list(cc), 'packed': pad(cc, N), 'packedN+2': pad(cc, N + 2),
      'packed-widths': pad(tuple(np.random.randn(W, n) for n in (6, 5, 4)), N)}
if PackedVectors is not None:
    samples['PV'] = PackedVectors.pack(ww)
    samples['PV-widths'] = PackedVectors.pack(ww_w)
    cs['PV'] = PackedVectors.pack(cc)
    cs['PV-widths'] = PackedVectors.pack(tuple(np.random.randn(W, n) for n in (6, 5, 4)))
indices = {'tuple': index_t, 'ints': (1, 2, 3), 'list': [1, 2, 3], 'lists': [list(m) for m in index_t],
           'array': np.stack(index_t), 'bool-mix': (True, 0, 1)}


def probe_truth(T, w):
    return [np.einsum('abc,wb,wc->wa', T, w[1], w[2]), np.einsum('abc,wa,wc->wb', T, w[0], w[2]),
            np.einsum('abc,wa,wb->wc', T, w[0], w[1])]


def entries_truth(T, idx):
    idx = tuple(np.asarray(m) for m in (idx if isinstance(idx, (tuple, list)) and not isinstance(idx[0], bool)
                                        else idx))
    return T[idx]


def check_probe(T):
    truth = probe_truth(T, ww)

    def check(out):
        modes, zero = real_modes(out, SHAPE)
        ok = all(np.allclose(a, b) for a, b in zip(modes, truth))
        return ok and zero, '' if zero else 'NONZERO PADDING'
    return check


def check_apply(T):
    truth = np.einsum('abc,wa,wb,wc->w', T, *ww)
    return lambda out: (np.allclose(out, truth), '')


def check_entries(T, idx):
    if isinstance(idx, tuple) and idx and isinstance(idx[0], bool):
        truth = T[1, 0, 1]                      # what 2026.5.0 read: the bool as 1
        return lambda out: (np.allclose(out, truth), '(the bool read as 1)')
    if isinstance(idx, np.ndarray):
        truth = T[tuple(idx)]
    elif isinstance(idx, (tuple, list)) and np.ndim(idx[0]) == 0:
        truth = T[tuple(int(i) for i in idx)]
    else:
        truth = T[tuple(np.asarray(m) for m in idx)]
    return lambda out: (np.allclose(out, truth), '')


# ------------------------------------------------------------------ UniformTuckerTensorTrain, forward
for form, s in samples.items():
    record('UT3.probe', form, lambda s=s: call(ux.probe, sample=s), check_probe(X))
    record('UT3.apply', form, lambda s=s: call(ux.apply, sample=s), check_apply(X))
for form, idx in indices.items():
    record('UT3.entries', form, lambda idx=idx: call(ux.entries, sample=idx), check_entries(X, idx))

# ------------------------------------------------------------------ corewise transposes, by a dense difference
np.random.seed(1)
udir = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT))   # zero padding


def dense_at(t):
    return ut3.UniformTuckerTensorTrain(ux.tucker_supercore + t * udir.tucker_supercore,
                                        ux.tt_supercore + t * udir.tt_supercore, ux.shape, ux.masks).to_dense()


def directional(pairing):
    h = 1e-4
    return (pairing(dense_at(h)) - pairing(dense_at(-h))) / (2 * h)


def check_grad(pairing):
    expect = directional(pairing)

    def check(out):
        gB, gG = out
        got = float(np.sum(gB * udir.tucker_supercore) + np.sum(gG * udir.tt_supercore))
        return abs(got - expect) <= 1e-6 * (1 + abs(expect)), ''
    return check


def probe_pair(T):
    return sum(float(np.sum(c * z)) for c, z in zip(cc, probe_truth(T, ww)))


for form in samples:
    record('UT3.probe_corewise_transpose', form + ' / c ' + form,
           lambda form=form: call(ux.probe_corewise_transpose, sample=samples[form], c=cs[form]),
           check_grad(probe_pair))
record('UT3.probe_corewise_transpose', 'tuple / c packed',
       lambda: call(ux.probe_corewise_transpose, sample=ww, c=cs['packed']), check_grad(probe_pair))
record('UT3.probe_corewise_transpose', 'packed / c tuple',
       lambda: call(ux.probe_corewise_transpose, sample=samples['packed'], c=cc), check_grad(probe_pair))
for form, s in samples.items():
    record('UT3.apply_corewise_transpose', form, lambda s=s: call(ux.apply_corewise_transpose, sample=s, c=ca),
           check_grad(lambda T: float(np.sum(ca * np.einsum('abc,wa,wb,wc->w', T, *ww)))))
for form in ('tuple', 'array', 'lists'):
    idx = indices[form]
    record('UT3.entries_corewise_transpose', form,
           lambda idx=idx: call(ux.entries_corewise_transpose, sample=idx, c=ca),
           check_grad(lambda T: float(np.sum(ca * T[index_t]))))

# ------------------------------------------------------------------ UT3Tangent
frame = ut3m.UNIFORM_MANIFOLD.frame(ux)
v = ut3m.UNIFORM_MANIFOLD.randn(frame)
V = v.to_dense()
for form, s in samples.items():
    record('UT3Tangent.probe', form, lambda s=s: call(v.probe, sample=s), check_probe(V))
    record('UT3Tangent.apply', form, lambda s=s: call(v.apply, sample=s), check_apply(V))
for form, idx in indices.items():
    record('UT3Tangent.entries', form, lambda idx=idx: call(v.entries, sample=idx), check_entries(V, idx))


def check_adjoint(lhs):
    return lambda out: (abs(float(out.corewise_inner(v)) - lhs) <= 1e-8 * (1 + abs(lhs)), '')


lhs_probe = sum(float(np.sum(c * z)) for c, z in zip(cc, probe_truth(V, ww)))
for form in samples:
    record('UT3Tangent.probe_transpose', form + ' / c ' + form,
           lambda form=form: call(ut3m.UT3Tangent.probe_transpose, sample=samples[form], c=cs[form], frame=frame),
           check_adjoint(lhs_probe))
lhs_apply = float(np.sum(ca * np.einsum('abc,wa,wb,wc->w', V, *ww)))
for form, s in samples.items():
    record('UT3Tangent.apply_transpose', form,
           lambda s=s: call(ut3m.UT3Tangent.apply_transpose, sample=s, c=ca, frame=frame), check_adjoint(lhs_apply))
lhs_entries = float(np.sum(ca * V[index_t]))
for form in ('tuple', 'array', 'lists'):
    idx = indices[form]
    record('UT3Tangent.entries_transpose', form,
           lambda idx=idx: call(ut3m.UT3Tangent.entries_transpose, sample=idx, c=ca, frame=frame),
           check_adjoint(lhs_entries))

# ------------------------------------------------------------------ the old call form on a uniform start
np.random.seed(2)
target = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT)
T_ = target.to_dense()
x0 = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT))
wt = tuple(np.random.randn(40, n) for n in SHAPE)
yp = tuple(probe_truth(T_, wt))
ya = np.einsum('abc,wa,wb,wc->w', T_, *wt)
it = tuple(np.random.randint(0, n, size=60) for n in SHAPE)
ye = T_[it]


def fit(kind, sample, data, start=x0, **kw):
    _, stats = optimizers.newton_cg(ut3m.UNIFORM_MANIFOLD if isinstance(start, ut3.UniformTuckerTensorTrain)
                                    else __import__('t3toolbox.manifold', fromlist=['x']).MANIFOLD,
                                    kind, sample, data, start, max_newton=3, **kw)
    return np.asarray(stats['losses'])


refs = {}
for kind, s, y in (('probe', wt, yp), ('apply', wt, ya), ('entries', np.stack(it), ye)):
    try:
        refs[kind] = fit(kind, s, y)
    except Exception as e:
        refs[kind] = None
        rows.append(dict(entry='old newton_cg %s' % kind, form='REFERENCE', outcome='RAISE',
                         detail='%s: %s' % (type(e).__name__, str(e)[:100])))


def check_fit(kind):
    return lambda losses: (refs[kind] is not None and losses.shape == refs[kind].shape
                           and np.allclose(losses, refs[kind], rtol=1e-9, atol=1e-14), '')


for kind, form, s, y in (('probe', 'tuple / y tuple', wt, yp), ('probe', 'packed / y tuple', pad(wt, N), yp),
                         ('probe', 'tuple / y packed', wt, pad(yp, N)),
                         ('probe', 'packed / y packed', pad(wt, N), pad(yp, N)),
                         ('probe', 'packedN+2 / y packedN+2', pad(wt, N + 2), pad(yp, N + 2)),
                         ('apply', 'tuple', wt, ya), ('apply', 'packed', pad(wt, N), ya),
                         ('apply', 'packedN+2', pad(wt, N + 2), ya),
                         ('entries', 'array', np.stack(it), ye), ('entries', 'tuple', it, ye),
                         ('entries', 'lists', [list(m) for m in it], ye)):
    record('old newton_cg %s (uniform x0)' % kind, form, lambda kind=kind, s=s, y=y: fit(kind, s, y),
           check_fit(kind))
record('old newton_cg probe_derivatives (uniform x0)', 'packed (ww, pp) / y packed',
       lambda: fit('probe_derivatives', (pad(wt, N), pad(wt, N)), pad([np.stack([a, a]) for a in yp], N), order=1),
       lambda out: (True, 'ran'))
record('old newton_cg probe_derivatives (uniform x0)', 'tuple (ww, pp) / y tuple',
       lambda: fit('probe_derivatives', (wt, wt), [np.stack([a, a]) for a in yp], order=1), lambda out: (True, 'ran'))

# ------------------------------------------------------------------ report
width = max(len(r['entry']) for r in rows)
print('%s: %d rows' % (LABEL, len(rows)))
for r in rows:
    print('%-*s  %-28s %-6s %s' % (width, r['entry'], r['form'], r['outcome'], r['detail']))
print('WRONG rows (silent):', sum(r['outcome'] == 'WRONG' for r in rows))
if '--json' in sys.argv:
    json.dump(rows, open(sys.argv[sys.argv.index('--json') + 1], 'w'), indent=0)
