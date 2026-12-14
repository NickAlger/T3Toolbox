#!/usr/bin/env python3
"""What a user of 2026.5.0 meets on the uniform layer: each released call form, run on a tree, its outcome printed.

    PYTHONPATH=<tree> python -B released_rows.py [--new]

Run on ``git archive v2026.5.0``, on the tree K4 starts from, and on K4's prototype (``--new`` adds the rows of the
new call forms, which only the prototype has). Each row prints ``OK <what came back>; <its check against the dense
tensor>`` or ``<Exception>: <its message, first 160 characters>``. The dense checks use ``np.einsum`` on
``x.to_dense()`` only (no library sampling function is the reference).
"""
import sys
import warnings

import numpy as np

warnings.simplefilter('ignore')
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.uniform_manifold as ut3m

NEW = '--new' in sys.argv
REL = hasattr(ut3.UniformTuckerTensorTrain, 'probe_derivatives')   # 2026.5.0: the transposes took c first
np.random.seed(0)
shape = (4, 5, 6)
x = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1))
ux = ut3.UniformTuckerTensorTrain.from_t3(x)
X = x.to_dense()
W = 3
ww = [np.random.randn(W, N) for N in shape]
packed = np.zeros((3, W, 6))
for i, w in enumerate(ww):
    packed[i, :, :w.shape[-1]] = w
probe_ref = [np.einsum('wijk,wj,wk->wi', np.broadcast_to(X, (W,) + X.shape), ww[1], ww[2]),
             np.einsum('wijk,wi,wk->wj', np.broadcast_to(X, (W,) + X.shape), ww[0], ww[2]),
             np.einsum('wijk,wi,wj->wk', np.broadcast_to(X, (W,) + X.shape), ww[0], ww[1])]
apply_ref = np.einsum('ijk,wi,wj,wk->w', X, *ww)
rows_idx = np.array([[3, 0], [1, 4], [2, 5]])
entries_ref = np.array([X[3, 1, 2], X[0, 4, 5]])


def describe(v):
    if isinstance(v, (tuple, list)):
        return '%s of %d: %s' % (type(v).__name__, len(v), [tuple(np.shape(a)) for a in v])
    if hasattr(v, 'mode_sizes'):
        return 'PackedVectors %s mode_sizes=%s' % (tuple(v.array.shape), v.mode_sizes)
    return '%s %s' % (type(v).__name__, tuple(np.shape(v)))


def as_modes(v):
    if hasattr(v, 'unpack'):
        return list(v.unpack())
    if isinstance(v, (tuple, list)):
        return [np.asarray(a) for a in v]
    return [np.asarray(v)[i, ..., :N] for i, N in enumerate(shape)]


def row(name, f, check=None):
    try:
        v = f()
        msg = 'OK %s' % describe(v)
        if check is not None:
            msg += '; matches dense: %s' % bool(check(v))
    except Exception as e:      # noqa: the outcome is the record
        msg = '%s: %s' % (type(e).__name__, str(e).replace('\n', ' ')[:160])
    print('%-58s %s' % (name, msg))


probe_ok = lambda v: all(np.allclose(a, b) for a, b in zip(as_modes(v), probe_ref))
row('ux.probe(ww list, ragged)', lambda: ux.probe(ww), probe_ok)
row('ux.probe(tuple(ww))', lambda: ux.probe(tuple(ww)), probe_ok)
row('ux.probe(packed array (d,)+W+(N,))', lambda: ux.probe(packed), probe_ok)
row('ux.apply(ww list)', lambda: ux.apply(ww), lambda v: np.allclose(v, apply_ref))
row('ux.apply(packed array)', lambda: ux.apply(packed), lambda v: np.allclose(v, apply_ref))
row('ux.entries((3, 1, 2))', lambda: ux.entries((3, 1, 2)), lambda v: np.allclose(v, X[3, 1, 2]))
row('ux.entries([3, 1, 2])', lambda: ux.entries([3, 1, 2]), lambda v: np.allclose(v, X[3, 1, 2]))
row('ux.entries(np.array([3, 1, 2]))', lambda: ux.entries(np.array([3, 1, 2])), lambda v: np.allclose(v, X[3, 1, 2]))
row('ux.entries(rows: (d,)+W array)', lambda: ux.entries(rows_idx), lambda v: np.allclose(v, entries_ref))
row('ux.entries(nested list (d,)+W)', lambda: ux.entries(rows_idx.tolist()), lambda v: np.allclose(v, entries_ref))
row('ux.entries(tuple of d arrays)', lambda: ux.entries(tuple(rows_idx)), lambda v: np.allclose(v, entries_ref))
row('ux.entries((True, 0, 1))', lambda: ux.entries((True, 0, 1)), lambda v: np.allclose(v, X[1, 0, 1]))
row('ux.entries(np.array([True, 0, 1])) (numpy: int64)', lambda: ux.entries(np.array([True, 0, 1])),
    lambda v: np.allclose(v, X[1, 0, 1]))
c_apply = np.random.randn(W)
row('ux.apply_corewise_transpose(ww list, c)', lambda: ux.apply_corewise_transpose(c_apply, ww) if REL else ux.apply_corewise_transpose(ww, c_apply),
    lambda v: v[0].shape == ux.tucker_supercore.shape)
row('ux.apply_corewise_transpose(packed, c)', lambda: ux.apply_corewise_transpose(c_apply, packed) if REL else ux.apply_corewise_transpose(packed, c_apply),
    lambda v: v[0].shape == ux.tucker_supercore.shape)
row('ux.entries_corewise_transpose(rows, c)', lambda: ux.entries_corewise_transpose(np.ones(2), rows_idx) if REL else ux.entries_corewise_transpose(rows_idx, np.ones(2)),
    lambda v: v[0].shape == ux.tucker_supercore.shape)
row('ux.entries_corewise_transpose(tuple, c)', lambda: ux.entries_corewise_transpose(np.ones(2), tuple(rows_idx)) if REL else ux.entries_corewise_transpose(tuple(rows_idx), np.ones(2)),
    lambda v: v[0].shape == ux.tucker_supercore.shape)
c_probe = [np.random.randn(W, N) for N in shape]
c_packed = np.zeros((3, W, 6))
for i, c in enumerate(c_probe):
    c_packed[i, :, :c.shape[-1]] = c
row('ux.probe_corewise_transpose(ww list, c list)', lambda: ux.probe_corewise_transpose(c_probe, ww) if REL else ux.probe_corewise_transpose(ww, c_probe),
    lambda v: v[0].shape == ux.tucker_supercore.shape)
row('ux.probe_corewise_transpose(packed, c packed)', lambda: ux.probe_corewise_transpose(c_packed, packed) if REL else ux.probe_corewise_transpose(packed, c_packed),
    lambda v: v[0].shape == ux.tucker_supercore.shape)
row('ux.probe_corewise_transpose(ww list, c packed) (mixed)', lambda: ux.probe_corewise_transpose(c_packed, ww) if REL else ux.probe_corewise_transpose(ww, c_packed),
    lambda v: v[0].shape == ux.tucker_supercore.shape)
row('ux.probe_corewise_transpose(packed, c list) (mixed)', lambda: ux.probe_corewise_transpose(c_probe, packed) if REL else ux.probe_corewise_transpose(packed, c_probe),
    lambda v: v[0].shape == ux.tucker_supercore.shape)

frame = ut3m.UNIFORM_MANIFOLD.frame(ux)
v = ut3m.UNIFORM_COREWISE.randn(frame)
V = v.to_dense()
vprobe_ref = [np.einsum('ijk,wj,wk->wi', V, ww[1], ww[2]), np.einsum('ijk,wi,wk->wj', V, ww[0], ww[2]),
              np.einsum('ijk,wi,wj->wk', V, ww[0], ww[1])]
vprobe_ok = lambda r: all(np.allclose(a, b) for a, b in zip(as_modes(r), vprobe_ref))
row('v.probe(ww list) (UT3Tangent)', lambda: v.probe(ww), vprobe_ok)
row('v.probe(packed array)', lambda: v.probe(packed), vprobe_ok)
row('v.apply(ww list)', lambda: v.apply(ww), lambda r: np.allclose(r, np.einsum('ijk,wi,wj,wk->w', V, *ww)))
row('v.entries(rows)', lambda: v.entries(rows_idx), lambda r: np.allclose(r, [V[3, 1, 2], V[0, 4, 5]]))
row('v.entries((3, 1, 2))', lambda: v.entries((3, 1, 2)), lambda r: np.allclose(r, V[3, 1, 2]))
row('UT3Tangent.probe_transpose(frame, ww list, c list)', lambda: ut3m.UT3Tangent.probe_transpose(c_probe, ww, frame) if REL else ut3m.UT3Tangent.probe_transpose(frame, ww, c_probe),
    lambda r: type(r).__name__ == 'UT3Tangent')
row('UT3Tangent.probe_transpose(frame, packed, c packed)',
    lambda: ut3m.UT3Tangent.probe_transpose(c_packed, packed, frame) if REL else ut3m.UT3Tangent.probe_transpose(frame, packed, c_packed), lambda r: type(r).__name__ == 'UT3Tangent')
row('UT3Tangent.apply_transpose(frame, ww list, c)', lambda: ut3m.UT3Tangent.apply_transpose(c_apply, ww, frame) if REL else ut3m.UT3Tangent.apply_transpose(frame, ww, c_apply),
    lambda r: type(r).__name__ == 'UT3Tangent')
row('UT3Tangent.entries_transpose(frame, rows, c)',
    lambda: ut3m.UT3Tangent.entries_transpose(np.ones(2), rows_idx, frame) if REL else ut3m.UT3Tangent.entries_transpose(frame, rows_idx, np.ones(2)), lambda r: type(r).__name__ == 'UT3Tangent')

if NEW:
    from t3toolbox import PackedVectors
    pv, cp = PackedVectors.pack(ww), PackedVectors.pack(c_probe)
    row('NEW ux.probe(PackedVectors)', lambda: ux.probe(pv), probe_ok)
    row('NEW ux.apply(PackedVectors)', lambda: ux.apply(pv), lambda r: np.allclose(r, apply_ref))
    row('NEW ux.probe_corewise_transpose(pv, cp)', lambda: ux.probe_corewise_transpose(pv, cp),
        lambda r: r[0].shape == ux.tucker_supercore.shape)
    row('NEW v.probe(PackedVectors)', lambda: v.probe(pv), vprobe_ok)
    row('NEW UT3Tangent.probe_transpose(frame, pv, cp)', lambda: ut3m.UT3Tangent.probe_transpose(frame, pv, cp),
        lambda r: type(r).__name__ == 'UT3Tangent')
    row('NEW ux.probe(PackedVectors of N=8)', lambda: ux.probe(PackedVectors.pack(ww, N=8)), probe_ok)
    ux8 = ut3.UniformTuckerTensorTrain.from_t3(x, N=8)
    row('NEW ux8.probe(PackedVectors.pack(ww, N=8))', lambda: ux8.probe(PackedVectors.pack(ww, N=8)), probe_ok)
