#!/usr/bin/env python3
"""What a user of 2026.5.0 meets on the uniform BACKEND: each released function and call form, run on a tree, its
outcome printed (K4's `released_rows.py` is the frontend's).

    PYTHONPATH=<tree> python -B released_rows.py

Run on `git archive v2026.5.0` (the released argument orders: `ut3_probe(ww, data)`, the transposes `c` first), on
the tree K5 starts from and on K5's prototype (today's orders). Each row prints `OK <what came back>; <check>` or
`<Exception>: <message, first 150 characters>`. The checks use `np.einsum` on `x.to_dense()` only. Rows B23, B24
(the part R closer): the released silent wrong answer of a ragged sample's widths, and what stays a precondition.
"""
import warnings

import numpy as np

warnings.simplefilter('ignore')
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.uniform_manifold as ut3m
import t3toolbox.backend.ut3_sampling as us
import t3toolbox.backend.utv_sampling as uv
import t3toolbox.backend.ut3_operations as uo
import t3toolbox.backend.uniform_fitting as uf

REL = hasattr(us, 'ut3_probe_derivatives')
np.random.seed(0)
shape, N, W = (4, 5, 6), 6, 3
x = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1))
ux = ut3.UniformTuckerTensorTrain.from_t3(x)
X = x.to_dense()
ww = [np.random.randn(W, n) for n in shape]
cc = [np.random.randn(W, n) for n in shape]
packed = np.zeros((3, W, N))
cpk = np.zeros((3, W, N))
for i in range(3):
    packed[i, :, :shape[i]] = ww[i]
    cpk[i, :, :shape[i]] = cc[i]
XW = np.broadcast_to(X, (W,) + X.shape)
probe_ref = [np.einsum('wijk,wj,wk->wi', XW, ww[1], ww[2]), np.einsum('wijk,wi,wk->wj', XW, ww[0], ww[2]),
             np.einsum('wijk,wi,wj->wk', XW, ww[0], ww[1])]
apply_ref = np.einsum('ijk,wi,wj,wk->w', X, *ww)
idx = np.array([[3, 0], [1, 4], [2, 5]])
entries_ref = np.array([X[3, 1, 2], X[0, 4, 5]])
# <c, probe(x)> = sum_w sum_i <c_i, z_i>: its gradient's pairing with x itself is the same number (multilinear: d * it)
pair_probe = sum(float(np.sum(c * z)) for c, z in zip(cc, probe_ref))
frame = ut3m.UNIFORM_MANIFOLD.frame(ux)
tangent = ut3m.UNIFORM_MANIFOLD.randn(frame)
vdata = tangent.variations.data
Tdense = tangent.to_ut3().to_dense() if hasattr(tangent, 'to_ut3') else None


def describe(v):
    if isinstance(v, (tuple, list)):
        return '%s of %d: %s' % (type(v).__name__, len(v), [tuple(np.shape(a)) if not isinstance(a, (tuple, list))
                                                            else type(a).__name__ for a in v][:4])
    return '%s %s' % (type(v).__name__, tuple(np.shape(v)))


def modes(v):
    return [np.asarray(a) for a in v] if isinstance(v, (tuple, list)) else [np.asarray(v)[i, ..., :n]
                                                                           for i, n in enumerate(shape)]


def row(name, f, check=None):
    try:
        v = f()
        msg = 'OK %s' % describe(v)
        if check is not None:
            msg += '; %s' % check(v)
    except Exception as e:
        msg = '%s: %s' % (type(e).__name__, str(e).replace('\n', ' ')[:150])
    print('%-5s %s' % (name, msg))


probe_ok = lambda v: 'equal to dense: %s' % all(np.allclose(a, b) for a, b in zip(modes(v), probe_ref))
apply_ok = lambda v: 'equal to dense: %s' % bool(np.allclose(v, apply_ref))
entries_ok = lambda v: 'equal to dense: %s' % bool(np.allclose(v, entries_ref))
d = ux.data


def call(fn, *args, **kw):
    return getattr(us if fn.startswith('ut3') else uv, fn)(*args, **kw)


if REL:
    row('B1', lambda: us.ut3_probe(ww, d), probe_ok)
    row('B2', lambda: us.ut3_probe(packed, d), probe_ok)
    row('B3', lambda: us.ut3_apply(d, ww), apply_ok)
    row('B4', lambda: us.ut3_apply(d, packed), apply_ok)
    row('B5', lambda: us.ut3_entries(d, idx), entries_ok)
    row('B6', lambda: us.ut3_entries(d, tuple(idx)), entries_ok)
    row('B7', lambda: us.ut3_probe_corewise_transpose(cc, ww, d))
    row('B8', lambda: us.ut3_probe_corewise_transpose(cpk, packed, d))
    row('B9', lambda: us.ut3_probe_corewise_transpose(cc, packed, d))
    row('B10', lambda: us.ut3_apply_corewise_transpose(np.ones(W), ww, d))
    row('B11', lambda: us.ut3_entries_corewise_transpose(np.ones(2), tuple(idx), d))
    row('B12', lambda: uv.utv_probe(ww, frame.data, vdata))
    row('B13', lambda: uv.utv_probe(packed, frame.data, vdata))
    row('B14', lambda: uv.utv_probe_transpose(cc, ww, frame.data))
    row('B15', lambda: uv.utv_apply(ww, frame.data, vdata))
    row('B16', lambda: us.ut3_probe_corewise_hessian(cc, ww, d, d[:2]))
else:
    row('B1', lambda: us.ut3_probe(d, ww), probe_ok)
    row('B2', lambda: us.ut3_probe(d, packed), probe_ok)
    row('B3', lambda: us.ut3_apply(d, ww), apply_ok)
    row('B4', lambda: us.ut3_apply(d, packed), apply_ok)
    row('B5', lambda: us.ut3_entries(d, idx), entries_ok)
    row('B6', lambda: us.ut3_entries(d, tuple(idx)), entries_ok)
    row('B7', lambda: us.ut3_probe_corewise_transpose(d, ww, cc))
    row('B8', lambda: us.ut3_probe_corewise_transpose(d, packed, cpk))
    row('B9', lambda: us.ut3_probe_corewise_transpose(d, packed, cc))
    row('B10', lambda: us.ut3_apply_corewise_transpose(d, ww, np.ones(W)))
    row('B11', lambda: us.ut3_entries_corewise_transpose(d, tuple(idx), np.ones(2)))
    row('B12', lambda: uv.utv_probe(frame.data, vdata, ww))
    row('B13', lambda: uv.utv_probe(frame.data, vdata, packed))
    row('B14', lambda: uv.utv_probe_transpose(frame.data, ww, cc))
    row('B15', lambda: uv.utv_apply(frame.data, vdata, ww))
    row('B16', lambda: us.ut3_probe_corewise_hessian(d, ww, cc, d[:2]))
    row('B16b', lambda: us.ut3_probe(x.data, packed))                       # a ragged point given to the twin
row('B17', lambda: us.ut3_full_sum(d), lambda v: 'equal to dense: %s' % bool(np.allclose(v, X.sum())))
# B23, B24 (the part R closer, 2026-12-04): a ragged mode wider than its N_i (mode 0: 5 > N_0 = 4) but within N = 6.
# 2026.5.0 packed a ragged sample without checking its widths: the fifth entry was dropped with no error (a silent
# wrong answer, B23). The uniform backend now refuses the ragged form (E1); the same mode packed by its caller (B24)
# is still read against the frame's sizes with no error: by design, a packed array carries no mode sizes, and keeping
# the widths right is the caller's precondition (the engine's module docstring; the checkers of packing, or the
# frontend's PackedVectors, check it).
wide = [np.random.randn(W, 5)] + ww[1:]
cut = [np.einsum('wijk,wi,wk->wj', XW, wide[0][:, :4], ww[2]), np.einsum('wijk,wi,wj->wk', XW, wide[0][:, :4], ww[1])]
silent = lambda v: 'modes 1, 2 equal to the probe with mode 0 cut to N_0 (its fifth entry dropped, no error): %s' % (
    all(np.allclose(a, b) for a, b in zip(modes(v)[1:], cut)))
try:
    import t3toolbox.backend.packing as packing
    pack_wide = lambda: packing.pack_vectors(wide, N=N)
except ImportError:
    pack_wide = lambda: uo.pack_vectors(wide, N)
if REL:
    row('B23', lambda: us.ut3_probe(wide, d), silent)
    row('B24', lambda: us.ut3_probe(pack_wide(), d), silent)
else:
    row('B23', lambda: us.ut3_probe(d, wide), silent)
    row('B24', lambda: us.ut3_probe(d, pack_wide()), silent)
row('B18', lambda: uo.pack_vectors(ww), lambda v: 'shape %s' % (v.shape,))
row('B19', lambda: uo.unpack_vectors(packed, shape))
row('B20', lambda: uo.is_packed(ww))
row('B21', lambda: uo.pack_if_ragged(ww, N))
if REL:
    row('B22', lambda: uf.pack_sample('probe', ww, N))
else:
    row('B22', lambda: uf.pack_sample('probe', (), ww, N))
