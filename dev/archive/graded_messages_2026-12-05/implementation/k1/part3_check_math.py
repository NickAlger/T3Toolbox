#!/usr/bin/env python3
"""K1 part 3's mathematics, checked by small dense computations before its prose states them (prose_edits.md §2).

    PYTHONPATH=<repo> python dev/graded_messages/implementation/k1/part3_check_math.py

Plain numpy with index loops; no library code is the oracle. Each check prints one line and asserts. The claims:

  1. the dual jet is the data metric (gamma = 1) applied, then every jet axis flipped:
     dual[k] = b[order-k]**2 f[order-k]**2 jet[order-k], block row i on mode i's jet axes (probe);
  2. its pairing with a jet a is the weighted inner product: sum_k dual[order-k] a[k] = sum_k b[k]**2 f[k]**2 r[k] a[k];
  3. the inverse divides by block**2 * full**2 at slot k after the flip back, and the divisor is the diagonal of M,
     M applied to ones (so a round trip is the identity where no weight is zero);
  4. an asymmetric block table tells "weight then flip" from "flip then weight";
  5. the k! of derivative coordinates goes into the block weight only, once, also beside a full weight given in
     derivative coordinates (equal misfits), and a full weight is the same in both coordinates;
  6. with no weight the Taylor block weight is the k! table ((d,)+F for probe, F for apply);
  7. the relative misfit is the same in both coordinates (7b: a relative weight 1/|y| computed on the Taylor data and
     passed beside the k! table weighs slot k by k_1! ... k_m! more than it; computed on the derivative data it gives
     the derivatives' relative misfit exactly: the caution of the module docstring);
  8. the throwaway prototype (scratchpad, not the library) agrees with 1 to 6 (when given as argv[1], its folder).
"""
import itertools
import math
import sys

import numpy as np

rng = np.random.default_rng(3)


def factorials(order):
    F = tuple(n + 1 for n in order)
    out = np.ones(F)
    for k in itertools.product(*(range(f) for f in F)):
        out[k] = math.prod(math.factorial(t) for t in k)
    return out


def at(weight, idx):
    '''weight read at idx, its size-1 axes at 0 (the full weight's broadcast, written as a loop).'''
    return weight[tuple(0 if s == 1 else i for s, i in zip(weight.shape, idx))]


def flip_idx(idx, order):
    return tuple(n - k for n, k in zip(order, idx[:len(order)])) + tuple(idx[len(order):])


# a probe problem with K: F + W + K + C + (Ni,), every size distinct, an asymmetric block table
order, W, K, C, Ns = (2, 1), (4,), (2,), (3,), (5, 6)
F, m, d = tuple(n + 1 for n in order), 2, 2
b = rng.random((d,) + F) + 0.5                                    # (d,)+F, no two slots equal along a jet axis
assert all(len(set(np.round(b[i][:, j], 12))) == F[0] for i in range(d) for j in range(F[1]))
f = [rng.random(F + (1,) + (1,) + C + (N,)) + 0.5 for N in Ns]   # W of 1, K placed (1), C full
r = [rng.standard_normal(F + W + K + C + (N,)) for N in Ns]
a = [rng.standard_normal(F + W + K + C + (N,)) for N in Ns]

# ---- 1. the dual jet, by loops ------------------------------------------------------------------------------------
dual = []
for i in range(d):
    out = np.empty_like(r[i])
    for idx in np.ndindex(r[i].shape):
        src = flip_idx(idx, order)
        out[idx] = b[i][src[:m]] ** 2 * at(f[i], src) ** 2 * r[i][src]
    dual.append(out)
print('1. dual jet = metric then flip, by loops: built')

# ---- 2. the pairing ---------------------------------------------------------------------------------------------
for i in range(d):
    lhs = np.zeros(W + K + C + (Ns[i],))
    rhs = np.zeros(W + K + C + (Ns[i],))
    for k in itertools.product(*(range(x) for x in F)):
        kk = tuple(n - t for n, t in zip(order, k))
        lhs += dual[i][kk] * a[i][k]
        rhs += b[i][k] ** 2 * f[i][k] ** 2 * r[i][k] * a[i][k]
    assert np.allclose(lhs, rhs, rtol=1e-13, atol=1e-13)
print('2. sum_k dual[order-k] a[k] == sum_k b[k]^2 f[k]^2 r[k] a[k] (per sample, direction, element, coordinate): ok')

# ---- 3. the inverse, and the divisor as the diagonal of M ---------------------------------------------------------
for i in range(d):
    back = np.empty_like(r[i])
    diag = np.empty_like(r[i])
    for idx in np.ndindex(r[i].shape):
        diag[idx] = b[i][idx[:m]] ** 2 * at(f[i], idx) ** 2                     # M applied to ones, at idx
        back[idx] = dual[i][flip_idx(idx, order)] / diag[idx]
    assert np.allclose(back, r[i], rtol=1e-13, atol=1e-13)
print('3. jet[k] = dual[order-k] / (b[k]^2 f[k]^2), the divisor diag(M) = M(ones): round trip ok')

# ---- 4. an asymmetric table: weight-then-flip differs from flip-then-weight ---------------------------------------
wrong = [np.empty_like(r[i]) for i in range(d)]
for i in range(d):
    for idx in np.ndindex(r[i].shape):
        src = flip_idx(idx, order)
        wrong[i][idx] = b[i][idx[:m]] ** 2 * at(f[i], src) ** 2 * r[i][src]   # the block factor after the flip
assert all(not np.allclose(w, x) for w, x in zip(wrong, dual))
print('4. the block weight applied after the flip gives another dual jet (asymmetric table): told apart')

# ---- 5. the k! goes into the block weight only, once ---------------------------------------------------------------
order5, W5 = (2, 1), (5,)
F5 = tuple(n + 1 for n in order5)
fact = factorials(order5)
z_t = rng.standard_normal(F5 + W5)                     # apply, F + W
y_t = rng.standard_normal(F5 + W5)
b_d = rng.random(F5) + 0.5
f_d = rng.random(F5 + W5) + 0.5                         # a full weight chosen in derivative coordinates, per entry
z_d, y_d = z_t * fact[..., None], y_t * fact[..., None]
mis_d = 0.5 * sum((b_d[idx[:2]] * f_d[idx] * (z_d[idx] - y_d[idx])) ** 2 for idx in np.ndindex(z_t.shape))
mis_t = 0.5 * sum((fact[idx[:2]] * b_d[idx[:2]] * f_d[idx] * (z_t[idx] - y_t[idx])) ** 2 for idx in np.ndindex(z_t.shape))
assert np.isclose(mis_d, mis_t, rtol=1e-13)
print('5. misfit with (b_d, f_d) on derivatives == with (k! b_d, f_d) on Taylor: %.6e, %.6e' % (mis_d, mis_t))

# ---- 6. no weight: the k! table ------------------------------------------------------------------------------------
mis_d = 0.5 * np.sum((z_d - y_d) ** 2)
mis_t = 0.5 * np.sum((fact[..., None] * (z_t - y_t)) ** 2)
assert np.isclose(mis_d, mis_t, rtol=1e-13)
print('6. ones on the derivatives == the k! table as the Taylor block weight: ok')

# ---- 7. a relative weight is coordinate-free; the k! table beside it multiplies slot k by k! once more --------------
rel_d = 1.0 / np.abs(y_d)
rel_t = 1.0 / np.abs(y_t)
mis_rel_d = 0.5 * np.sum((rel_d * (z_d - y_d)) ** 2)
mis_rel_t = 0.5 * np.sum((rel_t * (z_t - y_t)) ** 2)
mis_both = 0.5 * np.sum((fact[..., None] * rel_t * (z_t - y_t)) ** 2)
mis_extra = 0.5 * np.sum((fact[..., None] * rel_d * (z_d - y_d)) ** 2)
assert np.isclose(mis_rel_d, mis_rel_t, rtol=1e-13) and np.isclose(mis_both, mis_extra, rtol=1e-13)
assert not np.isclose(mis_both, mis_rel_t)
print('7. the relative misfit is the same in both coordinates: ok')
# 7b (prose round 1, finding 1): which data the relative weight is computed on decides what the k! table beside it does
mis_rel_t_with_table = 0.5 * np.sum((fact[..., None] * (1.0 / np.abs(y_t)) * (z_t - y_t)) ** 2)   # on the Taylor data
mis_rel_d_with_table = 0.5 * np.sum((fact[..., None] * (1.0 / np.abs(y_d)) * (z_t - y_t)) ** 2)   # on the derivatives
k_more = 0.5 * np.sum((fact[..., None] * (z_d - y_d) / np.abs(y_d)) ** 2)        # the derivatives' relative misfit, slot k times k!
assert np.isclose(mis_rel_t_with_table, k_more, rtol=1e-13) and not np.isclose(mis_rel_t_with_table, mis_rel_d)
assert np.isclose(mis_rel_d_with_table, mis_rel_d, rtol=1e-13)
assert not np.allclose(1.0 / np.abs(y_t), 1.0 / np.abs(y_d))                  # 1/|y| is not the same array
print('7b. 1/|y_taylor| beside the k! table: slot k weighs k! more than the relative misfit; 1/|y_derivatives| '
      'beside it: exactly the derivatives\' relative misfit: ok')

# ---- 8. the throwaway prototype against 1 to 6 ----------------------------------------------------------------------
if len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])
    import proto_jets as P
    got = P.probe_jet_to_dual_jet(order, r, b, f)
    assert all(np.allclose(g, x, rtol=1e-14, atol=0) for g, x in zip(got, dual))
    back = P.probe_dual_jet_to_jet(order, got, b, f)
    assert all(np.allclose(g, x, rtol=1e-13, atol=1e-14) for g, x in zip(back, r))
    Mr = P.probe_data_metric(order, r, b, f, 0.25)
    assert all(np.allclose(Mr[i], 0.25 * np.reshape(b[i], F + (1,) * 4) ** 2 * f[i] ** 2 * r[i]) for i in range(d))
    from t3toolbox.backend.ut3_operations import pack_vectors
    packed = P.probe_data_metric(order, pack_vectors(r, len_P=0), b, pack_vectors(f), 0.25)
    assert all(np.allclose(packed[i][..., :Ns[i]], Mr[i]) and not packed[i][..., Ns[i]:].any() for i in range(d))
    a_r = rng.standard_normal(F + W + C)
    a_f = rng.random(F + (1,) + C) + 0.5
    a_dual = P.apply_jet_to_dual_jet(order, a_r, b[0], a_f)
    for idx in np.ndindex(a_r.shape):
        src = flip_idx(idx, order)
        assert np.isclose(a_dual[idx], b[0][src[:m]] ** 2 * at(a_f, src) ** 2 * a_r[src], rtol=1e-14)
    assert np.allclose(P.apply_dual_jet_to_jet(order, a_dual, b[0], a_f), a_r, rtol=1e-13)
    assert np.array_equal(P.derivative_block_weight_to_taylor(order5, b_d), fact * b_d)
    assert np.array_equal(P.derivative_block_weight_to_taylor(order5, np.stack([b_d, 2 * b_d])), fact * np.stack([b_d, 2 * b_d]))
    yt, bt, _ = P.prepare_apply_derivative_data(order5, y_d, b_d)
    assert np.allclose(yt, y_t) and np.array_equal(bt, fact * b_d)
    _, bt, _ = P.prepare_probe_derivative_data(order5, [y_d[..., None], y_d[..., None]])
    assert bt.shape == (2,) + F5 and np.array_equal(bt[1], fact) and bt.flags.writeable
    print('8. the throwaway prototype agrees with 1 to 6 (probe ragged and packed, apply, derivative data): ok')
