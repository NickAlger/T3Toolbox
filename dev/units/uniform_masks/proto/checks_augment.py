"""Checks of augment.py against dense tensors and the library at host masks. Prints a table."""
import time
import numpy as np
import jax
import jax.numpy as jnp

import augment as aug

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
import t3toolbox.backend.algebra.ut3_conversions as ut3_conversions
import t3toolbox.backend.algebra.uniform_augmented_frames as lib

T0 = time.time()
d, N, n, r, ka, kb, SEED = 4, 9, 6, 7, 3, 3, 11
SHAPE = (9, 7, 8, 9)
WIDTHS = (n, n, r, r)

CASES = {  # name: (old tucker, old tt, target tucker, target tt); old None = the zero tensor
    'one edge':    ((3, 3, 3, 3), (1, 3, 3, 3, 1), (3, 3, 3, 3), (1, 3, 4, 3, 1)),
    'every +1':    ((3, 3, 3, 3), (1, 3, 3, 3, 1), (4, 4, 4, 4), (1, 4, 4, 4, 1)),
    'full ka kb':  ((3, 3, 3, 3), (1, 3, 3, 3, 1), (6, 6, 6, 6), (1, 6, 6, 6, 1)),
    'no increase': ((3, 3, 3, 3), (1, 3, 3, 3, 1), (3, 3, 3, 3), (1, 3, 3, 3, 1)),
    'rank 1':      ((1, 1, 1, 1), (1, 1, 1, 1, 1), (3, 3, 3, 3), (1, 3, 3, 3, 1)),
    'non-minimal': ((5, 2, 2, 4), (1, 2, 3, 2, 1), (6, 3, 3, 5), (1, 3, 4, 3, 1)),
    'gappy old':   ((3, 3, 3, 3), (1, 3, 3, 3, 1), (4, 5, 4, 4), (1, 4, 5, 4, 1)),
    'zero tensor': (None, None, (2, 2, 2, 2), (1, 2, 2, 2, 1)),
}


def host(masks):
    return tuple(np.asarray(m) for m in masks)


def lib_frame(frame, masks):
    """The library's frame tuple (host masks)."""
    return tuple(np.asarray(c) for c in frame) + (SHAPE, host(masks))


def pad(a, shape):
    return np.pad(np.asarray(a), [(0, t - s) for t, s in zip(shape, a.shape)])


def gappify(frame, centers, masks, rng):
    """The same frame and centers with the slots of every interior edge permuted (a gauge)."""
    D, U, L, R = (a.copy() for a in frame)
    V, H = (a.copy() for a in centers)
    mD, mU, mL, mR = (m.copy() for m in masks)
    for i in range(d):
        p = rng.permutation(n)
        D[i], L[i], R[i], H[i], mD[i] = D[i][p], L[i][:, p], R[i][:, p], H[i][:, p], mD[i][p]
        q = rng.permutation(n)
        U[i], V[i], mU[i] = U[i][:, q], V[i][q], mU[i][q]
    for b in range(1, d):
        p, q = rng.permutation(r), rng.permutation(r)
        L[b - 1], L[b], U[b], H[b], mL[b] = L[b - 1][:, :, p], L[b][p], U[b][p], H[b][p], mL[b][p]
        R[b], R[b - 1], U[b - 1], H[b - 1], mR[b] = R[b][q], R[b - 1][:, :, q], U[b - 1][:, :, q], H[b - 1][:, :, q], mR[b][q]
    return (D, U, L, R), (V, H), (mD, mU, mL, mR)


def old_point(name, tucker, tt):
    """An old orthonormal frame at the fixed widths, its centers, its masks."""
    rng = np.random.default_rng(len(name))
    if tucker is None:
        data = lib.ufv_compact_frame(lib.ufv_empty_frame(SHAPE, N), WIDTHS)
        return data[:4], (np.zeros((d, n, N)), np.zeros((d, r, n, r))), data[5], np.zeros(SHAPE)
    np.random.seed(len(name))
    x = t3.TuckerTensorTrain.randn(SHAPE, tucker, tt)
    data = (tuple(np.asarray(B) for B in x.tucker_cores), tuple(np.asarray(G) for G in x.tt_cores))
    ux = ut3_conversions.t3_to_ut3(data, n=n, r=r)
    frame, centers = ufv_conversions.ut3_orthogonal_representations(ux)
    V, H = centers
    frame = lib.ufv_compact_frame(frame, WIDTHS)
    V, H = pad(V, (d, n, N)), pad(H, (d, r, n, r))
    out = frame[:4], (V, H), frame[5]
    if name == 'gappy old':
        out = gappify(*out, rng)
    return out + (np.asarray(x.to_dense()),)


def dense(frame, centers, masks):
    return np.asarray(ut3_conversions.ut3_to_dense(ufv_operations.ufv_point_cores(lib_frame(frame, masks), centers)))


def cores_of(frame, masks, i):
    """(matrix with the output slot as columns, row mask, column mask) of every core at site i."""
    D, U, L, R = (np.asarray(a) for a in frame)
    mD, mU, mL, mR = host(masks)
    mode = np.arange(D.shape[-1]) < SHAPE[i]
    pairs = lambda a, b: np.outer(a, b).ravel()
    return (('D', D[i].T, mode, mD[i]),
            ('U', np.moveaxis(U[i], -2, -1).reshape(-1, U.shape[-2]), pairs(mL[i], mR[i + 1]), mU[i]),
            ('L', L[i].reshape(-1, L.shape[-1]), pairs(mL[i], mD[i]), mL[i + 1]),
            ('R', np.moveaxis(R[i], -3, -1).reshape(-1, R.shape[-3]), pairs(mD[i], mR[i + 1]), mR[i]))


def orthogonality(frame, masks):
    """(worst |Q^T Q - I| on marked slots, largest |entry| outside)."""
    worst, outside = 0.0, 0.0
    for i in range(d):
        for _, Q, rows, cols in cores_of(frame, masks, i):
            block = Q[np.ix_(rows, cols)]
            worst = max(worst, float(np.abs(block.T @ block - np.eye(block.shape[1])).max(initial=0.0)))
            outside = max(outside, float(np.abs(Q * ~np.outer(rows, cols)).max(initial=0.0)))
    return worst, outside


def marked(frame, masks, which):
    """The marked block of every core."""
    out = []
    for i in range(d):
        _, Q, rows, cols = cores_of(frame, masks, i)[which]
        out.append(Q[np.ix_(rows, cols)])
    return out


def block_difference(frame, masks, Na, Rb, old_frame, old_masks):
    """Largest difference between the old block of `frame` and the old frame, over all entries."""
    D, U, L, R = (np.asarray(a) for a in frame)
    D0, U0, L0, R0 = old_frame
    zeroed = aug.apply_masks(tuple(jnp.asarray(a) for a in old_frame), tuple(jnp.asarray(m) for m in old_masks), SHAPE)
    D0, U0, L0, R0 = (np.asarray(a) for a in zeroed)
    got = (D[:, :Na], U[:, :Rb, :Na, :Rb], L[:, :Rb, :Na, :Rb], R[:, :Rb, :Na, :Rb])
    want = [D0, U0, L0, R0]
    if not old_masks[2][-1].any():       # zero tensor: the end cores are unit cores, not the (empty) old ones
        got, want = got[:2], want[:2]
    mask_diff = sum(int((np.asarray(m)[..., :w] != m0).sum()) for m, m0, w in zip(masks, old_masks, (Na, Na, Rb, Rb)))
    return max(float(np.abs(a - b).max()) for a, b in zip(got, want)) + mask_diff


def sign_gauged(A, B):
    """B with one sign per slot of every edge chosen to match A. An SVD does not fix the signs of its vectors."""
    D, U, L, R = (np.asarray(a) for a in A)
    D1, U1, L1, R1 = (np.array(b) for b in B)
    sign = lambda dots: np.where(dots < 0, -1.0, 1.0)
    sD = sign(np.sum(D * D1, axis=2))                                  # (d, nD)
    D1 *= sD[:, :, None]
    sL, sR = np.ones((d + 1, L.shape[-1])), np.ones((d + 1, R.shape[-1]))
    for i in range(d):
        L1[i] *= sL[i][:, None, None] * sD[i][None, :, None]
        sL[i + 1] = sign(np.sum(L[i] * L1[i], axis=(0, 1)))
        L1[i] *= sL[i + 1]
    for i in range(d - 1, -1, -1):
        R1[i] *= sD[i][None, :, None] * sR[i + 1][None, None, :]
        sR[i] = sign(np.sum(R[i] * R1[i], axis=(1, 2)))
        R1[i] *= sR[i][:, None, None]
    for i in range(d):
        U1[i] *= sL[i][:, None, None] * sR[i + 1][None, None, :]
        U1[i] *= sign(np.sum(U[i] * U1[i], axis=(0, 2)))[None, :, None]
    return D1, U1, L1, R1


TRACES, FLIPPED = {}, []


def jit_counted(name, f, **kw):
    def g(*args):
        TRACES[name] = TRACES.get(name, 0) + 1
        return f(*args)
    return jax.jit(g, **kw)


J_aug = jit_counted('augmented_frame', lambda f, m, t, tt: aug.augmented_frame(f, m, SHAPE, t, tt, ka, kb, SEED))
J_cen = jit_counted('augmented_centers', lambda c, om, m: aug.augmented_centers(c, om, m, SHAPE))
J_cmp = jit_counted('compact_frame', lambda f, m: aug.compact_frame(f, m, WIDTHS))
J_zero = jit_counted('zero_point_frame', lambda m: aug.zero_point_frame(m, SHAPE, N, SEED))
J_align = jit_counted('align_pass', lambda f, m, c, t, tt: aug.align_pass(f, m, c, SHAPE, (n, r), t, tt))

TABLE, FAILURES = {}, []


def record(check, case, value, tol):
    TABLE.setdefault(check, {})[case] = value
    if not value <= tol:
        FAILURES.append('%s / %s: %.3e' % (check, case, value))


def j(tree):
    return jax.tree_util.tree_map(jnp.asarray, tree)


for name, (tucker, tt, t_tucker, t_tt) in CASES.items():
    old_frame, old_centers, old_masks, X = old_point(name, tucker, tt)
    frame, masks, ok = J_aug(j(old_frame), j(old_masks), jnp.asarray(t_tucker), jnp.asarray(t_tt))
    record('  augmented ok flag (0 = True)', name, float(not ok), 0)

    worst, outside = orthogonality(frame, masks)
    record('a orthonormal on marked slots', name, worst, 1e-12)
    record('a zero outside (exact)', name, outside, 0.0)
    record('a old block unchanged', name, block_difference(frame, masks, n, r, old_frame, old_masks), 0.0)

    lframe, _split = lib.ufv_augmented_frame(tuple(old_frame) + (SHAPE, old_masks), t_tucker, t_tt)
    lmasks = lframe[5]
    record('b mask counts = library', name,
           float(sum(int(np.abs(np.asarray(a).sum(-1) - b.sum(-1)).sum()) for a, b in zip(masks, lmasks))), 0)
    # the library's new block is as wide as the largest increment; padded to ka, kb its masks are the same arrays
    record('b masks = library, slot for slot', name,
           float(sum(int((np.asarray(a) != pad(b, a.shape)).sum()) for a, b in zip(masks, lmasks))), 0)

    centers = J_cen(j(old_centers), j(old_masks), masks)
    T_old = dense(old_frame, old_centers, old_masks)
    scale = max(float(np.linalg.norm(T_old)), 1.0)
    record('c old frame and centers = the T3', name, float(np.linalg.norm(T_old - X)) / scale, 1e-12)
    record('c tensor kept', name, float(np.linalg.norm(dense(frame, centers, masks) - T_old)) / scale, 1e-12)

    cframe, cmasks, cok = J_cmp(frame, masks)
    ccenters = J_cen(j(old_centers), j(old_masks), cmasks)
    record('  compact ok flag (0 = True)', name, float(not cok), 0)
    record('d compact: widths as given', name,
           float((cframe[0].shape[-2], cframe[1].shape[-2], cframe[2].shape[-1], cframe[3].shape[-1]) != WIDTHS), 0)
    record('d compact: prefix masks', name,
           float(sum(int((np.asarray(m) != (np.arange(m.shape[-1]) < np.asarray(m).sum(-1)[:, None])).sum())
                     for m in cmasks)), 0)
    worst, outside = orthogonality(cframe, cmasks)
    record('d compact: orthonormal', name, worst, 1e-12)
    record('d compact: zero outside', name, outside, 0.0)
    record('d compact: tensor kept', name, float(np.linalg.norm(dense(cframe, ccenters, cmasks) - T_old)) / scale, 1e-12)
    lc = lib.ufv_compact_frame(lib_frame(frame, masks), WIDTHS)
    record('d compact = library compact', name,
           max(float(np.abs(np.asarray(a) - b).max()) for a, b in zip(cframe, lc[:4])), 0.0)

    zframe = J_zero(cmasks)
    worst, outside = orthogonality(zframe, cmasks)
    record('e zero-point: orthonormal', name, worst, 1e-12)
    record('e zero-point: zero outside', name, outside, 0.0)

    # g: one pass at the augmented frame, random tangent, against the library's pass at host masks
    rng = np.random.default_rng(5)
    coords = (rng.standard_normal((d, n + ka, N)), rng.standard_normal((d, r + kb, n + ka, r + kb)))
    for label, out in (('own', (None, None)), ('trunc', 'trunc')):
        if out == 'trunc':   # oversample-then-truncate: from this frame down to halfway between old and target
            old_t = (0,) * d if tucker is None else tucker
            old_tt = (1,) + (0,) * (d - 1) + (1,) if tt is None else tt
            if tucker is None:
                out = ((1,) * d, (1,) * (d + 1))
            else:
                out = (tuple((a + b + 1) // 2 for a, b in zip(old_t, t_tucker)),
                       tuple((a + b + 1) // 2 for a, b in zip(old_tt, t_tt)))
        target = (jnp.asarray(t_tucker), jnp.asarray(t_tt)) if label == 'own' else (jnp.asarray(out[0]), jnp.asarray(out[1]))
        aframe, amasks, movement, aok = J_align(frame, masks, j(coords), *target)
        largs = (None, None) if label == 'own' else out
        lf, lmv = lib.utv_align_augmented_frame(lib_frame(frame, masks), coords, (n, r), *largs)
        record('  align ok flag, %s (0 = True)' % label, name, float(not aok), 0)
        record('g %s: masks = library' % label, name,
               float(sum(int((np.asarray(a) != pad(b, a.shape)).sum()) for a, b in zip(amasks, lf[5]))), 0)
        lcores = [pad(b, a.shape) for a, b in zip(aframe, lf[:4])]
        if max(float(np.abs(np.asarray(a) - b).max()) for a, b in zip(aframe, lcores)) > 1e-9:
            FLIPPED.append('%s/%s' % (name, label))
        record('g %s: cores = library up to signs' % label, name,
               max(float(np.abs(np.asarray(a) - b).max()) for a, b in zip(aframe, sign_gauged(aframe, lcores))), 1e-9)
        record('g %s: movement = library' % label, name, float(abs(movement - lmv)), 1e-9)
        worst, outside = orthogonality(aframe, amasks)
        record('g %s: orthonormal' % label, name, worst, 1e-12)
        record('g %s: zero outside' % label, name, outside, 0.0)
        record('g %s: old block unchanged' % label, name,
               block_difference(aframe, amasks, n, r, old_frame, old_masks), 1e-13)

# the flag that stands in for the library's ValueErrors
old_frame, _, old_masks, _ = old_point('one edge', (3, 3, 3, 3), (1, 3, 3, 3, 1))
for label, t_tucker, t_tt in (('grows by 4 > ka', (7, 3, 3, 3), (1, 3, 3, 3, 1)),
                              ('shrinks', (2, 3, 3, 3), (1, 3, 3, 3, 1)),
                              ('boundary rank 2', (3, 3, 3, 3), (2, 3, 3, 3, 1))):
    ok = J_aug(j(old_frame), j(old_masks), jnp.asarray(t_tucker), jnp.asarray(t_tt))[2]
    record('  refused: ' + label + ' (0 = ok False)', 'one edge', float(bool(ok)), 0)

old_frame, _, old_masks, _ = old_point('one edge', (5, 3, 3, 3), (1, 3, 3, 3, 1))
frame, masks, ok = J_aug(j(old_frame), j(old_masks), jnp.asarray((8, 3, 3, 3)), jnp.asarray((1, 3, 3, 3, 1)))
record('  refused: compact past its width (0 = ok False)', 'one edge', float(not ok or bool(J_cmp(frame, masks)[2])), 0)

# augmented_centers is called at two static shapes here (augmented and compacted frames), so it is traced twice
SHAPES_CALLED = {'augmented_centers': 2}
for name, count in TRACES.items():
    record('f one trace per static shape: %s (extra)' % name, 'one edge', float(count - SHAPES_CALLED.get(name, 1)), 0)

names = list(CASES)
print('d=%d, N=%d, shape=%s, old widths n=%d r=%d, ka=%d kb=%d. Worst value per check and case; 0.0e+00 is exact.\n'
      % (d, N, SHAPE, n, r, ka, kb))
print('%-48s' % 'check' + ''.join('%13s' % c for c in names))
for check in sorted(TABLE, key=lambda s: (s.strip()[:2] if s[0] != ' ' else 'z', s)):
    print('%-48s' % check + ''.join('%13s' % ('%.1e' % TABLE[check][c] if c in TABLE[check] else '-') for c in names))
print('\ntraces over the %d cases: %s' % (len(names), TRACES))
print('passes whose cores differ from the library before the sign gauge: %s' % FLIPPED)
print('wall time %.0f s' % (time.time() - T0))
print('\nALL CHECKS PASSED' if not FAILURES else '\nFAILURES:\n' + '\n'.join(FAILURES))
