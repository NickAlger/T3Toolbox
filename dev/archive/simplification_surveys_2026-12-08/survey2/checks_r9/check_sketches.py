import numpy as np, typing as typ, itertools
import t3toolbox.backend.algebra.ranks as R
import t3toolbox.backend.algebra.sharing as S
import t3toolbox.backend.algebra.stacking as st
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base import contractions

# ---- sketch A: minimal ranks over groups (singletons included) ----
def minimal_A(shape, tucker_ranks, tt_ranks, sharing=None, use_jax=False):
    d = len(shape)
    groups = tuple((i,) for i in range(d)) if sharing is None else S.validate_sharing(sharing, shape)
    xnp, _, _ = get_backend(False, use_jax)
    is_sequence = isinstance(tucker_ranks, typ.Sequence)
    n = list(xnp.array(tucker_ranks)); r = list(xnp.array(tt_ranks))
    one = xnp.ones_like(r[0])
    n = [xnp.minimum(n[i], shape[i]) for i in range(d)]
    r[d] = one
    for i in range(d - 1, 0, -1):
        r[i] = xnp.minimum(r[i], n[i] * r[i + 1])
    r[0] = one
    group_of = {i: g for g in groups for i in g}
    for i in range(d):
        g = group_of[i]
        ceiling = sum(xnp.minimum(shape[j], r[j] * r[j + 1]) for j in g)
        n_g = xnp.minimum(n[i], xnp.minimum(shape[i], ceiling))
        for j in g: n[j] = n_g
        r[i + 1] = xnp.minimum(r[i + 1], r[i] * n_g)
    if is_sequence: return tuple(int(v) for v in n), tuple(int(v) for v in r)
    return xnp.array(n), xnp.array(r)

rng = np.random.default_rng(1)
def rand_struct():
    d = int(rng.integers(1, 6)); labels = tuple(int(x) for x in rng.integers(0, 3, d))
    sizes = {l: int(rng.integers(1, 7)) for l in set(labels)}
    N = tuple(sizes[l] for l in labels)
    nl = {l: int(rng.integers(1, 9)) for l in set(labels)}
    n = tuple(nl[l] for l in labels)
    r = (1,) + tuple(int(x) for x in rng.integers(1, 12, d - 1)) + (1,)
    return N, n, r, labels
bad = 0
for _ in range(4000):
    N, n, r, lab = rand_struct()
    for sh in (None, lab):
        if minimal_A(N, n, r, sh) != R.compute_minimal_ranks(N, n, r, sharing=sh): bad += 1
print('A mismatches', bad)

# ---- sketch B: continuation over edges ----
def cont_B(shape, tsv, ttsv, tau=10.0, n_chunk=1, kappa_guard=1e12, max_grow=None, sharing=None):
    d = len(shape)
    groups = tuple((i,) for i in range(d)) if sharing is None else S.validate_sharing(sharing, shape)
    n = tuple(int(np.size(s)) for s in tsv); r = tuple(int(np.size(s)) for s in ttsv)
    kt, kb = R.edge_condition_numbers(tsv, ttsv)
    edges = [(kt[g[0]], 0, g) for g in groups] + [(kb[i], 1, (i,)) for i in range(1, d)]
    finite = [k for k in kt + kb if np.isfinite(k)]
    kmax = max(finite) if finite else 1.0
    def grow(n, r, edges):
        n, r = list(n), list(r)
        for _, kind, slots in edges:
            for j in slots:
                if kind == 0: n[j] += n_chunk
                else: r[j] += n_chunk
        return R.compute_minimal_ranks(shape, tuple(n), tuple(r), sharing=sharing)
    safe = [e for e in edges if e[0] < kappa_guard]
    eligible = [e for e in safe if e[0] < kmax / tau]
    if max_grow is None:
        new = grow(n, r, eligible)
    else:
        new, grown = (n, r), 0
        for e in sorted(eligible, key=lambda e: (e[0], e[1], e[2][0])):
            if grown == max_grow: break
            trial = grow(*new, [e])
            if trial != new: new, grown = trial, grown + 1
    if new == (n, r):
        new = grow(n, r, safe)
    return new
bad = 0; tot = 0
for _ in range(3000):
    N, n, r, lab = rand_struct()
    for sh in (None, lab):
        mn, mr = R.compute_minimal_ranks(N, n, r, sharing=sh)
        groups = S.validate_sharing(sh if sh else tuple(range(len(N))), N)
        tsv = [None] * len(N)
        for g in groups:
            s = np.sort(rng.random(mn[g[0]]) ** rng.integers(1, 30))[::-1]
            if rng.random() < 0.1: s[-1] = 0.0
            for j in g: tsv[j] = s
        ttsv = [np.sort(rng.random(k) ** rng.integers(1, 30))[::-1] for k in mr]
        for kw in (dict(), dict(max_grow=1, tau=1.0), dict(max_grow=2), dict(tau=2.0, kappa_guard=1e3)):
            tot += 1
            a = cont_B(N, tsv, ttsv, sharing=sh, **kw)
            b = R.compute_continuation_ranks(N, tsv, ttsv, sharing=sh, **kw)
            if (tuple(a[0]), tuple(a[1])) != (tuple(b[0]), tuple(b[1])): bad += 1
print('B mismatches', bad, 'of', tot)

# ---- sketch C: tied projection as U diag(keep) U^T ----
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.backend.algebra.fv_conversions as fvc
def share_C(variations_data, shared_data, rcond=None):
    tkv, ttv = variations_data
    xnp, _, _ = get_backend(False, tree_contains_jax(variations_data))
    new = list(tkv)
    for gi, group in enumerate(S.nontrivial_groups(shared_data.groups)):
        U_M, splits = shared_data.svd_U[gi], shared_data.row_splits[gi]
        keep_Ca = (S._tied_filter(shared_data, gi, None, rcond) > 0).astype(U_M.dtype)
        V_KCxn = xnp.concatenate([tkv[i] for i in group], axis=-2)
        t_KCan = contractions.contract('Cxa,KCxn->KCan', U_M, V_KCxn)
        t_KCan = contractions.contract('Ca,KCan->KCan', keep_Ca, t_KCan)
        P_KCxn = contractions.contract('Cxa,KCan->KCxn', U_M, t_KCan)
        for jj, i in enumerate(group):
            new[i] = P_KCxn[..., splits[jj]:splits[jj + 1], :]
    return tuple(new), tuple(ttv)
np.random.seed(0); errs = []
for shp, tk_r, tt_r, lab, C, K in [((6, 6, 5), (3, 3, 2), (1, 2, 2, 1), (0, 0, 1), (), ()),
                                   ((5, 4, 5, 5), (2, 2, 2, 2), (1, 2, 3, 2, 1), (0, 1, 0, 0), (2,), (3,)),
                                   ((6, 6, 6), (4, 4, 4), (1, 1, 2, 1), (0, 0, 0), (), (2,))]:
    x = t3.TuckerTensorTrain.randn(shp, tk_r, tt_r, stack_shape=C)
    tk, tt = x.data
    groups = S.validate_sharing(lab, shp)
    tk = list(tk)
    for g in groups:
        for j in g: tk[j] = tk[g[0]]
    frame, _ = fvc.t3_orthogonal_representations((tuple(tk), tt))
    sfd = S.fv_shared_frame_data(frame, groups)
    raw = (tuple(np.random.randn(*(K + U.shape[:-3] + (U.shape[-2], D.shape[-1]))) for U, D in zip(frame[1], frame[0])),
           tuple(np.random.randn(*(K + H.shape)) for H in frame[2]))
    a = S.fv_share_tucker_variations(raw, sfd)[0]; b = share_C(raw, sfd)[0]
    errs.append(max(float(np.max(np.abs(p - q))) for p, q in zip(a, b)))
print('C max abs diff', errs)

# ---- sketch E: leafwise stack ----
def stack_E(T, axes):
    depth = len(axes); stack_shape = (); elements = [T]
    for _ in range(depth):
        stack_shape += (len(elements[0]),)
        elements = [e for node in elements for e in node]
    def stack_like(leaves):
        first = leaves[0]
        if is_ndarray(first):
            use_jax = tree_contains_jax(leaves)
            xnp, _, _ = get_backend(False, use_jax)
            A = xnp.stack(leaves).reshape(stack_shape + first.shape)
            A = xnp.moveaxis(A, tuple(range(depth)), tuple(axes))
            return A if use_jax else np.ascontiguousarray(A)
        if isinstance(first, typ.Sequence) and not isinstance(first, (str, bytes)):
            return tuple(stack_like([l[i] for l in leaves]) for i in range(len(first)))
        return first
    return stack_like(elements)
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.backend.algebra.ut3_operations as uo
x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=(2, 3))
u = ut3.UniformTuckerTensorTrain.from_t3(x)
tree = uo.ut3_unstack(u.data)
s1 = uo.ut3_stack(tree); s2 = stack_E(tree, (1, 2))
print('E uniform equal', all(np.array_equal(a, b) for a, b in [(s1[0], s2[0]), (s1[1], s2[1]), (s1[3][0], s2[3][0]), (s1[3][1], s2[3][1])]), s2[2] == s1[2], type(s2[2]))
tr = st.unstack(x.data, (0, 1)); r1 = st.stack(tr, (0, 1)); r2 = stack_E(tr, (0, 1))
print('E ragged equal', all(np.array_equal(a, b) for a, b in zip(r1[0] + r1[1], r2[0] + r2[1])))
try:
    import jax.numpy as jnp
    jtree = st.apply_func_to_leaf_subtrees(tree, lambda l: (jnp.asarray(l[0]), jnp.asarray(l[1]), l[2], l[3]), uo.ut3_leaf_structure(3))
    s3 = stack_E(jtree, (1, 2)); print('E jax: supercore', type(s3[0]).__name__, 'mask', type(s3[3][0]).__name__)
except Exception as e: print('jax check', e)
