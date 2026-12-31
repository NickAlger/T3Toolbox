# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The local model of a fit at a uniform point: ``fitting.local_model`` on ``ut3.MANIFOLD``, ``ut3.COREWISE`` and ``ut3.shared(...)`` of each.

A fit minimizes a quadratic function of the tensor,

    f(X)  =  gamma/2 sum M (A X - y)^2  +  lam/2 |X|^2,        M = block_weight^2 full_weight^2,

where ``A`` samples the tensor. Everything about ``f`` is known from ``A`` as a matrix (:py:class:`LeastSquares`). The model at ``x`` is
``m(p) = f(x) + <g, p> + 1/2 <p, H p>`` for a tangent vector ``p``, whose tensor is ``P``.

- **Gauss-Newton.** ``m(p) = f(X + P)``, exactly, for ``P`` of any size. So ``<g, p>`` is the odd part of ``f(X + P)`` and
  ``<q, H p> = f(X + P + Q) - f(X + P) - f(X + Q) + f(X)``.
- **The exact Hessian on the manifold**, in two ways. With ``R(t p)`` the retraction,

      <p, H p>  =  <p, H_GN p>  +  <N, R(t p) + R(-t p) - 2 X> / t^2,         N the part of  grad f(X)  normal to the tangent space T;
      H p       =  the part in T of  [G(R(t p)) - G(R(-t p))] / 2t,           G(Y) the part of  grad f(Y)  in the tangent space at Y;

  up to ``O(t^2)``. The first differentiates the manifold and not the data, the second the gradient field.
- **On the corewise geometry** ``x`` and ``p`` are points of the core space, and ``f(x + t p)`` is a polynomial in ``t``. Its coefficients give the gradient and the
  exact Hessian. ``P`` is then the derivative of the tensor along ``p``, and the regularizer is ``lam/2`` times the sum of the squares of the cores.
- **With shared factors** the same holds for points and vectors whose Tucker factors are tied.

A tangent space is the span of the derivatives of the dense tensor in the cores (:py:func:`tangent_space`). A fit has boundary legs of size 1, a limitation.
"""
import dataclasses
import functools
import unittest

import numpy as np

import t3toolbox.fitting as fitting
import t3toolbox.manifold as older_manifold
import t3toolbox.safety as safety
import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close
from t3toolbox.optimizers import IdentityRegularizer

BATCH = {'entries': fitting.EntriesBatch, 'apply': fitting.ApplyBatch, 'probe': fitting.ProbeBatch}
AAB, NOT_ALONE = (0, 0, 1), dict(shape=(6, 6, 4), tucker_ranks=(4, 4, 2))      # mode 0 has 4 Tucker slots over bonds 1 and 2: alone it fills only 2

MANIFOLD_FITS = {
    'entries':            dict(kind='entries', W=(60,), size=50.0),
    'applies, jets':      dict(kind='apply', W=(8, 5), order=(2, 1), K=(2, 3), weights=('block', 'full'), own_frame=True, scale=2.5, ridge=3.0, size=300.0),
    'probes, ridge':      dict(kind='probe', W=(6,), K=(2,), weights=('full',), ridge=3.0, size=30.0),
    'a stack of points':  dict(kind='probe', W=(4,), order=(1,), C=(2,), K=(3,), weights=('block', 'full'), own_frame=True, ridge=2.0,
                               tucker_ranks=np.array([[2, 3], [3, 2], [2, 1]]), tt_ranks=np.array([[1, 1], [2, 3], [2, 1], [1, 1]])),
    'ranks not minimal':  dict(kind='apply', W=(50,), K=(2,), own_frame=True, size=150.0, tucker_ranks=(3, 1, 2), tt_ranks=(1, 3, 2, 1)),
    'shared':             dict(kind='probe', W=(8,), K=(2,), sharing=AAB, own_frame=True, ridge=2.0, size=300.0, **NOT_ALONE),
    'shared, a stack':    dict(kind='entries', W=(70,), C=(2,), K=(3,), sharing=(0, 1, 0), weights=('full',), one_data=True, own_frame=True, size=50.0, shape=(5, 4, 5),
                               tucker_ranks=np.array([[3, 2], [2, 2], [3, 2]]), tt_ranks=np.array([[1, 1], [2, 2], [2, 3], [1, 1]])),      # point 1: not minimal
    'groups of one':      dict(kind='apply', W=(50,), K=(3,), sharing=(0, 1, 2), ridge=2.0, size=100.0),
    'Tucker ranks above the modes': dict(kind='probe', W=(6,), K=(2,), own_frame=True, ridge=2.0, size=30.0, shape=(3, 4, 5), tucker_ranks=(4, 2, 2)),
}
COREWISE_FITS = {
    'entries, a stack':   dict(kind='entries', W=(30,), C=(2,), K=(3,), weights=('block', 'full'),
                               tucker_ranks=np.array([[2, 3], [3, 2], [2, 1]]), tt_ranks=np.array([[1, 1], [2, 3], [2, 1], [1, 1]])),
    'applies, jets':      dict(kind='apply', W=(8, 2), order=(2,), K=(2, 3), weights=('full',), ridge=2.0),
    'probes':             dict(kind='probe', W=(6,), weights=('block',), scale=2.5, ridge=2.0),
    'shared':             dict(kind='probe', W=(5,), order=(1,), K=(2,), sharing=AAB, ridge=2.0, **NOT_ALONE),
    'one mode':           dict(kind='apply', W=(9,), shape=(5,), tucker_ranks=(2,), tt_ranks=(1, 1)),
    'groups of one':      dict(kind='entries', W=(30,), sharing=(0, 1, 2), ridge=2.0),
    'Tucker ranks above the modes': dict(kind='probe', W=(6,), K=(2,), ridge=2.0, shape=(3, 4, 5), tucker_ranks=(4, 2, 2)),
}


# --------------------------------------------------------------------------------------------------
# The objective, a quadratic function of the dense tensor
# --------------------------------------------------------------------------------------------------
def sampling_matrices(kind, sample, shape, order=()):
    """Sampling is linear in the tensor. For ``probe`` one array for each mode, else one: ``z = A @ T.ravel()``, of shape ``F + W`` and, for a probe, the free mode.

    A sample of ``apply`` is the outer product of its vectors, here polynomials in the jet variables, cut at ``order``. A probe has the unit vectors of
    the free mode in place of a vector."""
    d, F = len(shape), tuple(n + 1 for n in order)
    if kind == 'entries':
        return [np.eye(np.prod(shape))[np.ravel_multi_index([i % N for i, N in zip(sample, shape)], shape)]]
    vectors = [w[..., :N] for w, N in zip(sample.array, shape)]
    W = vectors[0].shape[len(F):-1]

    def outer(factors, lead):
        rows = np.zeros(F + lead + (1,))
        rows[(0,) * len(F)] = 1.0
        for w in factors:
            longer = np.zeros(F + lead + (rows.shape[-1] * w.shape[-1],))
            for j in np.ndindex(*w.shape[:len(F)]):
                for k in np.ndindex(*F):
                    total = tuple(a + b for a, b in zip(j, k))
                    if all(a < size for a, size in zip(total, F)):
                        longer[total] += (rows[k][..., :, None] * w[j][..., None, :]).reshape(lead + (-1,))
            rows = longer
        return rows

    if kind == 'apply':
        return [outer(vectors, W)]
    return [outer([np.eye(N).reshape((1,) * (len(F) + len(W)) + (N, N)) if j == i else w[..., None, :] for j, w in enumerate(vectors)], W + (N,))
            for i, N in enumerate(shape)]


def numbers(z, shape, lead, s=()):
    """The numbers of ``z``, of the form of a sample, at place ``s`` of the stack that follows its ``lead`` jet and sample axes, as one vector. The padding of
    a probe is left out. A stack axis of size 1 stands for all."""
    if not isinstance(z, ut3.PackedVectors):
        z = np.asarray(z)
        return z[(slice(None),) * lead + tuple(min(i, size - 1) for i, size in zip(s, z.shape[lead:]))].ravel()
    s = tuple(min(i, size - 1) for i, size in zip(s, z.array.shape[1 + lead:-1]))
    return np.concatenate([z_i[(slice(None),) * lead + s + (slice(N),)].ravel() for z_i, N in zip(z.array, shape)])


class LeastSquares:
    """``f`` as a function of a dense tensor, for the data and the weights of place ``c`` of the stack of points. It takes complex tensors, as a polynomial."""

    def __init__(self, kind, batch, shape, c=(), ridge=0.0, scale=1.0):
        self.shape, self.ridge = shape, ridge
        order = () if kind == 'entries' else batch.order
        F, W = tuple(n + 1 for n in order), (batch.sample.shape[1:] if kind == 'entries' else batch.sample.array.shape[1 + len(order):-1])
        A = sampling_matrices(kind, batch.sample, shape, order)
        self.A = np.concatenate([A_i.reshape(-1, np.prod(shape)) for A_i in A])
        self.y = numbers(batch.y, shape, len(F + W), c)
        M = []
        for i, A_i in enumerate(A):                                     # each weight over the axes F + W and, for a probe, the free mode
            size, free = A_i.shape[:-1], A_i.shape[len(F + W):-1]
            block = 1.0 if batch.block_weight is None else np.asarray(batch.block_weight)[i if kind == 'probe' else ()]
            full = np.ones(F + free) if batch.full_weight is None else numbers(batch.full_weight, shape, len(F), c)
            if batch.full_weight is not None:
                full = (np.split(full, np.cumsum([np.prod(F, dtype=int) * N for N in shape])[:-1])[i] if kind == 'probe' else full).reshape(F + free)
            weight = np.reshape(block, np.shape(block) + (1,) * len(free)) * full
            M.append(np.broadcast_to(weight.reshape(F + (1,) * len(W) + free), size).ravel() ** 2)
        self.M = scale * np.concatenate(M)

    def residual(self, T):
        AT = self.A @ T.real.ravel()
        return AT - self.y if np.isrealobj(T) else AT + 1j * (self.A @ T.imag.ravel()) - self.y

    def __call__(self, T):
        return 0.5 * np.sum(self.M * self.residual(T) ** 2) + 0.5 * self.ridge * np.sum(T ** 2)

    def gradient(self, T):
        return (self.A.T @ (self.M * self.residual(T))).reshape(self.shape) + self.ridge * T


# --------------------------------------------------------------------------------------------------
# Points and vectors
# --------------------------------------------------------------------------------------------------
def groups_of(sharing, d):
    return [(i,) for i in range(d)] if sharing is None else [[i for i, a in enumerate(sharing) if a == label] for label in dict.fromkeys(sharing)]


def tensor(blocks):
    """The dense tensor of plain cores whose legs have size 1."""
    return ref.chain(*blocks)[0, ..., 0]


def tangent_space(blocks, sharing=None):
    """Orthonormal columns that span the derivatives of the tensor in the cores: in each TT core, and in each Tucker factor, the same for the modes of a group."""
    B, G = blocks
    d, N = len(B), [B_i.shape[1] for B_i in B]
    lefts = [np.ones((1, 1))] + [ref.chain(B[:i], G[:i]).reshape(-1, G[i].shape[0]) for i in range(1, d)]
    rights = [ref.chain(B[i + 1:], G[i + 1:]).reshape(G[i].shape[2], -1) for i in range(d - 1)] + [np.ones((1, 1))]
    size = np.prod(N)
    in_G = [np.einsum('xa,nk,by->xkyanb', lefts[i], B[i], rights[i]).reshape(size, -1) for i in range(d)]
    in_B = [np.einsum('xa,anb,by,kl->xkynl', lefts[i], G[i], rights[i], np.eye(N[i])).reshape(size, -1) for i in range(d)]
    Q, sizes, _ = np.linalg.svd(np.concatenate(in_G + [sum(in_B[i] for i in group) for group in groups_of(sharing, d)], axis=1), full_matrices=False)
    return Q[:, sizes > 1e-9 * sizes[0]]


def part_in(Q, T):
    return (Q @ (Q.T @ T.ravel())).reshape(T.shape)


def with_other_slots(rng, p, masks, sharing=None, extra=(1, 0, 1, 3)):
    """The base point ``(p, masks)`` with ``extra`` more slots on its down, up, left and right edges, and the slots of each edge in an order of its own: gaps
    between the real slots, four widths, and junk in the padding. The last core of ``L`` and the first of ``R``, which are no part of the point or of its tangent
    vectors, get the other sign. The boundary legs keep their slots, which are those of the T3, and the down edges of modes that share a factor stay equal."""
    d, orders, new_masks = p.d, [], []
    for m, more in zip(masks.data, extra):
        m = np.concatenate([m, np.zeros(m.shape[:-1] + (more,), dtype=bool)], axis=-1)
        order = [np.arange(m.shape[-1]) if len(m) > d and k in (0, d) else rng.permutation(m.shape[-1]) for k in range(len(m))]
        if not orders and sharing is not None:                          # the down edges
            order = [order[list(sharing).index(label)] for label in sharing]
        orders.append(order)
        new_masks.append(np.stack([m_k[..., o] for m_k, o in zip(m, order)]))
    masks, (down, up, left, right), modes = ut3.UT3FrameMasks(*new_masks), orders, [np.arange(p.frame.N)] * d

    def moved(A, *orders_of_axes):                                      # the cores of all modes, each axis in the order of its edge
        A = np.pad(A, [(0, 0)] * (A.ndim - len(orders_of_axes)) + [(0, len(o[0]) - size) for o, size in zip(orders_of_axes, A.shape[-len(orders_of_axes):])])
        return np.stack([A[i][(..., *np.ix_(*(o[i] for o in orders_of_axes)))] for i in range(d)])

    (D, U, L, R), (V, H) = p.frame.supercores, p.centers
    L, R = (np.where(np.arange(d).reshape(-1, *(1,) * (A.ndim - 1)) == end, -A, A) for A, end in ((L, d - 1), (R, 0)))
    frame = moved(D, down, modes), moved(U, left, up, right[1:]), moved(L, left, down, left[1:]), moved(R, right, down, right[1:])
    frame = with_junk(rng, frame, ref.frame_real_slots(p.shape, p.frame.N, masks))
    centers = with_junk(rng, (moved(V, up, modes), moved(H, left, down, right[1:])), ref.coordinate_real_slots(p.shape, p.frame.N, masks))
    return ut3.UT3BasePointSupercores(ut3.UT3FrameSupercores(*frame, p.shape), centers), masks


def with_junk(rng, arrays, real):
    return tuple(np.where(slots, A, 1e3 * rng.standard_normal(A.shape)) for A, slots in zip(arrays, real))


def coordinates_of(v, masks, s):
    """``D, U, L, R, V, H`` without padding at place ``s`` of the stack of ``v``."""
    return *ref.frame_blocks(v.frame, masks, s[len(s) - len(v.frame.stack_shape):]), *ref.coordinate_blocks(v, masks, s)


def random_tangent(rng, p, masks, K=(), sharing=None):
    """A random vector at a base point, or a stack ``K`` of them. It is not gauged, and there is junk in its padding.

    With shared factors it is tied: the derivative of the point as its cores change, the factor of a group by ``D_g`` at each of its modes. That is
    ``V[i] = S[i] D_g``, with ``S[i]`` the product of ``U[i]`` and the center ``Hc[i]`` over their two bonds. Then ``X D[i]`` is added to ``V[i]`` and
    ``U[i] X`` subtracted from ``H[i]``, which leaves the tensor."""
    v = ref.random_tangent(rng, p.frame, masks, K)
    mD, mU, mL, mR = masks.data
    for s in np.ndindex(*v.stack_shape):
        c = s[len(K):]
        D, U, _, _, _, Hc = coordinates_of(p, masks, c)
        for group in [g for g in groups_of(sharing, v.d) if len(g) > 1]:
            D_g = rng.standard_normal(D[group[0]].shape)
            for i in group:
                S, X = np.einsum('aub,anb->un', U[i], Hc[i]), rng.standard_normal((U[i].shape[1], D[i].shape[0]))
                v.tucker_coordinates[(i,) + s][mU[(i,) + c], :v.shape[i]] = S @ D_g + X @ D[i]
                v.tt_coordinates[(i,) + s][np.ix_(mL[(i,) + c], mD[(i,) + c], mR[(i + 1,) + c])] -= np.einsum('aub,un->anb', U[i], X)
    return v


def tensor_of_covector(g, masks, s):
    """The tensor ``Z`` with ``g(p) = <Z, P>``: that of the vector with the gauged part of the coordinates of ``g``, since ``g(p)`` is the dot of the
    coordinates of ``g`` with the gauged ones of ``p`` (``test_manifold_metric.py``)."""
    D, U, L, R, V, H = coordinates_of(g, masks, s)
    V = [V_i - V_i @ D_i.T @ D_i for V_i, D_i in zip(V, D)]
    H = [H_i - np.einsum('anb,cmb,cmr->anr', L_i, L_i, H_i) for L_i, H_i in zip(L[:-1], H)] + H[-1:]
    return sum(tensor((D[:i] + [V[i]] + D[i + 1:], L[:i] + [U[i]] + R[i + 1:])) + tensor((D, L[:i] + [H[i]] + R[i + 1:])) for i in range(g.d))


def core_blocks(v, masks, s=()):
    """The two lists of real blocks of a T3, or of a vector or a covector of the core space, at place ``s`` of its stack."""
    arrays = v.supercores if isinstance(v, ut3.UT3Supercores) else v.coordinates
    c = s[len(s) - len(masks.stack_shape):]
    return ref.real_blocks(ut3.UT3Supercores(*(A[(slice(None),) + s] for A in arrays), v.shape), ut3.UT3Masks(*(m[(slice(None),) + c] for m in masks.data)))


def plus(x, p, t=1.0):
    """The cores ``x + t p``."""
    return tuple([a + t * b for a, b in zip(x_k, p_k)] for x_k, p_k in zip(x, p))


def dot(a, b):
    """The dot of two sets of cores."""
    return sum(np.sum(a_i * b_i) for a_k, b_k in zip(a, b) for a_i, b_i in zip(a_k, b_k))


def taylor(F, degree):
    """The coefficients of a polynomial ``F(t)`` of at most this degree, from its values at the roots of unity. No step size, no truncation."""
    n = degree + 1
    return np.fft.fft([F(np.exp(2j * np.pi * k / n)) for k in range(n)], axis=0).real / n


# --------------------------------------------------------------------------------------------------
# The fits
# --------------------------------------------------------------------------------------------------
def random_batch(rng, kind, x, W, order=(), C=(), weights=(), size=1.0, one_data=False):
    """Random data of ``size``, which leaves a large residual, and weights. For a probe the full weight has a stack axis of size 1,
    the same for all points; with ``one_data`` the data of the other two kinds have."""
    F, d = tuple(n + 1 for n in order), x.d
    F_in = (2,) * len(F)                                                                # a point and a direction, along which the jets are taken
    shared_C = C[:-1] + (1,) * len(C[-1:])
    if kind == 'probe':
        y = ref.random_vectors(rng, x.shape, x.N, F + W + C)
        y = dataclasses.replace(y, array=size * y.array)
        full = ref.random_vectors(rng, x.shape, x.N, F + shared_C)
    else:
        y, full = size * rng.standard_normal(F + W + (shared_C if one_data else C)), rng.uniform(0.5, 1.5, F + C)
    sample = np.stack([rng.integers(-N, N, W) for N in x.shape]) if kind == 'entries' else ref.random_vectors(rng, x.shape, x.N, F_in + W)
    block = rng.uniform(0.5, 1.5, ((d,) if kind == 'probe' else ()) + F)
    options = dict(block_weight=block if 'block' in weights else None, full_weight=full if 'full' in weights else None)
    return BATCH[kind](sample, y, **options) if kind == 'entries' else BATCH[kind](order, sample, y, **options)


def random_point(rng, shape=(4, 5, 6), C=(), tucker_ranks=(2, 3, 2), tt_ranks=(1, 2, 2, 1), sharing=None):
    """A uniform T3 with boundary legs of size 1 and gaps between its real slots. With ``sharing`` its factors are tied.

    It is drawn until every singular value of its tensor, at every edge, is zero or at least a tenth of the largest: the manifold is as curved as the smallest one
    is small, and the difference quotients and the damping have their orders only where that is mild."""
    groups = groups_of(sharing, len(shape))
    while True:
        x, masks = ref.random_t3(rng, shape, C, tucker_ranks=tucker_ranks, tt_ranks=tt_ranks, n=5, junk=1e3 if sharing is None else 1.0)
        if sharing is not None:
            x, masks = ref.tied(x, masks, sharing)
            x = ut3.UT3Supercores(*with_junk(rng, x.supercores, ref.real_slots(shape, x.N, masks)), shape)
        edges = [s / s[0] for c in np.ndindex(*C) for at in ref.edge_singular_values(ref.dense_element(x, masks, c, 'open', 'open'), groups) for s in at]
        if not any(np.any((s > 1e-10) & (s < 0.1)) for s in edges):
            return x, masks


class Fit:
    """What a test reads of a fit: the attributes that :py:func:`fit` says."""

    def __init__(self, **attributes):
        self.__dict__.update(attributes)


@functools.lru_cache(maxsize=None)
def fit(geometry, name):
    """The fit of this name in ``MANIFOLD_FITS`` or ``COREWISE_FITS``: a function ``model(hessian)``, two vectors ``p`` and ``q`` (each a stack ``K``), and for each place
    ``c`` of the stack of points the objective ``f[c]`` and the cores ``x[c]``.

    On the manifold also the tensors ``X[c]``, ``P[s]`` and ``Q[s]``, the tangent spaces ``T[c]``, and the vectors come at the frame of the base point
    ``base``: that of the geometry, which the model makes too, or with ``own_frame`` one with gaps between its real slots and junk, given as ``base_point=``."""
    case = {'manifold': MANIFOLD_FITS, 'corewise': COREWISE_FITS}[geometry][name]
    case = {**dict(order=(), C=(), K=(), sharing=None, weights=(), ridge=0.0, scale=None, own_frame=False, one_data=False, size=10.0), **case}
    rng = np.random.default_rng(0)
    x, masks = random_point(rng, C=case['C'], sharing=case['sharing'], **{k: case[k] for k in ('shape', 'tucker_ranks', 'tt_ranks') if k in case})
    batch = random_batch(rng, case['kind'], x, case['W'], case['order'], case['C'], case['weights'], case['size'], case['one_data'])
    space = {'manifold': ut3.MANIFOLD, 'corewise': ut3.COREWISE}[geometry]
    space = space if case['sharing'] is None else ut3.shared(space, case['sharing'])
    options = dict(regularizer=IdentityRegularizer(case['ridge']) if case['ridge'] else None, misfit_scale=case['scale'])
    base = space.base_point(x, masks)
    if case['own_frame']:
        base = options['base_point'] = with_other_slots(rng, *base, case['sharing'])
    make = functools.lru_cache(maxsize=None)(lambda hessian: fitting.local_model(space, batch, (x, masks), hessian=hessian, **options))

    out = Fit(model=make, point=x, masks=masks, batch=batch, C=case['C'], K=case['K'], stack=case['K'] + case['C'], sharing=case['sharing'], geometry=space,
              options=options, lead=len(case['order'] + case['W']), ridge=case['ridge'], base=base, x={c: core_blocks(x, masks, c) for c in np.ndindex(*case['C'])})
    out.places = [(s, s[len(out.K):]) for s in np.ndindex(*out.stack)]                  # those of K + C, each with its part in C
    out.on_manifold = manifold = geometry == 'manifold'
    out.f = {c: LeastSquares(case['kind'], batch, x.shape, c, case['ridge'] if manifold else 0.0, case['scale'] or 1.0) for c in out.x}
    out.X = {c: tensor(blocks) for c, blocks in out.x.items()}
    if manifold:
        out.frame_masks = base[1]
        out.p, out.q = (random_tangent(rng, base[0], out.frame_masks, case['K'], case['sharing']) for _ in range(2))
        largest = max(np.linalg.norm(ref.dense_tangent_element(out.p, out.frame_masks, s)) for s, _ in out.places)
        out.p, out.q = (v * (0.2 * min(map(np.linalg.norm, out.X.values())) / largest) for v in (out.p, out.q))      # at most a fifth of the size of the point
        out.retracted = functools.lru_cache(maxsize=None)(lambda t: make('exact').retract(out.p * t))
        out.P, out.Q = ({s: ref.dense_tangent_element(v, out.frame_masks, s) for s, _ in out.places} for v in (out.p, out.q))
        out.T = {c: tangent_space(out.x[c], case['sharing']) for c in out.x}
    else:
        out.p, out.q = (random_core_vector(rng, x, masks, case['K'], case['sharing']) for _ in range(2))
    return out


def random_core_vector(rng, x, masks, K=(), sharing=None):
    """A random vector of the core space, with junk in its padding; tied with ``sharing``."""
    v = ref.random_corewise_vector(rng, x, masks, K)
    if sharing is None:
        return v
    first = [list(sharing).index(label) for label in sharing]
    real = [np.broadcast_to(slots.reshape(slots.shape[:1] + (1,) * len(K) + slots.shape[1:]), A.shape) for slots, A in zip(ref.real_slots(x.shape, x.N, masks), v.coordinates)]
    return dataclasses.replace(v, coordinates=with_junk(rng, (v.tucker_coordinates[first], v.tt_coordinates), real))


def for_each(manifold=(), corewise=()):
    """Runs a test once for each of these fits, each as a subtest: the test takes the fit as its argument ``it``."""
    def decorate(test):
        def run(self):
            for geometry, names in [('manifold', manifold), ('corewise', corewise)]:
                for name in names:
                    with self.subTest(geometry=geometry, fit=name):
                        test(self, fit(geometry, name))
        run.__name__, run.__doc__ = test.__name__, test.__doc__
        return run
    return decorate


# --------------------------------------------------------------------------------------------------
# What the vectors and the covectors say, in terms of the objective
# --------------------------------------------------------------------------------------------------
def linear_value(it, p, s):
    """``f`` at place ``s`` with its tensor linearized at the point: what the Gauss-Newton model is at the vector ``p``. On the manifold ``f(X + P)``. On the corewise
    geometry the regularizer is that of the cores ``x + p``."""
    c = s[len(it.K):]
    if it.on_manifold:
        return it.f[c](it.X[c] + ref.dense_tangent_element(p, it.frame_masks, s))
    x, p = it.x[c], core_blocks(p, it.masks, s)
    P = taylor(lambda t: tensor(plus(x, p, t)), 2 * it.point.d)[1]
    return it.f[c](it.X[c] + P) + 0.5 * it.ridge * dot(plus(x, p), plus(x, p))


def along(it, p, s):
    """The coefficients of the polynomial ``f(x + t p)`` on the corewise geometry, at place ``s``."""
    x, p = it.x[s[len(it.K):]], core_blocks(p, it.masks, s)

    def value(t):
        moved = plus(x, p, t)
        return it.f[s[len(it.K):]](tensor(moved)) + 0.5 * it.ridge * dot(moved, moved)
    return taylor(value, 4 * it.point.d)


def value_at(it, g, p, s, at=None):
    """The number ``g(p)`` for the covector ``g`` at place ``at`` (by default ``s``) of its stack, and the vector ``p`` at place ``s``."""
    at = s if at is None else at
    if isinstance(g, ut3.UT3CorewiseCotangentSupercores):
        return dot(core_blocks(g, it.masks, at), core_blocks(p, it.masks, s))
    return np.sum(tensor_of_covector(g, it.frame_masks, at) * ref.dense_tangent_element(p, it.frame_masks, s))


def plus_vector(p, q, t=1.0):
    return dataclasses.replace(p, coordinates=tuple(a + t * b for a, b in zip(p.coordinates, q.coordinates)))


def acceleration(it, s, t=1e-3):
    """``[R(t p) + R(-t p) - 2 X] / t^2`` for the retraction ``R`` of the model."""
    c, (forward, backward) = s[len(it.K):], (retracted(it, t, s), retracted(it, -t, s))
    return (tensor(forward) + tensor(backward) - 2 * it.X[c]) / t ** 2


def retracted(it, t, s):
    y, masks = it.retracted(t)
    return core_blocks(y, masks, s)


def curvature(it, s):
    """``<N, R(t p) + R(-t p) - 2 X> / t^2``, with ``N`` the part of ``grad f(X)`` that is normal to the tangent space."""
    c = s[len(it.K):]
    ambient = it.f[c].gradient(it.X[c])
    return np.sum((ambient - part_in(it.T[c], ambient)) * acceleration(it, s))


# --------------------------------------------------------------------------------------------------
# The point, the objective and the first derivatives
# --------------------------------------------------------------------------------------------------
class TestThePoint(unittest.TestCase):
    def test_inputs(self):
        """What the fits are there for: a frame with fewer real slots than the point; a factor that one mode of its group cannot fill alone."""
        it = fit('manifold', 'ranks not minimal')
        self.assertLess(it.frame_masks.up_mask.sum(), it.masks.tucker_edge_mask.sum())
        for geometry, name in [('manifold', 'shared'), ('corewise', 'shared')]:
            it = fit(geometry, name)
            at_modes, _ = ref.edge_ranks(it.X[()][None, ..., None])
            together, _ = ref.edge_ranks(it.X[()][None, ..., None], groups=((0, 1),))
            self.assertEqual((at_modes[0], together[0], int(it.masks.tucker_edge_mask[0].sum())), (2, 4, 4))

    @for_each(MANIFOLD_FITS)
    def test_base_point_and_frame(self, it):
        """On the manifold ``base_point`` is the point at an orthonormal frame, which is ``frame``."""
        model = it.model('exact')
        (p, masks), (frame, frame_masks) = model.base_point, model.frame
        self.assertTrue(np.all(ut3.frame_is_orthogonal(frame, frame_masks)))
        for c in np.ndindex(*it.C):
            D, _, _, R, _, H = coordinates_of(p, masks, c)
            assert_close(tensor((D, H[:1] + R[1:])), it.X[c])
            D_of_frame, _, L, _ = ref.frame_blocks(frame, frame_masks, c)
            assert_close(tensor((D_of_frame, L[:-1] + H[-1:])), it.X[c])

    @for_each(corewise=COREWISE_FITS)
    def test_corewise_base_point(self, it):
        """On the corewise geometry ``base_point`` is the point, and there is no frame."""
        x, masks = it.model('exact').base_point
        for c in np.ndindex(*it.C):
            for A, B in zip(sum(core_blocks(x, masks, c), []), sum(it.x[c], [])):
                assert_close(A, B)
        with self.assertRaises(AttributeError):
            it.model('exact').frame

    def test_shared_ties_the_point(self):
        """A shared geometry takes the point nearest it with tied factors, on both geometries the point of its own ``base_point``."""
        rng = np.random.default_rng(1)
        for space in (ut3.shared(ut3.MANIFOLD, AAB), ut3.shared(ut3.COREWISE, AAB)):
            with self.subTest(space=repr(space)):
                x, masks = ref.random_t3(rng, (5, 5, 4), tucker_ranks=(2, 2, 2), tt_ranks=(1, 2, 2, 1), junk=1.0)
                masks = ut3.UT3Masks(masks.tucker_edge_mask[[0, 0, 2]], masks.tt_edge_mask)
                batch = random_batch(rng, 'entries', x, (9,))
                model = fitting.local_model(space, batch, (x, masks))
                B, G = ref.real_blocks(x, masks)
                X = tensor(([(B[0] + B[1]) / 2] * 2 + B[2:], G))
                assert_close(model.objective_value, LeastSquares('entries', batch, x.shape)(X))

    def test_is_exact(self):
        it = fit('manifold', 'entries')
        self.assertEqual((it.model('exact').is_exact, it.model('gauss_newton').is_exact), (True, False))
        self.assertFalse(fitting.local_model(it.geometry, it.batch, (it.point, it.masks)).is_exact)        # the default


class TestObjectiveValueAndResidual(unittest.TestCase):
    @for_each(MANIFOLD_FITS, COREWISE_FITS)
    def test_objective_value(self, it):
        """``f(X)``; on the corewise geometry with the regularizer of the cores."""
        of_the_cores = 0.0 if it.on_manifold else 0.5 * it.ridge
        expected = np.reshape([f(it.X[c]) + of_the_cores * dot(it.x[c], it.x[c]) for c, f in it.f.items()], it.C)
        for hessian in ('gauss_newton', 'exact'):
            assert_close(it.model(hessian).objective_value, expected)

    @for_each(MANIFOLD_FITS, COREWISE_FITS)
    def test_residual(self, it):
        """``A X - y``, without the weights and the scale."""
        residual = it.model('exact').residual
        for c, f in it.f.items():
            assert_close(numbers(residual, it.point.shape, it.lead, c), f.residual(it.X[c]))


class TestJacobian(unittest.TestCase):
    @for_each(MANIFOLD_FITS)
    def test_manifold(self, it):
        """``A P``."""
        z = it.model('gauss_newton').jacobian(it.p)
        for s, c in it.places:
            assert_close(numbers(z, it.point.shape, it.lead, s), it.f[c].A @ it.P[s].ravel())

    @for_each(corewise=COREWISE_FITS)
    def test_corewise(self, it):
        """``A P``, with ``P`` the derivative of the tensor of ``x + t p``."""
        z = it.model('gauss_newton').jacobian(it.p)
        for s, c in it.places:
            P = taylor(lambda t: tensor(plus(it.x[c], core_blocks(it.p, it.masks, s), t)), 2 * it.point.d)[1]
            assert_close(numbers(z, it.point.shape, it.lead, s), it.f[c].A @ P.ravel())


class TestGradient(unittest.TestCase):
    @for_each(MANIFOLD_FITS)
    def test_manifold(self, it):
        """``<g, p> = [f(X + P) - f(X - P)] / 2``, for a random ``p``."""
        for hessian in ('gauss_newton', 'exact'):
            for s, c in it.places:
                f, X, P = it.f[c], it.X[c], it.P[s]
                assert_close(value_at(it, it.model(hessian).gradient, it.p, s, at=c), (f(X + P) - f(X - P)) / 2, scale=f(X) + f(P))

    @for_each(corewise=COREWISE_FITS)
    def test_corewise(self, it):
        """``<g, p>`` is the coefficient of ``t`` in ``f(x + t p)``."""
        for s, c in it.places:
            expected = along(it, it.p, s)[1]
            for hessian in ('gauss_newton', 'exact'):
                assert_close(value_at(it, it.model(hessian).gradient, it.p, s, at=c), expected)


# --------------------------------------------------------------------------------------------------
# Gauss-Newton: exact identities
# --------------------------------------------------------------------------------------------------
class TestGaussNewton(unittest.TestCase):
    """``f`` linearized at the point is a quadratic function ``m`` of the vector, and the model is that function."""

    @for_each(MANIFOLD_FITS, COREWISE_FITS)
    def test_evaluate(self, it):
        """``evaluate(p) = m(p)``: the objective itself at ``X + P``."""
        assert_close(it.model('gauss_newton').evaluate(it.p), np.reshape([linear_value(it, it.p, s) for s, _ in it.places], it.stack))

    @for_each(MANIFOLD_FITS, COREWISE_FITS)
    def test_gn_quadratic(self, it):
        """``gn_quadratic(p) = m(p) + m(-p) - 2 m(0)``, of an exact model too; and it is ``quadratic`` of a Gauss-Newton one."""
        expected = np.reshape([sum(linear_value(it, it.p * t, s) * w for t, w in [(1.0, 1), (-1.0, 1), (0.0, -2)]) for s, _ in it.places], it.stack)
        for actual in (it.model('gauss_newton').gn_quadratic(it.p), it.model('exact').gn_quadratic(it.p), it.model('gauss_newton').quadratic(it.p)):
            assert_close(actual, expected, scale=np.abs(expected).max() + np.max(it.model('exact').objective_value))

    @for_each(MANIFOLD_FITS, COREWISE_FITS)
    def test_gn_hessian(self, it):
        """``<q, H p> = m(p + q) - m(p) - m(q) + m(0)``, of an exact model too; and it is ``hessian`` of a Gauss-Newton one."""
        products = it.model('gauss_newton').gn_hessian(it.p), it.model('exact').gn_hessian(it.p), it.model('gauss_newton').hessian(it.p)
        for s, _ in it.places:
            m = lambda v: linear_value(it, v, s)
            expected = m(plus_vector(it.p, it.q)) - m(it.p) - m(it.q) + m(it.p * 0.0)
            for Hp in products:
                assert_close(value_at(it, Hp, it.q, s), expected, scale=m(it.p) + m(it.q))


# --------------------------------------------------------------------------------------------------
# The exact Hessian
# --------------------------------------------------------------------------------------------------
class TestExactHessianOnTheManifold(unittest.TestCase):
    """The curvature term is at least a twentieth of the Gauss-Newton one in every fit here, and is larger in some. The retraction is moved by ``t = 1e-3`` times a
    vector of at most a fifth of the size of the point. The error of a difference quotient is then of order ``t^2``, and 1e-5 as measured; rounding adds about 1e-7."""
    RTOL = 1e-4

    @for_each(MANIFOLD_FITS)
    def test_split_form(self, it):
        """The curvature part of ``<p, H p>`` is ``<N, R(t p) + R(-t p) - 2 X> / t^2``."""
        model = it.model('exact')
        expected, Cp = np.reshape([curvature(it, s) for s, _ in it.places], it.stack), model.curvature_hessian(it.p)
        self.assertGreater(np.abs(expected).max(), 0.05 * np.max(model.gn_quadratic(it.p)))
        assert_close(model.curvature_quadratic(it.p), expected, rtol=self.RTOL)
        for s, _ in it.places:
            assert_close(value_at(it, Cp, it.p, s), expected[s], rtol=self.RTOL, scale=np.abs(expected).max())

    def test_error_of_the_split_form(self):
        """The error of the difference quotient falls by four when ``t`` is halved, or by more: what it converges to is ``curvature_quadratic(p)``."""
        it = fit('manifold', 'entries')
        ambient = it.f[()].gradient(it.X[()])
        N = ambient - part_in(it.T[()], ambient)
        errors = [np.sum(N * acceleration(it, (), t)) - it.model('exact').curvature_quadratic(it.p) for t in (2e-2, 1e-2)]
        self.assertGreater(abs(errors[0]), 3.5 * abs(errors[1]))

    @for_each(MANIFOLD_FITS)
    def test_derivative_of_the_gradient(self, it):
        """``H p`` is the part in ``T`` of the central difference of the gradients at ``R(t p)`` and ``R(-t p)``. For one vector at each point: each difference
        needs two more tangent spaces."""
        Hp, t = it.model('exact').hessian(it.p), 1e-3
        for c in it.f:
            s = tuple(size - 1 for size in it.K) + c
            forward, backward = (part_in(tangent_space(y, it.sharing), it.f[c].gradient(tensor(y))) for y in (retracted(it, t, s), retracted(it, -t, s)))
            assert_close(part_in(it.T[c], tensor_of_covector(Hp, it.frame_masks, s)), part_in(it.T[c], forward - backward) / (2 * t), rtol=self.RTOL)

    @for_each(MANIFOLD_FITS)
    def test_symmetric(self, it):
        """``<q, H p> = <p, H q>``, to rounding."""
        for product in (it.model('exact').hessian, it.model('exact').curvature_hessian):
            Hp, Hq = product(it.p), product(it.q)
            for s, _ in it.places:
                assert_close(value_at(it, Hp, it.q, s), value_at(it, Hq, it.p, s), scale=np.linalg.norm(tensor_of_covector(Hp, it.frame_masks, s)) * np.linalg.norm(it.Q[s]))

    @for_each(MANIFOLD_FITS)
    def test_the_parts_add_up(self, it):
        """``quadratic(p) = <p, H p>`` is the sum of its two parts, and ``hessian(p)`` that of its two."""
        model = it.model('exact')
        quadratic = model.quadratic(it.p)
        assert_close(quadratic, model.gn_quadratic(it.p) + model.curvature_quadratic(it.p))
        Hp, GNp, Cp = model.hessian(it.p), model.gn_hessian(it.p), model.curvature_hessian(it.p)
        for s, _ in it.places:
            assert_close(value_at(it, Hp, it.p, s), quadratic[s], scale=np.abs(quadratic).max())
            assert_close(*(sum(tensor_of_covector(g, it.frame_masks, s) for g in parts) for parts in ([Hp], [GNp, Cp])))

    @for_each(MANIFOLD_FITS)
    def test_evaluate(self, it):
        """``evaluate(p) = f + <g, p> + 1/2 <p, H p>``: that is ``f(X + P)`` and half the curvature part."""
        model = it.model('exact')
        linear = np.reshape([linear_value(it, it.p, s) for s, _ in it.places], it.stack)
        assert_close(model.evaluate(it.p), linear + 0.5 * model.curvature_quadratic(it.p))

    def test_flat(self):
        """Where the tangent space is every tensor there is no curvature: one mode, and every rank as large as the shape allows."""
        rng = np.random.default_rng(0)
        for name, options in [('one mode', dict(shape=(5,), tucker_ranks=(1,), tt_ranks=(1, 1))),
                              ('largest ranks', dict(shape=(2, 3, 2), tucker_ranks=(2, 3, 2), tt_ranks=(1, 2, 2, 1)))]:
            with self.subTest(name=name):
                x, masks = random_point(rng, **options)
                model = fitting.local_model(ut3.MANIFOLD, random_batch(rng, 'apply', x, (20,), size=10.0), (x, masks), hessian='exact')
                base, frame_masks = model.base_point
                self.assertEqual(tangent_space(core_blocks(x, masks)).shape[1], np.prod(x.shape))
                p = random_tangent(rng, base, frame_masks, (3,))
                size = model.gn_quadratic(p).max()
                assert_close(model.curvature_quadratic(p), np.zeros(3), scale=size)
                assert_close(model.quadratic(p), model.gn_quadratic(p))
                for s in range(3):
                    Hp, GNp = (tensor_of_covector(g, frame_masks, (s,)) for g in (model.hessian(p), model.gn_hessian(p)))
                    assert_close(Hp, GNp)
                    assert_close(tensor_of_covector(model.curvature_hessian(p), frame_masks, (s,)), np.zeros(x.shape), scale=np.abs(GNp).max())


    def test_a_singular_value_of_zero(self):
        """At a point with a real slot that holds zeros, as after padding to a larger rank, the lift is singular and the manifold has no tangent space. The Gauss-Newton
        model is still that of the span of the frame, and the exact Hessian is finite and symmetric."""
        rng = np.random.default_rng(0)
        for sharing in (None, AAB):
            with self.subTest(sharing=sharing):
                x, masks = random_point(rng, (5, 5, 4), tucker_ranks=(3, 3, 3), tt_ranks=(1, 2, 3, 1), sharing=sharing)
                x.tt_supercore[1][..., np.flatnonzero(masks.tt_edge_mask[2])[0]] = 0.0
                for i in (0, 1):                                 # each mode's own first real slot; where the two are tied it is one slot
                    x.tucker_supercore[i, np.flatnonzero(masks.tucker_edge_mask[i])[0]] = 0.0
                geometry, batch = ut3.MANIFOLD if sharing is None else ut3.shared(ut3.MANIFOLD, sharing), random_batch(rng, 'probe', x, (6,), size=10.0)
                model = fitting.local_model(geometry, batch, (x, masks), hessian='exact')
                base, frame_masks = model.base_point
                p, q = (random_tangent(rng, base, frame_masks, sharing=sharing) for _ in range(2))
                P, Q = (ref.dense_tangent_element(v, frame_masks) for v in (p, q))
                f, X = LeastSquares('probe', batch, x.shape), tensor(core_blocks(x, masks))
                assert_close(model.gn_quadratic(p), f(X + P) + f(X - P) - 2 * f(X), scale=f(X) + f(P))
                Hp, Hq = (tensor_of_covector(model.hessian(v), frame_masks, ()) for v in (p, q))
                assert_close(np.sum(Hp * Q), np.sum(Hq * P), scale=np.linalg.norm(Hp) * np.linalg.norm(Q))

class TestExactHessianOnTheCorewiseGeometry(unittest.TestCase):
    """``f(x + t p)`` is a polynomial in ``t``, and ``1/2 <p, H p>`` its coefficient of ``t^2``."""

    @for_each(corewise=COREWISE_FITS)
    def test_quadratic_and_evaluate(self, it):
        """``quadratic(p)`` is twice the coefficient of ``t^2``, the curvature part what Gauss-Newton leaves of it, and ``evaluate(p)`` the first three terms at ``t = 1``."""
        model = it.model('exact')
        coefficients = [along(it, it.p, s) for s, _ in it.places]
        quadratic = np.reshape([2 * a[2] for a in coefficients], it.stack)
        assert_close(model.quadratic(it.p), quadratic)
        assert_close(model.curvature_quadratic(it.p), quadratic - model.gn_quadratic(it.p), scale=np.abs(quadratic).max())
        self.assertGreater(np.abs(model.curvature_quadratic(it.p)).max(), 0.05 * np.max(model.gn_quadratic(it.p)))
        assert_close(model.evaluate(it.p), np.reshape([np.sum(a[:3]) for a in coefficients], it.stack), scale=np.max(model.objective_value))

    @for_each(corewise=COREWISE_FITS)
    def test_hessian(self, it):
        """``<q, H p>`` is the coefficient of ``t^2`` along ``p + q``, less those along ``p`` and along ``q``."""
        Hp, GNp, Cp = (product(it.p) for product in (it.model('exact').hessian, it.model('exact').gn_hessian, it.model('exact').curvature_hessian))
        for s, _ in it.places:
            both, p, q = (along(it, v, s)[2] for v in (plus_vector(it.p, it.q), it.p, it.q))
            assert_close(value_at(it, Hp, it.q, s), both - p - q, scale=abs(p) + abs(q))
            assert_close(value_at(it, GNp, it.q, s) + value_at(it, Cp, it.q, s), both - p - q, scale=abs(p) + abs(q))


class TestCurvatureDamping(unittest.TestCase):
    """The damping ``e`` replaces a reciprocal singular value ``1/s`` of the point by ``s / (s^2 + (e |X|)^2)``, in the curvature term only. So the term is wrong by
    ``O(e^2)``, and nothing else is."""

    def test_error_is_of_second_order(self):
        for name in ('entries', 'a stack of points'):
            with self.subTest(fit=name):
                it = fit('manifold', name)
                damped = lambda e: fitting.local_model(it.geometry, it.batch, (it.point, it.masks), hessian='exact', curvature_damping=e, **it.options)
                exact = damped(0.0).curvature_quadratic(it.p)
                assert_close(it.model('exact').curvature_quadratic(it.p), exact)                                                # the default is small
                large, small = (np.abs(damped(e).curvature_quadratic(it.p) - exact) for e in (2e-3, 1e-3))
                self.assertTrue(np.all((3.5 < large / small) & (large / small < 4.5)), large / small)
                assert_close(damped(1e-1).gn_quadratic(it.p), it.model('exact').gn_quadratic(it.p))

    def test_is_relative_to_the_point(self):
        """With the point and the data both 100 times as large the normal gradient is, too, and the manifold curves 100 times less: the curvature term stays, damped or
        not, because ``e |X|`` grows with the point."""
        it = fit('manifold', 'entries')
        (p, frame_masks), x = it.base, it.point
        larger = ut3.UT3Supercores(x.tucker_supercore, np.concatenate([100 * x.tt_supercore[:1], x.tt_supercore[1:]]), x.shape)
        base = dataclasses.replace(p, centers=tuple(100 * A for A in p.centers)), frame_masks
        batch = dataclasses.replace(it.batch, y=100 * it.batch.y)
        term = lambda batch, x, base, e: fitting.local_model(it.geometry, batch, (x, it.masks), hessian='exact', curvature_damping=e, base_point=base).curvature_quadratic(it.p)
        assert_close(term(batch, larger, base, 1e-2), term(it.batch, x, it.base, 1e-2))
        self.assertGreater(abs(term(it.batch, x, it.base, 1e-2) / term(it.batch, x, it.base, 0.0) - 1), 1e-5)       # it is damped

    def test_one_for_each_point(self):
        """One damping for each point: each has the term that this damping gives it."""
        it = fit('manifold', 'a stack of points')
        damped = lambda e: fitting.local_model(it.geometry, it.batch, (it.point, it.masks), hessian='exact', curvature_damping=e, **it.options).curvature_quadratic(it.p)
        both = damped(np.array([1e-1, 1e-2]))
        assert_close(both, np.stack([damped(1e-1)[:, 0], damped(1e-2)[:, 1]], axis=1))
        self.assertGreater(np.abs(damped(1e-1) - damped(1e-2)).min(), 1e-6 * np.abs(both).max())


# --------------------------------------------------------------------------------------------------
# The step, and what must not matter
# --------------------------------------------------------------------------------------------------
class TestRetract(unittest.TestCase):
    @for_each(MANIFOLD_FITS)
    def test_manifold(self, it):
        """``R(t p) - (X + t P)`` is ``O(t^2)``, at no more than the ranks of the point, and tied where factors are shared."""
        for s, c in it.places:
            Y = [retracted(it, t, s) for t in (2e-3, 1e-3)]
            errors = [np.linalg.norm(tensor(y) - it.X[c] - t * it.P[s]) for y, t in zip(Y, (2e-3, 1e-3))]
            self.assertTrue(3.5 < errors[0] / errors[1] < 4.5, errors)
            for y, x in zip(sum(Y[0], []), sum(it.x[c], [])):
                self.assertTrue(np.all(np.less_equal(y.shape, x.shape)), (y.shape, x.shape))
            for group in groups_of(it.sharing, it.point.d):
                for i in group:
                    assert_close(Y[0][0][i], Y[0][0][group[0]])

    @for_each(corewise=COREWISE_FITS)
    def test_corewise(self, it):
        """``x + p``, core by core."""
        y, masks = it.model('gauss_newton').retract(it.p)
        for s, c in it.places:
            for A, B in zip(sum(core_blocks(y, masks, s), []), sum(plus(it.x[c], core_blocks(it.p, it.masks, s)), [])):
                assert_close(A, B)


class TestPlan(unittest.TestCase):
    """How the engine runs is not what it computes."""

    def assert_same_model(self, model, it):
        assert_close(model.evaluate(it.p), it.model('exact').evaluate(it.p))
        assert_close(*(tensor_of_covector(m.hessian(it.p), it.frame_masks, (0, 0)) for m in (model, it.model('exact'))))

    def test_same_model(self):
        """Eight chunks of five samples give the same model, and so does one that holds nothing between its queries."""
        it = fit('manifold', 'applies, jets')
        chunked, bare = (fitting.local_model(it.geometry, it.batch, (it.point, it.masks), hessian='exact', plan=plan, **it.options)
                         for plan in (fitting.Plan(chunk_ndim=1), fitting.Plan(hold=())))
        self.assertEqual(len(bare.held.keys()), 0)
        self.assertGreater(len(chunked.held.keys()), 0)
        self.assert_same_model(chunked, it)
        self.assert_same_model(bare, it)


class TestTheSameFrame(unittest.TestCase):
    def test_other_padding(self):
        """A vector at a frame that differs from the model's in its padding only is at the same frame."""
        it, rng = fit('manifold', 'applies, jets'), np.random.default_rng(5)
        frame = it.p.frame
        other = ut3.UT3FrameSupercores(*with_junk(rng, frame.supercores, ref.frame_real_slots(frame.shape, frame.N, it.frame_masks)), frame.shape)
        p = ut3.UT3TangentSupercores(other, it.p.coordinates)
        assert_close(it.model('exact').evaluate(p), it.model('exact').evaluate(it.p))


# --------------------------------------------------------------------------------------------------
# What is refused
# --------------------------------------------------------------------------------------------------
METHODS = ('jacobian', 'gn_quadratic', 'gn_hessian', 'hessian', 'quadratic', 'curvature_hessian', 'curvature_quadratic', 'evaluate', 'retract')


class TestLocalModelRefuses(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.x, self.masks = random_point(self.rng)
        self.batch = random_batch(self.rng, 'probe', self.x, (4,))

    def test_misfits_from_shapes(self):
        """Refused in both modes: read from types and shapes."""
        x, masks, batch, rng = self.x, self.masks, self.batch, self.rng
        point, wide = (x, masks), lambda **ranks: ref.random_t3(rng, x.shape, N=x.N, junk=1.0, **ranks)
        other_x, other_masks = random_point(rng, (4, 5, 5))
        wider = lambda v: ut3.PackedVectors(np.pad(v.array, [(0, 0)] * (v.array.ndim - 1) + [(0, 1)]), v.mode_sizes)
        base = ut3.MANIFOLD.base_point(x, masks)
        other_base = ut3.MANIFOLD.base_point(*random_point(rng, (4, 5, 5)))

        def other_leg(end):                                             # the base point with the slots of that leg one place on, in the masks and in the cores
            (D, U, L, R), (V, H), (down, up, left, right) = base[0].frame.supercores, base[0].centers, (m.copy() for m in base[1].data)
            U, L, R, H = (A.copy() for A in (U, L, R, H))
            for A in ((U, L, H) if end == 0 else (U, R, H)):
                A[-end] = np.roll(A[-end], 1, axis=-1 if end else -3)
            (left if end == 0 else right)[-end] = np.roll((left if end == 0 else right)[-end], 1, axis=-1)
            return ut3.UT3BasePointSupercores(ut3.UT3FrameSupercores(D, U, L, R, x.shape), (V, H)), ut3.UT3FrameMasks(down, up, left, right)

        three = tuple(rng.standard_normal((4, N)) for N in x.shape)
        cases = [
            ('a point without its masks',        dict(x=x), TypeError),
            ('masks of another width',           dict(x=(x, ut3.UT3Masks(masks.tucker_edge_mask[..., :-1], masks.tt_edge_mask))), ValueError),
            ('a batch of the backend',           dict(batch=batch.data), TypeError),
            ('a ragged batch',                   dict(batch=fitting.ProbeBatch((), three, three)), TypeError),
            ('a batch of another width',         dict(batch=fitting.ProbeBatch((), wider(batch.sample), wider(batch.y))), ValueError),
            ('a batch of other mode sizes',      dict(batch=random_batch(rng, 'probe', other_x, (4,))), ValueError),
            ('data of a stack of points',        dict(batch=random_batch(rng, 'probe', x, (4,), C=(2,))), ValueError),
            ('a wide left leg',                  dict(x=wide(legs=(2, 1))), ValueError),
            ('a wide right leg',                 dict(x=wide(legs=(1, 2))), ValueError),
            ('a wide leg, corewise',             dict(x=wide(legs=(1, 2)), geometry=ut3.COREWISE), ValueError),
            ('a geometry of the older package',  dict(geometry=older_manifold.MANIFOLD), TypeError),
            ('no geometry',                      dict(geometry='manifold'), TypeError),
            ('groups of unequal modes',          dict(geometry=ut3.shared(ut3.MANIFOLD, AAB)), ValueError),
            ('an unknown Hessian',               dict(hessian='newton'), ValueError),
            ('damping and Gauss-Newton',         dict(curvature_damping=1e-3), ValueError),
            ('a negative damping',               dict(curvature_damping=-1e-3, hessian='exact'), ValueError),
            ('damping, corewise',                dict(curvature_damping=1e-3, hessian='exact', geometry=ut3.COREWISE), ValueError),
            ('a number as the regularizer',      dict(regularizer=1.0), TypeError),
            ('a base point, corewise',           dict(base_point=base, geometry=ut3.COREWISE), ValueError),
            ('a base point without its masks',   dict(base_point=base[0]), TypeError),
            ('a base point of other sizes',      dict(base_point=other_base), ValueError),
            ('a wide leg beside a base point',   dict(x=wide(legs=(1, 2)), base_point=base), ValueError),
            ('a left leg in another slot',       dict(base_point=other_leg(0)), ValueError),
            ('a right leg in another slot',      dict(base_point=other_leg(1)), ValueError),
        ]
        fitting.local_model(ut3.MANIFOLD, batch, point, base_point=base)                        # what the cases change is accepted
        for name, change, error in cases:
            for mode in (safety.safe, safety.unsafe):
                with self.subTest(case=name, mode=mode.__name__), mode(), self.assertRaises(error):
                    fitting.local_model(**{**dict(geometry=ut3.MANIFOLD, batch=batch, x=point), **change})

    def test_base_point_of_another_tensor(self):
        """Refused in safe mode, from the numbers: another tensor, a frame that is not orthonormal, centers that do not fit the frame, factors that are not tied. Of
        a stack of two points only the second is wrong."""
        x, masks = ref.tied(*ref.random_t3(self.rng, (5, 5, 4), (2,), tucker_ranks=(2, 2, 2), tt_ranks=(1, 2, 2, 1), junk=1.0), AAB)
        batch, second = random_batch(self.rng, 'probe', x, (4,), C=(2,)), np.array([1.0, 2.0])
        base, frame_masks = ut3.MANIFOLD.base_point(x, masks)
        (D, U, L, R), (Vc, Hc) = base.frame.supercores, base.centers
        doubled = dataclasses.replace(base, centers=(second[:, None, None] * Vc, second[:, None, None, None] * Hc))
        stretched = dataclasses.replace(base, frame=ut3.UT3FrameSupercores(D, U, second[:, None, None, None] * L, R, x.shape))
        one_center = dataclasses.replace(base, centers=(second[:, None, None] * Vc, Hc))
        B, G = x.supercores[0].copy(), x.supercores[1]
        B[1, 1] *= np.linspace(1, 2, B.shape[-1])
        untied = ut3.UT3Supercores(B, G, x.shape)
        cases = [('another tensor', ut3.MANIFOLD, x, (doubled, frame_masks)), ('not orthonormal', ut3.MANIFOLD, x, (stretched, frame_masks)),
                 ('not consistent', ut3.MANIFOLD, x, (one_center, frame_masks)), ('not tied', ut3.shared(ut3.MANIFOLD, AAB), untied, ut3.MANIFOLD.base_point(untied, masks))]
        fitting.local_model(ut3.shared(ut3.MANIFOLD, AAB), batch, (x, masks), base_point=(base, frame_masks))            # what the cases change is accepted
        for name, geometry, point, given in cases:
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    fitting.local_model(geometry, batch, (point, masks), base_point=given)
                with safety.unsafe():
                    fitting.local_model(geometry, batch, (point, masks), base_point=given)


class TestAVectorElsewhereIsRefused(unittest.TestCase):
    """Every method that takes a vector refuses one that is not at the point of the model."""

    def refused(self, model, cases, modes=(safety.safe, safety.unsafe)):
        for method in METHODS:
            for name, p, error in cases:
                for mode in modes:
                    with self.subTest(method=method, case=name, mode=mode.__name__), mode(), self.assertRaises(error):
                        getattr(model, method)(p)

    def test_manifold(self):
        rng = np.random.default_rng(0)
        it = fit('manifold', 'a stack of points')
        frame, masks = it.model('exact').frame
        V, H = it.p.coordinates
        wide = lambda A, *axes: np.pad(A, [(0, int(k in axes)) for k in range(-A.ndim, 0)])
        D, U, L, R = frame.supercores
        wider = ut3.UT3TangentSupercores(ut3.UT3FrameSupercores(wide(D, -2), U, wide(L, -2), wide(R, -2), frame.shape), (V, wide(H, -2)))
        other_sizes = ut3.UT3TangentSupercores(ut3.UT3FrameSupercores(D, U, L, R, (4, 5, 5)), (V, H))
        self.refused(it.model('exact'), [
            ('a frame stored at another width', wider, ValueError),
            ('other mode sizes', other_sizes, ValueError),
            ('a covector', ut3.UT3CotangentSupercores(frame, (V, H)), TypeError),
            ('a corewise vector', ref.random_corewise_vector(rng, it.point, it.masks), TypeError),
        ])
        for k, real in enumerate(ref.frame_real_slots(frame.shape, frame.N, masks)):                          # one real number of D, U, L or R changed, at the second point
            cores = [A.copy() for A in frame.supercores]
            cores[k][(1, 1, *np.argwhere(real[1, 1])[0])] += 0.1
            elsewhere = ut3.UT3TangentSupercores(ut3.UT3FrameSupercores(*cores, frame.shape), (V, H))
            self.refused(it.model('exact'), [('another number in %s' % 'DULR'[k], elsewhere, ValueError)], [safety.safe])
        with safety.unsafe():
            assert_close(it.model('exact').evaluate(elsewhere), it.model('exact').evaluate(it.p))         # its coordinates are read at the frame of the model

    def test_corewise(self):
        it = fit('corewise', 'probes')
        dB, dG = it.p.coordinates
        self.refused(it.model('exact'), [
            ('another width', ut3.UT3CorewiseTangentSupercores((np.pad(dB, [(0, 0), (0, 1), (0, 0)]), np.pad(dG, [(0, 0), (0, 0), (0, 1), (0, 0)])), it.p.shape), ValueError),
            ('other mode sizes', ut3.UT3CorewiseTangentSupercores((dB, dG), (4, 5, 5)), ValueError),
            ('a covector', ut3.UT3CorewiseCotangentSupercores((dB, dG), it.p.shape), TypeError),
        ])

    def test_untied(self):
        """With shared factors, a vector that is not tied is refused in safe mode, also as the last of a stack of tied ones. In unsafe mode the methods compute."""
        rng = np.random.default_rng(0)
        for geometry in ('manifold', 'corewise'):
            it = fit(geometry, 'shared')
            model = it.model('exact')
            untied = random_tangent(rng, it.base[0], it.frame_masks) if it.on_manifold else random_core_vector(rng, it.point, it.masks)
            v = dataclasses.replace(it.p, coordinates=tuple(np.concatenate([A, B[:, None]], axis=1) for A, B in zip(it.p.coordinates, untied.coordinates)))
            self.refused(model, [('not tied', v, ValueError)], [safety.safe])
            with safety.unsafe():
                for method in METHODS:
                    getattr(model, method)(v)

    def test_curvature_of_a_gauss_newton_model(self):
        it = fit('manifold', 'entries')
        for method in ('curvature_hessian', 'curvature_quadratic'):
            with self.subTest(method=method), self.assertRaises(ValueError):
                getattr(it.model('gauss_newton'), method)(it.p)


if __name__ == '__main__':
    unittest.main()
