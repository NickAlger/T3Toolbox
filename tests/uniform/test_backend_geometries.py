# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The geometries that the optimizers work through on the uniform layer, ``UT3ManifoldGeometryOps`` and ``UT3CorewiseGeometryOps``, the objective at a point,
and the two preparations of a fit: ``uniform_minimal`` for the start and ``pack_batch`` for the data.

A point is ``x = (cores, masks)``, with boundary legs of size one, a limitation of the fits. Its tensor is ``X``.

- **Manifold.** At a point with frame ``(D, U, L, R)`` and centers ``(Vc, Hc)``, a vector is a pair ``(V, H)`` and stands for its tensor, a sum of chains (see
  ``_uniform_reference``). It is gauged when ``V[i] D[i]^T = 0`` at each mode, and ``L[i]^T H[i] = 0``, over the left bond and the Tucker edge, at each mode but
  the last. Gauged vectors have the inner product of their tensors.
- **Manifold with sharing.** The Tucker factors are equal within groups of modes. A vector is tied when the ``V[i]`` of a group come from one change ``E`` of
  the factor: ``V[i] = S[i] E``, where ``S[i]`` is ``U[i]`` and ``Hc[i]``, contracted over their two bonds, (up edge) x (down edge).
- **Corewise.** A vector is a change ``(dB, dG)`` of the cores, with the dot product of the real entries. With sharing it is tied when the ``dB`` of a group are
  equal.
"""
import unittest

import numpy as np

import _uniform_reference as ref
import t3toolbox.backend.reference.sampling_definitions as definitions
import t3toolbox.uniform as ut3
from _uniform_reference import assert_close
from t3toolbox.backend.optimization.fitting import ApplyBatch, EntriesBatch, Plan, ProbeBatch, point_objective, uniform_minimal
from t3toolbox.backend.optimization.geometry import DEFAULT_CURVATURE_DAMPING, UT3CorewiseGeometryOps, UT3ManifoldGeometryOps
from t3toolbox.backend.optimization.regularization import IdentityRegularizer
from t3toolbox.backend.optimization.uniform_fitting import pack_batch

SHAPE, SHARING, GROUP = (5, 4, 5), 'aba', (0, 2)
# Two stack elements, one in each column. In the first, mode 2 has Tucker rank 3 and can use 2; in the second, bond 1 has rank 4 and can use 2.
STACKED = dict(stack=(2,), tucker_ranks=np.array([[3, 2], [2, 3], [3, 2]]), tt_ranks=np.array([[1, 1], [3, 4], [2, 3], [1, 1]]))
SINGLE = dict(tucker_ranks=[3, 2, 3], tt_ranks=[1, 3, 2, 1])                                          # the first of the two
ONE_MODE = dict(shape=(5,), tucker_ranks=3, tt_ranks=1)


# --------------------------------------------------------------------------------------------------
# Points and vectors
# --------------------------------------------------------------------------------------------------
def with_junk(rng, arrays, real):
    return tuple(np.where(where, A, 1e3 * rng.standard_normal(A.shape)) for A, where in zip(arrays, real))


def random_x(rng, sharing=None, shape=SHAPE, **options):
    """A random T3 ``(x, masks)`` with legs of size one, junk in its padding, and equal Tucker factors where ``sharing`` has equal labels."""
    x, masks = ref.random_t3(rng, shape, legs=(1, 1), junk=1.0, **options)
    if sharing is not None:
        x, masks = ref.tied(x, masks, sharing)
    return ut3.UT3Supercores(*with_junk(rng, x.supercores, ref.real_slots(shape, x.N, masks)), shape), masks


def pair(x, masks):
    """A point as the geometries take it."""
    return x.supercores, masks.data


def as_t3(point, shape=SHAPE):
    cores, masks = point
    return ut3.UT3Supercores(*cores, shape), ut3.UT3Masks(*masks)


def as_point(frame_data, centers):
    *supercores, shape, masks = frame_data
    return ut3.UT3BasePointSupercores(ut3.UT3FrameSupercores(*supercores, shape), centers), ut3.UT3FrameMasks(*masks)


def data_of(p, masks):
    """A frame as the geometries take it."""
    return (*p.frame.supercores, p.shape, masks.data)


def random_point(rng, geometry, extra=(1, 0, 1, 3), **options):
    """A base point ``(p, masks)`` of a random T3. The slots of its down, up, left and right edges are put in another order, each with ``extra`` slots before
    them that are not real, so that there are gaps, junk, and four widths."""
    sharing = [min(group) for i in range(len(geometry.shape)) for group in geometry.groups if i in group] or None
    p, masks = as_point(*geometry.base_point(pair(*random_x(rng, sharing, geometry.shape, **options))))
    slots = [np.append(np.zeros(k, dtype=int), rng.permutation(mask.shape[-1])) for k, mask in zip(extra, masks.data)]
    masks = ut3.UT3FrameMasks(*(mask[..., order] & (np.arange(len(order)) >= k) for k, mask, order in zip(extra, masks.data, slots)))
    (down, up, left, right), modes = slots, np.arange(p.frame.N)
    pick = lambda A, *axes: A[(..., *np.ix_(*axes))]
    (D, U, L, R), (V, H) = p.frame.supercores, p.centers
    frame = pick(D, down, modes), pick(U, left, up, right), pick(L, left, down, left), pick(R, right, down, right)
    centers = pick(V, up, modes), pick(H, left, down, right)
    frame = ut3.UT3FrameSupercores(*with_junk(rng, frame, ref.frame_real_slots(p.shape, p.frame.N, masks)), p.shape)
    return ut3.UT3BasePointSupercores(frame, with_junk(rng, centers, ref.coordinate_real_slots(p.shape, p.frame.N, masks))), masks


def S_of(p, masks, c=()):
    U, Hc = ref.frame_blocks(p.frame, masks, c)[1], ref.coordinate_blocks(p, masks, c)[1]
    return [np.einsum('aub,anb->un', U_i, H_i) for U_i, H_i in zip(U, Hc)]


def random_gauged(rng, p, masks, K=(), group=()):
    """A gauged vector at an orthonormal frame, or a stack ``K`` of them, tied at the modes of ``group``."""
    v = ref.random_tangent(rng, p.frame, masks, K)
    mD, mU, mL, mR = masks.data
    for s in np.ndindex(*v.stack_shape):
        c = s[len(K):]
        D, _, L, _ = ref.frame_blocks(p.frame, masks, c)
        V, H = ref.coordinate_blocks(v, masks, s)
        E = rng.standard_normal(D[0].shape)
        for i in range(p.d):
            V_i = S_of(p, masks, c)[i] @ E if i in group else V[i]
            v.tucker_coordinates[(i,) + s][mU[(i,) + c], :p.shape[i]] = V_i - V_i @ D[i].T @ D[i]
            if i < p.d - 1:
                H_i = H[i] - np.einsum('anc,xyc,xyb->anb', L[i], L[i], H[i])
                v.tt_coordinates[(i,) + s][np.ix_(mL[(i,) + c], mD[(i,) + c], mR[(i + 1,) + c])] = H_i
    return v


def dense_point(p, masks, c=()):
    """``X``: the chain with the first center in its place."""
    D, _, _, R = ref.frame_blocks(p.frame, masks, c)
    return ref.chain(D, [ref.coordinate_blocks(p, masks, c)[1][0]] + R[1:])[0, ..., 0]


def dense_points(p, masks):
    return np.stack([dense_point(p, masks, c) for c in np.ndindex(*p.frame.stack_shape)]).reshape(p.frame.stack_shape + p.shape)


def over_K(real, K):
    """``real``, ``(d,) + rest``, repeated over a stack ``K`` after the mode axis."""
    return [np.broadcast_to(r.reshape(r.shape[:1] + (1,) * len(K) + r.shape[1:]), r.shape[:1] + K + r.shape[1:]) for r in real]


def entries(arrays, real):
    """The real entries, and zero elsewhere."""
    return [np.where(where, A, 0.0) for A, where in zip(arrays, real)]


def dot(a, b, real):
    """The dot product of the real entries of two pairs of arrays, for each element of the stack that stands after the mode axis."""
    return sum((A * B).sum(axis=(0, *range(-k, 0))) for A, B, k in zip(entries(a, real), entries(b, real), (2, 3)))


def assert_refused(test, calls):
    """Each of the calls ``name, function, *arguments`` is refused."""
    for name, function, *arguments in calls:
        with test.subTest(name), test.assertRaises((TypeError, ValueError)):
            function(*arguments)


# --------------------------------------------------------------------------------------------------
# What the two geometries have in common
# --------------------------------------------------------------------------------------------------
class TestParameters(unittest.TestCase):
    """A geometry is its shape and its groups, and is compared by them: it is a part of the key of a compiled program."""

    def test_equal(self):
        """Equal parameters, however they were given, make equal geometries with equal hashes."""
        for cls in (UT3ManifoldGeometryOps, UT3CorewiseGeometryOps):
            plain, shared = cls((5, 4, 5)), cls((5, 4, 5)).with_sharing('aba')
            for name, a, b in [('plain', plain, cls((5, 4, 5))), ('shared', shared, cls((5, 4, 5), ((0, 2), (1,)))),
                               ('labels', shared, plain.with_sharing((7, 1, 7))),
                               ('shared no more', shared.with_sharing(None), plain), ('no two modes in a group', plain.with_sharing('abc'), plain)]:
                with self.subTest(name, geometry=cls.__name__):
                    self.assertEqual(a, b)
                    self.assertEqual(hash(a), hash(b))

    def test_different(self):
        """Another shape, another sharing or another kind of geometry is another key."""
        geometries = [cls(shape).with_sharing(sharing) for cls in (UT3ManifoldGeometryOps, UT3CorewiseGeometryOps)
                      for shape, sharing in [((5, 5, 5), None), ((5, 5, 5), 'aba'), ((5, 5, 5), 'aab'), ((5, 5, 5), 'aaa'), ((5, 4, 5), None), ((5, 4, 5), 'aba')]]
        for k, geometry in enumerate(geometries):
            for other in geometries[:k]:
                self.assertNotEqual(geometry, other)

    def test_refuses_a_sharing_that_does_not_fit(self):
        """Modes of different sizes in a group, and a label too few."""
        for cls in (UT3ManifoldGeometryOps, UT3CorewiseGeometryOps):
            assert_refused(self, [(sharing, cls(SHAPE).with_sharing, sharing) for sharing in ('aab', 'ab')])


class TestPoints(unittest.TestCase):
    """The members that take a point ``(cores, masks)`` and are the same on both geometries."""
    geometries = (UT3ManifoldGeometryOps(SHAPE), UT3CorewiseGeometryOps(SHAPE))

    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_stack_shape(self):
        for geometry in self.geometries:
            for stack in [(), (2, 3)]:
                self.assertEqual(geometry.stack_shape(pair(*random_x(self.rng, stack=stack))), stack)

    def test_point_data(self):
        """The point, with its shape and its masks."""
        x, masks = random_x(self.rng, **STACKED)
        for geometry in self.geometries:
            B, G, shape, found = geometry.point_data(pair(x, masks))
            self.assertEqual(shape, SHAPE)
            assert_close(ref.dense(*as_t3(((B, G), found))), ref.dense(x, masks))

    def test_refusals(self):
        """No masks; a mask of another width; a frame in place of the point; and in ``base_point`` a boundary leg of size two, at either end, in one element of
        the stack."""
        x, masks = random_x(self.rng, **STACKED)
        frames = [geometry.base_point(pair(x, masks))[0] for geometry in self.geometries]
        mn, mr = masks.data
        for geometry in self.geometries:
            for member in (geometry.base_point, geometry.stack_shape, geometry.point_norm_sq, geometry.point_data):
                assert_refused(self, [('%s, %s' % (member.__name__, name), member, (x.supercores, given))
                                      for name, given in [('no masks', None), ('Tucker mask', (mn[..., 1:], mr)), ('bond mask', (mn, mr[..., 1:]))]])
                assert_refused(self, [('%s, a frame of %d parts' % (member.__name__, len(frame)), member, frame) for frame in frames])
            for end in (0, -1):
                wide = mr.copy()
                wide[end, 1] = np.arange(x.r) < 2
                with self.subTest('wide leg', end=end), self.assertRaises(ValueError):
                    geometry.base_point((x.supercores, (mn, wide)))


# --------------------------------------------------------------------------------------------------
# The manifold
# --------------------------------------------------------------------------------------------------
PLAIN, SHARED = UT3ManifoldGeometryOps(SHAPE), UT3ManifoldGeometryOps(SHAPE).with_sharing(SHARING)
MANIFOLDS = [('plain', PLAIN, ()), ('shared', SHARED, GROUP)]


class ManifoldCase(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def assert_orthonormal_frame(self, frame, masks, group):
        """On the real slots, at every element of the stack; and one down core for the group."""
        for c in np.ndindex(*frame.stack_shape):
            D, U, L, R = ref.frame_blocks(frame, masks, c)
            for i in range(frame.d):
                grams = [D[i] @ D[i].T, np.einsum('aub,avb->uv', U[i], U[i])]
                grams += [np.einsum('anb,anc->bc', L[i], L[i])] if i < frame.d - 1 else []
                grams += [np.einsum('anb,cnb->ac', R[i], R[i])] if i > 0 else []
                for gram in grams:
                    assert_close(gram, np.eye(len(gram)), scale=1.0)
            for i in group:
                np.testing.assert_array_equal(masks.down_mask[(i,) + c], masks.down_mask[(group[0],) + c])
                assert_close(D[i], D[group[0]])


class TestManifoldBasePoint(ManifoldCase):
    def test_definition(self):
        """An orthonormal frame, tied if the point is, with centers each of which gives ``X`` in its place in the chain."""
        for name, geometry, group in MANIFOLDS + [('one mode', UT3ManifoldGeometryOps((5,)), ())]:
            for options in [ONE_MODE] if name == 'one mode' else [SINGLE, STACKED]:
                x, x_masks = random_x(self.rng, SHARING if group else None, **options)
                p, masks = as_point(*geometry.base_point(pair(x, x_masks)))
                self.assert_orthonormal_frame(p.frame, masks, group)
                for c in np.ndindex(*x.stack_shape):
                    (D, U, L, R), (Vc, Hc) = ref.frame_blocks(p.frame, masks, c), ref.coordinate_blocks(p, masks, c)
                    X = ref.dense_element(x, x_masks, c, 'open', 'open')
                    for i in range(x.d):
                        with self.subTest(name, element=str(c), mode=i):
                            assert_close(ref.chain(D, L[:i] + [Hc[i]] + R[i + 1:]), X)
                            assert_close(ref.chain(D[:i] + [Vc[i]] + D[i + 1:], L[:i] + [U[i]] + R[i + 1:]), X)

    def test_zero_base_point(self):
        """The zero tensor, at an orthonormal frame with the shape and the ranks of the one given."""
        for name, geometry, group in MANIFOLDS:
            with self.subTest(name):
                frame, _ = geometry.base_point(pair(*random_x(self.rng, SHARING if group else None, **SINGLE)))
                p, masks = as_point(*geometry.zero_base_point(frame))
                self.assertEqual(p.shape, SHAPE)
                for mask, given in zip(masks.data, frame[5]):
                    np.testing.assert_array_equal(mask.sum(axis=-1), given.sum(axis=-1))
                self.assert_orthonormal_frame(p.frame, masks, group)
                for A in entries(p.centers, ref.coordinate_real_slots(SHAPE, p.frame.N, masks)):
                    assert_close(A, np.zeros(A.shape), scale=1.0)


class TestManifoldPoint(ManifoldCase):
    def test_point_cores(self):
        """Cores of ``X``, left-orthogonal, whose bonds are those of the left chain and at the end that of the right one."""
        p, masks = random_point(self.rng, PLAIN, **STACKED)
        x, x_masks = as_t3((PLAIN.point_cores(data_of(p, masks), p.centers), bonds_of_the_point(masks)))
        assert_close(ref.dense(x, x_masks), dense_points(p, masks))
        ref.assert_orthogonal(x, x_masks, 2)

    def test_point_tangent(self):
        """The point as a vector at its own frame, gauged: its tensor is ``X``."""
        for geometry, options in [(PLAIN, STACKED), (UT3ManifoldGeometryOps((5,)), ONE_MODE)]:
            p, masks = random_point(self.rng, geometry, **{k: v for k, v in options.items() if k != 'shape'})
            v = ut3.UT3TangentSupercores(p.frame, geometry.point_tangent(data_of(p, masks), p.centers))
            assert_close(ref.dense_tangent(v, masks), dense_points(p, masks))
            assert_gauged(v, masks)

    def test_point_norm_sq(self):
        """``|X|^2``, at cores that are not orthogonal and have surplus ranks."""
        for options in (SINGLE, STACKED):
            x, masks = random_x(self.rng, **options)
            assert_close(PLAIN.point_norm_sq(pair(x, masks)), np.sum(ref.dense(x, masks) ** 2, axis=(-3, -2, -1)))

    def test_require_frame_structure(self):
        """Passes the frame of the point. Refuses one with another shape, stored mode width, stack or slot of a boundary leg, and a corewise frame."""
        x = random_x(self.rng, **STACKED)
        frame, _ = PLAIN.base_point(pair(*x))
        PLAIN.require_frame_structure(pair(*x), frame)
        *supercores, shape, (down, up, left, right) = frame
        moved = [m.copy() for m in (left, right)]
        moved[0][0], moved[1][-1] = np.roll(left[0], 1, axis=-1), np.roll(right[-1], 1, axis=-1)
        single = random_x(self.rng, N=x[0].N, **SINGLE)
        assert_refused(self, [(name, PLAIN.require_frame_structure, pair(*point), given) for name, point, given in [
            ('shape', x, (*supercores, (4, 4, 5), frame[5])),
            ('stored mode width', x, (np.pad(supercores[0], [(0, 0)] * 3 + [(0, 1)]), *supercores[1:], shape, frame[5])),
            ('stack', single, frame),
            ('left leg', x, (*supercores, shape, (down, up, moved[0], right))),
            ('right leg', x, (*supercores, shape, (down, up, left, moved[1]))),
            ('a corewise frame', x, UT3CorewiseGeometryOps(SHAPE).base_point(pair(*x))[0])]])


def bonds_of_the_point(masks):
    """The masks of the cores ``D`` and ``L[0], ..., L[d-2], Hc[d-1]``. The bonds have one width, the larger of the left and the right chain's."""
    left, right = masks.frame_left_mask, masks.frame_right_mask
    bonds = np.zeros(left.shape[:-1] + (max(left.shape[-1], right.shape[-1]),), dtype=bool)
    bonds[:-1, ..., :left.shape[-1]], bonds[-1, ..., :right.shape[-1]] = left[:-1], right[-1]
    return masks.down_mask, bonds


def assert_gauged(v, masks):
    for s in np.ndindex(*v.stack_shape):
        c = s[len(s) - len(v.frame.stack_shape):]
        (D, _, L, _), (V, H) = ref.frame_blocks(v.frame, masks, c), ref.coordinate_blocks(v, masks, s)
        size = max(np.abs(A).max() for A in V + H)
        for i in range(v.d):
            assert_close(V[i] @ D[i].T, np.zeros((len(V[i]), len(D[i]))), scale=size)
            if i < v.d - 1:
                assert_close(np.einsum('anb,anc->bc', L[i], H[i]), np.zeros((L[i].shape[2], H[i].shape[2])), scale=size)


class TestManifoldMetric(ManifoldCase):
    def test_riesz(self):
        """The Riesz map takes a covector ``g`` to the vector ``w`` with ``<W, V> = g . v`` for every gauged ``v``, tied ones with sharing. ``w`` is gauged, and
        tied: its ``V`` at the modes of the group, on top of each other, lie in the range of the ``S[i]``."""
        for name, geometry, group in MANIFOLDS:
            for K, options in [((), SINGLE), ((3,), STACKED), ((2, 3), SINGLE)]:
                with self.subTest(name, K=K):
                    p, masks = random_point(self.rng, geometry, **options)
                    g = ref.random_tangent(self.rng, p.frame, masks, K, cls=ut3.UT3CotangentSupercores)
                    frame = data_of(p, masks)
                    w = ut3.UT3TangentSupercores(p.frame, geometry.riesz(frame, g.coordinates, geometry.precompute(frame, p.centers)))
                    v = random_gauged(self.rng, p, masks, K, group)
                    products = np.sum(ref.dense_tangent(w, masks) * ref.dense_tangent(v, masks), axis=(-3, -2, -1))
                    assert_close(products, dot(g.coordinates, v.coordinates, ref.coordinate_real_slots(SHAPE, p.frame.N, masks, K)))
                    assert_gauged(w, masks)
                    for s in np.ndindex(*w.stack_shape) if group else ():
                        S = np.concatenate([S_of(p, masks, s[len(K):])[i] for i in group])
                        V = np.concatenate([ref.coordinate_blocks(w, masks, s)[0][i] for i in group])
                        assert_close(S @ np.linalg.lstsq(S, V, rcond=None)[0], V)

    def test_refuses_wide_legs(self):
        """A frame with a boundary leg of size two, a limitation of ``riesz`` and ``curvature_precompute``."""
        for legs in [(2, 1), (1, 2)]:
            frame, masks = ref.random_frame(self.rng, SHAPE, legs=legs, orthonormal=True)
            p = ref.random_tangent(self.rng, frame, masks, cls=ut3.UT3BasePointSupercores)
            at, v = data_of(p, masks), p.centers
            assert_refused(self, [('riesz %s' % (legs,), PLAIN.riesz, at, v), ('curvature %s' % (legs,), PLAIN.curvature_precompute, at, v, v, None, None)])

    def test_shared_riesz_needs_its_companion(self):
        p, masks = random_point(self.rng, SHARED, **SINGLE)
        with self.assertRaises(ValueError):
            SHARED.riesz(data_of(p, masks), p.centers)

    def test_inner(self):
        """The inner product of the tensors of two gauged vectors, for each element of ``K + C``."""
        for K, options in [((), SINGLE), ((3,), STACKED), ((2, 3), SINGLE)]:
            with self.subTest(K=K):
                p, masks = random_point(self.rng, PLAIN, **options)
                v, w = (random_gauged(self.rng, p, masks, K) for _ in range(2))
                assert_close(PLAIN.inner(data_of(p, masks), v.coordinates, w.coordinates),
                             np.sum(ref.dense_tangent(v, masks) * ref.dense_tangent(w, masks), axis=(-3, -2, -1)))

    def test_pair(self):
        """The dot product of the real coordinates of a covector and a vector."""
        for K, options in [((), SINGLE), ((3,), STACKED), ((2, 3), SINGLE)]:
            with self.subTest(K=K):
                p, masks = random_point(self.rng, PLAIN, **options)
                g, v = (ref.random_tangent(self.rng, p.frame, masks, K) for _ in range(2))
                assert_close(PLAIN.pair(data_of(p, masks), g.coordinates, v.coordinates),
                             dot(g.coordinates, v.coordinates, ref.coordinate_real_slots(SHAPE, p.frame.N, masks, K)))


class TestManifoldRetract(ManifoldCase):
    def retracted(self, geometry, p, masks, coordinates, **options):
        return as_t3(geometry.retract(data_of(p, masks), p.centers, coordinates, **options))

    def test_exact_where_the_ranks_suffice(self):
        """A vector with one TT coordinate changes one core of the chain, so ``X + V`` has the ranks of the point, and is the new point. The zero vector gives
        ``X``. The companion can be given or left out."""
        for name, geometry, group in MANIFOLDS:
            for K, options in [((), SINGLE), ((3,), STACKED)]:
                p, masks = random_point(self.rng, geometry, **options)
                w = ref.random_tangent(self.rng, p.frame, masks, K)
                real = ref.coordinate_real_slots(SHAPE, p.frame.N, masks, K)
                for i in (None, 0, 1, 2):
                    with self.subTest(name, K=K, mode=i):
                        V, H = (np.where(where, 0.0, A) for A, where in zip(w.coordinates, real))                 # the padding keeps its junk
                        if i is not None:
                            H[i] = w.tt_coordinates[i]
                        v = ut3.UT3TangentSupercores(p.frame, (V, H))
                        aux = geometry.precompute(data_of(p, masks), p.centers) if i == 1 else None
                        y, y_masks = self.retracted(geometry, p, masks, (V, H), aux=aux)
                        assert_close(ref.dense(y, y_masks), dense_points(p, masks) + ref.dense_tangent(v, masks))

    def test_first_order(self):
        """``retract(t v)`` is ``X + t V`` up to ``O(t^2)`` (docs/retraction_order.md): the error is a hundred times smaller for ten times smaller ``t``."""
        for name, geometry, group in MANIFOLDS:
            with self.subTest(name):
                p, masks = random_point(self.rng, geometry, **STACKED)
                v, X = random_gauged(self.rng, p, masks, (3,), group), dense_points(p, masks)
                V = ref.dense_tangent(v, masks)
                errors = []
                for t in (1e-3, 1e-4):
                    y, y_masks = self.retracted(geometry, p, masks, tuple(t * A for A in v.coordinates))
                    errors.append(np.linalg.norm((ref.dense(y, y_masks) - (X + t * V)).reshape(6, -1), axis=1))
                self.assertTrue(np.all(errors[0] > 50 * errors[1]), errors)

    def test_the_new_point(self):
        """It has no more ranks than the old one, left-orthogonal cores, and with sharing tied Tucker factors. The vector is as large as the point."""
        for name, geometry, group in MANIFOLDS:
            with self.subTest(name):
                p, masks = random_point(self.rng, geometry, **STACKED)
                y, y_masks = self.retracted(geometry, p, masks, random_gauged(self.rng, p, masks, (3,), group).coordinates)
                self.assertTrue(np.all(y_masks.tucker_ranks <= masks.down_mask.sum(axis=-1)[:, None]))
                self.assertTrue(np.all(y_masks.tt_ranks <= bonds_of_the_point(masks)[1].sum(axis=-1)[:, None]))
                ref.assert_orthogonal(y, y_masks, 2)
                for s in np.ndindex(3, 2) if group else ():
                    B, _ = ref.real_blocks(y, y_masks, s)
                    np.testing.assert_array_equal(y_masks.tucker_edge_mask[(2,) + s], y_masks.tucker_edge_mask[(0,) + s])
                    assert_close(B[2], B[0])


# --------------------------------------------------------------------------------------------------
# The manifold's members for the exact Hessian
# --------------------------------------------------------------------------------------------------
def replaced(cores, *changes):
    """The tensor of a chain, given as ``d`` Tucker cores and then ``d`` TT cores, with the core ``i`` replaced by ``A`` for each ``(i, A)``."""
    cores = list(cores)
    for i, A in changes:
        cores[i] = A
    return ref.chain(cores[:len(cores) // 2], cores[len(cores) // 2:])


def derivative(cores, a):
    """The derivative of the tensor along the change ``a`` of its cores."""
    return sum(replaced(cores, (i, a[i])) for i in range(len(cores)))


def second_derivative(cores, a, b):
    """The mixed second derivative along ``a`` and ``b``. The tensor is linear in each core, so no core is changed twice."""
    return sum(replaced(cores, (i, a[i]), (j, b[j])) for i in range(len(cores)) for j in range(len(cores)) if i != j)


def blocks(arrays, x, masks, s):
    """The real blocks of a change ``(dB, dG)`` of the cores of ``x``, at place ``s`` of its stack ``K + C``."""
    c = s[len(s) - len(x.stack_shape):]
    mn, mr = ref.element_masks(x, masks, c)
    return [arrays[0][(i,) + s][mn[i], :x.shape[i]] for i in range(x.d)] + [arrays[1][(i,) + s][np.ix_(mr[i], mn[i], mr[i + 1])] for i in range(x.d)]


class TestManifoldCurvature(ManifoldCase):
    """``lift``, ``lift_transpose`` and ``tangential_curvature``, with what ``curvature_precompute`` makes for them at the point. The cores that vary are those
    of ``point_cores``."""

    def prepared(self, geometry, group, damping, options=STACKED):
        """The point ``p, masks``, its cores as a T3 ``x, x_masks``, a gradient at it, and the data."""
        p, masks = random_point(self.rng, geometry, **options)
        frame, gradient = data_of(p, masks), random_gauged(self.rng, p, masks, (), group)
        x, x_masks = as_t3((geometry.point_cores(frame, p.centers), bonds_of_the_point(masks)))
        x = ut3.UT3Supercores(*with_junk(self.rng, x.supercores, ref.real_slots(SHAPE, x.N, x_masks)), SHAPE)
        data = geometry.curvature_precompute(frame, p.centers, gradient.coordinates, geometry.precompute(frame, p.centers), damping)
        return p, masks, x, x_masks, gradient, data

    def test_lift(self):
        """A change of the cores along which the derivative of ``X`` is ``V``, where nothing is damped. With sharing the factors change alike."""
        for name, geometry, group in MANIFOLDS:
            for K, options in [((), SINGLE), ((3,), STACKED)]:
                p, masks, x, x_masks, _, data = self.prepared(geometry, group, 0.0, options)
                v = random_gauged(self.rng, p, masks, K, group)
                change = geometry.lift(data_of(p, masks), v.coordinates, data)
                for s in np.ndindex(*v.stack_shape):
                    with self.subTest(name, place=str(s)):
                        dx, cores = blocks(change, x, x_masks, s), sum(ref.real_blocks(x, x_masks, s[len(K):]), [])
                        assert_close(derivative(cores, dx)[0, ..., 0], ref.dense_tangent_element(v, masks, s))
                        for i in group:
                            assert_close(dx[i], dx[0])

    def test_damping(self):
        """A damping ``t`` is relative to the point: with ``eps = t |X|`` the change of a factor is ``(M^T M + eps^2)^-1 M^T V``, where ``M`` is ``S[i]``, or with
        sharing the ``S[i]`` of the group on top of each other. It is one number, one for each stack element, or by default 1e-6."""
        for name, geometry, group in MANIFOLDS:
            for damping, relative in [(0.3, [0.3, 0.3]), (np.array([0.1, 0.5]), [0.1, 0.5]), (None, [DEFAULT_CURVATURE_DAMPING] * 2)]:
                p, masks, x, x_masks, _, data = self.prepared(geometry, group, damping)
                eps = relative * np.linalg.norm(dense_points(p, masks).reshape(2, -1), axis=1)
                v = random_gauged(self.rng, p, masks, (), group)
                change = geometry.lift(data_of(p, masks), v.coordinates, data)
                assert_close(data.eps, eps)
                for c in range(2):
                    S, V, dx = S_of(p, masks, (c,)), ref.coordinate_blocks(v, masks, (c,))[0], blocks(change, x, x_masks, (c,))
                    for modes in [group, (1,)] if group else [(0,), (1,), (2,)]:
                        with self.subTest(name, damping=str(damping), element=c, modes=modes):
                            M, V_g = (np.concatenate([A[i] for i in modes]) for A in (S, V))
                            P, sizes, Qt = np.linalg.svd(M, full_matrices=False)
                            assert_close(dx[modes[0]], (Qt.T * (sizes / (sizes ** 2 + eps[c] ** 2))) @ P.T @ V_g)

    def test_sigma_min(self):
        """The smallest singular value that the lift inverts: of the ``S[i]``, stacked over a group, and of the matrices ``T[i]`` with ``Hc[i] = L[i] T[i]``."""
        for name, geometry, group in MANIFOLDS:
            p, masks, *_, data = self.prepared(geometry, group, None)
            for c in range(2):
                S, L, Hc = S_of(p, masks, (c,)), ref.frame_blocks(p.frame, masks, (c,))[2], ref.coordinate_blocks(p, masks, (c,))[1]
                inverted = [np.concatenate([S[i] for i in group]), S[1]] if group else S
                inverted = inverted + [np.einsum('anb,anc->bc', L[i], Hc[i]) for i in range(2)]
                with self.subTest(name, element=c):
                    assert_close(data.sigma_min[c], min(np.linalg.svd(M, compute_uv=False).min() for M in inverted))

    def test_lift_transpose(self):
        """The adjoint of the lift: ``y . lift(v) = lift_transpose(y) . v`` for every ``v`` and ``y``, damped or not. With sharing for every tied ``v``."""
        for name, geometry, group in MANIFOLDS:
            for K, options in [((), SINGLE), ((3,), STACKED)]:
                with self.subTest(name, K=K):
                    p, masks, x, x_masks, _, data = self.prepared(geometry, group, 0.3, options)
                    v = random_gauged(self.rng, p, masks, K, group)
                    y = ref.random_corewise_vector(self.rng, x, x_masks, K).coordinates
                    frame, real = data_of(p, masks), over_K(ref.real_slots(SHAPE, x.N, x_masks), K)
                    assert_close(dot(y, geometry.lift(frame, v.coordinates, data), real),
                                 dot(geometry.lift_transpose(frame, y, data), v.coordinates, ref.coordinate_real_slots(SHAPE, p.frame.N, masks, K)))

    def test_tangential_curvature(self):
        """At a change ``a`` of the cores, the covector whose value at ``b`` is ``<Z, D^2 X[a, b]>``: ``Z`` is the tensor of the gradient that was given, and
        ``D^2 X`` the second derivative of the tensor by the cores."""
        for name, geometry, group in MANIFOLDS:
            for K, options in [((), SINGLE), ((3,), STACKED)]:
                p, masks, x, x_masks, gradient, data = self.prepared(geometry, group, None, options)
                a, b = (ref.random_corewise_vector(self.rng, x, x_masks, K).coordinates for _ in range(2))
                found = dot(geometry.tangential_curvature(data_of(p, masks), a, data), b, over_K(ref.real_slots(SHAPE, x.N, x_masks), K))
                expected = np.zeros(found.shape)
                for s in np.ndindex(*K, *x.stack_shape):
                    c = s[len(K):]
                    D2 = second_derivative(sum(ref.real_blocks(x, x_masks, c), []), blocks(a, x, x_masks, s), blocks(b, x, x_masks, s))
                    expected[s] = np.sum(ref.dense_tangent_element(gradient, masks, c) * D2[0, ..., 0])
                with self.subTest(name, K=K):
                    assert_close(found, expected)

    def test_one_mode(self):
        """A tensor with one mode has no curvature, and no data."""
        geometry = UT3ManifoldGeometryOps((5,))
        p, masks = random_point(self.rng, geometry, tucker_ranks=3, tt_ranks=1)
        self.assertIsNone(geometry.curvature_precompute(data_of(p, masks), p.centers, p.centers, None, None))

    def test_refuses_a_negative_damping(self):
        """Also in one element of the stack, and where there is nothing to damp."""
        p, masks = random_point(self.rng, PLAIN, **STACKED)
        q, q_masks = random_point(self.rng, UT3ManifoldGeometryOps((5,)), tucker_ranks=3, tt_ranks=1)
        for name, geometry, at, centers, damping in [('one number', PLAIN, data_of(p, masks), p.centers, -0.1),
                                                     ('one element', PLAIN, data_of(p, masks), p.centers, np.array([0.1, -0.1])),
                                                     ('one mode', UT3ManifoldGeometryOps((5,)), data_of(q, q_masks), q.centers, -0.1)]:
            with self.subTest(name), self.assertRaises(ValueError):
                geometry.curvature_precompute(at, centers, centers, None, damping)


# --------------------------------------------------------------------------------------------------
# The core space
# --------------------------------------------------------------------------------------------------
COREWISE, SHARED_COREWISE = UT3CorewiseGeometryOps(SHAPE), UT3CorewiseGeometryOps(SHAPE).with_sharing(SHARING)


class TestCorewise(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def random(self, K=(), sharing=None, options=STACKED):
        """A point, its frame, two vectors at it, and which of their entries are real."""
        x, masks = random_x(self.rng, sharing, **options)
        a, b = (ref.random_corewise_vector(self.rng, x, masks, K).coordinates for _ in range(2))
        return x, masks, (*x.supercores, SHAPE, masks.data), a, b, over_K(ref.real_slots(SHAPE, x.N, masks), K)

    def mean_over_the_group(self, arrays, real):
        B, G = entries(arrays, real)
        B[list(GROUP)] = B[list(GROUP)].mean(axis=0)
        return B, G

    def assert_same_entries(self, found, expected, real):
        for A, E in zip(entries(found, real), entries(expected, real)):
            assert_close(A, E)

    def test_the_point(self):
        """The base point is the point itself, with no centers; its cores, and the point as a vector, are its cores."""
        x, masks, frame, *_, real = self.random()
        (B, G, shape, found), centers = COREWISE.base_point(pair(x, masks))
        self.assertEqual((shape, centers), (SHAPE, None))
        for mask, expected in zip(found, masks.data):
            np.testing.assert_array_equal(mask, expected)
        for cores in ((B, G), COREWISE.point_cores(frame, None), COREWISE.point_tangent(frame, None)):
            self.assert_same_entries(cores, x.supercores, real)

    def test_nothing_at_a_frame(self):
        """No companion, no zero point, no data for a lift, and no curvature of the space."""
        _, _, frame, a, _, _ = self.random()
        for geometry in (COREWISE, SHARED_COREWISE):
            self.assertIsNone(geometry.precompute(frame, None))
            self.assertIsNone(geometry.zero_base_point(frame))
            self.assertEqual(geometry.curvature_precompute(frame, None, a, None, None), ())
            self.assertIsNone(geometry.tangential_curvature(frame, a, ()))

    def test_lift(self):
        """A vector is a change of the cores already: the lift and its transpose are the identity."""
        _, _, frame, a, _, real = self.random((3,))
        self.assert_same_entries(COREWISE.lift(frame, a, ()), a, real)
        self.assert_same_entries(COREWISE.lift_transpose(frame, a, ()), a, real)

    def test_riesz(self):
        """The identity on the real entries; with sharing the mean over the group, which is the orthogonal projection onto the tied vectors."""
        for K, options in [((), SINGLE), ((4, 3), STACKED)]:
            with self.subTest(K=K):
                _, _, frame, a, _, real = self.random(K, SHARING, options)
                self.assert_same_entries(COREWISE.riesz(frame, a), a, real)
                self.assert_same_entries(SHARED_COREWISE.riesz(frame, a), self.mean_over_the_group(a, real), real)

    def test_inner_and_pair(self):
        """The dot product of the real entries, for each element of ``K + C``."""
        for K, options in [((), SINGLE), ((4, 3), STACKED)]:
            _, _, frame, a, b, real = self.random(K, None, options)
            for member in (COREWISE.inner, COREWISE.pair):
                with self.subTest(member.__name__, K=K):
                    assert_close(member(frame, a, b), dot(a, b, real))

    def test_point_norm_sq(self):
        """The sum of the squares of the real entries of the cores."""
        x, masks, *_, real = self.random()
        assert_close(COREWISE.point_norm_sq(pair(x, masks)), dot(x.supercores, x.supercores, real))

    def test_retract(self):
        """The sum of the cores, at the masks of the point, for each of the ``K`` vectors. With sharing the vector is first made tied, so the sum is."""
        for name, geometry in [('plain', COREWISE), ('shared', SHARED_COREWISE)]:
            for K, options in [((), SINGLE), ((4, 3), STACKED)]:
                with self.subTest(name, K=K):
                    x, masks, frame, a, _, real = self.random(K, SHARING, options)
                    cores, found = geometry.retract(frame, None, a)
                    for mask, expected in zip(found, over_K(masks.data, K)):
                        np.testing.assert_array_equal(mask, expected)
                    da = self.mean_over_the_group(a, real) if geometry.groups else a
                    self.assert_same_entries(cores, [A + dA for A, dA in zip(over_K(x.supercores, K), da)], real)

    def test_refuses_a_damping(self):
        """There is no lift to damp: any number is refused, zero too."""
        _, _, frame, a, _, _ = self.random()
        for damping in (0.0, 0.1):
            with self.subTest(damping=damping), self.assertRaises(ValueError):
                COREWISE.curvature_precompute(frame, None, a, None, damping)


class TestFramesOfAnotherForm(unittest.TestCase):
    """Each member that takes a frame refuses that of the other geometry."""

    def test_refusals(self):
        rng = np.random.default_rng(3)
        x, masks = random_x(rng, **SINGLE)
        p, p_masks = random_point(rng, PLAIN, **SINGLE)
        corewise, manifold = (*x.supercores, SHAPE, masks.data), data_of(p, p_masks)
        B, G = x.supercores
        v, dx = p.centers, x.supercores
        data = PLAIN.curvature_precompute(manifold, v, v, None, None)
        on_the_manifold = dict(point_cores=(v,), point_tangent=(v,), precompute=(v,), riesz=(v,), inner=(v, v), pair=(v, v), retract=(v, v), zero_base_point=(),
                               curvature_precompute=(v, v, None, None), lift=(v, data), lift_transpose=(PLAIN.point_cores(manifold, v), data),
                               tangential_curvature=(PLAIN.point_cores(manifold, v), data))
        on_the_cores = dict(point_cores=(None,), point_tangent=(None,), precompute=(None,), riesz=(dx,), inner=(dx, dx), pair=(dx, dx), retract=(None, dx),
                            zero_base_point=(), curvature_precompute=(None, dx, None, None), lift=(dx, ()), lift_transpose=(dx, ()), tangential_curvature=(dx, ()))
        for geometry, right, wrong, members in [(PLAIN, manifold, [corewise], on_the_manifold),
                                                (COREWISE, corewise, [manifold, (B, G, G, G, SHAPE, masks.data)], on_the_cores)]:
            for member, rest in members.items():
                if member != 'zero_base_point':                                       # on the manifold it asks for prefix masks, a limitation
                    getattr(geometry, member)(right, *rest)
                assert_refused(self, [('%s.%s, %d' % (type(geometry).__name__, member, k), getattr(geometry, member), frame, *rest)
                                      for k, frame in enumerate(wrong)])


# --------------------------------------------------------------------------------------------------
# The objective at a point
# --------------------------------------------------------------------------------------------------
class TestPointObjective(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)

    def random_batch(self, kind, order, W, C, N, weighted):
        """A packed batch with data for each element of ``C``, and junk in every padding. With jets each input is a line, so it has two slots."""
        F = tuple(n + 1 for n in order)
        weights = lambda shape: 0.5 + self.rng.random(shape)
        if kind == 'entries':
            index = np.stack([self.rng.integers(0, N_i, W) for N_i in SHAPE])
            return EntriesBatch(index, self.rng.standard_normal(W + C), **(dict(block_weight=1.7, full_weight=weights(C)) if weighted else {}))
        packed = lambda lead: ref.random_vectors(self.rng, SHAPE, N, lead).array
        ww = packed((2,) * len(order) + W)
        if kind == 'apply':
            return ApplyBatch(order, ww, self.rng.standard_normal(F + W + C), **(dict(block_weight=weights(F), full_weight=weights(F + C)) if weighted else {}))
        return ProbeBatch(order, ww, packed(F + W + C), **(dict(block_weight=weights((3,) + F), full_weight=packed(F + C)) if weighted else {}))

    def expected(self, x, masks, batch, c):
        """``1/2 |A(X) - y|^2`` in the weighted norm for stack element ``c``, by the dense definitions."""
        n_F, n_W = len(batch.order), batch.sample.ndim - 1 - (0 if batch.kind == 'entries' else 1 + len(batch.order))
        F, W = (slice(None),) * n_F, (slice(None),) * n_W
        B, G = ref.real_blocks(x, masks, c)
        cut = lambda A, at: [A[i][at][..., :N_i] for i, N_i in enumerate(SHAPE)]
        sample = tuple(batch.sample) if batch.kind == 'entries' else cut(batch.sample, ())
        y = cut(batch.y, F + W + c) if batch.kind == 'probe' else batch.y[F + W + c]
        full = batch.full_weight
        if full is not None:
            full = cut(full, F + c) if batch.kind == 'probe' else full[F + c]
        return definitions.f(batch.kind, (B, G, G, G), sample, order=batch.order, centers=(B, G), y=y, block_weight=batch.block_weight, full_weight=full)

    def test_definition(self):
        """``1/2 |A(X) - y|^2`` in the weighted norm, for each kind of data, and the regularizer ``1/2 s |x|^2`` in the norm of the geometry."""
        for kind, order, options, weighted, strength in [('entries', (),   SINGLE,  False, None), ('entries', (),   STACKED, True, 0.3),
                                                         ('apply',   (),   SINGLE,  False, None), ('apply',   (2,), STACKED, True, 0.3),
                                                         ('probe',   (),   SINGLE,  False, None), ('probe',   (2,), STACKED, True, 0.3)]:
            x, masks = random_x(self.rng, **options)
            C, W = x.stack_shape, (3, 4)
            batch = self.random_batch(kind, order, W, C, x.N, weighted)
            misfit = np.reshape([self.expected(x, masks, batch, c) for c in np.ndindex(*C)], C)
            norms = {PLAIN: np.sum(ref.dense(x, masks) ** 2, axis=(-3, -2, -1)), COREWISE: dot(x.supercores, x.supercores, ref.real_slots(SHAPE, x.N, masks))}
            for geometry, norm_sq in norms.items():
                with self.subTest(kind, order=order, geometry=type(geometry).__name__):
                    regularizer = None if strength is None else IdentityRegularizer(strength)
                    expected = misfit + 0.5 * (strength or 0.0) * norm_sq
                    assert_close(point_objective(geometry, batch, pair(x, masks), regularizer), expected)
                    assert_close(point_objective(geometry, batch, pair(x, masks), regularizer, plan=Plan(chunk_ndim=1)), expected)

    def test_refuses_wide_legs(self):
        """Boundary legs of size two, a limitation of the fits."""
        batch = self.random_batch('entries', (), (3,), (), 5, False)
        for legs in [(2, 1), (1, 2)]:
            x, masks = ref.random_t3(self.rng, SHAPE, N=5, legs=legs)
            for geometry in (PLAIN, COREWISE):
                with self.subTest(legs=legs, geometry=type(geometry).__name__), self.assertRaises(ValueError):
                    point_objective(geometry, batch, pair(x, masks))


# --------------------------------------------------------------------------------------------------
# The start of a fit, and its data
# --------------------------------------------------------------------------------------------------
class TestUniformMinimal(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5)

    def test_definition(self):
        """The same tensor in the ranks that it needs, which are its matrix ranks at the edges, in arrays of the same widths, with the boundary legs in their
        slots and the other real slots first. With sharing a group needs one Tucker rank, that of its modes together, and its factor stays tied."""
        surplus = dict(stack=(2,), n=6, r=7, tucker_ranks=np.array([[5, 2], [5, 4], [5, 2]]), tt_ranks=np.array([[1, 1], [6, 2], [3, 6], [1, 1]]))
        one_edge = dict(n=6, r=7, tucker_ranks=[2, 4, 2], tt_ranks=[1, 2, 3, 1])                       # bond 2 can use 2
        minimal = dict(tucker_ranks=[2, 3, 2], tt_ranks=[1, 2, 2, 1])
        for name, sharing, options in [('surplus', None, surplus), ('surplus, shared', SHARING, surplus), ('one edge', None, one_edge),
                                       ('one edge, shared', SHARING, one_edge), ('minimal, with gaps', None, minimal),
                                       ('minimal, shared', SHARING, minimal), ('one mode', None, ONE_MODE)]:
            x, masks = random_x(self.rng, sharing, **options)
            groups = (GROUP, (1,)) if sharing else ()
            *cores, shape, new_masks = uniform_minimal((*x.supercores, x.shape, masks.data), sharing)
            y, y_masks = as_t3((cores, new_masks), shape)
            self.assertEqual((y.shape, [A.shape for A in y.supercores]), (x.shape, [A.shape for A in x.supercores]))
            np.testing.assert_array_equal(y_masks.tt_edge_mask[[0, -1]], masks.tt_edge_mask[[0, -1]])
            for mask in (y_masks.tucker_edge_mask, y_masks.tt_edge_mask[1:-1]):
                np.testing.assert_array_equal(mask, np.arange(mask.shape[-1]) < mask.sum(axis=-1, keepdims=True))
            for c in np.ndindex(*x.stack_shape):
                with self.subTest(name, element=str(c)):
                    X = ref.dense_element(x, masks, c, 'open', 'open')
                    assert_close(ref.dense_element(y, y_masks, c, 'open', 'open'), X)
                    needed = ref.edge_ranks(X, groups)
                    had = [ranks[(slice(None),) + c].tolist() for ranks in (masks.tucker_ranks, masks.tt_ranks)]
                    self.assertEqual(had == [list(r) for r in needed], name.startswith('minimal'))
                    for ranks, expected in zip((y_masks.tucker_ranks, y_masks.tt_ranks), needed):
                        np.testing.assert_array_equal(ranks[(slice(None),) + c], expected)
                    if sharing:
                        B, _ = ref.real_blocks(y, y_masks, c)
                        assert_close(B[2], B[0])

    def test_refuses_wide_legs(self):
        """A boundary leg of size two, a limitation of the fits."""
        for legs in [(2, 1), (1, 2)]:
            x, masks = ref.random_t3(self.rng, SHAPE, legs=legs)
            with self.subTest(legs=legs), self.assertRaises(ValueError):
                uniform_minimal((*x.supercores, x.shape, masks.data))


class TestPackBatch(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(6)

    def vectors(self, *leads):
        """A random array ``lead + (N_i,)`` for each mode ``i``."""
        return [self.rng.standard_normal(lead + (N_i,)) for lead, N_i in zip(leads, SHAPE)]

    def assert_packed(self, packed, arrays, N, lead):
        """Mode ``i`` has the entries of ``arrays[i]`` in its first places, and zeros after them on the leading axes, where they are data."""
        self.assertEqual(packed.shape, (3,) + lead + (N,))
        for mode, A in zip(packed, arrays):
            expected = np.zeros(lead + A.shape[-1:])
            expected[tuple(slice(k) for k in A.shape)] = A
            assert_close(mode[..., :A.shape[-1]], expected)

    def test_vectors(self):
        """The inputs, with their jets brought to one size, and the data and the full weight of probes. The rest is as it was."""
        W, C = (3, 2), (2,)
        jets, flat = [(2, 1), (1, 2), (3, 1)], [()] * 3
        for name, order, F, F_in, largest in [('jets', (2, 1), (3, 2), jets, (3, 2)), ('no jets', (), (), flat, ())]:
            for N in (None, 7):
                with self.subTest(name, N=N):
                    ww, width = self.vectors(*(jet + W for jet in F_in)), N or 5
                    y, full = self.vectors(*[F + W + C] * 3), self.vectors(*[F + C] * 3)
                    block = self.rng.standard_normal((3,) + F)
                    packed = pack_batch(ProbeBatch(order, ww, y, block_weight=block, full_weight=full), N)
                    self.assertEqual((packed.kind, packed.order), ('probe', order))
                    self.assert_packed(packed.sample, ww, width, largest + W)
                    self.assert_packed(packed.y, y, width, F + W + C)
                    self.assert_packed(packed.full_weight, full, width, F + C)
                    assert_close(packed.block_weight, block)

                    y, block, full = (self.rng.standard_normal(lead) for lead in (F + W + C, F, F + C))
                    packed = pack_batch(ApplyBatch(order, ww, y, block_weight=block, full_weight=full), N)
                    self.assertEqual((packed.kind, packed.order), ('apply', order))
                    self.assert_packed(packed.sample, ww, width, largest + W)
                    for found, given in [(packed.y, y), (packed.block_weight, block), (packed.full_weight, full)]:
                        assert_close(found, given)

    def test_entries(self):
        """The positions, one row for each mode, and the numbers as they were."""
        index = [self.rng.integers(0, N_i, (3, 2)) for N_i in SHAPE]
        y, full = self.rng.standard_normal((3, 2, 2)), self.rng.standard_normal(2)
        packed = pack_batch(EntriesBatch(tuple(index), y, block_weight=1.7, full_weight=full))
        np.testing.assert_array_equal(packed.sample, np.stack(index))
        for found, given in [(packed.y, y), (packed.block_weight, 1.7), (packed.full_weight, full)]:
            assert_close(found, given)

    def test_what_is_left_out(self):
        """Data and weights that are not given are not there after it."""
        ww = self.vectors((3,), (3,), (3,))
        for batch in (ProbeBatch((), ww), ApplyBatch((), ww), EntriesBatch(tuple(np.ones((3, 2), dtype=int)))):
            packed = pack_batch(batch)
            self.assertEqual((packed.y, packed.block_weight, packed.full_weight), (None, None, None))

    def test_refusals(self):
        """A batch that is packed already, or in part, and a width below the largest mode size."""
        ww, y = (self.vectors((3,), (3,), (3,)) for _ in range(2))
        packed = lambda arrays: np.stack([np.pad(A, [(0, 0), (0, 5 - A.shape[-1])]) for A in arrays])
        index = np.ones((3, 2), dtype=int)
        assert_refused(self, [
            ('packed probes', lambda: pack_batch(ProbeBatch((), packed(ww), packed(y)))),
            ('packed applies', lambda: pack_batch(ApplyBatch((), packed(ww), np.ones(3)))),
            ('packed entries', lambda: pack_batch(EntriesBatch(index, np.ones(2)))),
            ('packed inputs only', lambda: pack_batch(ProbeBatch((), packed(ww), y))),
            ('packed data only', lambda: pack_batch(ProbeBatch((), ww, packed(y)))),
            ('packed weight only', lambda: pack_batch(ProbeBatch((), ww, y, full_weight=np.ones((3, 5))))),
            ('width', lambda: pack_batch(ProbeBatch((), ww, y), 4)),
            ('width of applies', lambda: pack_batch(ApplyBatch((), ww, np.ones(3)), 4))])


if __name__ == '__main__':
    unittest.main()
