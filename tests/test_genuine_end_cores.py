"""The orthogonal representation's frame against dense ground truth: every core orthonormal, the two end cores
``L[d-1]`` and ``R[0]`` included; the centers; the two chains, closed, equal to ``x / ||x||``; frames of open tensors.

The ground truth is contracted here by hand (:func:`_open`, :func:`_slot_terms`); it shares nothing with the library
beyond ``to_dense`` of a ``TuckerTensorTrain``. Both layers, ``d = 1, 2, 4``, mode sizes and ranks all different, a
stack ``C``, points of norm far from 1; on the uniform layer padded widths above the ranks and junk in the padding.
"""
import itertools
import unittest

import numpy as np

from _uniform_legs import dense as dense_at_slots

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.tangent_vectors as bvf
import t3toolbox.uniform_tangent_vectors as ubv
import t3toolbox.manifold as t3m
import t3toolbox.safety as safety
import t3toolbox.backend.algebra.fv_conversions as fvc
import t3toolbox.backend.algebra.ufv_conversions as ufvc
import t3toolbox.backend.algebra.fv_operations as fvo
import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.algebra.ut3_masking as ut3_masking

try:
    import jax
    jax.config.update("jax_enable_x64", True)
    HAS_JAX = True
except ImportError:
    HAS_JAX = False

SCALE = 37.0                                        # the points' norms are far from 1
#        shape             Tucker ranks     TT ranks (minimal once the legs are closed)
CLOSED = {'d=1':        ((7,),            (3,),            (1, 1)),
          'd=2':        ((5, 6),          (3, 4),          (1, 3, 1)),
          'd=4':        ((5, 6, 7, 8),    (3, 4, 2, 5),    (1, 3, 4, 5, 1)),
          'd=4, tails': ((5, 6, 7, 8),    (3, 4, 2, 5),    (2, 3, 4, 5, 3))}
#        shape             Tucker ranks     TT ranks with wide legs
OPEN = {'d=1':           ((7,),            (3,),            (2, 4)),
        'd=2':           ((5, 6),          (2, 3),          (3, 4, 2)),
        'd=3, shrinks':  ((5, 6, 7),       (3, 4, 1),       (2, 3, 2, 5)),       # rL[3] = 2 * 1 < rR[3] = 5
        'd=4':           ((4, 5, 6, 3),    (2, 3, 2, 3),    (3, 2, 4, 3, 2))}


# ------------------------------------------------------------------------------------------------ ground truth by hand
def _open(tucker, tt):
    """The tensor of the network ``G0 -- ... -- G(d-1)`` with ``B_i`` below ``G_i``, its boundary legs as axes:
    shape ``(r0, N0, ..., N(d-1), rd)``. Unstacked cores."""
    out = np.einsum('anb,nN->aNb', tt[0], tucker[0])
    for B, G in zip(tucker[1:], tt[1:]):
        out = np.einsum('a...b,bmc,mM->a...Mc', out, G, B)
    return out


def _close(T, left, right):
    """``T`` (legs first and last) with a leg closed by a vector, or kept where the vector is ``None``."""
    if left is not None:
        T = np.tensordot(left, T, axes=([0], [0]))
    if right is not None:
        T = np.tensordot(T, right, axes=([-1], [0]))
    return T


def _ones_closed(T):
    return _close(T, np.ones(T.shape[0]), np.ones(T.shape[-1]))


def _slot_terms(frame, coordinates):
    """The ``2d`` networks of a frame with one slot filled, open: Tucker slots, then TT slots. Unstacked."""
    D, U, L, R = frame
    V, H = coordinates
    d = len(D)
    return ([_open(D[:i] + (V[i],) + D[i + 1:], L[:i] + (U[i],) + R[i + 1:]) for i in range(d)]
            + [_open(D, L[:i] + (H[i],) + R[i + 1:]) for i in range(d)])


def _orthonormality(frame):
    """The largest deviation from the identity over every core of every store, each over the legs that face the
    slot. Unstacked."""
    D, U, L, R = frame
    eye = lambda G: np.eye(G.shape[0])
    grams = ([np.einsum('nN,mN->nm', A, A) for A in D] + [np.einsum('anb,amb->nm', A, A) for A in U]
             + [np.einsum('anb,anc->bc', A, A) for A in L] + [np.einsum('anb,cnb->ac', A, A) for A in R])
    return max((float(np.max(np.abs(G - eye(G)), initial=0.0)) for G in grams), default=0.0)


def _contract_modes(T, w, skip=None):
    """``T`` contracted with the vector ``w[j]`` in every mode ``j`` except ``skip``."""
    for j in reversed(range(T.ndim)):
        if j != skip:
            T = np.tensordot(T, w[j], axes=([j], [0]))
    return T


def _point(shape, tucker, tt, stack=(), scale=SCALE):
    return t3.TuckerTensorTrain.randn(shape, tucker, tt, stack_shape=stack) * scale


def _elements(base_point):
    """The unstacked ragged base points of a ragged or uniform base point, in row-major order."""
    if isinstance(base_point, ubv.UT3BasePoint):
        tree = base_point.to_t3basepoint()
    else:
        tree = base_point.unstack() if base_point.stack_shape else base_point
    out, stack = [], [tree]
    while stack:
        node = stack.pop(0)
        if isinstance(node, bvf.T3BasePoint):
            out.append(node)
        else:
            stack = list(node) + stack
    return out


def _uniform(x, rng):
    """``x`` packed one slot wider than every real size, with junk in the padding."""
    u = ut3.UniformTuckerTensorTrain.from_t3(x, N=max(x.shape) + 1, n=max(x.tucker_ranks) + 1,
                                             r=max(x.tt_ranks) + 2)
    real = ut3_masking.ut3_apply_masks((np.ones_like(u.tucker_supercore), np.ones_like(u.tt_supercore)), u.shape, u.masks.data)
    junk = [np.where(m != 0, a, 100.0 * rng.standard_normal(a.shape).astype(a.dtype))
            for a, m in zip((u.tucker_supercore, u.tt_supercore), real)]
    return ut3.UniformTuckerTensorTrain(junk[0], junk[1], u.shape, u.masks)


def _dense_elements(x):
    """The dense tensors of a (stacked) T3, legs open, one per stack element in row-major order."""
    X = x.to_dense(left_boundary='open', right_boundary='open')
    return list(X.reshape((-1,) + X.shape[len(x.stack_shape):]))


class _Layers:
    uniform = False

    def setUp(self):
        np.random.seed(0)
        self.rng = np.random.default_rng(0)

    def representation(self, x, **closing):
        """``x`` at an orthonormal frame, after closing what ``closing`` closes."""
        x = x.squash_tails(**{side: 'open' if closing.get(side) is None else closing[side] for side in ('left_boundary', 'right_boundary')})
        if self.uniform:
            return ubv.ut3_orthogonal_representations(_uniform(x, self.rng))
        return bvf.t3_orthogonal_representations(x)


# ------------------------------------------------------------------------------------------------ closed legs
class _Closed(_Layers):

    def representation(self, x):
        return super().representation(x, left_boundary='ones', right_boundary='ones')

    def test_every_core_is_orthonormal_and_every_center_is_the_point(self):
        for case, (shape, tucker, tt) in CLOSED.items():
            x = _point(shape, tucker, tt, stack=(2,))
            p = self.representation(x)
            for k, (q, X) in enumerate(zip(_elements(p), _dense_elements(x))):
                with self.subTest(case=case, element=k):
                    X = _ones_closed(X)
                    self.assertLess(_orthonormality(q.frame.data), 1e-12)
                    for term in _slot_terms(q.frame.data, q.centers):
                        np.testing.assert_allclose(_ones_closed(term), X, atol=1e-10 * np.max(np.abs(X)))
                    self.assertEqual((q.frame.left_ranks[-1], q.frame.right_ranks[0]), (1, 1))
            self.assertTrue(np.all(p.frame.is_orthogonal()))

    def test_norms_whose_square_is_not_representable(self):
        """A stack of a point of such a norm and one of norm 1; the frame, the centers and the two chains."""
        for dtype, tol, norms in ((np.float32, 1e-5, (1e-25, 1e20, 1e30)), (np.float64, 1e-12, (1e-160, 1e160))):
            for case, norm, site in itertools.product(('d=2', 'd=4'), norms, (0, -1)):     # the core that holds the norm
                with self.subTest(dtype=dtype.__name__, case=case, norm=norm, site=site):
                    x = _point(*CLOSED[case], stack=(2,), scale=1.0)
                    X = np.stack([_ones_closed(E) for E in _dense_elements(x)])
                    X = X / np.linalg.norm(X.reshape(2, -1), axis=-1).reshape((2,) + (1,) * (X.ndim - 1))
                    size = np.array([norm, 1.0]) / x.norm()
                    tk, tt = x.data
                    tt = list(tt)
                    tt[site] = tt[site] * size[:, None, None, None]
                    x = t3.TuckerTensorTrain(*(tuple(a.astype(dtype) for a in cores) for cores in (tk, tt)))
                    self._check_extreme(self.representation(x), X, (norm, 1.0), dtype, tol)
                    if HAS_JAX and (case, dtype, site) == ('d=2', np.float32, 0):
                        y = _uniform(x, self.rng) if self.uniform else x
                        base_point = jax.jit(t3m.MANIFOLD.base_point)(y.to_jax()).to_numpy()
                        self._check_extreme(base_point, X, (norm, 1.0), dtype, tol)

    def _check_extreme(self, p, X, norms, dtype, tol):   # p: the base point of norms[k] X[k], where ||X[k]|| = 1
        self.assertTrue(np.all(p.frame.is_orthogonal()))
        for q, Xk, norm in zip(_elements(p), X, norms):
            self.assertEqual({a.dtype for cores in q.frame.data + q.centers for a in cores}, {np.dtype(dtype)})
            frame = tuple(tuple(np.asarray(a, dtype=np.float64) for a in cores) for cores in q.frame.data)
            centers = tuple(tuple(np.asarray(a, dtype=np.float64) / norm for a in cores) for cores in q.centers)
            self.assertLess(_orthonormality(frame), tol)
            D, _, L, R = frame
            for T in _slot_terms(frame, centers) + [_open(D, L), _open(D, R)]:
                np.testing.assert_allclose(_ones_closed(T), Xk, atol=tol)

    def test_the_two_chains_closed_are_x_over_its_norm(self):
        for case, (shape, tucker, tt) in CLOSED.items():
            x = _point(shape, tucker, tt, stack=(2,))
            for k, (q, X) in enumerate(zip(_elements(self.representation(x)), _dense_elements(x))):
                with self.subTest(case=case, element=k):
                    X = _ones_closed(X)
                    D, _, L, R = q.frame.data
                    np.testing.assert_allclose(_ones_closed(_open(D, L)), X / np.linalg.norm(X), atol=1e-12)
                    np.testing.assert_allclose(_ones_closed(_open(D, R)), X / np.linalg.norm(X), atol=1e-12)

    def test_x_and_2x_have_one_frame_and_their_tangents_add(self):
        for case, (shape, tucker, tt) in CLOSED.items():
            with self.subTest(case=case):
                x = _point(shape, tucker, tt)
                p, p2 = self.representation(x), self.representation(2.0 * x)
                self.assertTrue(np.all(p.frame.allclose(p2.frame, rtol=1e-12)))
                a, b = t3m.MANIFOLD.randn(p.frame), t3m.MANIFOLD.randn(p2.frame)
                dense = lambda v: v.to_t3tangent().to_dense() if self.uniform else v.to_dense()   # uniform d = 1:
                np.testing.assert_allclose(dense(a + b), dense(a) + dense(b), atol=1e-10)          #   README row 5

    def test_x_and_minus_x_differ_in_the_sign_of_the_end_cores(self):
        for case, (shape, tucker, tt) in CLOSED.items():
            with self.subTest(case=case):
                x = _point(shape, tucker, tt)
                (q,), (m,) = _elements(self.representation(x)), _elements(self.representation(-1.0 * x))
                D, U, L, R = q.frame.data
                np.testing.assert_allclose(m.frame.left_tt_cores[-1], -L[-1], atol=1e-12)
                np.testing.assert_allclose(m.frame.right_tt_cores[0], -R[0], atol=1e-12)
                d = len(D)
                for got, want in zip(m.frame.left_tt_cores[:-1] + m.frame.right_tt_cores[1:], L[:-1] + R[1:]):
                    np.testing.assert_allclose(got, want, atol=1e-12)
                p, pm = self.representation(x), self.representation(-1.0 * x)
                a, b = t3m.MANIFOLD.randn(p.frame), t3m.MANIFOLD.randn(pm.frame)
                with safety.safe(), self.assertRaisesRegex(ValueError, 'different frames'):
                    a + b

    def test_the_zero_tensor_has_unit_end_cores(self):
        for case, (shape, tucker, tt) in CLOSED.items():
            with self.subTest(case=case):
                x = t3.TuckerTensorTrain.zeros(shape, tucker, tt)
                (q,) = _elements(self.representation(x))
                self.assertLess(_orthonormality(q.frame.data), 1e-12)
                for E in (q.frame.left_tt_cores[-1], q.frame.right_tt_cores[0]):
                    unit = np.zeros(E.size)
                    unit[0] = 1.0
                    np.testing.assert_array_equal(E.reshape(-1), unit)
                self.assertTrue(all(np.all(c == 0) for family in q.centers for c in family))

    def test_a_stack_mixing_a_zero_and_a_nonzero_point(self):
        shape, tucker, tt = CLOSED['d=4']
        x = _point(shape, tucker, tt, stack=(2,))
        tk, cores = x.data
        x = t3.TuckerTensorTrain(tk, (cores[0] * np.array([1.0, 0.0])[:, None, None, None],) + cores[1:])
        (q0, q1), (X0, X1) = _elements(self.representation(x)), _dense_elements(x)
        for q in (q0, q1):
            self.assertLess(_orthonormality(q.frame.data), 1e-12)
        D, _, L, _ = q0.frame.data
        X0 = _ones_closed(X0)
        np.testing.assert_allclose(_ones_closed(_open(D, L)), X0 / np.linalg.norm(X0), atol=1e-12)
        self.assertEqual(float(q1.frame.left_tt_cores[-1].reshape(-1)[0]), 1.0)

    def test_a_rank_deficient_and_a_non_minimal_point(self):
        shape, tucker, tt = CLOSED['d=4']
        x = _point(shape, tucker, tt)
        tk, cores = x.data
        u = np.random.randn(cores[1].shape[-1])
        deficient = t3.TuckerTensorTrain(tk, cores[:1] + (np.einsum('anb,b,c->anc', cores[1], u, u),) + cores[2:])
        for name, y in (('rank deficient', deficient),
                        ('non-minimal', _point(shape, (5, 6, 7, 8), (1, 9, 9, 9, 1)))):
            with self.subTest(point=name):
                (q,), (Y,) = _elements(self.representation(y)), _dense_elements(y)
                Y = _ones_closed(Y)
                self.assertLess(_orthonormality(q.frame.data), 1e-10)
                for term in _slot_terms(q.frame.data, q.centers):
                    np.testing.assert_allclose(_ones_closed(term), Y, atol=1e-10 * np.max(np.abs(Y)))
                D, _, L, R = q.frame.data
                np.testing.assert_allclose(_ones_closed(_open(D, L)), Y / np.linalg.norm(Y), atol=1e-10)
                np.testing.assert_allclose(_ones_closed(_open(D, R)), Y / np.linalg.norm(Y), atol=1e-10)


class TestRaggedClosed(_Closed, unittest.TestCase):
    pass


class TestUniformClosed(_Closed, unittest.TestCase):
    uniform = True

    def test_junk_in_the_frame_padding_changes_no_verdict(self):
        x = _point(*CLOSED['d=4'], stack=(2,))
        f = self.representation(x).frame
        real = [np.asarray(a) != 0 for a in ubv.UT3Frame(*(np.ones_like(sc) for sc in f.data[:4]), f.shape,
                                                         f.masks).apply_masks().data[:4]]
        junk = [np.where(m, a, 100.0) for a, m in zip(f.data[:4], real)]
        self.assertTrue(np.all(ubv.UT3Frame(*junk, f.shape, f.masks).is_orthogonal()))


# ------------------------------------------------------------------------------------------------ open legs
def _boundaries(rng, tt):
    """Leg treatments: both open; left open and right closed with a vector that is not ones; the mirror image."""
    b_left, b_right = rng.standard_normal(tt[0]), rng.standard_normal(tt[-1])
    return {'both open': (None, None), 'left open': (None, b_right), 'right open': (b_left, None)}


def _as_frame_closure(boundary):
    """How to read a leg of the frame: open where the tensor's leg is open, else closed by its one slot."""
    return 'open' if boundary is None or isinstance(boundary, str) and boundary == 'open' else 'ones'


class _Open(_Layers):

    def cases(self):
        for case, (shape, tucker, tt) in OPEN.items():
            for name, (lb, rb) in _boundaries(self.rng, tt).items():
                yield case + ', ' + name, shape, tucker, tt, lb, rb

    def test_every_core_is_orthonormal_and_the_point_is_the_open_tensor(self):
        for label, shape, tucker, tt, lb, rb in self.cases():
            x = _point(shape, tucker, tt, stack=(2,))
            p = self.representation(x, left_boundary=lb, right_boundary=rb)
            for k, (q, X) in enumerate(zip(_elements(p), _dense_elements(x))):
                with self.subTest(case=label, element=k):
                    X = _close(X, lb, rb)
                    self.assertLess(_orthonormality(q.frame.data), 1e-12)
                    closure = dict(left_boundary=_as_frame_closure(lb), right_boundary=_as_frame_closure(rb))
                    np.testing.assert_allclose(q.to_t3().to_dense(**closure), X, atol=1e-10 * np.max(np.abs(X)))
                    for term in _slot_terms(q.frame.data, q.centers):
                        T = _close(term, None if lb is None else np.ones(1), None if rb is None else np.ones(1))
                        np.testing.assert_allclose(T, X, atol=1e-10 * np.max(np.abs(X)))
                    stores = ranks.compute_orthogonal_representation_ranks(
                        shape, tucker, (tt[0] if lb is None else 1,) + tuple(tt[1:-1]) + (tt[-1] if rb is None else 1,))
                    self.assertEqual(stores, (q.frame.down_ranks, q.frame.up_ranks, q.frame.left_ranks,
                                              q.frame.right_ranks))

    def test_a_far_size_shrinks(self):
        shape, tucker, tt = OPEN['d=3, shrinks']
        (q,) = _elements(self.representation(_point(shape, tucker, tt), left_boundary='open', right_boundary='open'))
        self.assertEqual((q.frame.left_ranks, q.frame.right_ranks), ((2, 3, 2, 2), (2, 3, 2, 5)))

    def test_tangents_their_metric_and_the_sampling_maps(self):
        for label, shape, tucker, tt, lb, rb in self.cases():
            x = _point(shape, tucker, tt)
            (q,) = _elements(self.representation(x, left_boundary=lb, right_boundary=rb))
            frame = q.frame
            with self.subTest(case=label):
                draw = lambda: bvf.T3Tangent(frame, fvo.fv_coordinates_randn(frame.coordinate_shapes, (), False))
                v, w = draw(), draw()
                V = sum(_slot_terms(frame.data, v.coordinates))
                blocks = v.to_t3().to_dense(left_boundary='open', right_boundary='open')
                E_left, E_right = v.to_t3_boundaries('open', 'open')                      # (I, 0) and (0, I): onto the frame's own legs
                np.testing.assert_allclose(np.einsum('pa,a...b,qb->p...q', E_left, blocks, E_right), V, atol=1e-10 * np.max(np.abs(V)))
                np.testing.assert_allclose(v.to_dense(), _ones_closed(V), atol=1e-10 * np.max(np.abs(V)))
                a, b = v.gauged(), w.gauged()
                A, B = sum(_slot_terms(frame.data, a.coordinates)), sum(_slot_terms(frame.data, b.coordinates))
                self.assertAlmostEqual(float(a.coordinate_dot(b)), float(np.vdot(A, B)),
                                       delta=1e-10 * float(np.linalg.norm(A) * np.linalg.norm(B)))
                Vc = _ones_closed(V)
                ww = [np.random.randn(3, N) for N in shape]
                contracted = lambda T, s, skip=None: _contract_modes(T, [w[s] for w in ww], skip)
                np.testing.assert_allclose(v.apply(ww), [contracted(Vc, s) for s in range(3)],
                                           atol=1e-9 * np.max(np.abs(Vc)))
                index = tuple(np.random.randint(0, N, size=4) for N in shape)
                np.testing.assert_allclose(v.entries(index), Vc[index], atol=1e-10 * np.max(np.abs(Vc)))
                probes = v.probe(ww)
                for i in range(len(shape)):
                    np.testing.assert_allclose(probes[i], [contracted(Vc, s, i) for s in range(3)],
                                               atol=1e-9 * np.max(np.abs(Vc)))


class TestRaggedOpen(_Open, unittest.TestCase):
    pass


class TestUniformOpen(_Open, unittest.TestCase):
    uniform = True

    def test_the_tangents_of_a_uniform_open_frame(self):
        """The same tangent checks on the uniform layer, through the uniform frame (not its ragged image)."""
        for label, shape, tucker, tt, lb, rb in self.cases():
            x = _point(shape, tucker, tt)
            p = self.representation(x, left_boundary=lb, right_boundary=rb)
            if len(shape) == 1:
                continue                         # the uniform doubled-rank tangent does not exist at d = 1 (README row 5)
            with self.subTest(case=label):
                (q,) = _elements(p)
                v = t3m.MANIFOLD.randn(p.frame, entrywise=True)
                V = sum(_slot_terms(q.frame.data, v.to_t3tangent().coordinates))
                np.testing.assert_allclose(dense_at_slots(v, 'open', 'open'), V,
                                           atol=1e-10 * np.max(np.abs(V)))

    def test_gappy_boundary_masks(self):
        """An open leg whose mask has gaps (a sum) keeps its mask in the frame."""
        x = _point((4, 5, 6), (2, 3, 2), (2, 2, 2, 1))
        y = _point((4, 5, 6), (2, 2, 2), (1, 2, 2, 2))
        s = ut3.UniformTuckerTensorTrain.from_t3(x).direct_sum(ut3.UniformTuckerTensorTrain.from_t3(y))
        self.assertFalse(np.array_equal(s.masks.tt_edge_mask[-1], np.sort(s.masks.tt_edge_mask[-1])[::-1]))
        p = ubv.ut3_orthogonal_representations(s)
        np.testing.assert_array_equal(p.frame.masks.frame_right_mask[-1], s.masks.tt_edge_mask[-1])
        np.testing.assert_array_equal(p.frame.masks.frame_left_mask[0], s.masks.tt_edge_mask[0])
        (q,) = _elements(p)
        self.assertLess(_orthonormality(q.frame.data), 1e-12)
        S = (x.direct_sum(y)).to_dense(left_boundary='open', right_boundary='open')
        np.testing.assert_allclose(dense_at_slots(p.to_ut3(), 'open', 'open'), S, atol=1e-9)
        for term in _slot_terms(q.frame.data, q.centers):
            np.testing.assert_allclose(term, S, atol=1e-9)


class TestOneRealSlotNotFirst(unittest.TestCase):
    """A uniform boundary leg with one real slot that is not slot 0: the end core's column goes to the first slot of
    the far bond's mask, open or closed with ones, at one end and at both."""

    def _gappy(self, left, right):
        np.random.seed(0)
        x = 20 * t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
        u = ut3.UniformTuckerTensorTrain.from_t3(x, N=8, n=4, r=4)
        tk, tt = np.array(u.tucker_supercore), np.array(u.tt_supercore)
        tkm, ttm = np.array(u.masks.tucker_edge_mask), np.array(u.masks.tt_edge_mask)
        if right:                                                   # the right leg's slot is 2
            tt[-1][..., 2], tt[-1][..., 0] = tt[-1][..., 0], 0.0
            ttm[-1] = [False, False, True, False]
        if left:                                                    # the left leg's slot is 1
            tt[0][1], tt[0][0] = tt[0][0], 0.0
            ttm[0] = [False, True, False, False]
        return x, ut3.UniformTuckerTensorTrain(tk, tt, u.shape, ut3.UT3Masks(tkm, ttm))

    def test_the_end_cores_are_orthonormal_and_the_point_is_x(self):
        for left, right in ((False, True), (True, False), (True, True)):
            for squash in (False, True):
                with self.subTest(left=left, right=right, squash=squash):
                    x, u = self._gappy(left, right)
                    u = u.squash_tails() if squash else u
                    p = ubv.ut3_orthogonal_representations(u)
                    self.assertLess(float(p.frame.orthogonality_residual), 1e-12)
                    self.assertLess(float(p.consistency_residual), 1e-12 * float(p.to_ut3().norm()))
                    (q,) = _elements(p)
                    self.assertLess(_orthonormality(q.frame.data), 1e-12)
                    X = _ones_closed(_dense_elements(x)[0])
                    np.testing.assert_allclose(q.to_t3().to_dense(), X, atol=1e-10 * np.max(np.abs(X)))


class TestOpenFramesUnderTheBoundaryRule(unittest.TestCase):
    """On a frame of a tensor with a leg wider than 1, ``project_ambient``, ``transport`` and the frame's rank methods count the
    leg in; ``random_orthogonal_like`` keeps it. The numbers are checked in ``tests/test_boundary_rule_frames.py``."""

    def setUp(self):
        np.random.seed(3)
        self.x = _point(*OPEN['d=3, shrinks'])

    def points(self):
        x = self.x
        for name, geometry in (('MANIFOLD', t3m.MANIFOLD), ('shared', t3m.shared(t3m.MANIFOLD, (0, 1, 2)))):
            for layer, y in (('ragged', x), ('uniform', ut3.UniformTuckerTensorTrain.from_t3(x))):
                yield name + ', ' + layer, geometry, y, geometry.base_point(y)

    def test_project_ambient_and_transport(self):
        for label, geometry, y, p in self.points():
            with self.subTest(case=label):
                at = p if geometry is not t3m.MANIFOLD else p.frame
                v = t3m.MANIFOLD.randn(p.frame)
                for z, call in ((y, geometry.project_ambient), (v, lambda at, z: geometry.transport(z, at))):
                    self.assertEqual(type(call(at, z)), type(v))
                    if label.endswith('ragged'):                         # uniform legs meet slot by slot (tests/test_uniform_legs.py)
                        with self.assertRaisesRegex(ValueError, 'size'):
                            call(at, z.squash_tails())                   # legs of other sizes than the frame's

    def test_the_rank_methods_count_the_legs(self):
        """A frame of these ranks is minimal, its far sizes shrunk or not; one with another far size is not."""
        for label, geometry, y, p in self.points():
            with self.subTest(case=label):
                x = self.x
                self.assertTrue(np.all(p.frame.has_minimal_ranks()) and np.all(p.frame.has_numerically_minimal_ranks()))
                self.assertEqual(int(p.frame.tangent_space_dimension()), ranks.compute_manifold_dim(x.shape, x.tucker_ranks, x.tt_ranks))
        f = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (2, 2, 2, 2))).frame
        self.assertFalse(f.squash_tails().has_minimal_ranks())

    def test_the_rank_methods_read_the_tensor_ranks_at_boundary_size_one(self):
        """A rank-0 frame has left rank 0 at bond d; the tensor's right leg is 1."""
        shape, tucker, tt = (5, 6, 7), (2, 3, 2), (1, 2, 2, 1)
        for zero in (False, True):
            x = t3.TuckerTensorTrain.zeros(shape, (0, 0, 0), (1, 0, 0, 1)) if zero else _point(shape, tucker, tt)
            want = ranks.compute_manifold_dim(shape, x.tucker_ranks, x.tt_ranks)
            for layer, y in (('ragged', x), ('uniform', ut3.UniformTuckerTensorTrain.from_t3(x, n=3, r=3))):
                with self.subTest(zero=zero, layer=layer):     # (packed at width 0 the uniform rank-0 frame fails)
                    f = t3m.MANIFOLD.base_point(y).frame
                    self.assertEqual(int(f.tangent_space_dimension()), want)
                    mn = f.minimal_ranks()[1]
                    self.assertEqual(tuple(int(r) for r in mn), tuple(ranks.compute_minimal_ranks(
                        shape, x.tucker_ranks, x.tt_ranks)[1]))

    def test_random_orthogonal_like_keeps_the_legs(self):
        for label, geometry, y, p in self.points():
            with self.subTest(case=label):
                g = type(p.frame).random_orthogonal_like(p.frame)
                self.assertEqual([np.shape(a) for a in g.data[:4]] if label.endswith('uniform') else
                                 [[c.shape for c in fam] for fam in g.data],
                                 [np.shape(a) for a in p.frame.data[:4]] if label.endswith('uniform') else
                                 [[c.shape for c in fam] for fam in p.frame.data])
                self.assertEqual(np.asarray(g.left_ranks).tolist(), np.asarray(p.frame.left_ranks).tolist())
                self.assertEqual(np.asarray(g.right_ranks).tolist(), np.asarray(p.frame.right_ranks).tolist())
                self.assertTrue(np.all(g.is_orthogonal()))


class TestRankArithmeticOfOpenTensors(unittest.TestCase):
    """``compute_minimal_ranks`` keeps an open leg's size; ``compute_manifold_dim`` is the rank of the Jacobian of the
    map from cores to the tensor with its legs open."""

    @staticmethod
    def _jacobian_rank(shape, tucker, tt):
        rng = np.random.default_rng(0)
        B = [rng.standard_normal((n, N)) for n, N in zip(tucker, shape)]
        G = [rng.standard_normal((tt[i], tucker[i], tt[i + 1])) for i in range(len(shape))]
        columns = []
        for which, family in ((0, B), (1, G)):
            for i, core in enumerate(family):
                for k in range(core.size):
                    E = np.zeros(core.size)
                    E[k] = 1.0
                    cores = [list(B), list(G)]
                    cores[which][i] = E.reshape(core.shape)          # the map is linear in each core
                    columns.append(_open(*cores).ravel())
        s = np.linalg.svd(np.array(columns).T, compute_uv=False)
        return int(np.sum(s > 1e-9 * s[0]))

    def test_an_open_leg_keeps_its_size(self):
        """Against the ranks of the open dense tensor's unfoldings, at both ends."""
        rng = np.random.default_rng(1)
        for shape, tucker, tt in (((5, 6, 7), (3, 4, 1), (2, 3, 2, 5)), ((5, 6, 7), (1, 4, 3), (5, 2, 3, 2))):
            with self.subTest(tt=tt):
                B = [rng.standard_normal((n, N)) for n, N in zip(tucker, shape)]
                G = [rng.standard_normal((tt[i], tucker[i], tt[i + 1])) for i in range(len(shape))]
                T = _open(B, G)
                unfolding = [np.linalg.matrix_rank(T.reshape(int(np.prod(T.shape[:k + 1])), -1))
                             for k in range(len(shape) + 1)]
                want = (T.shape[0],) + tuple(unfolding[1:-1]) + (T.shape[-1],)
                got = ranks.compute_minimal_ranks(shape, tucker, tt)[1]
                self.assertEqual(tuple(got), want)
                self.assertEqual((got[0], got[-1]), (tt[0], tt[-1]))

    def test_the_manifold_dimension_is_the_jacobian_rank(self):
        for (shape, tucker, tt), want in ((((5, 6, 7), (3, 4, 3), (3, 3, 4, 2)), 100),
                                          (((5, 6, 7), (3, 4, 1), (2, 3, 2, 5)), 59)):
            with self.subTest(tt=tt):
                self.assertEqual(self._jacobian_rank(shape, tucker, tt), want)
                self.assertEqual(ranks.compute_manifold_dim(shape, tucker, tt), want)


# ------------------------------------------------------------------------------------------------ the T3-SVD variant
class TestT3svdOrthogonalRepresentations(unittest.TestCase):
    """``t3svd_orthogonal_representations`` keeps the legs; its end cores are genuine too."""

    def test_closed_and_open(self):
        np.random.seed(2)
        for uniform in (False, True):
            for lb, rb in (('ones', 'ones'), ('open', 'open'), ('open', 'ones')):
                shape, tucker, tt = OPEN['d=4']
                x = _point(shape, tucker, tt).squash_tails(lb, rb)
                with self.subTest(uniform=uniform, left=lb, right=rb):
                    if uniform:
                        p, _, _ = ubv.ut3svd_orthogonal_representations(ut3.UniformTuckerTensorTrain.from_t3(x))
                    else:
                        p, _, _ = bvf.t3svd_orthogonal_representations(x)
                    (q,), (X,) = _elements(p), _dense_elements(x)
                    ones = lambda b, n: None if b == 'open' else np.ones(n)
                    X = _close(X, ones(lb, X.shape[0]), ones(rb, X.shape[-1]))
                    self.assertLess(_orthonormality(q.frame.data), 1e-12)
                    closure = dict(left_boundary=_as_frame_closure(lb), right_boundary=_as_frame_closure(rb))
                    np.testing.assert_allclose(q.to_t3().to_dense(**closure), X, atol=1e-10 * np.max(np.abs(X)))


# ------------------------------------------------------------------------------------------------ jit
@unittest.skipUnless(HAS_JAX, 'jax not available')
class TestJit(unittest.TestCase):

    def test_jit_equals_eager_on_a_stack_mixing_a_zero_and_a_nonzero_point(self):
        np.random.seed(0)
        shape, tucker, tt = CLOSED['d=4, tails']
        x = _point(shape, tucker, tt, stack=(2,))
        tk, cores = x.data
        data = (tk, (cores[0] * np.array([1.0, 0.0])[:, None, None, None],) + cores[1:])
        eager = fvc.t3_orthogonal_representations(data)
        jitted = jax.jit(fvc.t3_orthogonal_representations)(jax.tree_util.tree_map(jax.numpy.asarray, data))
        for a, b in zip(jax.tree_util.tree_leaves(eager), jax.tree_util.tree_leaves(jitted)):
            np.testing.assert_allclose(np.asarray(b), a, atol=1e-12)
        open_eager = fvc.t3_orthogonal_representations(data)
        open_jitted = jax.jit(lambda z: fvc.t3_orthogonal_representations(z))(
            jax.tree_util.tree_map(jax.numpy.asarray, data))
        (D, U, L, R), centers = open_eager
        (Dj, Uj, Lj, Rj), centers_j = jax.tree_util.tree_map(np.asarray, open_jitted)
        for a, b in zip(jax.tree_util.tree_leaves((D, U, L[:-1], R[1:], centers)),
                        jax.tree_util.tree_leaves((Dj, Uj, Lj[:-1], Rj[1:], centers_j))):
            np.testing.assert_allclose(b, a, atol=1e-10)
        for a, b in ((L[-1], Lj[-1]), (np.swapaxes(R[0], -3, -1), np.swapaxes(Rj[0], -3, -1))):
            a, b = a.reshape(a.shape[:-3] + (-1, a.shape[-1])), b.reshape(b.shape[:-3] + (-1, b.shape[-1]))
            sign = np.sign(np.sum(a * b, axis=-2, keepdims=True))   # an SVD's column signs are free at a wide leg
            np.testing.assert_allclose(b * sign, a, atol=1e-10)

    def test_uniform_jit_equals_eager(self):
        np.random.seed(1)
        x = _uniform(_point(*CLOSED['d=4'], stack=(2,)), np.random.default_rng(1))
        eager = ubv.ut3_orthogonal_representations(x)
        jitted = jax.jit(ubv.ut3_orthogonal_representations)(x.to_jax())
        for a, b in zip(eager.frame.apply_masks().data[:4], jitted.frame.apply_masks().data[:4]):
            np.testing.assert_allclose(np.asarray(b), a, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
