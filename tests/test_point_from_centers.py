"""The backend algebra reads the point through its centers ``(Vc, Hc)``, never through the frame's two end cores.

The last left core ``L[d-1]`` and the first right core ``R[0]`` appear in no slot's network; in a frame built by
orthogonalization their chains give ``x / ||x||``, not the point. The functions here take the point as its centers. The
main check
(:class:`TestJunkInTheEndCores`) overwrites the two end cores with junk, passes the true centers, and asks for the
same result as on the untouched frame: a function that still read the point through an end core would fail it.
The points have norms far from 1, so a reading of ``x / ||x||`` would also show.

The other classes check the new functions and the converted ones against dense ground truth: contractions written
here with ``np.einsum`` and the point's ``.to_dense()``.
"""
import unittest

import numpy as np

from _masking_caller import closed_chain, dense_of, retracted, uniform_frame
from _uniform_legs import at_slots

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.backend.algebra.fv_conversions as fvc
import t3toolbox.backend.algebra.fv_operations as fvo
import t3toolbox.backend.algebra.tv_operations as tvo
import t3toolbox.backend.algebra.sharing as sharing
import t3toolbox.backend.algebra.t3_conversions as t3c
import t3toolbox.backend.algebra.t3_operations as t3ops
import t3toolbox.backend.algebra.ufv_conversions as ufc
import t3toolbox.backend.algebra.ufv_masking as ufm
import t3toolbox.backend.algebra.ufv_operations as ufo
import t3toolbox.backend.algebra.utv_operations as utvo

OPEN = dict(left_boundary='open', right_boundary='open')


def _tied(x, labels):   # a T3's cores (tucker_cores, tt_cores), its Tucker factors tied by the mean
    return sharing.tucker_tie_factors(x[0], labels), tuple(x[1])


# Minimal ranks, so that the lift is exact (at d = 2 minimality leaves no room for the ranks to differ).
#        shape             Tucker ranks     TT ranks          stack
CASES = {'d=1':           ((7,),            (3,),            (1, 1),          ()),
         'd=2':           ((5, 6),          (3, 3),          (1, 3, 1),       ()),
         'd=4':           ((5, 6, 7, 8),    (3, 4, 2, 5),    (1, 3, 4, 5, 1), ()),
         'd=4, stacked':  ((5, 6, 7, 8),    (3, 4, 2, 5),    (1, 3, 4, 5, 1), (2,)),
         'd=4, tails':    ((5, 6, 7, 8),    (3, 4, 2, 5),    (2, 3, 4, 5, 3), ())}
SCALE = 37.0          # the point's norm is far from 1


def _point(case, rng):
    """``(x, frame, centers)``: a random T3 of norm far from 1 and its orthogonal representation. The tails case
    keeps its boundary legs."""
    shape, tucker, tt, C = CASES[case]
    np.random.seed(int(rng.integers(1 << 30)))
    x = t3.TuckerTensorTrain.randn(shape, tucker, tt, stack_shape=C) * SCALE
    frame, centers = fvc.t3_orthogonal_representations(x.data)
    return x, frame, centers


def _with_junk(frame, rng):
    """The frame with its two end cores ``L[d-1]`` and ``R[0]`` replaced by junk of the same shapes."""
    D, U, L, R = frame
    junk = lambda A: 100.0 * rng.standard_normal(A.shape)
    return D, U, tuple(L[:-1]) + (junk(L[-1]),), (junk(R[0]),) + tuple(R[1:])


def _with_reshaped_junk(frame, rng):
    """The frame with junk end cores of other shapes: ``L[d-1]``'s right leg and ``R[0]``'s left leg one wider.
    The two legs belong to these cores alone, so the frame stays well formed."""
    D, U, L, R = frame
    newL = 100.0 * rng.standard_normal(L[-1].shape[:-1] + (L[-1].shape[-1] + 1,))
    newR = 100.0 * rng.standard_normal(R[0].shape[:-3] + (R[0].shape[-3] + 1,) + R[0].shape[-2:])
    return D, U, tuple(L[:-1]) + (newL,), (newR,) + tuple(R[1:])


def _widths(*frames):
    """Padded widths one wider than the largest real size of any of the frames."""
    m = lambda f: max(max(A.shape[-3], A.shape[-1]) for A in f) + 1
    return dict(N=max(A.shape[-1] for fr in frames for A in fr[0]) + 1,
                nD=max(A.shape[-2] for fr in frames for A in fr[0]) + 1,
                nU=max(A.shape[-2] for fr in frames for A in fr[1]) + 1,
                rL=max(m(fr[2]) for fr in frames), rR=max(m(fr[3]) for fr in frames))


def _uniform(frame, centers):
    """The ragged frame and centers padded one wider than their largest real size everywhere (uniform ``.data``,
    and the bare centers' supercores)."""
    widths = _widths(frame)
    return uniform_frame(frame, **widths), ufc.t3coordinates_to_ut3coordinates(centers, **widths)


def _uniform_with_junk(frame_data, rng):
    """The uniform frame with its slices ``L[d-1]`` and ``R[0]`` replaced by junk, padding included."""
    down, up, left, right, shape, masks = frame_data
    left, right = np.array(left), np.array(right)
    left[-1] = 100.0 * rng.standard_normal(left[-1].shape)
    right[0] = 100.0 * rng.standard_normal(right[0].shape)
    return down, up, left, right, shape, masks


def _leaves(tree):
    """The arrays of a nested result, in order (dataclass fields included)."""
    if hasattr(tree, '__dataclass_fields__'):
        tree = tuple(getattr(tree, f) for f in tree.__dataclass_fields__)
    if isinstance(tree, (tuple, list)):
        return [a for t in tree for a in _leaves(t)]
    return [tree] if hasattr(tree, 'shape') else []


def _shared_point(d, rng):
    """A tied point (modes 0 and 1 share their Tucker factor), its frame, centers and sharing groups."""
    shape, tucker, tt = {2: ((6, 6), (3, 3), (1, 3, 1)), 4: ((6, 6, 5, 7), (3, 3, 2, 4), (1, 3, 4, 2, 1))}[d]
    np.random.seed(int(rng.integers(1 << 30)))
    labels = (0, 0) + tuple(range(1, d - 1))
    x = t3.TuckerTensorTrain(*_tied(t3.TuckerTensorTrain.randn(shape, tucker, tt).data, labels)) * SCALE
    frame, centers = fvc.t3_orthogonal_representations(x.data)
    return x, frame, centers, sharing.validate_sharing(labels, shape)


# ------------------------------------------------------------------------------------------------ ground truth by hand
def _network(tucker, tt, open_legs=False):
    """The tensor of ``G0 -- ... -- G(d-1)`` with ``B_i`` below ``G_i``, unstacked; boundary legs closed with ones,
    or open (the left leg first, the right leg last)."""
    out = np.eye(tt[0].shape[0]) if open_legs else np.ones(tt[0].shape[0])
    for B, G in zip(tucker, tt):
        out = np.einsum('...a,anb,nN->...Nb', out, G, B)
    return out if open_legs else out @ np.ones(out.shape[-1])


def _tangent_dense(frame, coordinates, open_legs=False):
    """The tangent's tensor, unstacked: the sum of the ``2d`` networks with one slot filled."""
    D, U, L, R = frame
    V, H = coordinates
    d = len(D)
    return (sum(_network(D[:i] + (V[i],) + D[i + 1:], L[:i] + (U[i],) + R[i + 1:], open_legs) for i in range(d))
            + sum(_network(D, L[:i] + (H[i],) + R[i + 1:], open_legs) for i in range(d)))


def _element(tree, c):
    """Stack element ``c`` of every array of a nested tuple."""
    return tuple(_element(t, c) for t in tree) if isinstance(tree, tuple) else tree[c]


# ------------------------------------------------------------------------------------------------ the junk test
class TestJunkInTheEndCores(unittest.TestCase):
    """With junk in ``L[d-1]`` and ``R[0]`` and the true centers passed, every converted function gives what it
    gives on the untouched frame, bit for bit."""

    def setUp(self):
        self.rng = np.random.default_rng(0)

    def assert_same(self, f, frame, junk, msg):
        clean, dirty = _leaves(f(frame)), _leaves(f(junk))
        self.assertEqual(len(clean), len(dirty))
        for a, b in zip(clean, dirty):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=msg)

    def test_ragged(self):
        for case in CASES:
            x, frame, centers = _point(case, self.rng)
            v = fvo.fv_coordinates_randn(fvo.fv_coordinate_shapes(frame), CASES[case][3])
            functions = {
                'fv_point_cores':                   lambda f: fvo.fv_point_cores(f, centers),
                'fv_center_factors':                lambda f: fvo.fv_center_factors(f, centers),
                'fv_lift_factors':                  lambda f: fvo.fv_lift_factors(f, centers, 1e-3),
                'fv_centers_consistency_residual':  lambda f: fvo.fv_centers_consistency_residual(f, centers),
                'tv_retract':                       lambda f: tvo.tv_retract(f, centers, v),
                "tv_to_t3, on the point's legs":    lambda f: t3ops.t3_fixed_environment(tvo.tv_to_t3(f, v), f[2][0].shape[-3], f[3][-1].shape[-1]),
                'tv_to_dense':                      lambda f: tvo.tv_to_dense(f, v),
            }
            for junk in (_with_junk(frame, self.rng), _with_reshaped_junk(frame, self.rng)):
                for name, f in functions.items():
                    with self.subTest(case=case, function=name, junk_shape=junk[2][-1].shape):
                        self.assert_same(f, frame, junk, name)

    def test_ragged_shared(self):
        for d in (2, 4):
            x, frame, centers, groups = _shared_point(d, self.rng)
            sfd = sharing.fv_shared_frame_data(frame, centers, groups)
            v = tvo.tv_orthogonal_gauge_projection(frame, fvo.fv_coordinates_randn(fvo.fv_coordinate_shapes(frame)),
                                                   shared_data=sfd)
            functions = {
                'fv_shared_frame_data':  lambda f: sharing.fv_shared_frame_data(f, centers, groups),
                'fv_tied_lift_factors':  lambda f: sharing.fv_tied_lift_factors(f, centers, 1e-3, sfd),
                'tv_retract, shared':    lambda f: tvo.tv_retract(f, centers, v, shared_data=sfd),
            }
            for junk in (_with_junk(frame, self.rng), _with_reshaped_junk(frame, self.rng)):
                for name, f in functions.items():
                    with self.subTest(d=d, function=name, junk_shape=junk[2][-1].shape):
                        self.assert_same(f, frame, junk, name)

    def test_uniform(self):
        for case in CASES:
            x, frame, centers = _point(case, self.rng)
            uframe, ucenters = _uniform(frame, centers)
            junk = _uniform_with_junk(uframe, self.rng)
            uv = ufc.t3coordinates_to_ut3coordinates(
                fvo.fv_coordinates_randn(fvo.fv_coordinate_shapes(frame), CASES[case][3]),
                *(uframe[0].shape[-1], uframe[0].shape[-2], uframe[1].shape[-2], uframe[2].shape[-1],
                  uframe[3].shape[-1]))
            functions = {
                'ufv_point_cores':                   lambda f: ufo.ufv_point_cores(f[:4], ucenters),
                'ufv_lift_factors':                  lambda f: ufo.ufv_lift_factors(f[:4], ucenters, f[4], f[5], 1e-3),
                'ufv_centers_consistency_residual':  lambda f: ufo.ufv_centers_consistency_residual(f[:4], ucenters, f[4], f[5]),
            }
            if len(CASES[case][0]) > 1:          # the uniform doubled-rank tangent does not exist at d = 1
                functions['utv_retract'] = lambda f: retracted(f, ucenters, uv)[:2]
                functions['utv_to_ut3'] = lambda f: (closed_chain(f, uv),)     # the end cores stand under the zeros of the closing vectors
            for name, f in functions.items():
                with self.subTest(case=case, function=name):
                    self.assert_same(f, uframe, junk, name)

    def test_uniform_end_cores_of_other_shapes(self):
        """Junk end cores one wider than the other basis at the end bonds, packed at common widths: the same real
        results, the lift's included (the two bases differ in real size at bond ``d``: its last slot is in the right
        basis, as the point's last core)."""
        for case in CASES:
            x, frame, centers = _point(case, self.rng)
            junk = _with_reshaped_junk(frame, self.rng)
            widths = _widths(frame, junk)
            uframe, ujunk = uniform_frame(frame, **widths), uniform_frame(junk, **widths)
            ucenters = ufc.t3coordinates_to_ut3coordinates(centers, **widths)
            uv = ufc.t3coordinates_to_ut3coordinates(
                fvo.fv_coordinates_randn(fvo.fv_coordinate_shapes(frame), (2,) + CASES[case][3]), **widths)
            functions = {
                'ufv_point_cores':                   lambda f: ufo.ufv_point_cores(f[:4], ucenters),
                'ufv_centers_consistency_residual':  lambda f: ufo.ufv_centers_consistency_residual(f[:4], ucenters, f[4], f[5]),
                'ufv_lift_factors':                  lambda f: ufo.ufv_lift_factors(f[:4], ucenters, f[4], f[5], 1e-3),
            }
            if len(CASES[case][0]) > 1:
                functions['utv_retract'] = lambda f: retracted(f, ucenters, uv)[:2]
                functions['utv_to_ut3'] = lambda f: (closed_chain(f, uv),)
            for name, f in functions.items():
                with self.subTest(case=case, function=name):
                    self.assert_same(f, uframe, ujunk, name)

    def test_uniform_shared(self):
        for d in (2, 4):
            x, frame, centers, groups = _shared_point(d, self.rng)
            uframe, ucenters = _uniform(frame, centers)
            junk = _uniform_with_junk(uframe, self.rng)
            usfd = sharing.ufv_shared_frame_data(uframe[:4], ucenters, uframe[4], uframe[5], groups)
            v = tvo.tv_orthogonal_gauge_projection(
                frame, fvo.fv_coordinates_randn(fvo.fv_coordinate_shapes(frame)),
                shared_data=sharing.fv_shared_frame_data(frame, centers, groups))
            uv = ufc.t3coordinates_to_ut3coordinates(
                v, *(uframe[0].shape[-1], uframe[0].shape[-2], uframe[1].shape[-2], uframe[2].shape[-1],
                     uframe[3].shape[-1]))
            functions = {
                'ufv_shared_frame_data':  lambda f: sharing.ufv_shared_frame_data(f[:4], ucenters, f[4], f[5], groups),
                'ufv_tied_lift_factors':  lambda f: ufo.ufv_tied_lift_factors(f[:4], ucenters, f[4], f[5], 1e-3, usfd),
                'utv_retract, shared':    lambda f: retracted(f, ucenters, uv, shared_data=usfd)[:2],
            }
            for name, f in functions.items():
                with self.subTest(d=d, function=name):
                    self.assert_same(f, uframe, junk, name)


# ------------------------------------------------------------------------------------------------ dense ground truth
class TestThePointFromItsCenters(unittest.TestCase):
    """The point's cores, the point as coordinates, the shifted tangent and the retraction, against dense."""

    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_the_point_s_cores_and_coordinates_are_the_point(self):
        for case in CASES:
            with self.subTest(case=case):
                x, frame, centers = _point(case, self.rng)
                X = x.to_dense()
                np.testing.assert_allclose(t3c.t3_to_dense(fvo.fv_point_cores(frame, centers)), X,
                                           atol=1e-10 * np.abs(X).max())
                uframe, ucenters = _uniform(frame, centers)
                masks = ufm.ufv_point_cores_masks(uframe[5])
                np.testing.assert_allclose(dense_of((*ufo.ufv_point_cores(uframe[:4], ucenters), uframe[4], masks)), X,
                                           atol=1e-10 * np.abs(X).max())
                coordinates = fvo.fv_point_coordinates(centers)
                ucoordinates = ufo.ufv_point_coordinates(ucenters)
                for c in np.ndindex(*CASES[case][3]):
                    Xc = X[c]
                    np.testing.assert_allclose(_tangent_dense(_element(frame, c), _element(coordinates, c)), Xc,
                                               atol=1e-10 * np.abs(Xc).max())
                for a, b in zip(ucoordinates, ufc.t3coordinates_to_ut3coordinates(
                        coordinates, *(uframe[0].shape[-1], uframe[0].shape[-2], uframe[1].shape[-2],
                                       uframe[2].shape[-1], uframe[3].shape[-1]))[:2]):
                    np.testing.assert_allclose(a, b, atol=1e-12 * np.abs(b).max())

    def test_the_shifted_tangent_is_x_plus_v(self):
        """The tangent with the point's coordinates added to ``v``'s is ``x + v``."""
        for case in CASES:
            with self.subTest(case=case):
                x, frame, centers = _point(case, self.rng)
                X = x.to_dense()
                C = CASES[case][3]
                v = fvo.fv_coordinates_randn(fvo.fv_coordinate_shapes(frame), C)
                shifted = tuple(tuple(a + b for a, b in zip(p, q))
                                for p, q in zip(v, fvo.fv_point_coordinates(centers)))
                got = t3c.t3_to_dense(tvo.tv_to_t3(frame, shifted), *tvo.tv_to_t3_boundaries(frame, shifted))
                for c in np.ndindex(*C):
                    expected = X[c] + _tangent_dense(_element(frame, c), _element(v, c))
                    np.testing.assert_allclose(got[c], expected, atol=1e-10 * np.abs(expected).max())

    def test_the_retraction(self):
        """``retract(0) = x`` and ``retract(t v) = x + t v + O(t^2)``, both layers."""
        for case in CASES:
            x, frame, centers = _point(case, self.rng)
            X = x.to_dense()
            C = CASES[case][3]
            v = fvo.fv_coordinates_randn(fvo.fv_coordinate_shapes(frame), C)
            uframe, ucenters = _uniform(frame, centers)
            widths = (uframe[0].shape[-1], uframe[0].shape[-2], uframe[1].shape[-2], uframe[2].shape[-1],
                      uframe[3].shape[-1])
            t = 1e-4
            tv = tuple(tuple(t * a for a in family) for family in v)
            zero = tuple(tuple(0.0 * a for a in family) for family in v)
            layers = {'ragged': lambda w: t3c.t3_to_dense(tvo.tv_retract(frame, centers, w))}
            if len(CASES[case][0]) > 1:
                layers['uniform'] = lambda w: dense_of(
                    retracted(uframe, ucenters, ufc.t3coordinates_to_ut3coordinates(w, *widths)))
            for layer, retract in layers.items():
                with self.subTest(case=case, layer=layer):
                    np.testing.assert_allclose(retract(zero), X, atol=1e-10 * np.abs(X).max())
                    Y = retract(tv)
                    for c in np.ndindex(*C):
                        T = _tangent_dense(_element(frame, c), _element(v, c))
                        self.assertLess(np.linalg.norm(Y[c] - X[c] - t * T), 1e-3 * t * np.linalg.norm(T))


class TestTheRetractionKeepsTheLegs(unittest.TestCase):
    """A point with boundary legs 2 and 3 retracts to a T3 with legs 2 and 3: ``retract(0)`` is the point with its
    legs open, and the first-order term is the tangent with its legs open. Both layers."""

    def test_open_legs(self):
        rng = np.random.default_rng(5)
        x, frame, centers = _point('d=4, tails', rng)
        X = t3c.t3_to_dense(x.data, **OPEN)        # (2, N0, .., N3, 3)
        v = fvo.fv_coordinates_randn(fvo.fv_coordinate_shapes(frame))
        T = _tangent_dense(frame, v, open_legs=True)
        t = 1e-4
        tv = tuple(tuple(t * a for a in family) for family in v)
        zero = tuple(tuple(0.0 * a for a in family) for family in v)
        uframe, ucenters = _uniform(frame, centers)
        widths = _widths(frame)
        open_dense = dict(left_boundary='open', right_boundary='open')

        def uniform_dense(y):                      # its legs at their real slots
            return at_slots(at_slots(dense_of(y, **open_dense), y[3][1][-1], -1), y[3][1][0], 0)

        layers = {'ragged': lambda w: t3c.t3_to_dense(tvo.tv_retract(frame, centers, w), **open_dense),
                  'uniform': lambda w: uniform_dense(retracted(uframe, ucenters, ufc.t3coordinates_to_ut3coordinates(w, **widths)))}
        for layer, retract in layers.items():
            with self.subTest(layer=layer):
                Y0 = retract(zero)
                self.assertEqual(Y0.shape, X.shape)
                np.testing.assert_allclose(Y0, X, atol=1e-10 * np.abs(X).max())
                Y = retract(tv)
                self.assertLess(np.linalg.norm(Y - X - t * T), 1e-3 * t * np.linalg.norm(T))


class TestThePointPlusAStackOfTangents(unittest.TestCase):
    """``x + v`` on a tangent stack ``K`` whose length is ``d``: adding the point's coordinates as whole supercores
    would line the centers' mode axis up with ``K`` and raise nothing. The retraction and the frontend's shifted
    tangent add ``Hc[d-1]`` slice by slice."""

    def test_k_equals_d(self):
        import t3toolbox.manifold as t3m
        import t3toolbox.uniform_tangent_vectors as ubv
        import t3toolbox.tangent_vectors as bvf
        rng = np.random.default_rng(6)
        x, frame, centers = _point('d=2', rng)
        X = x.to_dense()
        v = fvo.fv_coordinates_randn(fvo.fv_coordinate_shapes(frame), (2,))         # K = (2,) = d
        uframe, ucenters = _uniform(frame, centers)
        uv = ufc.t3coordinates_to_ut3coordinates(v, **_widths(frame))
        expected = [X + _tangent_dense(frame, _element(v, k)) for k in range(2)]
        shifted = utvo._add_point_coordinates(ucenters, uv)
        tangent = bvf.T3Tangent(bvf.T3Frame(*frame), tuple(v))
        got = {'utv_to_ut3 after the shift': closed_chain(uframe, shifted),
               'x.as_tangent() + v, uniform': np.asarray((ubv.UT3Tangent.stack_tangents(
                   [ubv.UT3BasePoint.from_t3basepoint(bvf.T3BasePoint(bvf.T3Frame(*frame), centers),
                                                      **_widths(frame)).as_tangent()] * 2)
                   + ubv.UT3Tangent.from_t3tangent(tangent, **_widths(frame))).to_dense()),
               'x.as_tangent() + v': (bvf.T3Tangent.stack_tangents(
                   [bvf.T3BasePoint(bvf.T3Frame(*frame), centers).as_tangent()] * 2) + tangent).to_dense()}
        for name, dense in got.items():
            for k in range(2):
                with self.subTest(path=name, k=k):
                    np.testing.assert_allclose(dense[k], expected[k], atol=1e-10 * np.abs(expected[k]).max())


class TestTheFactorsAndTheLift(unittest.TestCase):
    """The center factors, the lift factors and the shared companion against their definitions."""

    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_center_factors(self):
        """``Vc_i = S_i^T D_i`` and ``Hc_i = L_i T_i``; the singular values of ``S_i`` are the mode-``i`` spectrum
        of ``X``, those of ``T_i`` its spectrum at bond ``i+1``."""
        for case in ('d=2', 'd=4', 'd=4, stacked'):
            with self.subTest(case=case):
                x, frame, centers = _point(case, self.rng)
                D, U, L, R = frame
                Vc, Hc = centers
                STs, Ts = fvo.fv_center_factors(frame, centers)
                X = x.to_dense()
                for c in np.ndindex(*CASES[case][3]):
                    Xc = X[c]
                    scale = np.abs(Xc).max()
                    for i, S in enumerate(STs):
                        np.testing.assert_allclose(np.einsum('xu,un->xn', S[c], D[i][c]), Vc[i][c], atol=1e-10 * scale)
                        s_dense = np.linalg.svd(np.moveaxis(Xc, i, 0).reshape(Xc.shape[i], -1), compute_uv=False)
                        s = np.linalg.svd(S[c], compute_uv=False)
                        np.testing.assert_allclose(s, s_dense[:len(s)], atol=1e-10 * s_dense[0])
                    for i, T in enumerate(Ts):
                        np.testing.assert_allclose(np.einsum('aib,bc->aic', L[i][c], T[c]), Hc[i][c],
                                                   atol=1e-10 * scale)
                        s_dense = np.linalg.svd(Xc.reshape(int(np.prod(Xc.shape[:i + 1])), -1), compute_uv=False)
                        s = np.linalg.svd(T[c], compute_uv=False)
                        np.testing.assert_allclose(s, s_dense[:len(s)], atol=1e-10 * s_dense[0])

    def lifts(self, frame, centers, v):
        """The ragged and the uniform lift of ``v`` (``eps = 0``), the uniform one cut to the ragged shapes."""
        theta_hat = tvo.tv_corewise_lift(frame, v, fvo.fv_lift_factors(frame, centers, 0.0))
        uframe, ucenters = _uniform(frame, centers)
        widths = (uframe[0].shape[-1], uframe[0].shape[-2], uframe[1].shape[-2], uframe[2].shape[-1],
                  uframe[3].shape[-1])
        dB, dG = utvo.utv_corewise_lift(ufc.t3coordinates_to_ut3coordinates(v, *widths),
                                              ufo.ufv_lift_factors(uframe[:4], ucenters, uframe[4], uframe[5], 0.0), uframe[4], uframe[5])
        cut = lambda A, ref: A[tuple(slice(0, n) for n in ref.shape)]
        return theta_hat, (tuple(cut(dB[i], B) for i, B in enumerate(theta_hat[0])),
                           tuple(cut(dG[i], G) for i, G in enumerate(theta_hat[1])))

    def test_the_lift_is_the_derivative_at_the_point_s_cores(self):
        """The derivative of the cores-to-tensor map at the point's cores ``theta`` along the lift is the tangent's
        tensor, in both layers; on the tails case too, where the right boundary leg has three real slots and the
        uniform lift's last slot passes each of them (the two bases have the same real size at bond ``d``)."""
        for case in ('d=1', 'd=2', 'd=4', 'd=4, tails'):
            with self.subTest(case=case):
                x, frame, centers = _point(case, self.rng)
                v = fvo.fv_coordinates_randn(fvo.fv_coordinate_shapes(frame))
                T = _tangent_dense(frame, v)
                B, G = fvo.fv_point_cores(frame, centers)
                for layer, (dB, dG) in zip(('ragged', 'uniform'), self.lifts(frame, centers, v)):
                    derivative = _tangent_dense((B, G, G, G), (dB, dG))     # one core at a time replaced: the product rule
                    np.testing.assert_allclose(derivative, T, atol=1e-10 * np.abs(T).max(), err_msg=layer)

    def test_the_damping_is_relative_to_the_norm(self):
        x, frame, centers = _point('d=4', self.rng)
        uframe, ucenters = _uniform(frame, centers)
        norm = np.linalg.norm(x.to_dense())
        self.assertAlmostEqual(float(fvo.fv_lift_factors(frame, centers, 1e-3).eps), 1e-3 * norm,
                               delta=1e-12 * norm)
        self.assertAlmostEqual(float(ufo.ufv_lift_factors(uframe[:4], ucenters, uframe[4], uframe[5], 1e-3).eps), 1e-3 * norm,
                               delta=1e-12 * norm)

    def test_the_shared_companion(self):
        """The companion's group spectrum is the spectrum of the concatenated matricizations of ``X`` over the
        group, and its centers are ``Hc``; the uniform one agrees on the real levels."""
        for d in (2, 4):
            with self.subTest(d=d):
                x, frame, centers, groups = _shared_point(d, self.rng)
                X = x.to_dense()
                sfd = sharing.fv_shared_frame_data(frame, centers, groups)
                mats = [np.moveaxis(X, i, 0).reshape(X.shape[i], -1) for i in (0, 1)]
                s_dense = np.linalg.svd(np.concatenate(mats, axis=1), compute_uv=False)
                s = sfd.svd_s[0]
                np.testing.assert_allclose(s, s_dense[:len(s)], atol=1e-10 * s_dense[0])
                for H, Hc in zip(sfd.centers[0], (centers[1][0], centers[1][1])):
                    self.assertIs(H, Hc)
                uframe, ucenters = _uniform(frame, centers)
                us = sharing.ufv_shared_frame_data(uframe[:4], ucenters, uframe[4], uframe[5], groups).svd_s[0]
                np.testing.assert_allclose(us[:len(s)], s, atol=1e-10 * s_dense[0])


class TestTheCentersResidual(unittest.TestCase):
    """The residual's reference is the point of the centers, not ``T(D, L)``."""

    def test_its_reference_is_the_point_of_the_centers(self):
        rng = np.random.default_rng(4)
        x, frame, centers = _point('d=4', rng)
        error, norm = fvo.fv_centers_consistency_residual(frame, centers)
        self.assertLess(error, 1e-12 * norm)
        Vc, Hc = centers
        wrong_last = (Vc, Hc[:-1] + (1.5 * Hc[-1],))      # the point of these centers is 1.5 x; the others say x
        error, wrong_norm = fvo.fv_centers_consistency_residual(frame, wrong_last)
        self.assertAlmostEqual(float(error / norm), 0.5, delta=1e-10)
        self.assertAlmostEqual(float(wrong_norm / norm), 1.5, delta=1e-10)
        uframe, ucenters = _uniform(frame, centers)
        error, norm = ufo.ufv_centers_consistency_residual(uframe[:4], ucenters, uframe[4], uframe[5])
        self.assertLess(error, 1e-12 * norm)


if __name__ == '__main__':
    unittest.main()
