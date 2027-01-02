# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
import itertools
import numpy as np
import unittest

import t3toolbox.tangent_vectors as bvf
import t3toolbox.uniform_tangent_vectors as ubv
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.manifold as t3m
import t3toolbox.safety as safety
import t3toolbox.backend.base.corewise as cw
import t3toolbox.backend.algebra.fv_conversions as fvc
import t3toolbox.backend.algebra.fv_operations as fvo
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense
from t3toolbox.backend.algebra.tv_operations import tv_to_t3
from _uniform_reference import chain

np.random.seed(0)
tol = 1e-9
norm = np.linalg.norm
randn = np.random.randn


def _random_frame_coordinates(structure):
    """Build a frame and coordinates ``(V, H)`` that fill its slots, from a rank spec.

    structure = (shape, down_ranks, up_ranks, left_ranks, right_ranks, stack_shape)
        down_ranks, up_ranks:  len=d
        left_ranks, right_ranks: len=d+1
    Core shapes (with leading stack_shape):
        D_i = (nD_i, N_i)           L_i = (rL_i, nD_i, rL_(i+1))
        R_i = (rR_i, nD_i, rR_(i+1))  U_i = (rL_i, nU_i, rR_(i+1))
        V_i = (nU_i, N_i)           H_i = (rL_i, nD_i, rR_(i+1))
    """
    shape, down_ranks, up_ranks, left_ranks, right_ranks, stack_shape = structure
    rnd = lambda *s: np.random.randn(*s)

    D = tuple(rnd(*(stack_shape + (nD, N)))       for nD, N       in zip(down_ranks, shape))
    L = tuple(rnd(*(stack_shape + (rL, nD, rLn))) for rL, nD, rLn in zip(left_ranks[:-1], down_ranks, left_ranks[1:]))
    R = tuple(rnd(*(stack_shape + (rR, nD, rRn))) for rR, nD, rRn in zip(right_ranks[:-1], down_ranks, right_ranks[1:]))
    U = tuple(rnd(*(stack_shape + (rL, nU, rRn))) for rL, nU, rRn in zip(left_ranks[:-1], up_ranks, right_ranks[1:]))
    V = tuple(rnd(*(stack_shape + (nU, N)))       for nU, N       in zip(up_ranks, shape))
    H = tuple(rnd(*(stack_shape + (rL, nD, rRn))) for rL, nD, rRn in zip(left_ranks[:-1], down_ranks, right_ranks[1:]))

    return bvf.T3Frame(D, U, L, R), (V, H)


def _good_frame_cores():
    """A small, valid set of (down, up, left, right) cores for d=2, no stacking."""
    D = (randn(4, 14), randn(5, 15))            # (nD_i, N_i)
    L = (randn(1, 4, 2), randn(2, 5, 1))        # (rL_i, nD_i, rL_(i+1))
    R = (randn(1, 4, 2), randn(2, 5, 1))        # (rR_i, nD_i, rR_(i+1))
    U = (randn(1, 3, 2), randn(2, 4, 1))        # (rL_i, nU_i, rR_(i+1))
    return D, U, L, R


def _slice_frame(frame, idx):
    """The unstacked T3Frame at stack index ``idx`` (idx=() returns the whole frame)."""
    s = lambda C: np.asarray(C)[idx]
    down, up, left, right = frame.data
    return bvf.T3Frame(tuple(map(s, down)), tuple(map(s, up)), tuple(map(s, left)), tuple(map(s, right)))


def _slice_coordinates(var, idx):
    """The unstacked coordinates at stack index ``idx``."""
    s = lambda C: np.asarray(C)[idx]
    return tuple(map(s, var[0])), tuple(map(s, var[1]))


def _slot_t3(index, frame, coordinates):
    """The T3 of one slot term (the backend ``fv_to_t3``), at the coordinates' stack."""
    return t3.TuckerTensorTrain(*fvc.fv_to_t3(index, frame.data, coordinates))


class TestTangentVectors(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    frame_structures = [
        #  (shape,             down_ranks,    up_ranks,      left_ranks,        right_ranks)
        ((14,),                (4,),          (3,),          (1, 1),            (1, 1)),
        ((14, 15),             (4, 5),        (3, 4),        (1, 2, 1),         (1, 2, 1)),
        ((14, 15, 16),         (4, 5, 6),     (3, 4, 5),     (1, 2, 3, 1),      (1, 3, 2, 1)),
        ((10, 11, 12, 13),     (2, 3, 4, 3),  (2, 2, 3, 2),  (1, 2, 3, 2, 1),   (1, 2, 2, 3, 1)),
    ]
    stack_shapes = [(), (2,), (2, 3)]

    def _equal_cores(self, AA, BB):
        self.assertEqual(len(AA), len(BB))
        for A, B in zip(AA, BB):
            self.assertTrue(np.array_equal(np.asarray(A), np.asarray(B)))

    @staticmethod
    def _expected_coordinate_shapes(structure):
        shape, down_ranks, up_ranks, left_ranks, right_ranks = structure[:5]
        tucker_coordinate_shapes = tuple(zip(up_ranks, shape))
        tt_coordinate_shapes = tuple(zip(left_ranks[:-1], down_ranks, right_ranks[1:]))
        return tucker_coordinate_shapes, tt_coordinate_shapes

    def test_t3frame_properties(self):
        for FRAME_STRUCTURE in self.frame_structures:
            shape, down_ranks, up_ranks, left_ranks, right_ranks = FRAME_STRUCTURE
            for STACK_SHAPE in self.stack_shapes:
                structure = FRAME_STRUCTURE + (STACK_SHAPE,)
                with self.subTest(FRAME_STRUCTURE=FRAME_STRUCTURE, STACK_SHAPE=STACK_SHAPE):
                    frame, _ = _random_frame_coordinates(structure)

                    self.assertEqual(len(shape), frame.d)
                    self.assertEqual(shape, frame.shape)
                    self.assertEqual(down_ranks, frame.down_ranks)
                    self.assertEqual(up_ranks, frame.up_ranks)
                    self.assertEqual(left_ranks, frame.left_ranks)
                    self.assertEqual(right_ranks, frame.right_ranks)
                    self.assertEqual(STACK_SHAPE, frame.stack_shape)
                    self.assertEqual(structure, frame.structure)
                    self.assertEqual(self._expected_coordinate_shapes(structure), frame.coordinate_shapes)
                    self.assertEqual((frame.down_tucker_cores, frame.up_tt_cores,
                                      frame.left_tt_cores, frame.right_tt_cores), frame.data)

    def test_tangent_properties(self):
        for FRAME_STRUCTURE in self.frame_structures:
            shape, down_ranks, up_ranks, left_ranks, right_ranks = FRAME_STRUCTURE
            for STACK_SHAPE in self.stack_shapes:
                structure = FRAME_STRUCTURE + (STACK_SHAPE,)
                with self.subTest(FRAME_STRUCTURE=FRAME_STRUCTURE, STACK_SHAPE=STACK_SHAPE):
                    frame, coordinates = _random_frame_coordinates(structure)
                    for cls in (bvf.T3Tangent, bvf.T3Cotangent):
                        v = cls(frame, coordinates)
                        self.assertEqual(len(shape), v.d)
                        self.assertEqual(shape, v.shape)
                        self.assertEqual((), v.tangent_stack_shape)
                        self.assertEqual(STACK_SHAPE, v.frame_stack_shape)
                        self.assertEqual(self._expected_coordinate_shapes(structure),
                                         tuple(tuple(c.shape[len(STACK_SHAPE):] for c in fam) for fam in v.coordinates))
                        self.assertEqual((v.tucker_coordinates, v.tt_coordinates), v.coordinates)
                        self.assertEqual((frame.data, v.coordinates), v.data)

    def test_t3frame_validate_raises(self):
        # Each corruption introduces exactly one inconsistency into an otherwise-valid set of cores.
        corruptions = [
            ("wrong number of cores",    lambda D, U, L, R: (D[:-1], U, L, R)),
            ("down core not a matrix",   lambda D, U, L, R: ((randn(4),) + D[1:], U, L, R)),
            ("left core not 3-tensor",   lambda D, U, L, R: (D, U, (randn(1, 4),) + L[1:], R)),
            ("tucker rank mismatch",     lambda D, U, L, R: ((randn(99, 14),) + D[1:], U, L, R)),
            ("up-left rank mismatch",    lambda D, U, L, R: (D, (randn(99, 3, 2),) + U[1:], L, R)),
            ("up-right rank mismatch",   lambda D, U, L, R: (D, (randn(1, 3, 99),) + U[1:], L, R)),
            ("left chain inconsistent",  lambda D, U, L, R: (D, U, (L[0], randn(99, 5, 1)), R)),
            ("right chain inconsistent", lambda D, U, L, R: (D, U, L, (R[0], randn(99, 5, 1)))),
            ("inconsistent stack shape", lambda D, U, L, R: (D, U, (randn(2, 1, 4, 2),) + L[1:], R)),
        ]
        for label, corrupt in corruptions:
            with self.subTest(corruption=label):
                D, U, L, R = _good_frame_cores()
                with self.assertRaises(ValueError):
                    bvf.T3Frame(*corrupt(D, U, L, R))

    def test_t3frame_validate_accepts_good(self):
        D, U, L, R = _good_frame_cores()
        bvf.T3Frame(D, U, L, R)  # must not raise

    def test_coordinates_validate_raises(self):
        # Coordinates that do not fill the frame's slots raise, for a tangent, a cotangent and a base point's centers.
        frame = bvf.T3Frame(*_good_frame_cores())
        def good():
            V = (randn(3, 14), randn(4, 15))         # (nU_i, N_i)
            H = (randn(1, 4, 2), randn(2, 5, 1))     # (rL_i, nD_i, rR_(i+1))
            return V, H

        corruptions = [
            ("wrong number of cores",    lambda V, H: (V[:-1], H)),
            ("tucker coordinate not matrix", lambda V, H: ((randn(3),) + V[1:], H)),
            ("tt coordinate not 3-tensor", lambda V, H: (V, (randn(1, 4),) + H[1:])),
            ("inconsistent stack shape", lambda V, H: ((randn(2, 3, 14),) + V[1:], H)),
        ]
        for cls in (bvf.T3Tangent, bvf.T3Cotangent, bvf.T3BasePoint):
            cls(frame, good())                                   # consistent: must not raise
            for label, corrupt in corruptions:
                with self.subTest(cls=cls.__name__, corruption=label):
                    V, H = good()
                    with self.assertRaises(ValueError):
                        cls(frame, corrupt(V, H))

    def test_coordinates_fit_the_slots(self):
        structure = ((14, 15, 16), (4, 5, 6), (3, 4, 5), (1, 2, 3, 1), (1, 3, 2, 1), ())
        frame, (V, H) = _random_frame_coordinates(structure)
        bvf.T3Tangent(frame, (V, H))  # consistent: must not raise

        # Tucker coordinates do not fit a slot
        badV = (randn(V[0].shape[-2] + 1, V[0].shape[-1]),) + V[1:]
        with self.assertRaises(ValueError):
            bvf.T3Tangent(frame, (badV, H))

        # TT coordinates do not fit a slot
        badH = (randn(H[0].shape[-3] + 1, H[0].shape[-2], H[0].shape[-1]),) + H[1:]
        with self.assertRaises(ValueError):
            bvf.T3Tangent(frame, (V, badH))

    def test_coordinates_stacking(self):
        # Coordinates may carry extra OUTER stack axes K; the frame stack C must be the trailing (inner) part of the
        # coordinates' stack (K + C). A base point's centers have the stack C exactly.
        def coordinates_with_stack(frame, full_stack):
            VV_shapes, HH_shapes = frame.coordinate_shapes
            VV = tuple(randn(*(full_stack + s)) for s in VV_shapes)
            HH = tuple(randn(*(full_stack + s)) for s in HH_shapes)
            return VV, HH

        STRUCT = ((14, 15, 16), (4, 5, 6), (3, 4, 5), (1, 2, 3, 1), (1, 3, 2, 1))

        # frame stack G is a suffix of the coordinate stack -> consistent (incl. extra tangent stack V)
        for FRAME_STACK, TANGENT_STACK in [((), ()), ((), (4,)), ((2,), ()), ((2,), (4,)), ((2, 3), (4,))]:
            with self.subTest(case="ok", FRAME_STACK=FRAME_STACK, TANGENT_STACK=TANGENT_STACK):
                frame, _ = _random_frame_coordinates(STRUCT + (FRAME_STACK,))
                v = bvf.T3Tangent(frame, coordinates_with_stack(frame, TANGENT_STACK + FRAME_STACK))
                self.assertEqual((TANGENT_STACK, FRAME_STACK), (v.tangent_stack_shape, v.frame_stack_shape))
                if TANGENT_STACK:
                    with self.assertRaises(ValueError):
                        bvf.T3BasePoint(frame, coordinates_with_stack(frame, TANGENT_STACK + FRAME_STACK))

        # frame stack G is NOT a suffix of the coordinate stack -> raises
        for FRAME_STACK, VAR_STACK in [((2,), (3,)), ((2,), ()), ((2, 3), (2,)), ((2, 3), (4, 2))]:
            with self.subTest(case="bad", FRAME_STACK=FRAME_STACK, VAR_STACK=VAR_STACK):
                frame, _ = _random_frame_coordinates(STRUCT + (FRAME_STACK,))
                with self.assertRaises(ValueError):
                    bvf.T3Tangent(frame, coordinates_with_stack(frame, VAR_STACK))

    def test_stack_unstack(self):
        for FRAME_STRUCTURE in self.frame_structures:
            for STACK_SHAPE in [(2,), (2, 3)]:
                structure = FRAME_STRUCTURE + (STACK_SHAPE,)
                with self.subTest(FRAME_STRUCTURE=FRAME_STRUCTURE, STACK_SHAPE=STACK_SHAPE):
                    frame, coordinates = _random_frame_coordinates(structure)

                    # round trips
                    frame2 = bvf.T3Frame.stack(frame.unstack())
                    self.assertLessEqual(float(cw.corewise_norm(cw.corewise_sub(frame.data, frame2.data))), tol)
                    for cls in (bvf.T3Tangent, bvf.T3Cotangent):
                        v = cls(frame, coordinates)
                        v2 = cls.stack_frame(v.unstack_frame())
                        self.assertLessEqual(float(cw.corewise_norm(cw.corewise_sub(v.data, v2.data))), tol)
                    p = bvf.T3BasePoint(frame, coordinates)
                    p2 = bvf.T3BasePoint.stack(p.unstack())
                    self.assertLessEqual(float(cw.corewise_norm(cw.corewise_sub(p.data, p2.data))), tol)

                    # an unstacked leaf equals the manually sliced sub-frame
                    idx = tuple(0 for _ in STACK_SHAPE)
                    leaf = frame.unstack()
                    for k in idx:
                        leaf = leaf[k]
                    sliced = bvf.T3Frame(
                        tuple(D[idx] for D in frame.down_tucker_cores),
                        tuple(G[idx] for G in frame.up_tt_cores),
                        tuple(G[idx] for G in frame.left_tt_cores),
                        tuple(G[idx] for G in frame.right_tt_cores),
                    )
                    self.assertLessEqual(float(cw.corewise_norm(cw.corewise_sub(sliced.data, leaf.data))), tol)

    def test_stack_frame_of_vectors_that_have_a_stack(self):
        """Two vectors, each at a stack ``C = (2,)`` of frames, stacked: element ``(j, c)`` of the result is element ``c`` of vector ``j``."""
        np.random.seed(0)
        pieces = [bvf.T3Tangent(*_random_frame_coordinates(self.frame_structures[0] + ((2,),))) for _ in range(2)]
        stacked = bvf.T3Tangent.stack_frame(pieces)
        self.assertEqual(stacked.frame_stack_shape, (2, 2))
        for j, v in enumerate(pieces):
            np.testing.assert_allclose(stacked.to_dense()[j], v.to_dense(), rtol=1e-9)

    def test_fv_to_t3(self):
        for FRAME_STRUCTURE in self.frame_structures:
            shape = FRAME_STRUCTURE[0]
            d = len(shape)
            for STACK_SHAPE in self.stack_shapes:
                structure = FRAME_STRUCTURE + (STACK_SHAPE,)
                frame, coordinates = _random_frame_coordinates(structure)
                D, U, L, R = frame.data
                V, H = coordinates
                for ii in range(d):
                    with self.subTest(FRAME_STRUCTURE=FRAME_STRUCTURE, STACK_SHAPE=STACK_SHAPE,
                                      ii=ii, kind="TT"):
                        x = _slot_t3((True, ii), frame, coordinates)
                        self._equal_cores(x.tucker_cores, D)
                        self._equal_cores(x.tt_cores, L[:ii] + (H[ii],) + R[ii + 1:])

                    with self.subTest(FRAME_STRUCTURE=FRAME_STRUCTURE, STACK_SHAPE=STACK_SHAPE,
                                      ii=ii, kind="Tucker"):
                        x = _slot_t3((False, ii), frame, coordinates)
                        self._equal_cores(x.tucker_cores, D[:ii] + (V[ii],) + D[ii + 1:])
                        self._equal_cores(x.tt_cores, L[:ii] + (U[ii],) + R[ii + 1:])

    def test_fv_to_t3_tangent_stacked(self):
        # A V-stacked coordinate (tangent stack V over frame stack G): fv_to_t3 must broadcast the
        # G-stacked frame cores up to V+G so the term is a valid uniform-stack TuckerTensorTrain whose
        # every (v, g) slice equals the corresponding unstacked term (frame shared across V).
        for FRAME_STRUCTURE in self.frame_structures:
            shape = FRAME_STRUCTURE[0]
            d = len(shape)
            for BASE_G, V in [((), (2,)), ((2,), (2,))]:
                with self.subTest(FRAME_STRUCTURE=FRAME_STRUCTURE, BASE_G=BASE_G, V=V):
                    frame, _ = _random_frame_coordinates(FRAME_STRUCTURE + (BASE_G,))
                    rnd = lambda *s: np.random.randn(*s)
                    VG = V + BASE_G
                    tuck_shapes, tt_shapes = frame.coordinate_shapes
                    var = (
                        tuple(rnd(*(VG + s)) for s in tuck_shapes),
                        tuple(rnd(*(VG + s)) for s in tt_shapes),
                    )
                    for ii in range(d):
                        for use_tt in (True, False):
                            term = _slot_t3((use_tt, ii), frame, var)
                            self.assertEqual(VG, term.stack_shape)  # valid uniform-stack T3
                            term_dense = np.asarray(term.to_dense())
                            for idx in np.ndindex(*VG):
                                g_idx = idx[len(idx) - len(BASE_G):] if BASE_G else ()
                                ref = _slot_t3((use_tt, ii), _slice_frame(frame, g_idx),
                                               _slice_coordinates(var, idx))
                                self.check_relerr(np.asarray(ref.to_dense()), term_dense[idx])

    # ----------------------------------------------------------------------
    # Reconstruction / orthogonality tier: t3_orthogonal_representations
    # ----------------------------------------------------------------------

    t3_structures = [
        #  (shape,             tucker_ranks,   tt_ranks)
        ((14,),                (4,),           (1, 1)),
        ((14, 15),             (4, 5),         (1, 3, 1)),
        ((14, 15, 16),         (4, 5, 6),      (1, 3, 2, 1)),
        ((14, 15, 16, 17),     (4, 5, 6, 5),   (1, 3, 4, 2, 1)),
    ]

    def check_relerr(self, xtrue, x):
        xtrue, x = np.asarray(xtrue), np.asarray(x)
        self.assertLessEqual(norm(xtrue - x), tol * norm(xtrue))

    def test_metadata_repr_backend(self):
        # T3Frame / T3Tangent slice-1: size/data_size, minimal_ranks, backend-convert, copy, repr.
        STRUCT = ((5, 6, 4), (2, 3, 2), (1, 2, 2, 1))
        for C in [(), (2,)]:
            x = t3.TuckerTensorTrain.randn(*STRUCT, stack_shape=C)
            p = bvf.t3_orthogonal_representations(x)
            frame = p.frame
            var = t3m.MANIFOLD.randn(frame, (3,))
            for obj in (frame, p, var, bvf.T3Cotangent(frame, var.coordinates)):
                self.assertEqual(int(np.prod(STRUCT[0])), obj.size)            # dense element count
                arrays = obj.data if obj is frame else obj.data[0] + obj.data[1]
                self.assertEqual(sum(int(c.size) for fam in arrays for c in fam), obj.data_size)
                self.assertFalse(obj.contains_jax)
                cp = obj.copy(); (cp.data if obj is frame else cp.data[1])[0][0][...] = 7.0   # copy is independent
                self.assertFalse(np.allclose(np.asarray((obj.data if obj is frame else obj.data[1])[0][0]), 7.0))
                self.assertIn(type(obj).__name__, repr(obj))                   # concise repr (no array dump)
                self.assertNotIn("array", repr(obj))
            self.assertEqual(                                                  # structural minimal ranks
                t3.TuckerTensorTrain.get_minimal_ranks(frame.shape, frame.down_ranks, frame.left_ranks),
                frame.minimal_ranks())
            try:
                import jax  # noqa: F401
                self.assertTrue(frame.to_jax().contains_jax and var.to_jax().contains_jax and p.to_jax().contains_jax)
                self.assertFalse(frame.to_jax().to_numpy().contains_jax or p.to_jax().to_numpy().contains_jax)
            except ImportError:
                pass

    def test_constructors(self):
        # the frame of t3_orthogonal_representations / random_orthogonal / random_orthogonal_like; zeros / unit /
        # zeros_like on tangents and cotangents.
        STRUCT = ((5, 6, 4), (2, 3, 2), (1, 2, 2, 1))
        x = t3.TuckerTensorTrain.randn(*STRUCT, stack_shape=(2,))
        b = bvf.t3_orthogonal_representations(x).frame
        b2 = bvf.t3_orthogonal_representations(x).frame
        self.assertEqual(b.structure, b2.structure)
        self.assertTrue(b.is_orthogonal().all())
        ro = bvf.T3Frame.random_orthogonal(*STRUCT, stack_shape=(2,))
        self.assertTrue(ro.is_orthogonal().all())
        self.assertEqual((STRUCT[0], STRUCT[1], STRUCT[2], (2,)),
                         (ro.shape, ro.down_ranks, ro.left_ranks, ro.stack_shape))
        self.assertEqual(b.structure, bvf.T3Frame.random_orthogonal_like(b).structure)
        for cls in (bvf.T3Tangent, bvf.T3Cotangent):
            z = cls.zeros(b, tangent_stack_shape=(3,))
            self.assertEqual(((3,), (2,)), (z.tangent_stack_shape, z.frame_stack_shape))
            self.assertTrue(all(np.all(np.asarray(c) == 0) for c in z.tucker_coordinates + z.tt_coordinates))
            u = cls.unit(b, (True, 1, (0, 1, 0)))                               # tt core 1, entry (0,1,0)
            self.assertEqual(2, sum(int(np.count_nonzero(np.asarray(c)))        # one '1' per stack element
                                    for c in u.tucker_coordinates + u.tt_coordinates))
            self.assertEqual(((3,), (2,)), (cls.zeros_like(z).tangent_stack_shape, cls.zeros_like(z).frame_stack_shape))
        self.assertEqual((5, 6, 4), t3m.MANIFOLD.randn(b, tangent_stack_shape=(2,), entrywise=True).shape)

    def test_to_from_vector(self):
        # to_vector / from_vector round-trip (flat length == the coordinates' entries).
        frame = bvf.T3Frame.random_orthogonal((5, 6, 4), (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,))
        for cls in (bvf.T3Tangent, bvf.T3Cotangent):
            var = cls(frame, t3m.MANIFOLD.randn(frame, tangent_stack_shape=(3,), entrywise=True).coordinates)
            flat = var.to_vector()
            self.assertEqual((var.data_size - frame.data_size,), flat.shape)
            var2 = cls.from_vector(flat, frame, tangent_stack_shape=(3,))
            self.assertEqual(0.0, cw.corewise_relerr(var.coordinates, var2.coordinates))
            self.assertFalse(any(np.shares_memory(flat, c) for family in var2.coordinates for c in family))

    def test_save_load(self):
        import tempfile, os
        p = bvf.t3_orthogonal_representations(t3.TuckerTensorTrain.randn((5, 6, 4), (2, 3, 2), (1, 2, 2, 1),
                                                                          stack_shape=(2,)))
        frame = p.frame
        var = t3m.MANIFOLD.randn(frame, tangent_stack_shape=(3,), entrywise=True)
        d = tempfile.mkdtemp()
        for obj, loader, name in [(frame, bvf.T3Frame.load, 'b'), (p, bvf.T3BasePoint.load, 'p'),
                                  (var, bvf.T3Tangent.load, 'v'),
                                  (bvf.T3Cotangent(frame, var.coordinates), bvf.T3Cotangent.load, 'g')]:
            f = os.path.join(d, name + '.npz'); obj.save(f)
            loaded = loader(f)
            self.assertIs(type(loaded), type(obj))
            self.assertTrue(all(np.array_equal(a, b) for a, b in zip(*(
                [c for fam in (o.data if o is frame or isinstance(o, bvf.T3Frame) else o.data[0] + o.data[1])
                 for c in fam] for o in (obj, loaded)))))

    def test_reverse(self):
        # T3Frame.reverse stays orthogonal with reversed shape; reverse is an involution.
        STRUCT = ((5, 6, 4), (2, 3, 2), (1, 2, 2, 1))
        frame = bvf.T3Frame.random_orthogonal(*STRUCT, stack_shape=(2,))
        rb = frame.reverse()
        self.assertEqual(STRUCT[0][::-1], rb.shape)
        self.assertTrue(rb.is_orthogonal().all())
        self.assertEqual(frame.structure, rb.reverse().structure)
        var = t3m.MANIFOLD.randn(frame, tangent_stack_shape=(3,), entrywise=True)
        self.assertEqual(0.0, cw.corewise_relerr(var.coordinates, var.reverse().reverse().coordinates))
        self.check_relerr(var.to_dense().transpose(0, 1, 4, 3, 2), var.reverse().to_dense())   # K + C + modes
        x = t3.TuckerTensorTrain.randn(*STRUCT, stack_shape=(2,))
        p = bvf.t3_orthogonal_representations(x)
        self.check_relerr(x.to_dense().transpose(0, 3, 2, 1), p.reverse().to_t3().to_dense())

    def test_tangent_arithmetic(self):
        # +, -, *, / and unary - on coordinates are the tensors' linear algebra; sum_tangents sums the stack K.
        frame = bvf.T3Frame.random_orthogonal((5, 6, 4), (2, 3, 2), (1, 2, 2, 1))
        a = t3m.MANIFOLD.randn(frame, entrywise=True)
        b = t3m.MANIFOLD.randn(frame, entrywise=True)
        dn = lambda v: np.asarray(v.to_dense())
        self.check_relerr(dn(a) + dn(b), dn(a + b))
        self.check_relerr(dn(a) - dn(b), dn(a - b))
        self.check_relerr(2.5 * dn(a), dn(2.5 * a))
        self.check_relerr(dn(a) / 4.0, dn(a / 4.0))
        self.check_relerr(-dn(a), dn(-a))
        vs = t3m.MANIFOLD.randn(frame, tangent_stack_shape=(3,), entrywise=True)
        self.assertEqual((), vs.sum_tangents().tangent_stack_shape)
        self.check_relerr(dn(vs).sum(axis=0), dn(vs.sum_tangents()))

    def test_tangents_at_one_frame_up_to_rounding(self):
        # the frames of x and of (x * 3) / 3 are one frame; the second structure has ranks that are not minimal
        for structure in (((4, 5, 6), (2, 3, 2), (1, 2, 2, 1)), ((4, 5, 6), (3, 4, 3), (1, 5, 5, 1))):
            for seed in range(8):
                np.random.seed(seed)
                x = t3.TuckerTensorTrain.randn(*structure)
                p, q = (bvf.t3_orthogonal_representations(y) for y in (x, (x * 3.0) / 3.0))
                with self.subTest(structure=str(structure), seed=seed):
                    p.as_tangent() + q.as_tangent()                       # not refused

    def test_base_point_to_t3(self):
        # T3BasePoint.to_t3 is the point; as_tangent is the point as a vector of its own tangent space.
        STRUCT = ((5, 6, 4), (2, 3, 2), (1, 2, 2, 1))
        for C in [(), (2,)]:
            x = t3.TuckerTensorTrain.randn(*STRUCT, stack_shape=C)
            p = bvf.t3_orthogonal_representations(x)
            self.check_relerr(np.asarray(x.to_dense()), np.asarray(p.to_t3().to_dense()))
            self.check_relerr(np.asarray(x.to_dense()), np.asarray(p.as_tangent().to_dense()))
            self.assertEqual(x.shape, p.to_t3().shape)

    @staticmethod
    def _center_terms(frame, centers):
        """The dense tensor of every center alone in its slot (Tucker slots, then TT slots), and the point ``P``
        (``Hc[d-1]`` in its slot), for one unstacked frame, contracted here, the boundary legs open."""
        def dense(tucker, tt):
            out = np.eye(tt[0].shape[0])
            for B, G in zip(tucker, tt):
                out = np.einsum('...a,anb,nN->...Nb', out, G, B)
            return out                                                       # (r0, N0, ..., N(d-1), rd)
        D, U, L, R = frame
        V, H = centers
        d = len(D)
        terms = [dense(D[:i] + (V[i],) + D[i + 1:], L[:i] + (U[i],) + R[i + 1:]) for i in range(d)]
        terms += [dense(D, L[:i] + (H[i],) + R[i + 1:]) for i in range(d)]
        return terms, terms[-1]

    def test_the_t3s_of_the_pieces_join_to_the_t3_of_the_whole(self):
        """The T3 of a piece of ``v`` is the piece of the T3 of ``v``: for each side of a cut either one joins to the other side, whatever the size of ``v``."""
        x = t3.TuckerTensorTrain.randn((4, 5, 6, 3), (3, 4, 3, 2), (2, 3, 13, 3, 5), stack_shape=(2,))
        p = bvf.t3_orthogonal_representations(x)
        v = 1e3 * t3m.MANIFOLD.randn(p.frame, (3,), entrywise=True)
        self.assertEqual((p.frame.left_ranks[2], p.frame.right_ranks[2]), (12, 9))
        z = v.to_t3()
        whole = z.to_dense(left_boundary='open', right_boundary='open')
        for bond in (1, 2, 3):
            with self.subTest(bond=bond):
                for first in (v.segment(0, bond).to_t3(), z.segment(0, bond)):
                    for second in (v.segment(bond).to_t3(), z.segment(bond, 4)):
                        joined = t3.TuckerTensorTrain.concatenate([first, second])
                        np.testing.assert_allclose(joined.to_dense(left_boundary='open', right_boundary='open'), whole, atol=1e-12 * np.linalg.norm(whole))

    def test_the_t3_on_the_points_legs(self):
        """``v.to_t3_fixed_environment()`` is the tensor of ``v`` with its legs open, on the legs of ``x``, so ``x`` plus it is ``x + v``."""
        OPEN = dict(left_boundary='open', right_boundary='open')
        x = t3.TuckerTensorTrain.randn((4, 5, 6, 3), (3, 4, 3, 2), (2, 3, 4, 3, 5), stack_shape=(2,))
        frame = t3m.MANIFOLD.base_point(x).frame
        for K in ((), (3,)):
            with self.subTest(K=K):
                v = t3m.MANIFOLD.randn(frame, K, entrywise=True)
                dX = v.to_t3_fixed_environment()
                self.assertEqual((dX.tt_ranks[0], dX.tt_ranks[-1], dX.stack_shape), (2, 5, K + (2,)))
                self.check_relerr(v.to_dense(**OPEN), dX.to_dense(**OPEN))
        v = t3m.MANIFOLD.randn(frame, entrywise=True)
        a, b = np.random.randn(2), np.random.randn(5)
        self.check_relerr(x.to_dense(a, b) + v.to_dense(a, b), (x + v.to_t3_fixed_environment()).to_dense(a, b))

    def test_consistency_residual_is_the_dense_definition(self):
        # max over the 2d centers of ||T_i - P||, per stack element, P = Hc[d-1] in its slot: on
        # random frames and centers (tails in both stores), against dense tensors formed here.
        structure = ((5, 6, 4), (3, 4, 2), (2, 3, 3), (2, 2, 3, 2), (3, 2, 2, 1))     # tails in both stores
        for C in [(), (2,), (2, 3)]:
            with self.subTest(C=C):
                frame, centers = _random_frame_coordinates(structure + (C,))
                p = bvf.T3BasePoint(frame, centers)
                residual = p.consistency_residual
                self.assertEqual(residual.shape, C)
                for idx in np.ndindex(*C):
                    at = lambda fams: tuple(tuple(np.asarray(c)[idx] for c in fam) for fam in fams)
                    terms, P = self._center_terms(at(frame.data), at(centers))
                    expected = max(np.linalg.norm(T - P) for T in terms)
                    self.assertGreater(expected, 1e-3)
                    self.assertLess(abs(float(residual[idx]) - expected) / expected, 1e-12)
                    np.testing.assert_allclose(np.asarray(p.to_t3().to_dense(left_boundary='open', right_boundary='open'))[idx], P,
                                               atol=1e-12 * np.linalg.norm(P))
                self.assertFalse(p.is_consistent().any())

    def test_is_consistent_passes_a_library_built_base_point_and_fails_a_perturbed_center(self):
        for C in [(), (2,), (2, 3)]:
            with self.subTest(C=C):
                x = t3.TuckerTensorTrain.randn((5, 6, 4), (3, 4, 3), (1, 2, 3, 1), stack_shape=C)
                p = bvf.t3_orthogonal_representations(x)
                self.assertEqual(p.is_consistent().shape, C)
                self.assertTrue(p.is_consistent().all())
                self.assertLess(float(np.max(p.consistency_residual / x.norm())), 1e-12)
                self.assertTrue(p.is_consistent(rtol=1e-12).all())                    # rtol is the threshold
                for family in (0, 1):
                    for site in range(3 - family):                                  # Hc[d-1] is the point itself
                        centers = [list(p.centers[0]), list(p.centers[1])]
                        c = centers[family][site]
                        centers[family][site] = c * (1.0 + 0.1 * np.random.randn(*c.shape))
                        bad = bvf.T3BasePoint(p.frame, (tuple(centers[0]), tuple(centers[1])))
                        self.assertFalse(bad.is_consistent().any(), (family, site))
                        self.assertTrue(bad.is_consistent(rtol=10.0).all())           # a loose threshold passes it

    def test_is_consistent_at_any_scale(self):
        """A wrong center is seen however small the point; the zero point passes, and so does what rounding leaves of ``x - x``. On both layers."""
        x = t3.TuckerTensorTrain.randn((5, 6, 4), (3, 4, 3), (1, 2, 3, 1))
        layers = lambda p: (p, ubv.UT3BasePoint.from_t3basepoint(p))
        for scale in (1e-100, 1e-10, 1.0, 1e10):
            p = bvf.t3_orthogonal_representations(scale * x)
            for q in layers(p):
                self.assertTrue(q.is_consistent())
            for q in layers(bvf.T3BasePoint(p.frame, (tuple(1.5 * c for c in p.centers[0]), p.centers[1]))):
                self.assertFalse(q.is_consistent())
                self.assertFalse(q.is_consistent(atol=0.4 * scale * float(x.norm())))
                self.assertTrue(q.is_consistent(atol=0.6 * scale * float(x.norm())))
        for q in layers(bvf.t3_orthogonal_representations(0.0 * x)):
            self.assertEqual(q.consistency_residual, 0.0)
            self.assertTrue(q.is_consistent())
        for q in layers(bvf.t3_orthogonal_representations(x - x)):
            self.assertTrue(q.is_consistent())

    def test_is_consistent_is_per_stack_element(self):
        x = t3.TuckerTensorTrain.randn((5, 6, 4), (3, 4, 3), (1, 2, 3, 1), stack_shape=(3,))
        p = bvf.t3_orthogonal_representations(x)
        H = list(p.tt_centers)
        core = H[1].copy()
        core[2] *= 1.5                                                    # stack element 2 only
        H[1] = core
        bad = bvf.T3BasePoint(p.frame, (p.tucker_centers, tuple(H)))
        self.assertTrue(np.array_equal(bad.is_consistent(), np.array([True, True, False])))

    def test_consistency_residual_is_computed_once(self):
        # cached like orthogonality_residual: a base point checked again and again is contracted once, and the cache
        # is the base point's own (another computes its own).
        import unittest.mock as mock
        x = t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 3), (1, 2, 2, 1))
        p = bvf.t3_orthogonal_representations(x)
        other = bvf.t3_orthogonal_representations(x)
        import functools
        real = fvo.fv_centers_consistency_residual
        backend_checker = mock.MagicMock(wraps=real)

        @functools.wraps(real)          # the checker reads its annotations through its own name, now this function's
        def spy(*args, **kwargs):
            return backend_checker(*args, **kwargs)
        with mock.patch.object(fvo, 'fv_centers_consistency_residual', spy):
            self.assertNotIn('consistency_residual', p.__dict__)
            self.assertTrue(p.is_consistent())
            self.assertEqual(backend_checker.call_count, 1)
            self.assertIn('consistency_residual', p.__dict__)
            self.assertTrue(p.is_consistent(rtol=1e-12))
            first = p.consistency_residual
            self.assertIs(p.consistency_residual, first)
            self.assertEqual(backend_checker.call_count, 1)                # three more uses, no more calls
            self.assertIs(backend_checker.call_args.args[0], p.frame.data)  # the frame's raw data, as it is
            self.assertTrue(other.is_consistent())
            self.assertEqual(backend_checker.call_count, 2)

    def test_is_consistent_forms_no_dense_tensor(self):
        # d = 12, N = 100: the dense tensor has 1e24 entries and could not be allocated; the check returns.
        x = t3.TuckerTensorTrain.randn((100,) * 12, (5,) * 12, (1,) + (4,) * 11 + (1,))
        p = bvf.t3_orthogonal_representations(x)
        self.assertTrue(bool(p.is_consistent(rtol=1e-12)))
        H = list(p.tt_centers)
        H[7] = 1.01 * H[7]                                          # that center's tensor is 1.01 x
        bad = bvf.T3BasePoint(p.frame, (p.tucker_centers, tuple(H)))
        xn = float(x.norm())
        self.assertLess(abs(float(bad.consistency_residual) - 0.01 * xn), 1e-10 * xn)
        self.assertFalse(bool(bad.is_consistent()))

    def test_allclose(self):
        # T3Frame.allclose and T3BasePoint.allclose compare the stored arrays; a tangent's compares vectors.
        for C in [(), (2,)]:
            x = t3.TuckerTensorTrain.randn((5, 6, 4), (3, 4, 3), (1, 2, 3, 1), stack_shape=C)
            p = bvf.t3_orthogonal_representations(x)
            frame = p.frame
            self.assertTrue(frame.allclose(frame).all())
            self.assertTrue(frame.allclose(frame.copy()).all())
            self.assertFalse(frame.allclose(bvf.t3_orthogonal_representations(-x).frame).all())  # same space, other cores
            y = t3.TuckerTensorTrain.randn((5, 6, 4), (3, 4, 3), (1, 2, 3, 1), stack_shape=C)
            self.assertFalse(frame.allclose(bvf.t3_orthogonal_representations(y).frame).all())
            self.assertTrue(p.allclose(p.copy()).all())
            self.assertFalse(p.allclose(bvf.T3BasePoint(frame, (p.tucker_centers, tuple(2 * c for c in p.tt_centers)))).all())

            v = t3m.MANIFOLD.randn(frame, entrywise=True)
            self.assertTrue(v.allclose(v).all())
            self.assertFalse(v.allclose(v * 2.0).all())
            self.assertTrue(v.allclose(v + v * 1e-12).all())
            self.assertTrue(v.allclose(v.gauged()).all())                   # the same vector in other coordinates

    def test_allclose_at_any_size(self):
        """Cores of size 1e200, or 1e-200, are not close to their doubles: for a frame, and for the centers of a point."""
        x = t3.TuckerTensorTrain.randn((5, 6, 4), (3, 4, 3), (1, 2, 3, 1), stack_shape=(2,))
        p = bvf.t3_orthogonal_representations(x)
        frames = lambda s: bvf.T3Frame(*cw.corewise_scale(p.frame.data, s))
        points = lambda s: bvf.T3BasePoint(p.frame, cw.corewise_scale(p.centers, s))
        for make in (frames, points):
            for size in (1e200, 1e-200):
                with self.subTest(size=size):
                    self.assertFalse(np.any(make(size).allclose(make(2 * size))))
                    self.assertTrue(np.all(make(size).allclose(make((1 + 1e-12) * size))))

    def _assert_orthonormal(self, gram, n):
        # gram has shape stack_shape + (n, n); each stacked block must be the identity
        self.assertLessEqual(norm(np.asarray(gram) - np.eye(n)), tol)

    def test_orthogonal_representations_reconstruction(self):
        # Replacing any single hole with its matching coordinate reconstructs the original tensor.
        for T3_STRUCTURE in self.t3_structures:
            for STACK_SHAPE in self.stack_shapes:
                x = t3.TuckerTensorTrain.randn(*T3_STRUCTURE, stack_shape=STACK_SHAPE)
                with self.subTest(T3_STRUCTURE=T3_STRUCTURE, STACK_SHAPE=STACK_SHAPE):
                    p = bvf.t3_orthogonal_representations(x)
                    x_dense = x.to_dense()
                    for ii in range(x.d):
                        self.check_relerr(x_dense, _slot_t3((True, ii), p.frame, p.centers).to_dense())
                        self.check_relerr(x_dense, _slot_t3((False, ii), p.frame, p.centers).to_dense())

    def test_orthogonal_representations_frame_orthogonality(self):
        # D: down-orthogonal (all i); U: up-orthogonal (all i);
        # L: left-orthogonal (i=0..d-2); R: right-orthogonal (i=1..d-1).
        for T3_STRUCTURE in self.t3_structures:
            for STACK_SHAPE in self.stack_shapes:
                x = t3.TuckerTensorTrain.randn(*T3_STRUCTURE, stack_shape=STACK_SHAPE)
                with self.subTest(T3_STRUCTURE=T3_STRUCTURE, STACK_SHAPE=STACK_SHAPE):
                    frame = bvf.t3_orthogonal_representations(x).frame
                    D = [np.asarray(c) for c in frame.down_tucker_cores]
                    U = [np.asarray(c) for c in frame.up_tt_cores]
                    L = [np.asarray(c) for c in frame.left_tt_cores]
                    R = [np.asarray(c) for c in frame.right_tt_cores]
                    d = x.d

                    for ii in range(d):
                        self._assert_orthonormal(np.einsum('...io,...jo->...ij', D[ii], D[ii]), D[ii].shape[-2])
                        self._assert_orthonormal(np.einsum('...iaj,...ibj->...ab', U[ii], U[ii]), U[ii].shape[-2])
                    for ii in range(d - 1):
                        self._assert_orthonormal(np.einsum('...iaj,...iak->...jk', L[ii], L[ii]), L[ii].shape[-1])
                    for ii in range(1, d):
                        self._assert_orthonormal(np.einsum('...iaj,...kaj->...ik', R[ii], R[ii]), R[ii].shape[-3])

    def test_orthogonal_representations_keep_the_legs(self):
        x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (2, 4, 4, 3))
        frame, _ = fvc.t3_orthogonal_representations(x.data)
        self.assertEqual((frame[2][0].shape[-3], frame[3][-1].shape[-1]), (2, 3))

    def test_t3frame_is_orthogonal(self):
        # bases from t3_orthogonal_representations are orthogonal
        for T3_STRUCTURE in [((10, 11, 12), (3, 4, 3), (1, 2, 2, 1)),
                             ((9, 10, 11, 12), (2, 3, 3, 2), (1, 2, 3, 2, 1))]:
            for STACK_SHAPE in [(), (2,)]:
                with self.subTest(T3_STRUCTURE=T3_STRUCTURE, STACK_SHAPE=STACK_SHAPE):
                    x = t3.TuckerTensorTrain.randn(*T3_STRUCTURE, stack_shape=STACK_SHAPE)
                    frame = bvf.t3_orthogonal_representations(x).frame
                    self.assertTrue(frame.is_orthogonal().all())

        # a generic (non-orthogonal) frame is not orthogonal
        structure = ((14, 15, 16), (4, 5, 6), (3, 4, 5), (1, 2, 3, 1), (1, 3, 2, 1), ())
        frame2, _ = _random_frame_coordinates(structure)
        self.assertFalse(frame2.is_orthogonal().all())

    def test_t3frame_has_minimal_ranks(self):
        # minimal-rank x -> minimal-rank frame
        for STACK_SHAPE in [(), (2,), (2, 3)]:
            x = t3.TuckerTensorTrain.randn((6, 7, 5), (2, 2, 2), (1, 2, 2, 1), stack_shape=STACK_SHAPE)
            self.assertTrue(x.has_minimal_ranks())
            frame = bvf.t3_orthogonal_representations(x).frame
            self.assertTrue(frame.has_minimal_ranks())

        # non-minimal Tucker rank (4 > rL*rR = 1*3) -> down_ranks != up_ranks -> not minimal
        x2 = t3.TuckerTensorTrain.randn((14, 15, 16), (4, 5, 6), (1, 3, 2, 1))
        frame2 = bvf.t3_orthogonal_representations(x2).frame
        self.assertFalse(frame2.has_minimal_ranks())

        # hand-built frame with left_ranks != right_ranks and down_ranks != up_ranks -> not minimal
        structure = ((14, 15, 16), (4, 5, 6), (3, 4, 5), (1, 2, 3, 1), (1, 3, 2, 1), ())
        frame3, _ = _random_frame_coordinates(structure)
        self.assertFalse(frame3.has_minimal_ranks())

    def test_t3frame_has_numerically_minimal_ranks(self):
        # frame numerical minimality is certified WITHOUT an SVD: orthogonal AND structurally minimal.
        frame = bvf.t3_orthogonal_representations(
            t3.TuckerTensorTrain.randn((6, 7, 5), (2, 2, 2), (1, 2, 2, 1))).frame     # orthogonal + minimal
        self.assertTrue(frame.is_orthogonal().all() and frame.has_minimal_ranks())
        self.assertTrue(frame.has_numerically_minimal_ranks().all())

        nb = bvf.t3_orthogonal_representations(
            t3.TuckerTensorTrain.randn((10, 11, 12), (4, 5, 4), (1, 2, 3, 1))).frame  # orthogonal, NON-minimal
        self.assertTrue(nb.is_orthogonal().all())
        self.assertFalse(nb.has_minimal_ranks())
        self.assertFalse(nb.has_numerically_minimal_ranks().all())                   # structural fail -> False

        # a non-orthogonal frame returns False (the SVD certification path is intentionally not built),
        # even when its ranks happen to be structurally minimal
        nonorth, _ = _random_frame_coordinates(((6, 7, 5), (2, 2, 2), (2, 2, 2), (1, 2, 2, 1), (1, 2, 2, 1), ()))
        self.assertFalse(nonorth.is_orthogonal().all())
        self.assertFalse(nonorth.has_numerically_minimal_ranks().all())

    def test_stores_are_named_by_side(self):
        """The ranks that kept their spelling in 2026.5.0 (plan section 5.2), read against the physical frame at a point
        whose four stores all differ: the down store is ``data[0]``, the Tucker factors ``(n, N)`` below each Tucker
        edge; the up store is ``data[1]``, the TT-shaped cores above it, counted by their middle leg."""
        np.random.seed(0)
        F = bvf.t3_orthogonal_representations(t3.TuckerTensorTrain.randn((5, 6, 7), (3, 6, 2), (1, 2, 5, 1))).frame
        self.assertEqual([c.shape for c in F.data[0]], [(3, 5), (6, 6), (2, 7)])      # the Tucker factors
        self.assertEqual(F.down_ranks, tuple(c.shape[0] for c in F.data[0]))          # (3, 6, 2)
        self.assertEqual(F.up_ranks, tuple(c.shape[1] for c in F.data[1]))            # (2, 4, 2)
        self.assertNotEqual(F.down_ranks, F.up_ranks)



NOT_OF_A_T3 = [      # shape, and the ranks D, U, L, R of an orthonormal frame that is the frame of no T3
    ((3, 4), (2, 2), (1, 2), (1, 2, 1), (1, 1, 1)),
    ((4, 5, 6), (2, 3, 2), (2, 1, 2), (1, 2, 2, 1), (1, 2, 2, 1)),
    ((4, 4), (3, 1), (2, 1), (2, 2, 2), (2, 2, 3)),                     # legs of 2 and 3
    ((3, 4, 3), (2, 2, 3), (3, 2, 1), (2, 3, 1, 1), (2, 2, 3, 2)),      # left and right ranks that cross
]


class TestFrameRanks(unittest.TestCase):
    """What the four families of ranks of a frame allow, and the dimension of the space of its tangents."""
    def setUp(self):
        np.random.seed(11)

    @staticmethod
    def generic(shape, D, U, L, R, stack=()):
        return _random_frame_coordinates((shape, D, U, L, R, stack))[0]

    @staticmethod
    def orthonormal(shape, D, U, L, R):
        """A random orthonormal frame of these ranks, which must allow one."""
        def q(rows, k):                                                                 # k orthonormal vectors over the axes `rows`
            return np.linalg.qr(randn(int(np.prod(rows)), k))[0].reshape(rows + (k,))
        d = range(len(shape))
        return bvf.T3Frame(tuple(q((shape[i],), D[i]).T for i in d), tuple(np.moveaxis(q((L[i], R[i + 1]), U[i]), 2, 1) for i in d),
                           tuple(q((L[i], D[i]), L[i + 1]) for i in d), tuple(np.moveaxis(q((D[i], R[i + 1]), R[i]), 2, 0) for i in d))

    @staticmethod
    def dimension_of_span(frame, count):
        """Of the tensors of ``count`` random tangents, the legs open: sums of ``2d`` chains, each with one core that is a coordinate."""
        D, U, L, R = (list(cores) for cores in frame.data)
        tensors = []
        for _ in range(count):
            V, H = ([randn(*s) for s in slots] for slots in frame.coordinate_shapes)
            tensors.append(sum(chain(D[:j] + [V[j]] + D[j + 1:], L[:j] + [U[j]] + R[j + 1:]) + chain(D, L[:j] + [H[j]] + R[j + 1:])
                               for j in range(frame.d)).ravel())
        s = np.linalg.svd(np.array(tensors), compute_uv=False)
        dimension = int(np.sum(s > 1e-10 * s[0]))
        assert dimension < count
        return dimension

    @staticmethod
    def of_a_t3(shape, n, r):
        return bvf.t3_orthogonal_representations(t3.TuckerTensorTrain.randn(shape, n, r)).frame

    def test_dimension_is_that_of_the_span(self):
        """At frames of T3s, with ranks to spare or without, at orthonormal frames of no T3, and at generic cores of more rank than they can fill."""
        for frame in ([self.of_a_t3((3, 4, 3), (2, 2, 2), (1, 2, 2, 1)), self.of_a_t3((4, 4, 4), (4, 3, 2), (1, 2, 2, 3)), self.of_a_t3((5,), (3,), (2, 3))]
                      + [self.orthonormal(*case) for case in NOT_OF_A_T3]
                      + [self.generic((3, 4, 3), (4, 2, 3), (2, 5, 3), (1, 4, 3, 2), (3, 2, 5, 1)), self.generic((2, 3), (3, 1), (2, 3), (2, 7, 1), (1, 1, 2))]):
            with self.subTest(frame.structure):
                self.assertEqual(frame.tangent_space_dimension(), self.dimension_of_span(frame, 145))

    def test_dimension_of_a_stack(self):
        """All frames of a stack have one set of ranks, and one dimension."""
        for case in NOT_OF_A_T3:
            self.assertEqual(self.generic(*case, stack=(2, 3)).tangent_space_dimension(), self.dimension_of_span(self.generic(*case), 145))

    def test_dimension_is_the_trace_of_the_gauge_projection(self):
        """At an orthonormal frame, ``gauged`` is a projection of the coordinates along those that give the zero tensor. Its trace is the dimension of what it
        keeps. No dense tensor is made, so the frame is larger."""
        frame = self.orthonormal((12, 14, 13, 15), (5, 4, 6, 3), (4, 6, 3, 3), (2, 6, 5, 4, 2), (2, 4, 6, 3, 2))
        sizes = [[int(np.prod(s)) for s in slots] for slots in frame.coordinate_shapes]
        unit = np.split(np.eye(sum(sizes[0] + sizes[1])), np.cumsum(sizes[0] + sizes[1])[:-1], axis=1)              # K: one for each coordinate
        V, H = (tuple(a.reshape((-1,) + s) for a, s in zip(part, slots)) for part, slots in zip((unit[:4], unit[4:]), frame.coordinate_shapes))
        V, H = bvf.T3Tangent(frame, (V, H)).gauged().coordinates
        projection = np.concatenate([a.reshape(len(a), -1) for a in V + H], axis=1)
        self.assertAlmostEqual(frame.tangent_space_dimension(), np.trace(projection), places=8)

    def test_orthonormal_ranks(self):
        """Each family is lowered to what its cores can fill, in the order D, L and R, U: by hand."""
        frame = self.generic((3, 4), (5, 2), (4, 9), (1, 4, 9), (2, 7, 2))
        self.assertEqual(frame.orthonormal_ranks(), ((3, 2), (4, 6), (1, 3, 6), (2, 4, 2)))
        self.assertFalse(frame.has_orthonormal_ranks())
        for case in NOT_OF_A_T3:
            frame = self.orthonormal(*case)
            self.assertEqual(frame.orthonormal_ranks(), case[1:])
            self.assertTrue(frame.has_orthonormal_ranks())

    def test_minimal_ranks(self):
        """At the frame of a T3 they are the T3's own. Read from the other end of the chain, they are in reverse, also at a frame of no T3."""
        for structure in [((6, 6, 6), (4, 4, 4), (1, 2, 2, 1)), ((5, 6, 7), (3, 6, 2), (3, 2, 5, 2)), ((3, 7), (5, 5), (2, 9, 4))]:
            x = t3.TuckerTensorTrain.randn(*structure)
            self.assertEqual(bvf.t3_orthogonal_representations(x).frame.minimal_ranks(), x.minimal_ranks())
        for (shape, D, U, L, R), expected in zip(NOT_OF_A_T3, [((1, 1), (1, 1, 1)), ((2, 1, 2), (1, 2, 2, 1)), ((2, 1), (2, 2, 3)), ((2, 2, 1), (2, 2, 1, 2))]):
            self.assertEqual(self.generic(shape, D, U, L, R).minimal_ranks(), expected)
            n, r = self.generic(shape[::-1], D[::-1], U[::-1], R[::-1], L[::-1]).minimal_ranks()
            self.assertEqual((n[::-1], r[::-1]), expected)

    def test_has_tangent_space_ranks(self):
        """True at the frame of a T3, of minimal ranks or not. False where the tangents span more than the tangent space at a T3 of the minimal ranks."""
        spare = self.of_a_t3((6, 6, 6), (4, 4, 4), (1, 2, 2, 1))
        self.assertFalse(spare.has_minimal_ranks())
        self.assertTrue(spare.has_tangent_space_ranks())
        self.assertTrue(self.of_a_t3((6, 6, 6), (2, 4, 2), (1, 2, 2, 1)).has_tangent_space_ranks())
        for case in NOT_OF_A_T3:
            frame = self.generic(*case)
            self.assertGreater(self.dimension_of_span(frame, 145), self.dimension_of_span(self.of_a_t3(case[0], *frame.minimal_ranks()), 145))
            self.assertFalse(frame.has_tangent_space_ranks())

    def test_sharing_away_from_the_frame_of_a_t3(self):
        """A limitation: with tied factors, the ranks of a frame have to be those of the frame of a T3."""
        for case in NOT_OF_A_T3:
            frame = self.generic(*case)
            for f in (frame.minimal_ranks, frame.tangent_space_dimension):
                with self.assertRaises(ValueError):
                    f(sharing=tuple(range(frame.d)))
        frame = self.of_a_t3((6, 6, 4), (4, 4, 3), (1, 2, 2, 1))
        self.assertEqual(frame.minimal_ranks(sharing=(0, 0, 1)), ((4, 4, 2), (1, 2, 2, 1)))         # by hand, in tests/backend/test_ranks.py
        self.assertEqual(frame.tangent_space_dimension(sharing=(0, 0, 1)), 32)


class TestOrthonormalized(unittest.TestCase):
    """An orthonormal frame of the same space, and what stands at a frame, taken along. The space of a frame is that of the tensors of its tangents, legs open."""
    AT_REST = (3, 4, 2), (2, 3, 2), (2, 1, 2), (2, 2, 3, 1), (1, 2, 2, 3)               # ranks that an orthonormal frame can have, the legs 2 and 3
    TOO_MANY = (3, 4, 2), (4, 2, 3), (2, 5, 3), (1, 4, 3, 2), (3, 2, 5, 1)              # ranks that none has

    def setUp(self):
        np.random.seed(12)

    @staticmethod
    def dense(frame, coordinates):
        """The tensor of a tangent, legs open: ``2d`` chains, each with one core that is a coordinate."""
        (D, U, L, R), (V, H) = (list(map(list, cores)) for cores in (frame.data, coordinates))
        return sum(chain(D[:j] + [V[j]] + D[j + 1:], L[:j] + [U[j]] + R[j + 1:]) + chain(D, L[:j] + [H[j]] + R[j + 1:]) for j in range(frame.d))

    def space(self, frame):
        """An orthonormal basis of the space, as columns, from more random tangents than it has dimensions."""
        slots = frame.coordinate_shapes
        tensors = [self.dense(frame, [[randn(*s) for s in family] for family in slots]).ravel() for _ in range(145)]
        Q, s, _ = np.linalg.svd(np.array(tensors).T, full_matrices=False)
        return Q[:, s > 1e-10 * s[0]]

    @staticmethod
    def dependent(frame):
        """``D_0`` and ``L_1`` are zero, and the slots of ``U_0`` have one matrix."""
        D, U, L, R = (list(cores) for cores in frame.data)
        D[0], L[1], U[0] = 0.0 * D[0], 0.0 * L[1], np.repeat(U[0][..., :1, :], U[0].shape[-2], axis=-2)
        return bvf.T3Frame(tuple(D), tuple(U), tuple(L), tuple(R))

    def assert_orthonormal(self, frame):
        for D, U, L, R in zip(*frame.data):
            for core, vectors in ((D, -2), (U, -2), (L, -1), (R, -3)):
                M = np.moveaxis(core, vectors, -1)
                M = M.reshape(frame.stack_shape + (-1, M.shape[-1]))
                gram = np.einsum('...xa,...xb->...ab', M, M)
                np.testing.assert_allclose(gram, np.broadcast_to(np.eye(M.shape[-1]), gram.shape), atol=1e-12)

    def test_orthonormal(self):
        """Every core of the result, for normal cores and for cores that depend on each other, with a stack; its ranks are the orthonormal ones."""
        by_hand = {self.AT_REST: self.AT_REST[1:], self.TOO_MANY: ((3, 2, 2), (2, 5, 3), (1, 3, 3, 2), (3, 2, 2, 1))}       # D <= N, L <= L D, R <= D R, U <= L R
        for ranks, expected in by_hand.items():
            for stack in ((), (2, 3)):
                frame, _ = _random_frame_coordinates(ranks + (stack,))
                for cores in (frame, self.dependent(frame)):
                    new = cores.orthonormalized()
                    self.assert_orthonormal(new)
                    self.assertEqual(new.structure, (frame.shape,) + expected + (stack,))

    def test_space(self):
        """It is that of the frame given, and where vectors depend on others it contains it."""
        for ranks in (self.AT_REST, self.TOO_MANY):
            frame, _ = _random_frame_coordinates(ranks + ((),))
            for cores, larger in ((frame, False), (self.dependent(frame), True)):
                S, T = self.space(cores), self.space(cores.orthonormalized())
                with self.subTest(ranks=ranks, larger=larger):
                    self.assertEqual(T.shape[1] > S.shape[1], larger)
                    np.testing.assert_allclose(T @ (T.T @ S), S, atol=1e-9)

    def test_tensors(self):
        """A tangent and each center of a base point keep their tensors: of a stack ``K`` of tangents at a stack ``C`` of frames."""
        C, K = (2,), (3,)
        frame, centers = _random_frame_coordinates(self.TOO_MANY + (C,))
        coordinates = tuple(tuple(randn(*(K + A.shape)) for A in family) for family in centers)
        w = bvf.T3Tangent(frame, coordinates).orthonormalized()
        q = bvf.T3BasePoint(frame, centers).orthonormalized()
        self.assert_orthonormal(w.frame)
        for c in np.ndindex(*C):
            old, new = _slice_frame(frame, c), _slice_frame(w.frame, c)
            for k in np.ndindex(*K):
                np.testing.assert_allclose(self.dense(new, _slice_coordinates(w.coordinates, k + c)), self.dense(old, _slice_coordinates(coordinates, k + c)), rtol=1e-9)
            for at in np.ndindex(2, 3):
                alone = [tuple(tuple(A * ((j, i) == at) for i, A in enumerate(family)) for j, family in enumerate(_slice_coordinates(cores, c)))
                         for cores in (q.centers, centers)]
                np.testing.assert_allclose(self.dense(_slice_frame(q.frame, c), alone[0]), self.dense(old, alone[1]), rtol=1e-9)

    def test_messages(self):
        """The chain of a tangent in an environment that varies, ``(a, a') chain (b', b)``, is that at the new frame in the environment that the messages make of it."""
        for ranks, C in itertools.product((self.AT_REST, self.TOO_MANY), ((), (2,))):
            frame, coordinates = _random_frame_coordinates(ranks + (C,))
            for f in (frame, self.dependent(frame)):
                new_frame, new_coordinates, (X_L, X_R), (Y_L, Y_R) = fvo.fv_orthonormalized(f.data, coordinates)
                a, a1, b1, b = (randn(*C, k) for k in (f.left_ranks[0], f.right_ranks[0], f.left_ranks[-1], f.right_ranks[-1]))
                row, column = (lambda v, X: np.einsum('...i,...ij->...j', v, X)), (lambda Y, v: np.einsum('...ij,...j->...i', Y, v))
                closed = lambda frame, coordinates, left, right: t3_to_dense(tv_to_t3(frame, coordinates), np.concatenate(left, axis=-1), np.concatenate(right, axis=-1))
                with self.subTest(ranks=ranks, C=C):
                    np.testing.assert_allclose(closed(new_frame, new_coordinates, (row(a, X_L), row(a1, X_R)), (column(Y_L, b1), column(Y_R, b))),
                                               closed(f.data, coordinates, (a, a1), (b1, b)), atol=1e-9)

    def test_an_orthonormal_frame_stays(self):
        for case in NOT_OF_A_T3:
            frame = TestFrameRanks.orthonormal(*case)
            for cores, given in zip(frame.orthonormalized().data, frame.data):
                for core, core_given in zip(cores, given):
                    np.testing.assert_allclose(core, core_given, atol=1e-12)

    def test_order(self):
        """The first ``k`` vectors of each store span what its first ``k`` spanned: here of the rows of ``D_1``, and of the left and the right chain beside it."""
        frame, _ = _random_frame_coordinates(self.AT_REST + ((),))
        vectors = []
        for f in (frame, frame.orthonormalized()):
            D, _, L, R = f.data
            vectors.append((D[1].T, chain(D[:2], L[:2]).reshape(-1, L[1].shape[2]), chain(D[1:], R[1:]).reshape(R[1].shape[0], -1).T))
        for F, G in zip(*vectors):
            for k in range(1, F.shape[1] + 1):
                np.testing.assert_allclose(G[:, :k] @ (G[:, :k].T @ F[:, :k]), F[:, :k], atol=1e-10)


class TestRandomOrthogonalLike(unittest.TestCase):
    """A random orthonormal frame with the shape, the ranks, the boundary legs and the stack of a given one, which has any cores."""
    AT_REST, TOO_MANY = TestOrthonormalized.AT_REST, TestOrthonormalized.TOO_MANY         # the first: ranks of no T3, legs of 2 and 3
    assert_orthonormal = TestOrthonormalized.assert_orthonormal

    def setUp(self):
        np.random.seed(13)

    def test_definition(self):
        """The four families keep their ranks if an orthonormal frame can have them, and else have its orthonormal ranks, here by hand."""
        lowered = (3, 2, 2), (2, 5, 3), (1, 3, 3, 2), (3, 2, 2, 1)                        # D <= N, L <= L D, R <= D R, U <= L R
        for ranks, expected in ((self.AT_REST, self.AT_REST[1:]), (self.TOO_MANY, lowered)):
            for stack in ((), (2, 3)):
                with self.subTest(ranks=ranks, stack=stack):
                    frame, _ = _random_frame_coordinates(ranks + (stack,))
                    new = bvf.T3Frame.random_orthogonal_like(frame)
                    self.assert_orthonormal(new)
                    self.assertEqual(new.structure, (frame.shape,) + expected + (stack,))

    def test_draws(self):
        """Two draws span different spaces, and so do two elements of the stack, at a stack of one frame repeated: here the rows of ``D_0``."""
        frame, _ = _random_frame_coordinates(self.AT_REST + ((),))
        frame = bvf.T3Frame.stack((frame, frame))
        D, E = (bvf.T3Frame.random_orthogonal_like(frame).down_tucker_cores[0] for _ in range(2))
        projectors = [Q.T @ Q for Q in (D[0], D[1], E[0], E[1])]
        for a in range(4):
            for b in range(a):
                self.assertGreater(np.abs(projectors[a] - projectors[b]).max(), 1e-2)


class TestReviewC13Frames(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_coordinates_reject_a_d_mismatch(self):
        np.random.seed(3)
        x3 = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 2, 2), (1, 2, 2, 1))
        x2 = t3.TuckerTensorTrain.randn((5, 6), (2, 2), (1, 2, 1))
        frame3 = bvf.t3_orthogonal_representations(x3).frame
        var2 = bvf.t3_orthogonal_representations(x2).centers
        with self.assertRaises(ValueError) as cm:
            bvf.T3Tangent(frame3, var2)
        self.assertIn('disagree on d', str(cm.exception))
        self.assertIn('so d = 3', str(cm.exception))

    def test_already_left_orthogonal_is_checked_in_safe_mode(self):
        """A T3 that is not left-orthogonal is refused, a right-orthogonal one too. In unsafe mode it is taken as it is, and the frame is not orthonormal."""
        for stack in ((), (2,)):
            x = t3.TuckerTensorTrain.randn((6, 7, 8), (3, 4, 3), (1, 3, 3, 1), stack_shape=stack)
            left = x.t3svd()[0]
            for name, bad in (('neither', x), ('right-orthogonal', left.rank_adjustment_sweep('right_to_left'))):
                with self.subTest(name, stack=stack), self.assertRaisesRegex(ValueError, 'left-orthogonal'):
                    bvf.t3_orthogonal_representations(bad, already_left_orthogonal=True)
            with safety.unsafe():
                self.assertFalse(np.any(bvf.t3_orthogonal_representations(x, already_left_orthogonal=True).frame.is_orthogonal()))
            self.assertTrue(np.all(bvf.t3_orthogonal_representations(left, already_left_orthogonal=True).frame.is_orthogonal()))

    def test_validate_message_reports_the_ranks_not_the_stack(self):
        np.random.seed(4)
        x = t3.TuckerTensorTrain.randn((5, 6, 7), (3, 3, 3), (1, 2, 2, 1), stack_shape=(2, 3))
        frame = bvf.t3_orthogonal_representations(x).frame
        down = list(frame.down_tucker_cores)
        down[1] = np.random.randn(2, 3, 4, 6)                      # Tucker rank 4 where L/R say 3
        with self.assertRaises(ValueError) as cm:
            bvf.T3Frame(tuple(down), frame.up_tt_cores, frame.left_tt_cores, frame.right_tt_cores)
        self.assertIn('down_tucker_cores[1]', str(cm.exception))
        self.assertIn('so nD[1] = 4', str(cm.exception))

if __name__ == "__main__":
    unittest.main()
