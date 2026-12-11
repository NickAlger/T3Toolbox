# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
import numpy as np
import unittest

import t3toolbox.frame_variations_format as bvf
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.backend.base.corewise as cw
import t3toolbox.backend.algebra.fv_conversions as fvc

np.random.seed(0)
tol = 1e-9
norm = np.linalg.norm
randn = np.random.randn


def _random_frame_variations(structure):
    """Build a consistent (T3Frame, T3Variations) pair from a rank spec.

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

    return bvf.T3Frame(D, U, L, R), bvf.T3Variations(V, H)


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


def _slice_variations(var, idx):
    """The unstacked T3Variations at stack index ``idx``."""
    s = lambda C: np.asarray(C)[idx]
    return bvf.T3Variations(tuple(map(s, var.tucker_variations)), tuple(map(s, var.tt_variations)))


class TestFrameVariationsFormat(unittest.TestCase):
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
    def _expected_variation_shapes(structure):
        shape, down_ranks, up_ranks, left_ranks, right_ranks = structure[:5]
        tucker_variation_shapes = tuple(zip(up_ranks, shape))
        tt_variation_shapes = tuple(zip(left_ranks[:-1], down_ranks, right_ranks[1:]))
        return tucker_variation_shapes, tt_variation_shapes

    def test_t3frame_properties(self):
        for FRAME_STRUCTURE in self.frame_structures:
            shape, down_ranks, up_ranks, left_ranks, right_ranks = FRAME_STRUCTURE
            for STACK_SHAPE in self.stack_shapes:
                structure = FRAME_STRUCTURE + (STACK_SHAPE,)
                with self.subTest(FRAME_STRUCTURE=FRAME_STRUCTURE, STACK_SHAPE=STACK_SHAPE):
                    frame, _ = _random_frame_variations(structure)

                    self.assertEqual(len(shape), frame.d)
                    self.assertEqual(shape, frame.shape)
                    self.assertEqual(down_ranks, frame.down_ranks)
                    self.assertEqual(up_ranks, frame.up_ranks)
                    self.assertEqual(left_ranks, frame.left_ranks)
                    self.assertEqual(right_ranks, frame.right_ranks)
                    self.assertEqual(STACK_SHAPE, frame.stack_shape)
                    self.assertEqual(structure, frame.structure)
                    self.assertEqual(self._expected_variation_shapes(structure), frame.variation_shapes)
                    self.assertEqual((frame.down_tucker_cores, frame.up_tt_cores,
                                      frame.left_tt_cores, frame.right_tt_cores), frame.data)

    def test_t3variations_properties(self):
        for FRAME_STRUCTURE in self.frame_structures:
            shape, down_ranks, up_ranks, left_ranks, right_ranks = FRAME_STRUCTURE
            for STACK_SHAPE in self.stack_shapes:
                structure = FRAME_STRUCTURE + (STACK_SHAPE,)
                with self.subTest(FRAME_STRUCTURE=FRAME_STRUCTURE, STACK_SHAPE=STACK_SHAPE):
                    _, variations = _random_frame_variations(structure)

                    self.assertEqual(len(shape), variations.d)
                    self.assertEqual(shape, variations.shape)
                    self.assertEqual(STACK_SHAPE, variations.stack_shape)
                    self.assertEqual(self._expected_variation_shapes(structure), variations.variation_shapes)
                    self.assertEqual((variations.tucker_variations, variations.tt_variations), variations.data)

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

    def test_t3variations_validate_raises(self):
        def good():
            V = (randn(3, 14), randn(4, 15))         # (nU_i, N_i)
            H = (randn(1, 4, 2), randn(2, 5, 1))     # (rL_i, nD_i, rR_(i+1))
            return V, H

        corruptions = [
            ("wrong number of cores",    lambda V, H: (V[:-1], H)),
            ("tucker variation not matrix", lambda V, H: ((randn(3),) + V[1:], H)),
            ("tt variation not 3-tensor", lambda V, H: (V, (randn(1, 4),) + H[1:])),
            ("inconsistent stack shape", lambda V, H: ((randn(2, 3, 14),) + V[1:], H)),
        ]
        for label, corrupt in corruptions:
            with self.subTest(corruption=label):
                V, H = good()
                with self.assertRaises(ValueError):
                    bvf.T3Variations(*corrupt(V, H))

    def test_check_fv_pair(self):
        structure = ((14, 15, 16), (4, 5, 6), (3, 4, 5), (1, 2, 3, 1), (1, 3, 2, 1), ())
        frame, variations = _random_frame_variations(structure)
        bvf.check_fv_pair(frame, variations)  # consistent: must not raise

        V, H = variations.tucker_variations, variations.tt_variations

        # Tucker variation does not fit a frame hole
        badV = (randn(V[0].shape[-2] + 1, V[0].shape[-1]),) + V[1:]
        with self.assertRaises(ValueError):
            bvf.check_fv_pair(frame, bvf.T3Variations(badV, H))

        # TT variation does not fit a frame hole
        badH = (randn(H[0].shape[-3] + 1, H[0].shape[-2], H[0].shape[-1]),) + H[1:]
        with self.assertRaises(ValueError):
            bvf.check_fv_pair(frame, bvf.T3Variations(V, badH))

    def test_check_fv_pair_stacking(self):
        # A variation may carry extra OUTER tangent-stack axes V; consistency requires the frame
        # stack G to be the trailing (inner) part of the variation stack (variation stack = V + G).
        def variations_with_stack(frame, full_stack):
            VV_shapes, HH_shapes = frame.variation_shapes
            VV = tuple(randn(*(full_stack + s)) for s in VV_shapes)
            HH = tuple(randn(*(full_stack + s)) for s in HH_shapes)
            return bvf.T3Variations(VV, HH)

        STRUCT = ((14, 15, 16), (4, 5, 6), (3, 4, 5), (1, 2, 3, 1), (1, 3, 2, 1))

        # frame stack G is a suffix of the variation stack -> consistent (incl. extra tangent stack V)
        for FRAME_STACK, TANGENT_STACK in [((), ()), ((), (4,)), ((2,), ()), ((2,), (4,)), ((2, 3), (4,))]:
            with self.subTest(case="ok", FRAME_STACK=FRAME_STACK, TANGENT_STACK=TANGENT_STACK):
                frame, _ = _random_frame_variations(STRUCT + (FRAME_STACK,))
                bvf.check_fv_pair(frame, variations_with_stack(frame, TANGENT_STACK + FRAME_STACK))

        # frame stack G is NOT a suffix of the variation stack -> raises
        for FRAME_STACK, VAR_STACK in [((2,), (3,)), ((2,), ()), ((2, 3), (2,)), ((2, 3), (4, 2))]:
            with self.subTest(case="bad", FRAME_STACK=FRAME_STACK, VAR_STACK=VAR_STACK):
                frame, _ = _random_frame_variations(STRUCT + (FRAME_STACK,))
                with self.assertRaises(ValueError):
                    bvf.check_fv_pair(frame, variations_with_stack(frame, VAR_STACK))

    def test_stack_unstack(self):
        for FRAME_STRUCTURE in self.frame_structures:
            for STACK_SHAPE in [(2,), (2, 3)]:
                structure = FRAME_STRUCTURE + (STACK_SHAPE,)
                with self.subTest(FRAME_STRUCTURE=FRAME_STRUCTURE, STACK_SHAPE=STACK_SHAPE):
                    frame, variations = _random_frame_variations(structure)

                    # round trips
                    frame2 = bvf.T3Frame.stack(frame.unstack())
                    self.assertLessEqual(float(cw.corewise_norm(cw.corewise_sub(frame.data, frame2.data))), tol)
                    variations2 = bvf.T3Variations.stack(variations.unstack())
                    self.assertLessEqual(float(cw.corewise_norm(cw.corewise_sub(variations.data, variations2.data))), tol)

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

    def test_fv_to_t3(self):
        for FRAME_STRUCTURE in self.frame_structures:
            shape = FRAME_STRUCTURE[0]
            d = len(shape)
            for STACK_SHAPE in self.stack_shapes:
                structure = FRAME_STRUCTURE + (STACK_SHAPE,)
                frame, variations = _random_frame_variations(structure)
                D, U, L, R = frame.data
                V, H = variations.data
                for ii in range(d):
                    with self.subTest(FRAME_STRUCTURE=FRAME_STRUCTURE, STACK_SHAPE=STACK_SHAPE,
                                      ii=ii, kind="TT"):
                        x = bvf.fv_to_t3((True, ii), frame, variations)
                        self._equal_cores(x.tucker_cores, D)
                        self._equal_cores(x.tt_cores, L[:ii] + (H[ii],) + R[ii + 1:])

                    with self.subTest(FRAME_STRUCTURE=FRAME_STRUCTURE, STACK_SHAPE=STACK_SHAPE,
                                      ii=ii, kind="Tucker"):
                        x = bvf.fv_to_t3((False, ii), frame, variations)
                        self._equal_cores(x.tucker_cores, D[:ii] + (V[ii],) + D[ii + 1:])
                        self._equal_cores(x.tt_cores, L[:ii] + (U[ii],) + R[ii + 1:])

    def test_fv_to_t3_tangent_stacked(self):
        # A V-stacked variation (tangent stack V over frame stack G): fv_to_t3 must broadcast the
        # G-stacked frame cores up to V+G so the term is a valid uniform-stack TuckerTensorTrain whose
        # every (v, g) slice equals the corresponding unstacked term (frame shared across V).
        for FRAME_STRUCTURE in self.frame_structures:
            shape = FRAME_STRUCTURE[0]
            d = len(shape)
            for BASE_G, V in [((), (2,)), ((2,), (2,))]:
                with self.subTest(FRAME_STRUCTURE=FRAME_STRUCTURE, BASE_G=BASE_G, V=V):
                    frame, _ = _random_frame_variations(FRAME_STRUCTURE + (BASE_G,))
                    rnd = lambda *s: np.random.randn(*s)
                    VG = V + BASE_G
                    tuck_shapes, tt_shapes = frame.variation_shapes
                    var = bvf.T3Variations(
                        tuple(rnd(*(VG + s)) for s in tuck_shapes),
                        tuple(rnd(*(VG + s)) for s in tt_shapes),
                    )
                    for ii in range(d):
                        for use_tt in (True, False):
                            term = bvf.fv_to_t3((use_tt, ii), frame, var)
                            self.assertEqual(VG, term.stack_shape)  # valid uniform-stack T3
                            term_dense = np.asarray(term.to_dense())
                            for idx in np.ndindex(*VG):
                                g_idx = idx[len(idx) - len(BASE_G):] if BASE_G else ()
                                ref = bvf.fv_to_t3((use_tt, ii), _slice_frame(frame, g_idx),
                                                   _slice_variations(var, idx))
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
        # T3Frame / T3Variations slice-1: size/data_size, minimal_ranks, backend-convert, copy, repr.
        STRUCT = ((5, 6, 4), (2, 3, 2), (1, 2, 2, 1))
        for C in [(), (2,)]:
            x = t3.TuckerTensorTrain.randn(*STRUCT, stack_shape=C)
            frame, var = bvf.t3_orthogonal_representations(x)
            for obj in (frame, var):
                self.assertEqual(int(np.prod(STRUCT[0])), obj.size)            # dense element count
                self.assertEqual(sum(int(c.size) for fam in obj.data for c in fam), obj.data_size)
                self.assertFalse(obj.contains_jax)
                cp = obj.copy(); cp.data[0][0][...] = 7.0                      # copy is independent
                self.assertFalse(np.allclose(np.asarray(obj.data[0][0]), 7.0))
                self.assertIn(type(obj).__name__, repr(obj))                   # concise repr (no array dump)
                self.assertNotIn("array", repr(obj))
            self.assertEqual(                                                  # structural minimal ranks
                t3.TuckerTensorTrain.get_minimal_ranks(frame.shape, frame.down_ranks, frame.left_ranks),
                frame.minimal_ranks)
            try:
                import jax  # noqa: F401
                self.assertTrue(frame.to_jax().contains_jax and var.to_jax().contains_jax)
                self.assertFalse(frame.to_jax().to_numpy().contains_jax)
            except ImportError:
                pass

    def test_constructors(self):
        # T3Frame.from_t3 / random_orthogonal / random_orthogonal_like; T3Variations zeros/randn/unit/_like.
        STRUCT = ((5, 6, 4), (2, 3, 2), (1, 2, 2, 1))
        x = t3.TuckerTensorTrain.randn(*STRUCT, stack_shape=(2,))
        b = bvf.T3Frame.from_t3(x)
        b2, _ = bvf.t3_orthogonal_representations(x)
        self.assertEqual(b.structure, b2.structure)
        self.assertTrue(b.is_orthogonal().all())
        ro = bvf.T3Frame.random_orthogonal(*STRUCT, stack_shape=(2,))
        self.assertTrue(ro.is_orthogonal().all())
        self.assertEqual((STRUCT[0], STRUCT[1], STRUCT[2], (2,)),
                         (ro.shape, ro.down_ranks, ro.left_ranks, ro.stack_shape))
        self.assertEqual(b.structure, bvf.T3Frame.random_orthogonal_like(b).structure)
        vs = b.variation_shapes
        z = bvf.T3Variations.zeros(vs, stack_shape=(2,))
        self.assertTrue(all(np.all(np.asarray(c) == 0) for c in z.tucker_variations + z.tt_variations))
        self.assertEqual((5, 6, 4), bvf.T3Variations.randn(vs, stack_shape=(2,)).shape)
        u = bvf.T3Variations.unit(vs, (True, 1, (0, 1, 0)), stack_shape=(2,))   # tt core 1, entry (0,1,0)
        self.assertEqual(2, sum(int(np.count_nonzero(np.asarray(c)))            # one '1' per stack element
                                for c in u.tucker_variations + u.tt_variations))
        self.assertEqual(b.stack_shape, bvf.T3Variations.zeros_like(b).stack_shape)
        self.assertEqual(z.stack_shape, bvf.T3Variations.randn_like(z).stack_shape)

    def test_to_from_vector(self):
        # T3Variations.to_vector / from_vector round-trip (flat length == stored DOF).
        frame = bvf.T3Frame.random_orthogonal((5, 6, 4), (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,))
        var = bvf.T3Variations.randn(frame.variation_shapes, stack_shape=(3, 2))
        flat = var.to_vector()
        self.assertEqual((var.data_size,), flat.shape)
        var2 = bvf.T3Variations.from_vector(flat, frame.variation_shapes, stack_shape=(3, 2))
        self.assertEqual(0.0, cw.corewise_relerr(var.data, var2.data))

    def test_save_load(self):
        import tempfile, os
        frame = bvf.T3Frame.random_orthogonal((5, 6, 4), (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,))
        var = bvf.T3Variations.randn(frame.variation_shapes, stack_shape=(2,))
        d = tempfile.mkdtemp()
        for obj, loader, name in [(frame, bvf.T3Frame.load, 'b'), (var, bvf.T3Variations.load, 'v')]:
            f = os.path.join(d, name + '.npz'); obj.save(f)
            self.assertEqual(0.0, cw.corewise_relerr(obj.data, loader(f).data))

    def test_reverse(self):
        # T3Frame.reverse stays orthogonal with reversed shape; reverse is an involution.
        STRUCT = ((5, 6, 4), (2, 3, 2), (1, 2, 2, 1))
        frame = bvf.T3Frame.random_orthogonal(*STRUCT, stack_shape=(2,))
        rb = frame.reverse()
        self.assertEqual(STRUCT[0][::-1], rb.shape)
        self.assertTrue(rb.is_orthogonal().all())
        self.assertEqual(frame.structure, rb.reverse().structure)
        var = bvf.T3Variations.randn(frame.variation_shapes, stack_shape=(2,))
        self.assertEqual(0.0, cw.corewise_relerr(var.data, var.reverse().reverse().data))

    def test_variations_arithmetic(self):
        # T3Variations corewise +,-,*,neg correspond to tangent linearity; sum_stack reduces the stack.
        import t3toolbox.manifold as t3m
        frame = bvf.T3Frame.random_orthogonal((5, 6, 4), (2, 3, 2), (1, 2, 2, 1))
        a = t3m.COREWISE.randn(frame).variations
        b = t3m.COREWISE.randn(frame).variations
        dn = lambda var: np.asarray(t3m.T3Tangent(frame, var).to_dense())
        self.check_relerr(dn(a) + dn(b), dn(a + b))
        self.check_relerr(dn(a) - dn(b), dn(a - b))
        self.check_relerr(2.5 * dn(a), dn(2.5 * a))
        self.check_relerr(-dn(a), dn(-a))
        vs = bvf.T3Variations.randn(frame.variation_shapes, stack_shape=(3,))
        self.assertEqual((), vs.sum_stack().stack_shape)

    def test_to_t3_to_dense(self):
        # T3Frame.to_t3 / to_dense reconstruct the base point (== the original T3 for a consistent frame).
        STRUCT = ((5, 6, 4), (2, 3, 2), (1, 2, 2, 1))
        for C in [(), (2,)]:
            x = t3.TuckerTensorTrain.randn(*STRUCT, stack_shape=C)
            frame = bvf.T3Frame.from_t3(x)
            self.check_relerr(np.asarray(x.to_dense()), np.asarray(frame.to_dense()))
            self.check_relerr(np.asarray(x.to_dense()), np.asarray(frame.to_t3().to_dense()))
            self.assertEqual(x.shape, frame.to_t3().shape)

    def test_orthogonalize_is_consistent(self):
        # orthogonalize() reconstructs the same base point as a valid orthogonal frame; is_consistent()
        # is True for a from_t3 frame and False when the left/right reconstructions disagree.
        for C in [(), (2,)]:
            x = t3.TuckerTensorTrain.randn((5, 6, 4), (3, 4, 3), (1, 2, 3, 1), stack_shape=C)
            frame = bvf.T3Frame.from_t3(x)
            b2 = frame.orthogonalize()
            b2.validate()
            self.assertTrue(b2.is_orthogonal().all())
            self.check_relerr(np.asarray(x.to_dense()), np.asarray(b2.to_dense()))
            self.assertTrue(frame.is_consistent().all())
            # perturb the left cores only -> left/right reconstructions no longer agree
            bad = bvf.T3Frame(frame.down_tucker_cores, frame.up_tt_cores,
                              tuple(c + 0.1 * np.random.randn(*c.shape) for c in frame.left_tt_cores),
                              frame.right_tt_cores)
            self.assertFalse(bad.is_consistent().all())

    # ---- is_consistent through the cached consistency_residual (graded messages, P4) ----
    def test_consistency_residual_is_the_dense_definition(self):
        # ||T(D, L) - T(D, R)|| / max(1, ||T(D, R)||) per stack element, on hand-made (inconsistent) frames:
        # the stores' two dense reconstructions, formed here, against the residual through the cores.
        structure = ((5, 6, 4), (3, 4, 2), (2, 3, 3), (2, 2, 3, 2), (3, 2, 2, 1))     # tails in both stores
        for C in [(), (2,), (2, 3)]:
            with self.subTest(C=C):
                frame, _ = _random_frame_variations(structure + (C,))
                through_left = t3.TuckerTensorTrain(frame.down_tucker_cores, frame.left_tt_cores).to_dense()
                through_right = t3.TuckerTensorTrain(frame.down_tucker_cores, frame.right_tt_cores).to_dense()
                modes = tuple(range(len(C), through_left.ndim))
                expected = (np.sqrt(np.sum((through_left - through_right) ** 2, axis=modes))
                            / np.maximum(1.0, np.sqrt(np.sum(through_right ** 2, axis=modes))))
                residual = frame.consistency_residual
                self.assertEqual(residual.shape, C)
                self.assertTrue(np.all(expected > 1e-3))
                self.assertLess(float(np.max(np.abs(residual - expected) / expected)), 1e-12)
                self.assertFalse(frame.is_consistent().any())

    def test_is_consistent_passes_a_library_built_frame_and_fails_a_perturbed_store(self):
        for C in [(), (2,), (2, 3)]:
            with self.subTest(C=C):
                x = t3.TuckerTensorTrain.randn((5, 6, 4), (3, 4, 3), (1, 2, 3, 1), stack_shape=C)
                frame = bvf.T3Frame.from_t3(x)
                self.assertEqual(frame.is_consistent().shape, C)
                self.assertTrue(frame.is_consistent().all())
                self.assertLess(float(np.max(frame.consistency_residual)), 1e-12)
                self.assertTrue(frame.is_consistent(rtol=1e-12).all())                # rtol is the threshold
                for name in ('left_tt_cores', 'right_tt_cores'):
                    for site in range(3):
                        cores = list(getattr(frame, name))
                        cores[site] = cores[site] * (1.0 + 0.1 * np.random.randn(*cores[site].shape))
                        stores = dict(down_tucker_cores=frame.down_tucker_cores, up_tt_cores=frame.up_tt_cores,
                                      left_tt_cores=frame.left_tt_cores, right_tt_cores=frame.right_tt_cores)
                        stores[name] = tuple(cores)
                        bad = bvf.T3Frame(**stores)
                        self.assertFalse(bad.is_consistent().any(), (name, site))
                        self.assertTrue(bad.is_consistent(rtol=10.0).all())           # a loose threshold passes it

    def test_is_consistent_is_per_stack_element(self):
        x = t3.TuckerTensorTrain.randn((5, 6, 4), (3, 4, 3), (1, 2, 3, 1), stack_shape=(3,))
        frame = bvf.T3Frame.from_t3(x)
        right = list(frame.right_tt_cores)
        core = right[1].copy()
        core[2] *= 1.5                                                    # stack element 2 only
        right[1] = core
        bad = bvf.T3Frame(frame.down_tucker_cores, frame.up_tt_cores, frame.left_tt_cores, tuple(right))
        self.assertTrue(np.array_equal(bad.is_consistent(), np.array([True, True, False])))

    def test_consistency_residual_is_computed_once(self):
        # cached like orthogonality_residual: a frame checked again and again is contracted once, and the cache
        # is the frame's own (another frame computes its own).
        import unittest.mock as mock
        import t3toolbox.backend.algebra.fv_operations as fvo
        x = t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 3), (1, 2, 2, 1))
        frame = bvf.T3Frame.from_t3(x)
        other = bvf.T3Frame.from_t3(x)
        with mock.patch.object(fvo, 'fv_frame_consistency_residual',
                               wraps=fvo.fv_frame_consistency_residual) as backend_checker:
            self.assertNotIn('consistency_residual', frame.__dict__)
            self.assertTrue(frame.is_consistent())
            self.assertEqual(backend_checker.call_count, 1)
            self.assertIn('consistency_residual', frame.__dict__)
            self.assertTrue(frame.is_consistent(rtol=1e-12))
            first = frame.consistency_residual
            self.assertIs(frame.consistency_residual, first)
            self.assertEqual(backend_checker.call_count, 1)                # three more uses, no more calls
            self.assertIs(backend_checker.call_args.args[0], frame.data)   # the frame's raw data, as it is
            self.assertTrue(other.is_consistent())
            self.assertEqual(backend_checker.call_count, 2)

    def test_is_consistent_forms_no_dense_tensor(self):
        # d = 12, N = 100: the dense tensor has 1e24 entries and could not be allocated; the check returns.
        x = t3.TuckerTensorTrain.randn((100,) * 12, (5,) * 12, (1,) + (4,) * 11 + (1,))
        frame = bvf.T3Frame.from_t3(x)
        verdict = frame.is_consistent(rtol=1e-12)
        self.assertTrue(bool(verdict))
        right = list(frame.right_tt_cores)
        right[7] = 1.01 * right[7]
        bad = bvf.T3Frame(frame.down_tucker_cores, frame.up_tt_cores, frame.left_tt_cores, tuple(right))
        self.assertLess(abs(float(bad.consistency_residual) - 0.01 / 1.01), 1e-10)
        self.assertFalse(bool(bad.is_consistent()))

    def test_allclose(self):
        # T3Frame.allclose compares represented base points (gauge-invariant); T3Variations.allclose
        # compares variations corewise.
        for C in [(), (2,)]:
            x = t3.TuckerTensorTrain.randn((5, 6, 4), (3, 4, 3), (1, 2, 3, 1), stack_shape=C)
            frame = bvf.T3Frame.from_t3(x)
            self.assertTrue(frame.allclose(frame).all())
            self.assertTrue(frame.allclose(frame.orthogonalize()).all())  # same point, possibly different gauge
            y = t3.TuckerTensorTrain.randn((5, 6, 4), (3, 4, 3), (1, 2, 3, 1), stack_shape=C)
            self.assertFalse(frame.allclose(bvf.T3Frame.from_t3(y)).all())

            _, variations = bvf.t3_orthogonal_representations(x)
            self.assertTrue(variations.allclose(variations).all())
            self.assertFalse(variations.allclose(variations * 2.0).all())
            self.assertTrue(variations.allclose(variations + variations * 1e-12).all())

    def _assert_orthonormal(self, gram, n):
        # gram has shape stack_shape + (n, n); each stacked block must be the identity
        self.assertLessEqual(norm(np.asarray(gram) - np.eye(n)), tol)

    def test_orthogonal_representations_reconstruction(self):
        # Replacing any single hole with its matching variation reconstructs the original tensor.
        for T3_STRUCTURE in self.t3_structures:
            for STACK_SHAPE in self.stack_shapes:
                x = t3.TuckerTensorTrain.randn(*T3_STRUCTURE, stack_shape=STACK_SHAPE)
                with self.subTest(T3_STRUCTURE=T3_STRUCTURE, STACK_SHAPE=STACK_SHAPE):
                    frame, variations = bvf.t3_orthogonal_representations(x)
                    x_dense = x.to_dense()
                    for ii in range(x.d):
                        self.check_relerr(x_dense, bvf.fv_to_t3((True, ii), frame, variations).to_dense())
                        self.check_relerr(x_dense, bvf.fv_to_t3((False, ii), frame, variations).to_dense())

    def test_orthogonal_representations_frame_orthogonality(self):
        # D: down-orthogonal (all i); U: up-orthogonal (all i);
        # L: left-orthogonal (i=0..d-2); R: right-orthogonal (i=1..d-1).
        for T3_STRUCTURE in self.t3_structures:
            for STACK_SHAPE in self.stack_shapes:
                x = t3.TuckerTensorTrain.randn(*T3_STRUCTURE, stack_shape=STACK_SHAPE)
                with self.subTest(T3_STRUCTURE=T3_STRUCTURE, STACK_SHAPE=STACK_SHAPE):
                    frame, _ = bvf.t3_orthogonal_representations(x)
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

    def test_orthogonal_representations_squash_tails_flag(self):
        # Regression: `squash_tails` used to be shadowed by a local helper of the same name, so
        # `squash_tails=False` silently still squashed. On an already-squashed input the two flag
        # values agree exactly; on a fat-boundary input (a concatenation) only True collapses the
        # boundary bonds to 1.
        x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
        frame_t, var_t = fvc.t3_orthogonal_representations(x.data, squash_tails=True)
        frame_f, var_f = fvc.t3_orthogonal_representations(x.data, squash_tails=False)
        for fam_t, fam_f in zip(frame_t + var_t, frame_f + var_f):
            self._equal_cores(fam_t, fam_f)

        y = (x + x).data                                             # boundary bonds become 2
        self.assertEqual(np.asarray(y[1][0]).shape[-3], 2)
        frame_t2, _ = fvc.t3_orthogonal_representations(y, squash_tails=True)
        self.assertEqual(np.asarray(frame_t2[2][0]).shape[-3], 1)    # left-chain boundary squashed
        frame_f2, _ = fvc.t3_orthogonal_representations(y, squash_tails=False)
        self.assertEqual(np.asarray(frame_f2[2][0]).shape[-3], 2)    # ...preserved when skipped

    def test_t3frame_is_orthogonal(self):
        # bases from t3_orthogonal_representations are orthogonal
        for T3_STRUCTURE in [((10, 11, 12), (3, 4, 3), (1, 2, 2, 1)),
                             ((9, 10, 11, 12), (2, 3, 3, 2), (1, 2, 3, 2, 1))]:
            for STACK_SHAPE in [(), (2,)]:
                with self.subTest(T3_STRUCTURE=T3_STRUCTURE, STACK_SHAPE=STACK_SHAPE):
                    x = t3.TuckerTensorTrain.randn(*T3_STRUCTURE, stack_shape=STACK_SHAPE)
                    frame, _ = bvf.t3_orthogonal_representations(x)
                    self.assertTrue(frame.is_orthogonal().all())

        # a generic (non-orthogonal) frame is not orthogonal
        structure = ((14, 15, 16), (4, 5, 6), (3, 4, 5), (1, 2, 3, 1), (1, 3, 2, 1), ())
        frame2, _ = _random_frame_variations(structure)
        self.assertFalse(frame2.is_orthogonal().all())

    def test_t3frame_has_minimal_ranks(self):
        # minimal-rank x -> minimal-rank frame
        for STACK_SHAPE in [(), (2,), (2, 3)]:
            x = t3.TuckerTensorTrain.randn((6, 7, 5), (2, 2, 2), (1, 2, 2, 1), stack_shape=STACK_SHAPE)
            self.assertTrue(x.has_minimal_ranks)
            frame, _ = bvf.t3_orthogonal_representations(x)
            self.assertTrue(frame.has_minimal_ranks)

        # non-minimal Tucker rank (4 > rL*rR = 1*3) -> down_ranks != up_ranks -> not minimal
        x2 = t3.TuckerTensorTrain.randn((14, 15, 16), (4, 5, 6), (1, 3, 2, 1))
        frame2, _ = bvf.t3_orthogonal_representations(x2)
        self.assertFalse(frame2.has_minimal_ranks)

        # hand-built frame with left_ranks != right_ranks and down_ranks != up_ranks -> not minimal
        structure = ((14, 15, 16), (4, 5, 6), (3, 4, 5), (1, 2, 3, 1), (1, 3, 2, 1), ())
        frame3, _ = _random_frame_variations(structure)
        self.assertFalse(frame3.has_minimal_ranks)

    def test_t3frame_has_numerically_minimal_ranks(self):
        # frame numerical minimality is certified WITHOUT an SVD: orthogonal AND structurally minimal.
        frame, _ = bvf.t3_orthogonal_representations(
            t3.TuckerTensorTrain.randn((6, 7, 5), (2, 2, 2), (1, 2, 2, 1)))     # orthogonal + minimal
        self.assertTrue(frame.is_orthogonal().all() and frame.has_minimal_ranks)
        self.assertTrue(frame.has_numerically_minimal_ranks().all())

        nb, _ = bvf.t3_orthogonal_representations(
            t3.TuckerTensorTrain.randn((10, 11, 12), (4, 5, 4), (1, 2, 3, 1)))  # orthogonal, NON-minimal
        self.assertTrue(nb.is_orthogonal().all())
        self.assertFalse(nb.has_minimal_ranks)
        self.assertFalse(nb.has_numerically_minimal_ranks().all())                   # structural fail -> False

        # a non-orthogonal frame returns False (the SVD certification path is intentionally not built),
        # even when its ranks happen to be structurally minimal
        nonorth, _ = _random_frame_variations(((6, 7, 5), (2, 2, 2), (2, 2, 2), (1, 2, 2, 1), (1, 2, 2, 1), ()))
        self.assertFalse(nonorth.is_orthogonal().all())
        self.assertFalse(nonorth.has_numerically_minimal_ranks().all())

    def test_stores_are_named_by_side(self):
        """The ranks that kept their spelling in 2026.5.0 (plan section 5.2), read against the physical frame at a point
        whose four stores all differ: the down store is ``data[0]``, the Tucker factors ``(n, N)`` below each Tucker
        edge; the up store is ``data[1]``, the TT-shaped cores above it, counted by their middle leg."""
        np.random.seed(0)
        F = bvf.T3Frame.from_t3(t3.TuckerTensorTrain.randn((5, 6, 7), (3, 6, 2), (1, 2, 5, 1)))
        self.assertEqual([c.shape for c in F.data[0]], [(3, 5), (6, 6), (2, 7)])      # the Tucker factors
        self.assertEqual(F.down_ranks, tuple(c.shape[0] for c in F.data[0]))          # (3, 6, 2)
        self.assertEqual(F.up_ranks, tuple(c.shape[1] for c in F.data[1]))            # (2, 4, 2)
        self.assertNotEqual(F.down_ranks, F.up_ranks)



class TestReviewC13Frames(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_check_fv_pair_rejects_a_d_mismatch(self):
        np.random.seed(3)
        x3 = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 2, 2), (1, 2, 2, 1))
        x2 = t3.TuckerTensorTrain.randn((5, 6), (2, 2), (1, 2, 1))
        frame3, _ = bvf.t3_orthogonal_representations(x3)
        _, var2 = bvf.t3_orthogonal_representations(x2)
        with self.assertRaises(ValueError) as cm:
            bvf.check_fv_pair(frame3, var2)
        self.assertIn('d=3', str(cm.exception))

    def test_validate_message_reports_the_ranks_not_the_stack(self):
        np.random.seed(4)
        x = t3.TuckerTensorTrain.randn((5, 6, 7), (3, 3, 3), (1, 2, 2, 1), stack_shape=(2, 3))
        frame, _ = bvf.t3_orthogonal_representations(x)
        down = list(frame.down_tucker_cores)
        down[1] = np.random.randn(2, 3, 4, 6)                      # Tucker rank 4 where L/R say 3
        with self.assertRaises(ValueError) as cm:
            bvf.T3Frame(tuple(down), frame.up_tt_cores, frame.left_tt_cores, frame.right_tt_cores)
        self.assertIn('D.shape[-2]=4', str(cm.exception))

if __name__ == "__main__":
    unittest.main()
