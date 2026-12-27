# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
"""Tests for the uniform frame-coordinates layer (UT3Frame), uniform-fix slice 3a.

Increment 1 covers the rebuilt UT3Frame data structure: the int-tuple `shape` + UT3FrameMasks holder +
pytree composition (mirroring the plain UT3 layer). Conversions / to_dense round-trips, unstack/stack, and
the method buildout land in later increments.
"""
import unittest
import numpy as np

from _uniform_legs import dense as dense_at_slots

from _masking_caller import orthogonal_representations, uniform_frame
import t3toolbox.uniform_tangent_vectors as ubv
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.tangent_vectors as bvf
import t3toolbox.manifold as t3m
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions

try:
    import jax
    HAS_JAX = True
except ImportError:
    HAS_JAX = False


def _prefix_mask(ranks, pad):  # ranks: HOST int (...,) -> bool (..., pad)
    return np.arange(pad) < np.asarray(ranks)[..., None]


def _make_frame(d, N, nD, nU, rL, rR, shape, down_r, up_r, left_r, right_r, ss=()):
    """Build a structurally-valid UT3Frame with prefix masks (ranks may vary per stack element)."""
    down  = np.random.randn(*((d,) + ss + (nD, N)))
    up    = np.random.randn(*((d,) + ss + (rL, nU, rR)))
    left  = np.random.randn(*((d,) + ss + (rL, nD, rL)))
    right = np.random.randn(*((d,) + ss + (rR, nD, rR)))
    masks = ubv.UT3FrameMasks(
        _prefix_mask(down_r, nD), _prefix_mask(up_r, nU),
        _prefix_mask(left_r, rL), _prefix_mask(right_r, rR),
    )
    return ubv.UT3Frame(down, up, left, right, tuple(shape), masks)


# concrete padded structure shared across tests
_D, _N, _ND, _NU, _RL, _RR = 3, 6, 4, 5, 3, 2
_SHAPE = (4, 5, 6)
_DOWN_R, _UP_R = [2, 3, 4], [3, 4, 5]            # (d,)
_LEFT_R, _RIGHT_R = [1, 2, 3, 1], [1, 2, 2, 1]   # (d+1,)



def _point_dense(p):
    """The tensor of a base point, uniform or ragged (a ragged stacked one: its stack leading)."""
    return p.to_ut3().to_dense() if isinstance(p, ubv.UT3BasePoint) else p.to_t3().to_dense()


class TestUT3Frame(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def _frame(self, ss=()):
        # broadcast the unstacked ranks onto the stack (same ranks every element, for simplicity)
        def b(r, length):
            a = np.broadcast_to(np.array(r).reshape((length,) + (1,) * len(ss)), (length,) + ss)
            return a.copy()
        return _make_frame(_D, _N, _ND, _NU, _RL, _RR, _SHAPE,
                           b(_DOWN_R, _D), b(_UP_R, _D), b(_LEFT_R, _D + 1), b(_RIGHT_R, _D + 1), ss=ss)

    # ---- construction + structure recovery ----
    def test_construct_and_structure(self):
        for ss in ((), (2,)):
            with self.subTest(stack=ss):
                B = self._frame(ss)
                self.assertEqual(B.shape, _SHAPE)
                self.assertEqual(B.stack_shape, ss)
                self.assertEqual(B.uniform_structure, (_D, _N, _ND, _NU, _RL, _RR, ss))
                # first stack element's ranks recover the chosen ranks
                idx = (slice(None),) + (0,) * len(ss)
                self.assertEqual(np.asarray(B.down_ranks)[idx].tolist(), _DOWN_R)
                self.assertEqual(np.asarray(B.up_ranks)[idx].tolist(), _UP_R)
                self.assertEqual(np.asarray(B.left_ranks)[idx].tolist(), _LEFT_R)
                self.assertEqual(np.asarray(B.right_ranks)[idx].tolist(), _RIGHT_R)

    def test_data_layout(self):
        B = self._frame()
        down_sc, up_sc, left_sc, right_sc, shape, masks = B.data
        self.assertEqual(shape, _SHAPE)              # .data[4] is the static int tuple
        self.assertEqual(len(masks), 4)              # .data[5] is the 4-mask tuple
        self.assertTrue(all(m.dtype == bool for m in masks))

    # ---- validate (structural hard errors) ----
    def test_validate_rejects_bad_supercore(self):
        B = self._frame()
        with self.assertRaises(ValueError):
            ubv.UT3Frame(B.down_tucker_supercore[..., :-1],  # wrong N on down core
                         B.up_tt_supercore, B.left_tt_supercore, B.right_tt_supercore,
                         B.shape, B.masks)

    def test_validate_rejects_bad_shape_tuple(self):
        B = self._frame()
        with self.assertRaises(ValueError):
            ubv.UT3Frame(*B.data[:4], _SHAPE[:-1], B.masks)             # wrong length
        with self.assertRaises(ValueError):
            ubv.UT3Frame(*B.data[:4], (_N + 1,) + _SHAPE[1:], B.masks)  # exceeds padded N

    # ---- masking semantics: real region preserved, padding zeroed ----
    def test_apply_masks_zeros_padding(self):
        # all-ones down core -> after masking, exactly the (down_mask AND shape_mask) region survives
        down  = np.ones((_D, _ND, _N))
        up    = np.random.randn(_D, _RL, _NU, _RR)
        left  = np.random.randn(_D, _RL, _ND, _RL)
        right = np.random.randn(_D, _RR, _ND, _RR)
        masks = ubv.UT3FrameMasks(_prefix_mask(_DOWN_R, _ND), _prefix_mask(_UP_R, _NU),
                                  _prefix_mask(_LEFT_R, _RL), _prefix_mask(_RIGHT_R, _RR))
        B = ubv.UT3Frame(down, up, left, right, _SHAPE, masks)

        masked_down = B.apply_masks().down_tucker_supercore
        shape_mask = np.arange(_N) < np.array(_SHAPE)[:, None]            # (d, N)
        expected = (_prefix_mask(_DOWN_R, _ND)[:, :, None] & shape_mask[:, None, :]).astype(float)
        self.assertTrue(np.array_equal(masked_down, expected))

    def test_apply_masks_idempotent(self):
        B = self._frame((2,))
        once = B.apply_masks()
        twice = once.apply_masks()
        for a, b in zip(once.data[:4], twice.data[:4]):
            self.assertEqual(float(np.linalg.norm(a - b)), 0.0)

    # ---- value-based mask hashing (the jit-cache-stability contract) ----
    def test_masks_value_hash_eq(self):
        # a rebuilt-but-array-identical UT3FrameMasks must be == and hash-equal (so a re-orthogonalized
        # frame is the SAME jit cache key); a different rank structure must not be.
        def masks(down_r):
            return ubv.UT3FrameMasks(_prefix_mask(down_r, _ND), _prefix_mask(_UP_R, _NU),
                                     _prefix_mask(_LEFT_R, _RL), _prefix_mask(_RIGHT_R, _RR))
        a, b = masks(_DOWN_R), masks(_DOWN_R)
        self.assertIsNot(a, b)
        self.assertEqual(a, b)
        self.assertEqual(hash(a), hash(b))
        self.assertNotEqual(a, masks([1, 3, 4]))   # different down ranks -> not equal

    # ---- jax pytree composition (supercores = children; (shape, masks) = static aux) ----
    @unittest.skipUnless(HAS_JAX, 'jax not installed')
    def test_pytree_roundtrip(self):
        B = self._frame((2,))
        leaves, treedef = jax.tree_util.tree_flatten(B)
        self.assertEqual(len(leaves), 4)                                  # the 4 supercores are children
        B2 = jax.tree_util.tree_unflatten(treedef, leaves)
        for a, b in zip(B.data[:4], B2.data[:4]):
            self.assertTrue(np.array_equal(np.asarray(a), np.asarray(b)))
        self.assertEqual(B2.shape, B.shape)                              # value-hashed shape survives in aux
        self.assertIs(B2.masks, B.masks)                                 # identity-hashed holder carried in aux
        self.assertIsInstance(hash(treedef), int)                        # aux is hashable -> valid jit key

    @unittest.skipUnless(HAS_JAX, 'jax not installed')
    def test_jit_over_frame_keeps_masks_concrete(self):
        # a jitted op on a UT3Frame traces the supercores; masks/shape stay static host structure
        B = self._frame()

        @jax.jit
        def total(b):
            return sum(jax.numpy.sum(c) for c in b.data[:4])

        val = total(B)
        self.assertTrue(np.isfinite(float(val)))
        self.assertTrue(all(isinstance(m, np.ndarray) for m in B.masks.data))

    def test_stores_are_named_by_side(self):
        """The same-spelling names of UT3Frame, UT3FrameMasks, from_t3frame and the backend packers (plan section 5.2),
        at a frame whose four stores and four padded widths all differ, read against the ragged source frame and the
        supercores: the down supercore holds the Tucker factors at width nD, the up supercore the TT-shaped cores at
        width nU, whether the widths are passed by position (N, nD, nU, rL, rR) or by keyword."""
        np.random.seed(0)
        F = bvf.t3_orthogonal_representations(t3.TuckerTensorTrain.randn((5, 6, 7), (3, 6, 2), (1, 2, 5, 1))).frame
        down, up = [c.shape[0] for c in F.data[0]], [c.shape[1] for c in F.data[1]]      # [3, 6, 2], [2, 4, 2]
        packed = uniform_frame(F.data, N=8, nD=7, nU=5, rL=6, rR=3)
        masks = ufv_masking.ufv_make_frame_masks(
            down_ranks=np.array(down), up_ranks=np.array(up),
            left_ranks=np.array([c.shape[0] for c in F.data[2]] + [1]),
            right_ranks=np.array([1] + [c.shape[2] for c in F.data[3]]), nD=7, nU=5, rL=6, rR=3)
        frames = {'positional': ubv.UT3Frame.from_t3frame(F, 8, 7, 5, 6, 3),
                  'keywords': ubv.UT3Frame.from_t3frame(F, N=8, nD=7, nU=5, rL=6, rR=3),
                  'backend keywords': ubv.UT3Frame(*packed[:5], ubv.UT3FrameMasks(*packed[5])),
                  'mask keywords': ubv.UT3Frame(*packed[:5], ubv.UT3FrameMasks(
                      down_mask=masks[0], up_mask=masks[1], frame_left_mask=masks[2], frame_right_mask=masks[3]))}
        for name, uF in frames.items():
            with self.subTest(frame=name):
                self.assertEqual((uF.nD, uF.nU), (7, 5))
                self.assertEqual((uF.down_tucker_supercore.shape, uF.up_tt_supercore.shape), ((3, 7, 8), (3, 6, 5, 3)))
                for i, (Di, Ui) in enumerate(zip(F.data[0], F.data[1])):       # the ragged cores in the leading slots
                    self.assertTrue(np.array_equal(uF.down_tucker_supercore[i][:Di.shape[0], :Di.shape[1]], Di))
                    self.assertTrue(np.array_equal(
                        uF.up_tt_supercore[i][:Ui.shape[0], :Ui.shape[1], :Ui.shape[2]], Ui))
                self.assertEqual(uF.down_ranks.tolist(), down)
                self.assertEqual(uF.up_ranks.tolist(), up)
                self.assertEqual((uF.masks.down_mask.shape[-1], uF.masks.up_mask.shape[-1]), (7, 5))
                self.assertEqual((uF.masks.down_mask.sum(-1).tolist(), uF.masks.up_mask.sum(-1).tolist()), (down, up))
                self.assertTrue(all(np.array_equal(a, b) for a, b in zip(uF.masks.data, masks)))


# ---- UT3Tangent (the coordinates at a frame): the masks are the frame's, constant along the tangent stack K ----
def _make_tangent(ss=(), K=()):
    """A tangent at a hand-made frame (stack ss), with a tangent stack K and random coordinates, padding included."""
    def b(r, length):
        a = np.broadcast_to(np.array(r).reshape((length,) + (1,) * len(ss)), (length,) + ss)
        return a.copy()
    frame = _make_frame(_D, _N, _ND, _NU, _RL, _RR, _SHAPE,
                        b(_DOWN_R, _D), b(_UP_R, _D), b(_LEFT_R, _D + 1), b(_RIGHT_R, _D + 1), ss=ss)
    V = np.random.randn(*((_D,) + K + ss + (_NU, _N)))
    H = np.random.randn(*((_D,) + K + ss + (_RL, _ND, _RR)))
    return ubv.UT3Tangent(frame, (V, H))


class TestUT3Tangent(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_construct_and_structure(self):
        for ss, K in [((), ()), ((2,), ()), ((), (3,)), ((2,), (3, 4))]:
            with self.subTest(stack=ss, K=K):
                v = _make_tangent(ss, K)
                self.assertEqual(v.shape, _SHAPE)
                self.assertEqual((v.frame_stack_shape, v.tangent_stack_shape, v.stack_shape), (ss, K, K + ss))
                idx = (slice(None),) + (0,) * len(ss)
                self.assertEqual(np.asarray(v.frame.down_ranks)[idx].tolist(), _DOWN_R)
                self.assertEqual(np.asarray(v.frame.left_ranks)[idx].tolist(), _LEFT_R)
                self.assertEqual(v.tucker_coordinates.shape, (_D,) + K + ss + (_NU, _N))
                self.assertEqual(v.tt_coordinates.shape, (_D,) + K + ss + (_RL, _ND, _RR))

    def test_data_layout(self):
        v = _make_tangent((2,), (3,))
        (frame_data, coordinates) = v.data
        self.assertIs(coordinates[0], v.tucker_coordinates)
        self.assertIs(coordinates[1], v.tt_coordinates)
        self.assertEqual(len(frame_data), 6)                       # the frame's own data
        # the coordinates are read through the frame's masks, constant along K
        masks = v._coordinate_masks
        self.assertEqual(v.frame.shape, _SHAPE)
        self.assertEqual(len(masks), 4)
        self.assertTrue(all(m.dtype == bool for m in masks))
        self.assertEqual(masks[0].shape, (_D, 3, 2, _ND))          # (d,) + K + C + (nD,)
        for m, fm in zip(masks, (v.frame.masks.down_mask, v.frame.masks.up_mask,
                                 v.frame.masks.frame_left_mask[:-1], v.frame.masks.frame_right_mask[1:])):
            for k in range(3):
                self.assertTrue(np.array_equal(m[:, k], fm))

    def test_validate_rejects_bad(self):
        v = _make_tangent()
        with self.assertRaises(ValueError):
            ubv.UT3Tangent(v.frame, (v.tucker_coordinates[..., :-1], v.tt_coordinates))     # wrong N
        with self.assertRaises(ValueError):
            ubv.UT3Tangent(v.frame, (v.tucker_coordinates, v.tt_coordinates[..., :-1]))     # wrong rR
        with self.assertRaises(ValueError):
            ubv.UT3Tangent(v.frame, (v.tucker_coordinates,))                                # not a pair
        with self.assertRaises(ValueError):                                                  # frame stack C = (2,) missing
            ubv.UT3Tangent(_make_tangent((2,)).frame, (v.tucker_coordinates, v.tt_coordinates))
        with self.assertRaises(TypeError):
            ubv.UT3Tangent(v.frame.data, v.coordinates)                                      # not a UT3Frame

    def test_masked_coordinates_zero_the_padding(self):
        # ones tucker coordinates -> after masking, exactly (up mask AND shape mask) survives. (This also pins the
        # tucker-axis masking: the old reshape was a bug.)
        v = _make_tangent()
        ones = ubv.UT3Tangent(v.frame, (np.ones_like(v.tucker_coordinates), v.tt_coordinates))
        masked_tk = ufv_masking.ufv_apply_coordinates_masks(ones.coordinates, ones.frame.shape, ones._coordinate_masks)[0]
        shape_mask = np.arange(_N) < np.array(_SHAPE)[:, None]                       # (d, N)
        expected = (_prefix_mask(_UP_R, _NU)[:, :, None] & shape_mask[:, None, :]).astype(float)
        self.assertEqual(masked_tk.shape, (_D, _NU, _N))                             # not the old broken shape
        self.assertTrue(np.array_equal(masked_tk, expected))

    @unittest.skipUnless(HAS_JAX, 'jax not installed')
    def test_pytree_roundtrip(self):
        v = _make_tangent((2,), (3,))
        leaves, treedef = jax.tree_util.tree_flatten(v)
        self.assertEqual(len(leaves), 6)                                  # the frame's 4 supercores, then V and H
        v2 = jax.tree_util.tree_unflatten(treedef, leaves)
        for a, b in zip(v.frame.supercores + v.coordinates, v2.frame.supercores + v2.coordinates):
            self.assertTrue(np.array_equal(np.asarray(a), np.asarray(b)))
        self.assertEqual(v2.frame.shape, v.frame.shape)
        self.assertIs(v2.frame.masks, v.frame.masks)
        self.assertIsInstance(hash(treedef), int)

    def test_stores_are_named_by_side(self):
        """The same-spelling names of UT3Tangent, from_t3tangent and the backend packer (plan section 5.2), against the
        ragged source coordinates at a frame whose stores and padded widths all differ: the Tucker coordinates' rows
        are the up store's (width nU), the TT coordinates' middle leg the down store's (nD)."""
        np.random.seed(0)
        p = bvf.t3_orthogonal_representations(t3.TuckerTensorTrain.randn((5, 6, 7), (3, 6, 2), (1, 2, 5, 1)))
        F, V = p.frame, p.centers
        down, up = [h.shape[1] for h in V[1]], [g.shape[0] for g in V[0]]   # [3,6,2], [2,4,2]
        self.assertEqual((down, up), ([c.shape[0] for c in F.data[0]], [c.shape[1] for c in F.data[1]]))
        rt = t3m.MANIFOLD.randn(F, entrywise=True)
        packed = ufv_conversions.t3coordinates_to_ut3coordinates(rt.coordinates, N=8, nD=7, nU=5, rL=6, rR=3)
        tangents = {'positional': ubv.UT3Tangent.from_t3tangent(rt, 8, 7, 5, 6, 3),
                    'keywords': ubv.UT3Tangent.from_t3tangent(rt, N=8, nD=7, nU=5, rL=6, rR=3)}
        for name, uv in tangents.items():
            with self.subTest(tangent=name):
                self.assertEqual((uv.frame.nD, uv.frame.nU), (7, 5))
                self.assertEqual((uv.tucker_coordinates.shape, uv.tt_coordinates.shape), ((3, 5, 8), (3, 6, 7, 3)))
                for i, (g, h) in enumerate(zip(rt.coordinates[0], rt.coordinates[1])):
                    self.assertTrue(np.array_equal(uv.tucker_coordinates[i][:g.shape[0], :g.shape[1]], g))
                    self.assertTrue(np.array_equal(uv.tt_coordinates[i][:h.shape[0], :h.shape[1], :h.shape[2]], h))
                self.assertEqual((uv.frame.down_ranks.tolist(), uv.frame.up_ranks.tolist()), (down, up))
                masks = uv.frame.masks
                self.assertEqual((masks.down_mask.shape[-1], masks.up_mask.shape[-1]), (7, 5))
                self.assertEqual((masks.down_mask.sum(-1).tolist(), masks.up_mask.sum(-1).tolist()), (down, up))
        # the backend packer, by keyword, agrees with the frontend on the arrays
        for a, b in zip(packed[:2], tangents['keywords'].coordinates):
            self.assertTrue(np.array_equal(a, b))


class TestTangentAtFrameStacks(unittest.TestCase):
    """The pairing of a frame with coordinates (replaces the old ``check_ufv_pair``): the coordinates are structurally
    validated against the frame at construction, with a tangent stack ``K`` in front of the frame stack ``C``. The
    masks are the frame's, constant along ``K`` by construction, so there is no mask pair to be inconsistent."""
    def setUp(self):
        np.random.seed(0)

    def test_tangent_K_stack_passes(self):
        # the 3b-0 capability: a frame with C=() and a K-stacked tangent (K != ()).
        for K in [(2,), (4,), (2, 3)]:
            with self.subTest(K=K):
                v = _make_tangent((), K)
                self.assertEqual(v.tangent_stack_shape, K)

    def test_tangent_K_plus_C_stack_passes(self):
        # the frame carries a core stack C; the coordinates K + C with C as the trailing suffix.
        v = _make_tangent((3,), (2,))
        self.assertEqual((v.frame_stack_shape, v.tangent_stack_shape, v.stack_shape), ((3,), (2,), (2, 3)))

    def test_frame_stack_not_suffix_raises(self):
        # frame C=(3,) is NOT a trailing suffix of the coordinates' stack (5,) -> reject.
        v = _make_tangent((3,))
        bad = (5,)
        with self.assertRaises(ValueError):
            ubv.UT3Tangent(v.frame, (np.random.randn(_D, *bad, _NU, _N), np.random.randn(_D, *bad, _RL, _ND, _RR)))

    def test_the_masks_are_constant_along_K(self):
        # a tangent stack K sees the frame's masks on every vector: the stored padding of a vector is junk and
        # cannot make a slot real in one vector and not in another.
        v = _make_tangent((), (2,))
        junk = ubv.UT3Tangent(v.frame, tuple(sc + np.where(np.arange(2).reshape((1, 2) + (1,) * (sc.ndim - 2)) == 1,
                                                          1e3, 0.0) for sc in v.coordinates))
        masked = ufv_masking.ufv_apply_coordinates_masks(junk.coordinates, junk.frame.shape, junk._coordinate_masks)
        for m, a in zip(masked, ufv_masking.ufv_apply_coordinates_masks(v.coordinates, v.frame.shape, v._coordinate_masks)):
            self.assertTrue(np.array_equal(np.asarray(m) == 0, np.asarray(a) == 0))        # the same slots zeroed


class TestUt3OrthogonalRepresentations(unittest.TestCase):
    """The equivalence-contract anchor (increment 2b): orthogonalize a uniform T3 into a base point, convert it back
    to ragged, and check it reconstructs the original tensor (and the ragged orthogonal representation's)."""
    def setUp(self):
        np.random.seed(0)

    def test_unstacked_roundtrip_reconstructs_x(self):
        x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        p = ubv.ut3_orthogonal_representations(ut3.UniformTuckerTensorTrain.from_t3(x))
        self.assertIsInstance(p, ubv.UT3BasePoint)
        p.validate()
        self.assertTrue(bool(p.frame.is_orthogonal()) and bool(p.is_consistent()))
        rp = p.to_t3basepoint()                                  # uniform base point -> ragged T3BasePoint
        self.assertLess(float(np.linalg.norm(_point_dense(rp) - x.to_dense())), 1e-10)
        rref = bvf.t3_orthogonal_representations(x)              # uniform == ragged on the point (the gauges differ)
        self.assertLess(float(np.linalg.norm(_point_dense(rp) - _point_dense(rref))), 1e-10)

    def test_stacked_roundtrip_per_element(self):
        x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,))
        p = ubv.ut3_orthogonal_representations(ut3.UniformTuckerTensorTrain.from_t3(x))
        tree = p.to_t3basepoint()                               # nested tree of T3BasePoint
        xd = x.to_dense()
        for i in range(2):
            self.assertLess(float(np.linalg.norm(_point_dense(tree[i]) - xd[i])), 1e-10)

    def test_backend_path_on_raw_data(self):
        # the backend twin: raw plain-UT3 .data in -> raw (frame, coordinate) .data out, NO frontend objects.
        # the round-trip also proves the prefix masks are right (i.e. SVD put the real content upper-left).
        x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        frame_data, centers = orthogonal_representations(
            ut3.UniformTuckerTensorTrain.from_t3(x).data)
        self.assertEqual(len(frame_data), 6)          # (down, up, left, right, shape, masks)
        self.assertEqual(len(centers), 2)             # (Vc, Hc), read through the frame's masks
        self.assertEqual(frame_data[4], (4, 5, 6))    # shape carried through
        self.assertEqual(len(frame_data[5]), 4)       # four frame rank masks
        ragged_cores = ufv_conversions.ut3frame_to_t3frame(frame_data[:4], frame_data[4], frame_data[5])   # backend uniform->ragged, all on raw .data
        ragged_centers = ufv_conversions.ut3coordinates_to_t3coordinates(
            centers, frame_data[4], ufv_masking.ufv_coordinate_masks(frame_data[5]))
        rp = bvf.T3BasePoint(bvf.T3Frame(*ragged_cores), tuple(tuple(c) for c in ragged_centers[:2]))
        self.assertLess(float(np.linalg.norm(rp.to_t3().to_dense() - x.to_dense())), 1e-10)


class TestCrossLayerConverters(unittest.TestCase):
    """2c-A: the ragged<->uniform converters as methods (from_t3frame/to_t3frame, from_t3tangent/to_t3tangent),
    verified by round-trip + dense/corewise equivalence."""
    def setUp(self):
        np.random.seed(0)

    def _ragged_pair(self, ss=()):
        x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=ss)
        p = bvf.t3_orthogonal_representations(x)
        return x, p.frame, p.centers

    def _frame_err(self, a, b):  # the cores of two ragged frames, entry by entry
        import t3toolbox.backend.base.corewise as cw
        return float(cw.corewise_norm(cw.corewise_sub(a.data, b.data)))

    def test_from_t3frame_roundtrip_unstacked(self):
        _, frame, _ = self._ragged_pair()
        UB = ubv.UT3Frame.from_t3frame(frame)              # ragged frame -> uniform
        UB.validate()
        B2 = UB.to_t3frame()                               # unstacked -> back to ragged T3Frame
        self.assertEqual(self._frame_err(B2, frame), 0.0)
        self.assertTrue(bool(np.all(B2.allclose(frame, rtol=0.0))))

    def test_from_t3frame_roundtrip_stacked(self):
        _, frame, _ = self._ragged_pair(ss=(2,))
        UB = ubv.UT3Frame.from_t3frame(frame)
        UB.validate()
        tree = UB.to_t3frame()                            # nested tree of T3Frame
        for i in range(2):
            ref = tuple(tuple(c[i] for c in fam) for fam in frame.data)
            self.assertEqual(self._frame_err(tree[i], bvf.T3Frame(*ref)), 0.0)

    def test_from_t3frame_extra_padding_still_roundtrips(self):
        # padding-invariance: forcing larger pad than the natural max must not change the frame.
        _, frame, _ = self._ragged_pair()
        UB = ubv.UT3Frame.from_t3frame(frame, N=10, nD=8, nU=8, rL=6, rR=6)
        UB.validate()
        self.assertEqual((UB.N, UB.nD, UB.nU, UB.rL, UB.rR), (10, 8, 8, 6, 6))
        self.assertEqual(self._frame_err(UB.to_t3frame(), frame), 0.0)

    def test_padded_sizes_below_raise(self):
        # padding never truncates: each size one below the largest it pads raises, backend and frontend.
        for ss in [(), (2,)]:
            _, frame, coordinates = self._ragged_pair(ss=ss)
            UB = ubv.UT3Frame.from_t3frame(frame)                  # the defaults are the largest sizes
            tight = dict(N=UB.N, nD=UB.nD, nU=UB.nU, rL=UB.rL, rR=UB.rR)
            converters = {
                'frame backend':       lambda **kw: uniform_frame(frame.data, **kw),
                'frame frontend':      lambda **kw: ubv.UT3Frame.from_t3frame(frame, **kw),
                'coordinates backend': lambda **kw: ufv_conversions.t3coordinates_to_ut3coordinates(coordinates, **kw),
                'tangent frontend':    lambda **kw: ubv.UT3Tangent.from_t3tangent(bvf.T3Tangent(frame, coordinates), **kw),
                'base point frontend': lambda **kw: ubv.UT3BasePoint.from_t3basepoint(bvf.T3BasePoint(frame, coordinates), **kw),
            }
            for name, size in tight.items():
                for where, convert in converters.items():
                    with self.subTest(stack=ss, size=name, where=where):
                        with self.assertRaisesRegex(ValueError, '%s=%d is too small.*>= %d'
                                                    % (name, size - 1, size)):
                            convert(**{name: size - 1})

    def test_from_t3tangent_roundtrip_unstacked(self):
        import t3toolbox.backend.base.corewise as cw
        _, frame, coordinates = self._ragged_pair()
        UV = ubv.UT3Tangent.from_t3tangent(bvf.T3Tangent(frame, coordinates))  # ragged tangent -> uniform
        UV.validate()
        V2 = UV.to_t3tangent()                                 # unstacked -> back to ragged
        self.assertTrue(np.allclose(cw.corewise_norm(cw.corewise_sub(V2.coordinates, coordinates)), 0.0))

    def test_from_t3tangent_roundtrip_stacked(self):
        import t3toolbox.backend.base.corewise as cw
        _, frame, coordinates = self._ragged_pair(ss=(2,))
        UV = ubv.UT3Tangent.from_t3tangent(bvf.T3Tangent(frame, coordinates))
        UV.validate()
        tree = UV.to_t3tangent()                              # nested tree of ragged tangents
        unstacked = [tuple(tuple(c[i] for c in fam) for fam in coordinates) for i in range(2)]
        for i in range(2):
            self.assertTrue(np.allclose(
                cw.corewise_norm(cw.corewise_sub(tree[i].coordinates, unstacked[i])), 0.0))


class TestBasePointAndDtype(unittest.TestCase):
    """2c-B: base-point conversions (to_ut3 / from the orthogonal representation) + dtype/copy/repr utilities.
    Users build base points via ut3_orthogonal_representations, so that is the path under test."""
    def setUp(self):
        np.random.seed(0)

    def _point(self, ss=()):
        x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=ss)
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        return x, ux, ubv.ut3_orthogonal_representations(ux)

    def test_to_ut3_reconstructs_base_point(self):
        x, _, p = self._point()
        self.assertLess(float(np.linalg.norm(_point_dense(p) - x.to_dense())), 1e-10)

    def test_to_ut3_matches_to_dense_and_x(self):
        x, _, p = self._point()
        ub = p.to_ut3()
        self.assertIsInstance(ub, ut3.UniformTuckerTensorTrain)
        self.assertTrue(np.allclose(ub.to_dense(), x.to_dense()))       # reconstructs x
        self.assertTrue(bool(ub.allclose(ut3.UniformTuckerTensorTrain.from_t3(x))))

    def test_to_ut3_stacked(self):
        x, _, p = self._point(ss=(2,))
        self.assertEqual((p.stack_shape, p.frame.stack_shape), ((2,), (2,)))
        self.assertTrue(np.allclose(_point_dense(p), x.to_dense()))

    def test_frame_of_the_orthogonal_representation(self):
        # replaces UT3Frame.from_ut3: the frame is the base point's .frame
        x, ux, p = self._point()
        self.assertIsInstance(p.frame, ubv.UT3Frame)
        self.assertTrue(bool(p.frame.is_orthogonal()))
        self.assertLess(float(np.linalg.norm(_point_dense(ubv.ut3_orthogonal_representations(p.to_ut3())) - x.to_dense())),
                        1e-10)                                          # replaces frame.orthogonalize()

    def test_frame_dtype_copy_repr(self):
        import t3toolbox.backend.base.common as common
        _, _, p = self._point()
        frame = p.frame
        cp = frame.copy()
        self.assertTrue(bool(np.all(cp.allclose(frame, rtol=0.0))))
        # deep copy: supercores are independent arrays (mirrors ragged T3Frame.copy)
        self.assertTrue(all(not np.shares_memory(a, b) for a, b in zip(cp.supercores, frame.supercores)))
        self.assertFalse(frame.contains_jax)
        self.assertIn('UT3Frame(shape=(4, 5, 6)', repr(frame))
        if HAS_JAX:
            jb = frame.to_jax()
            self.assertTrue(jb.contains_jax)
            self.assertTrue(all(common.is_jax_ndarray(sc) for sc in jb.supercores))    # data -> jax
            self.assertTrue(all(common.is_numpy_ndarray(m) for m in jb.masks.data))    # masks stay host
            self.assertFalse(jb.to_numpy().contains_jax)

    def test_base_point_dtype_copy_repr(self):
        import t3toolbox.backend.base.common as common
        _, _, p = self._point()
        cp = p.copy()
        self.assertTrue(bool(np.all(cp.allclose(p, rtol=0.0))))
        self.assertTrue(all(not np.shares_memory(a, b) for a, b in zip(cp.centers, p.centers)))
        self.assertFalse(p.contains_jax)
        self.assertIn('UT3BasePoint(', repr(p))
        if HAS_JAX:
            jp = p.to_jax()
            self.assertTrue(jp.contains_jax)
            self.assertTrue(all(common.is_jax_ndarray(c) for c in jp.centers))
            self.assertTrue(all(common.is_numpy_ndarray(m) for m in jp.frame.masks.data))
            self.assertFalse(jp.to_numpy().contains_jax)

    def test_tangent_dtype_copy_repr(self):
        import t3toolbox.backend.base.common as common
        _, _, p = self._point()
        v = t3m.MANIFOLD.randn(p.frame, (2,), entrywise=True)
        cp = v.copy()
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(cp.coordinates, v.coordinates)))
        # deep copy: the arrays are independent (mirrors ragged T3Tangent.copy)
        self.assertTrue(all(not np.shares_memory(a, b) for a, b in zip(cp.coordinates, v.coordinates)))
        self.assertFalse(v.contains_jax)
        self.assertIn('UT3Tangent(shape=(4, 5, 6)', repr(v))
        if HAS_JAX:
            jv = v.to_jax()
            self.assertTrue(jv.contains_jax)
            self.assertTrue(all(common.is_jax_ndarray(sc) for sc in jv.coordinates + jv.frame.supercores))
            self.assertTrue(all(common.is_numpy_ndarray(m) for m in jv.frame.masks.data))
            self.assertFalse(jv.to_numpy().contains_jax)


class TestStackUnstack(unittest.TestCase):
    """2c-C: UT3Frame / UT3BasePoint / UT3Tangent unstack <-> stack (the frame stack C rides axes 1..len(C), the
    tangent stack K in front of it; shape is shared; the four masks unstack along C too)."""
    def setUp(self):
        np.random.seed(0)

    def _point(self, ss):
        x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=ss)
        return x, ubv.ut3_orthogonal_representations(ut3.UniformTuckerTensorTrain.from_t3(x))

    def _assert_exact_frame_roundtrip(self, obj, restacked):
        for a, b in zip(restacked.supercores, obj.supercores):
            self.assertEqual(float(np.max(np.abs(a - b))), 0.0)        # supercores exact
        for a, b in zip(restacked.masks.data, obj.masks.data):
            self.assertTrue(np.array_equal(a, b))                      # masks exact

    def test_frame_stack_is_inverse_of_unstack(self):
        for ss in [(), (2,), (2, 3)]:
            with self.subTest(stack=ss):
                _, p = self._point(ss)
                self._assert_exact_frame_roundtrip(p.frame, ubv.UT3Frame.stack(p.frame.unstack()))

    def test_base_point_stack_is_inverse_of_unstack(self):
        for ss in [(), (2,), (2, 3)]:
            with self.subTest(stack=ss):
                _, p = self._point(ss)
                q = ubv.UT3BasePoint.stack(p.unstack())
                self._assert_exact_frame_roundtrip(p.frame, q.frame)
                for a, b in zip(q.centers, p.centers):
                    self.assertEqual(float(np.max(np.abs(a - b))), 0.0)

    def test_tangent_stack_frame_is_inverse_of_unstack_frame(self):
        for ss in [(2,), (2, 3)]:
            with self.subTest(stack=ss):
                _, p = self._point(ss)
                v = t3m.MANIFOLD.randn(p.frame, (4,), entrywise=True)
                w = ubv.UT3Tangent.stack_frame(v.unstack_frame())
                self._assert_exact_frame_roundtrip(v.frame, w.frame)
                for a, b in zip(w.coordinates, v.coordinates):
                    self.assertEqual(float(np.max(np.abs(a - b))), 0.0)

    def test_tangent_stack_tangents_is_inverse_of_unstack_tangents(self):
        for K in [(2,), (2, 3)]:
            with self.subTest(K=K):
                _, p = self._point((2,))
                v = t3m.MANIFOLD.randn(p.frame, K, entrywise=True)
                w = ubv.UT3Tangent.stack_tangents(v.unstack_tangents())
                self.assertIs(w.frame, v.frame)                         # every leaf holds the one frame
                self.assertEqual(w.tangent_stack_shape, K)
                for a, b in zip(w.coordinates, v.coordinates):
                    self.assertEqual(float(np.max(np.abs(a - b))), 0.0)

    def test_frame_unstack_leaves_reconstruct_per_element(self):
        x, p = self._point((2,))
        tree = p.unstack()                              # 1D stack -> tuple of UT3BasePoint
        self.assertEqual(len(tree), 2)
        xd = x.to_dense()
        for i in range(2):
            tree[i].validate()
            self.assertLess(float(np.linalg.norm(_point_dense(tree[i]) - xd[i])), 1e-10)

    def test_unstacked_unstack_returns_single_object(self):
        _, p = self._point(())
        self.assertIsInstance(p.frame.unstack(), ubv.UT3Frame)   # no stack axes -> the object itself
        self.assertIsInstance(p.unstack(), ubv.UT3BasePoint)

    def test_stack_heterogeneous_ranks(self):
        # the point of the uniform layer: stack points of DIFFERENT ranks into one batch (common padding),
        # a varying-rank slice of the determinantal variety. Per-element masks then differ along the stack.
        xs = [t3.TuckerTensorTrain.randn((4, 5, 6), (2, 2, 2), (1, 2, 2, 1)),
              t3.TuckerTensorTrain.randn((4, 5, 6), (3, 3, 2), (1, 1, 2, 1))]
        pad = dict(N=6, nD=4, nU=4, rL=3, rR=3)        # common padded dims so they stack
        ubases = [ubv.UT3BasePoint.from_t3basepoint(bvf.t3_orthogonal_representations(x), **pad) for x in xs]
        stacked = ubv.UT3BasePoint.stack(ubases)
        stacked.validate()
        self.assertEqual(stacked.stack_shape, (2,))
        self.assertFalse(np.array_equal(stacked.frame.masks.down_mask[:, 0], stacked.frame.masks.down_mask[:, 1]))  # ranks vary
        tree = stacked.unstack()
        for i, x in enumerate(xs):
            self.assertLess(float(np.linalg.norm(_point_dense(tree[i]) - x.to_dense())), 1e-10)


def _random_tangent(frame, K=(), seed=1):
    np.random.seed(seed)
    return t3m.MANIFOLD.randn(frame, K, entrywise=True)


def _real_slots(v):
    """The real slots of a uniform tangent's coordinates, as booleans (from the frame's masks, K broadcast)."""
    return [np.asarray(a) != 0 for a in ufv_masking.ufv_apply_coordinates_masks(
        tuple(np.ones(np.shape(c)) for c in v.coordinates), v.frame.shape, v._coordinate_masks)]


class TestCoordinateLinearAlgebra(unittest.TestCase):
    """2c-D: UT3Tangent vector-space ops (corewise at one frame) + constructors. Verified against the ragged T3Tangent
    via the equivalence contract."""
    def setUp(self):
        np.random.seed(0)

    def _frame(self, ss=()):
        x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=ss)
        return ubv.ut3_orthogonal_representations(ut3.UniformTuckerTensorTrain.from_t3(x)).frame

    def _cerr(self, a, b):
        import t3toolbox.backend.base.corewise as cw
        return float(cw.corewise_norm(cw.corewise_sub(a, b)))

    def test_vector_space_ops_match_ragged(self):
        import t3toolbox.backend.base.corewise as cw
        frame = self._frame()
        v, w = _random_tangent(frame, seed=1), _random_tangent(frame, seed=2)       # two tangents at the SAME frame
        rv, rw = v.to_t3tangent().coordinates, w.to_t3tangent().coordinates         # ragged coordinates
        self.assertEqual(self._cerr((v + w).to_t3tangent().coordinates, cw.corewise_add(rv, rw)), 0.0)
        self.assertEqual(self._cerr((v - w).to_t3tangent().coordinates, cw.corewise_sub(rv, rw)), 0.0)
        self.assertEqual(self._cerr((2.5 * v).to_t3tangent().coordinates, cw.corewise_scale(rv, 2.5)), 0.0)
        self.assertEqual(self._cerr((v * 2.5).to_t3tangent().coordinates, cw.corewise_scale(rv, 2.5)), 0.0)  # __rmul__
        self.assertEqual(self._cerr((-v).to_t3tangent().coordinates, cw.corewise_neg(rv)), 0.0)
        self.assertEqual(self._cerr((v / 2.0).to_t3tangent().coordinates, cw.corewise_scale(rv, 0.5)), 0.0)

    def test_ops_preserve_the_frame(self):
        frame = self._frame()
        v, w = _random_tangent(frame, seed=1), _random_tangent(frame, seed=2)
        for r in (v + w, v - w, 2.0 * v, -v):
            self.assertIs(r.frame, frame)               # the masks are the frame's: nothing to preserve separately

    def test_sum_tangents_matches_ragged(self):
        frame = self._frame(ss=(2,))
        v = _random_tangent(frame, (3,))
        s = v.sum_tangents()
        s.validate()
        self.assertEqual((s.tangent_stack_shape, s.frame_stack_shape), ((), (2,)))
        tree = v.to_t3tangent()                          # K = (3,), C = (2,): ragged tangents are unstacked leaves
        for c in range(2):
            expected = sum(np.asarray(tree[k][c].to_dense()) for k in range(3))
            self.assertLess(float(np.linalg.norm(np.asarray(s.to_dense())[c] - expected)), 1e-10)
            summed = s.to_t3tangent()[c].coordinates                  # the stored arrays: their real entries
            for family in range(2):
                for i, a in enumerate(summed[family]):
                    np.testing.assert_array_equal(a, tree[0][c].coordinates[family][i]
                                                  + tree[1][c].coordinates[family][i]
                                                  + tree[2][c].coordinates[family][i])

    def test_sum_tangents_over_varying_ranks_ignores_garbage(self):
        # The ranks vary over the frame stack C; the sum over the tangent stack K reads the real slots only.
        xs = [t3.TuckerTensorTrain.randn((4, 5, 6), tr, ttr) for tr, ttr in
              (((2, 3, 2), (1, 2, 2, 1)), ((3, 2, 2), (1, 3, 2, 1)))]
        ux = ut3.UniformTuckerTensorTrain.stack(tuple(ut3.UniformTuckerTensorTrain.from_t3(x, N=6, n=4, r=4)
                                                      for x in xs))
        frame = ubv.ut3_orthogonal_representations(ux).frame
        self.assertTrue(any(not np.array_equal(m[:, 0], m[:, 1]) for m in frame.masks.data))   # the masks vary
        v = _random_tangent(frame, (3,))
        vc = ubv.UT3Tangent(frame, tuple(np.where(r, c, 0.0) for c, r in zip(v.coordinates, _real_slots(v))))
        clean, dirty = vc.sum_tangents(), _corrupt(vc).sum_tangents()
        real = _real_slots(clean)
        self.assertTrue(any((~r).any() for r in real))                           # there is padding to be junked
        for c, g, r in zip(clean.coordinates, dirty.coordinates, real):
            self.assertTrue(np.array_equal(np.where(r, c, 0), np.where(r, g, 0)))   # garbage changes no real entry
        expected = [np.sum(a, axis=1) for a in vc.coordinates]                       # the sum of the real parts
        for c, e, r in zip(clean.coordinates, expected, real):
            self.assertTrue(np.array_equal(np.where(r, c, 0), np.where(r, e, 0)))

    def test_sum_tangents_axis_follows_numpy_semantics(self):
        # Review 2026-08-22 (S10): a negative axis counts from the LAST stack axis (the raw `1 + axis`
        # sent axis=-1 to the mode index -- a silent sum over modes when K == d). Out of range raises.
        frame = self._frame(ss=(4,))
        v = _random_tangent(frame, (3, 2))
        for axis in (-1, -2, 0, 1):
            with self.subTest(axis=axis):
                s = v.sum_tangents(axis=axis)
                s.validate()
                self.assertEqual(s.tangent_stack_shape, (3,) if axis in (-1, 1) else (2,))
                self.assertEqual(s.frame_stack_shape, (4,))                          # C is never summed
        # axis=-1 == axis=1 and axis=-2 == axis=0, and never the mode axis
        self.assertTrue(all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in
                            zip(v.sum_tangents(axis=-1).coordinates, v.sum_tangents(axis=1).coordinates)))
        self.assertTrue(all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in
                            zip(v.sum_tangents(axis=-2).coordinates, v.sum_tangents(axis=0).coordinates)))
        for bad in (2, -3):
            with self.assertRaises(ValueError):
                v.sum_tangents(axis=bad)

    def test_zeros_is_the_zero_tangent_at_frame(self):
        frame = self._frame()
        z = ubv.UT3Tangent.zeros(frame)
        z.validate()
        self.assertIs(z.frame, frame)
        self.assertEqual(float(np.max(np.abs(z.tucker_coordinates))), 0.0)
        self.assertEqual(float(np.max(np.abs(z.tt_coordinates))), 0.0)
        self.assertEqual(float(np.max(np.abs(z.to_dense()))), 0.0)
        zk = ubv.UT3Tangent.zeros(frame, (2, 3))
        self.assertEqual(zk.tangent_stack_shape, (2, 3))
        self.assertEqual(ubv.UT3Tangent.zeros_like(zk).tangent_stack_shape, (2, 3))

    def test_randn_pairs_with_frame_stacked(self):
        frame = self._frame(ss=(2,))
        for K in [(), (3,)]:
            r = t3m.MANIFOLD.randn(frame, K)
            r.validate()
            self.assertEqual((r.frame_stack_shape, r.tangent_stack_shape, r.stack_shape), ((2,), K, K + (2,)))
            self.assertTrue(bool(np.all(r.is_gauged())))                         # the default draw is gauged

    def test_randn_zero_padding_keyword(self):
        """MANIFOLD.randn: ``zero_padding`` does not change the real slots, and with ``entrywise=True`` they are the raw draw
        (``np.random.randn`` of the same seed). Ranks vary over C = (2,); the tangent stack is K = (3,)."""
        np.random.seed(0)
        frame = ubv.UT3Frame.random_orthogonal((5, 6, 7), np.array([[2, 3], [3, 4], [2, 3]]),
                                               np.array([[1, 1], [2, 3], [2, 3], [1, 1]]), stack_shape=(2,))
        for entrywise in (True, False):
            with self.subTest(entrywise=entrywise):
                make = lambda **kw: t3m.MANIFOLD.randn(frame, (3,), entrywise=entrywise, **kw)
                np.random.seed(7); clean = make()
                np.random.seed(7); junk = make(zero_padding=False)
                real = _real_slots(clean)
                self.assertFalse(all(m.all() for m in real))                     # there is padding
                for c, j, m in zip(clean.coordinates, junk.coordinates, real):
                    self.assertTrue(np.array_equal(c[m], j[m]))                  # the real slots: identical
                if entrywise:
                    np.random.seed(7)
                    raw = [np.random.randn(*np.shape(a)) for a in clean.coordinates]    # the raw draw
                    for j, r, m in zip(junk.coordinates, raw, real):
                        self.assertTrue(np.array_equal(j[m], r[m]))
                self.assertIs(clean.frame, frame)

    def test_unit(self):
        frame = self._frame()
        (_, nU, N), (_, rL, nD, rR) = frame.coordinate_shapes
        u = ubv.UT3Tangent.unit(frame, (False, 1, (1, 2)))
        u.validate()
        self.assertEqual(u.tucker_coordinates[1, 1, 2], 1.0)
        self.assertEqual(float(np.sum(np.abs(u.tucker_coordinates))), 1.0)       # exactly one nonzero
        self.assertEqual(float(np.sum(np.abs(u.tt_coordinates))), 0.0)
        u = ubv.UT3Tangent.unit(frame, (True, 2, (0, 1, 0)))
        self.assertEqual(u.tt_coordinates[2, 0, 1, 0], 1.0)
        self.assertEqual(float(np.sum(np.abs(u.tt_coordinates))), 1.0)

    def test_allclose(self):
        frame = self._frame()
        v = _random_tangent(frame, seed=1)
        self.assertTrue(v.allclose(v).all())
        self.assertTrue(v.allclose(v.copy()).all())
        self.assertTrue(v.allclose(v.gauged()).all())                            # the same vector, other coordinates
        self.assertFalse(v.allclose(_random_tangent(frame, seed=2)).all())

    def test_precondition_same_structure_different_masks(self):
        # the uniform-specific footgun: same padded shape, DIFFERENT masks (different ranks) -> different
        # tangent space. Ragged would catch a rank mismatch as a shape error; uniform padding hides it,
        # so add/sub must reject it explicitly.
        pad = dict(N=6, nD=4, nU=4, rL=3, rR=3)
        v1, v2 = (ubv.UT3Tangent.from_t3tangent(t3m.MANIFOLD.randn(bvf.t3_orthogonal_representations(
            t3.TuckerTensorTrain.randn((4, 5, 6), tr, ttr)).frame, entrywise=True), **pad)
            for tr, ttr in (((2, 2, 2), (1, 2, 2, 1)), ((3, 3, 2), (1, 1, 2, 1))))
        self.assertEqual(v1.frame.uniform_structure, v2.frame.uniform_structure)   # same padded structure...
        self.assertNotEqual(v1.frame.masks, v2.frame.masks)                        # ...but different rank masks
        with self.assertRaises(ValueError):
            v1 + v2


class TestReverse(unittest.TestCase):
    """2c-E: UT3Frame / UT3BasePoint / UT3Tangent reverse + UT3Frame random_orthogonal (direct uniform)."""
    def setUp(self):
        np.random.seed(0)

    def _point(self, ss=()):
        x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=ss)
        return x, ubv.ut3_orthogonal_representations(ut3.UniformTuckerTensorTrain.from_t3(x))

    def _cerr(self, a, b):
        import t3toolbox.backend.base.corewise as cw
        return float(cw.corewise_norm(cw.corewise_sub(a, b)))

    def test_base_point_reverse_commutes_with_to_t3basepoint(self):
        x, p = self._point()
        p.reverse().validate()
        # Nick's correctness lens: reverse commutes with conversion (on the point they hold)
        self.assertLess(float(np.linalg.norm(_point_dense(p.reverse()) - np.transpose(x.to_dense()))), 1e-10)
        self.assertTrue(bool(p.reverse().is_consistent()))
        self.assertTrue(bool(p.reverse().frame.is_orthogonal()))

    def test_frame_reverse_commutes_with_to_t3frame(self):
        _, p = self._point()
        p.frame.reverse().validate()
        self.assertEqual(self._cerr(p.frame.reverse().to_t3frame().data, p.frame.to_t3frame().reverse().data), 0.0)

    def test_reverse_involution(self):
        for ss in [(), (2,)]:
            with self.subTest(stack=ss):
                _, p = self._point(ss)
                self.assertLess(float(np.linalg.norm(
                    _point_dense(p.reverse().reverse()) - _point_dense(p))), 1e-10)
                self.assertTrue(bool(np.all(p.frame.reverse().reverse().allclose(p.frame, rtol=0.0))))

    def test_tangent_reverse_commutes_and_involution(self):
        _, p = self._point()
        v = _random_tangent(p.frame)
        v.reverse().validate()
        import t3toolbox.backend.algebra.tt_operations as tt_operations
        reverse = lambda c: (tuple(c[0][::-1]), tt_operations.tt_reverse(c[1]))
        self.assertEqual(self._cerr(v.reverse().to_t3tangent().coordinates, reverse(v.to_t3tangent().coordinates)), 0.0)
        self.assertEqual(self._cerr(v.reverse().reverse().to_t3tangent().coordinates, v.to_t3tangent().coordinates), 0.0)

    def test_random_orthogonal(self):
        b = ubv.UT3Frame.random_orthogonal((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,))
        b.validate()
        self.assertEqual((b.shape, b.stack_shape), ((4, 5, 6), (2,)))
        self.assertTrue(bool(np.all(b.is_orthogonal())))

    def test_random_orthogonal_like_matches_structure(self):
        _, p = self._point(ss=(2,))
        like = ubv.UT3Frame.random_orthogonal_like(p.frame)
        like.validate()
        self.assertEqual((like.shape, like.stack_shape), (p.frame.shape, p.frame.stack_shape))


class TestSaveLoad(unittest.TestCase):
    """2c-F: UT3Frame / UT3BasePoint / UT3Tangent / UT3Cotangent save/load round-trip (supercores, masks, shape)."""
    def setUp(self):
        np.random.seed(0)

    def _point(self):
        x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,))
        return ubv.ut3_orthogonal_representations(ut3.UniformTuckerTensorTrain.from_t3(x))

    def _roundtrip(self, obj, loader, name):
        import tempfile, os
        fname = os.path.join(tempfile.mkdtemp(), name)
        obj.save(fname)
        obj2 = loader(fname)
        obj2.validate()
        f, f2 = getattr(obj, 'frame', obj), getattr(obj2, 'frame', obj2)
        arrays = lambda o: tuple(getattr(o, 'supercores', ())) + tuple(getattr(o, 'coordinates', getattr(o, 'centers', ())))
        for a, b in zip(arrays(obj2) if f is obj else f2.supercores + arrays(obj2),
                        arrays(obj) if f is obj else f.supercores + arrays(obj)):
            self.assertEqual(float(np.max(np.abs(a - b))), 0.0)             # arrays exact
        for a, b in zip(f2.masks.data, f.masks.data):
            self.assertTrue(np.array_equal(a, b))                           # masks exact...
            self.assertTrue(isinstance(a, np.ndarray) and a.dtype == bool)  # ...and host bool
        self.assertEqual(f2.shape, f.shape)
        return fname

    def test_frame_save_load(self):
        self._roundtrip(self._point().frame, ubv.UT3Frame.load, 'ut3frame.npz')

    def test_base_point_save_load(self):
        self._roundtrip(self._point(), ubv.UT3BasePoint.load, 'ut3point.npz')

    def test_tangent_and_cotangent_save_load(self):
        p = self._point()
        v = _random_tangent(p.frame, (3,))
        self._roundtrip(v, ubv.UT3Tangent.load, 'ut3tangent.npz')
        self._roundtrip(ubv.UT3Cotangent(p.frame, v.coordinates), ubv.UT3Cotangent.load, 'ut3cotangent.npz')

    @unittest.skipUnless(HAS_JAX, 'jax not installed')
    def test_load_use_jax_keeps_masks_host(self):
        import t3toolbox.backend.base.common as common
        frame = self._point().frame
        fname = self._roundtrip(frame, ubv.UT3Frame.load, 'ut3frame_jax.npz')
        jb = ubv.UT3Frame.load(fname, use_jax=True)
        self.assertTrue(all(common.is_jax_ndarray(s) for s in jb.supercores))   # supercores -> jax
        self.assertTrue(all(common.is_numpy_ndarray(m) for m in jb.masks.data)) # masks stay host


class TestUT3FrameCheckers(unittest.TestCase):
    """2c-G2: uniform-native per-element checkers (masked-Gram orthogonality, minimal-rank on the frame; consistency on
    the base point; allclose), verified against the ragged oracle (to_t3frame / to_t3basepoint + per-element)."""
    def setUp(self):
        np.random.seed(0)

    def _point(self, struct=((4, 5, 6), (2, 2, 2), (1, 2, 2, 1)), ss=()):
        x = t3.TuckerTensorTrain.randn(*struct, stack_shape=ss)
        return ubv.ut3_orthogonal_representations(ut3.UniformTuckerTensorTrain.from_t3(x))

    def _frame(self, struct=((4, 5, 6), (2, 2, 2), (1, 2, 2, 1)), ss=()):
        return self._point(struct, ss).frame

    def _oracle(self, obj, fn):  # ragged per-element verdict via to_t3frame / to_t3basepoint
        tree = obj.to_t3basepoint() if isinstance(obj, ubv.UT3BasePoint) else obj.to_t3frame()
        if obj.stack_shape == ():
            return np.asarray(bool(fn(tree)))
        return np.array([bool(fn(tree[i])) for i in range(obj.stack_shape[0])])

    def test_is_orthogonal_matches_oracle(self):
        for ss in [(), (2,)]:
            with self.subTest(stack=ss):
                frame = self._frame(ss=ss)
                self.assertEqual(frame.is_orthogonal().shape, ss)        # scalar unstacked, array stacked
                self.assertTrue(np.array_equal(frame.is_orthogonal(),
                                               self._oracle(frame, lambda b: b.is_orthogonal())))
                self.assertTrue(frame.is_orthogonal().all())             # an orthogonal frame

    def test_is_orthogonal_mixed_stack(self):
        good = self._frame()
        bad = ubv.UT3Frame(good.down_tucker_supercore + 0.5, good.up_tt_supercore,
                           good.left_tt_supercore, good.right_tt_supercore, good.shape, good.masks)
        mixed = ubv.UT3Frame.stack([good, bad])
        self.assertTrue(np.array_equal(mixed.is_orthogonal(), np.array([True, False])))

    def test_minimal_rank_checkers_match_oracle(self):
        for struct in [((4, 5, 6), (2, 2, 2), (1, 2, 2, 1)),        # minimal
                       ((10, 11, 12), (4, 5, 4), (1, 2, 3, 1))]:    # non-minimal (tucker rank 4 > 1*3)
            with self.subTest(struct=struct):
                frame = self._frame(struct, ss=(2,))
                self.assertTrue(np.array_equal(frame.has_minimal_ranks(),
                                               self._oracle(frame, lambda b: b.has_minimal_ranks())))
                self.assertTrue(np.array_equal(frame.has_numerically_minimal_ranks(),
                                               self._oracle(frame, lambda b: b.has_numerically_minimal_ranks())))

    def test_is_consistent_matches_oracle(self):
        p = self._point(ss=(2,))
        self.assertTrue(np.array_equal(p.is_consistent(), self._oracle(p, lambda b: b.is_consistent())))
        self.assertTrue(p.is_consistent().all())

    # ---- is_consistent through the cached consistency_residual and the uniform twin (graded messages, P4) ----
    def _ragged_residuals(self, p):  # the ragged residual of every stack element, via to_t3basepoint
        tree = p.to_t3basepoint()
        if p.stack_shape == ():
            return np.asarray(tree.consistency_residual)
        return np.array([float(tree[i].consistency_residual) for i in range(p.stack_shape[0])])

    def _with_centers(self, p, Hc):
        return ubv.UT3BasePoint(p.frame, (p.centers[0], Hc))

    def test_consistency_residual_matches_the_ragged_one(self):
        # hand-made (inconsistent) uniform base points with garbage in the padding, the unstacked and the stacked
        # layout: the uniform residual is the ragged one of each element's real part. The numbers are compared,
        # not the verdicts alone.
        for ss in [(), (3,)]:
            with self.subTest(stack=ss):
                good = self._point(struct=((4, 5, 6), (2, 3, 2), (1, 2, 3, 1)), ss=ss)
                p = ubv.UT3BasePoint(
                    ubv.UT3Frame(*[np.random.randn(*sc.shape) for sc in good.frame.supercores], good.frame.shape,
                                 good.frame.masks),
                    tuple(np.random.randn(*c.shape) for c in good.centers))
                residual = p.consistency_residual
                expected = self._ragged_residuals(p)
                self.assertEqual(residual.shape, ss)
                self.assertTrue(np.all(expected > 1e-3))
                self.assertLess(float(np.max(np.abs(residual - expected) / expected)), 1e-11)
                self.assertFalse(p.is_consistent().any())
                self.assertLess(float(np.max(good.consistency_residual / good.to_ut3().norm())), 1e-12)      # the library's own point
                self.assertTrue(good.is_consistent(rtol=1e-12).all())

    def test_is_consistent_mixed_stack(self):
        p = self._point(ss=(3,))
        Hc = np.array(p.centers[1])
        Hc[1, 2] *= 1.5                                                   # site 1, stack element 2 only
        bad = self._with_centers(p, Hc)
        self.assertTrue(np.array_equal(bad.is_consistent(), np.array([True, True, False])))
        self.assertTrue(np.array_equal(bad.is_consistent(), self._oracle(bad, lambda b: b.is_consistent())))
        self.assertTrue(bad.is_consistent(rtol=10.0).all())               # rtol is the threshold

    def test_consistency_residual_is_computed_once(self):
        # cached like orthogonality_residual, and through the uniform backend twin (no UT3 arithmetic)
        import unittest.mock as mock
        import t3toolbox.backend.algebra.ufv_operations as ufvo
        import functools
        p = self._point(ss=(2,))
        real = ufvo.ufv_centers_consistency_residual
        backend_checker = mock.MagicMock(wraps=real)

        @functools.wraps(real)          # the checker reads its annotations through its own name, now this function's
        def spy(*args, **kwargs):
            return backend_checker(*args, **kwargs)
        with mock.patch.object(ufvo, 'ufv_centers_consistency_residual', spy), \
                mock.patch.object(ut3.UniformTuckerTensorTrain, 'norm') as ut3_norm:
            self.assertNotIn('consistency_residual', p.__dict__)
            self.assertTrue(p.is_consistent().all())
            self.assertIn('consistency_residual', p.__dict__)
            self.assertTrue(p.is_consistent(rtol=1e-12).all())
            self.assertIs(p.consistency_residual, p.consistency_residual)
            self.assertEqual(backend_checker.call_count, 1)
            for given, held in zip(backend_checker.call_args.args[0], p.frame.supercores):
                self.assertIs(given, held)
            self.assertIs(backend_checker.call_args.args[1], p.centers)
            ut3_norm.assert_not_called()

    def test_is_consistent_forms_no_dense_tensor(self):
        # d = 12, N = 100: the dense tensor has 1e24 entries and could not be allocated; the check returns.
        p = self._point(struct=((100,) * 12, (5,) * 12, (1,) + (4,) * 11 + (1,)))
        verdict = p.is_consistent(rtol=1e-12)
        self.assertTrue(bool(verdict))
        Hc = np.array(p.centers[1])
        Hc[7] *= 1.01                                                     # one center scaled: one network is 1.01 x
        bad = self._with_centers(p, Hc)
        self.assertLess(abs(float(bad.consistency_residual / p.to_ut3().norm()) - 0.01), 1e-10)
        self.assertFalse(bool(bad.is_consistent()))

    def test_allclose(self):
        frame = self._frame(ss=(2,))
        self.assertTrue(frame.allclose(frame).all())
        other = self._frame(ss=(2,))
        self.assertFalse(frame.allclose(other).all())                  # different frames
        x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((4, 5, 6), (2, 2, 2), (1, 2, 2, 1), stack_shape=(2,)))
        a, b = ubv.ut3_orthogonal_representations(x), ubv.ut3_orthogonal_representations(-x)
        self.assertTrue(a.to_ut3().allclose(a.to_ut3()).all())
        self.assertFalse(a.to_ut3().allclose(b.to_ut3()).all())        # different points
        self.assertTrue(a.allclose(a.copy()).all())                    # a base point: frame and centers


class TestNonMinimalUniformFrame(unittest.TestCase):
    """Review 2026-08-22 (S1a): ut3_orthogonal_representations on a structurally
    NON-minimal point must be orthogonal and equal the ragged frame per element -- the frame masks used to
    come from a rank recurrence in the wrong sweep order, leaving the up cores non-orthonormal."""

    def test_frame_on_non_minimal_points(self):
        import t3toolbox.tucker_tensor_train as t3
        import t3toolbox.uniform_tucker_tensor_train as ut3
        import t3toolbox.tangent_vectors as fvf
        np.random.seed(0)
        for shape, tk, tt, C in [((5, 5, 5), (2, 2, 2), (1, 4, 4, 1), ()),
                                 ((5, 7, 6), (2, 3, 2), (1, 2, 3, 1), ()),
                                 ((4, 5, 3), (2, 3, 2), (1, 2, 3, 1), (2,)),
                                 ((3, 5, 4), (2, 3, 2), (1, 4, 3, 1), (2, 2))]:
            with self.subTest(shape=shape, tucker=tk, tt=tt, stack=C):
                x = t3.TuckerTensorTrain.randn(shape, tk, tt, stack_shape=C)
                self.assertFalse(bool(np.all(x.has_minimal_ranks())))
                up = ubv.ut3_orthogonal_representations(ut3.UniformTuckerTensorTrain.from_t3(x))
                uf = up.frame
                self.assertTrue(bool(np.all(uf.is_orthogonal())), float(np.max(np.asarray(uf.orthogonality_residual))))
                rf = fvf.t3_orthogonal_representations(x).frame
                self.assertLess(float(np.max(np.abs(np.asarray(up.to_ut3().to_dense()) - np.asarray(x.to_dense())))),
                                1e-9 * (1 + float(np.max(np.abs(np.asarray(x.to_dense()))))))
                down, up, left, right = uf.data[5]
                ref = (tuple(D.shape[-2] for D in rf.down_tucker_cores), tuple(U.shape[-2] for U in rf.up_tt_cores),
                       tuple(L.shape[-3] for L in rf.left_tt_cores) + (rf.left_tt_cores[-1].shape[-1],),
                       tuple(R.shape[-3] for R in rf.right_tt_cores) + (rf.right_tt_cores[-1].shape[-1],))
                got = tuple(tuple(int(v) for v in np.reshape(m.sum(-1), (m.shape[0],) + C)[(slice(None),) + (0,) * len(C)])
                            for m in (down, up, left, right))
                self.assertEqual(got, ref)


class TestRetractAtWideLegs(unittest.TestCase):

    def test_an_open_right_leg_wider_than_the_padding_of_the_left_cores(self):
        """The result's last bond is the right leg. ``from_t3basepoint`` pads L and R each to its own largest rank."""
        legs = dict(left_boundary='open', right_boundary='open')
        for stack in ((), (2,)):
            for tt_ranks in ((4, 3, 2, 6), (6, 3, 2, 4), (1, 3, 2, 5), (1, 3, 2, 1)):
                with self.subTest(stack=stack, tt_ranks=tt_ranks):
                    np.random.seed(0)
                    p = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((9, 8, 7), (3, 3, 2), tt_ranks, stack_shape=stack))
                    v = t3m.MANIFOLD.randn(p.frame)
                    want = p.to_t3().to_dense(**legs) + v.to_dense(**legs)
                    ragged = t3m.MANIFOLD.retract(p, v).to_dense(**legs)
                    up = ubv.UT3BasePoint.from_t3basepoint(p)
                    y = t3m.MANIFOLD.retract(up, ubv.UT3Tangent.from_t3tangent(v))
                    self.assertLess(np.linalg.norm(dense_at_slots(y, **legs) - ragged), 1e-10 * np.linalg.norm(want))
                    self.assertEqual(y.masks.tt_edge_mask.shape[-1], max(up.frame.left_tt_supercore.shape[-1], tt_ranks[-1]))


if __name__ == '__main__':
    unittest.main()


class TestPadSafeFrame(unittest.TestCase):
    """Review S1b: the uniform frame at a numerically rank-deficient point. The sweep's SVDs are
    pad-safe (``linalg.pad_safe_svd``), so the sigma~0 completion columns stay OFF the padding and
    the masked real block keeps FULL mask rank -- no lost tangent directions. Before the fix, a
    zero-padded ``resize`` warm start (THE rank-continuation restart) lost directions in 60/60
    trials: the frame LOOKED orthonormal but was rank-deficient on the real block, silently losing
    exactly the directions continuation needs to grow into.

    The uniform frame is gauge-EQUIVALENT to ragged (same tangent space and singular values), not
    bit-identical -- compare subspaces/invariants across representations, never cores entrywise
    (docs/uniform_equivalence_contract.md, "Gauge-carrying operations")."""

    @staticmethod
    def _lost_directions(uframe):
        """Mask rank minus numerical rank of the masked real block, summed over cores/families."""
        mdown, mup, mleft, mright = ufv_masking.ufv_apply_frame_masks(uframe.supercores, uframe.shape, uframe.masks.data)
        dm, um, lm, rm = uframe.data[5]
        d = mdown.shape[0]
        tot = 0
        for i in range(d):
            tot += int(dm[i].sum()) - np.linalg.matrix_rank(np.asarray(mdown[i]), tol=1e-10)
            tot += int(um[i].sum()) - np.linalg.matrix_rank(
                np.moveaxis(np.asarray(mup[i]), 1, 0).reshape(mup.shape[-2], -1), tol=1e-10)
        for i in range(d - 1):
            tot += int(lm[i + 1].sum()) - np.linalg.matrix_rank(
                np.asarray(mleft[i]).reshape(-1, mleft.shape[-1]), tol=1e-10)
        for i in range(1, d):
            tot += int(rm[i].sum()) - np.linalg.matrix_rank(
                np.asarray(mright[i]).reshape(mright.shape[-3], -1), tol=1e-10)
        return tot

    def _cases(self):
        np.random.seed(0)
        x0 = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 2, 2), (1, 2, 2, 1))
        return {
            'control randn':         t3.TuckerTensorTrain.randn((5, 6, 7), (3, 3, 3), (1, 3, 3, 1)),
            'resize warm start':     x0.resize((5, 6, 7), (3, 3, 3), (1, 3, 3, 1)),
            'struct non-minimal':    t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 3, 1)),
            'x0 + x0':               x0 + x0,
            'tucker-only deficient': x0.resize((5, 6, 7), (3, 3, 3), (1, 2, 2, 1)),
            'tt-only deficient':     x0.resize((5, 6, 7), (2, 2, 2), (1, 3, 3, 1)),
        }

    def test_frame_full_rank_on_real_block(self):
        """The sweep frame (ut3_orthogonal_representations): orthonormal AND no lost directions, all six cases."""
        for name, x in self._cases().items():
            with self.subTest(case=name):
                uf = ubv.ut3_orthogonal_representations(ut3.UniformTuckerTensorTrain.from_t3(x)).frame
                self.assertLess(float(np.max(np.asarray(uf.orthogonality_residual))), 1e-12)
                self.assertEqual(self._lost_directions(uf), 0)

    def test_t3svd_gauge_frame_full_rank_on_real_block(self):
        """The t3svd-gauge frame (ut3svd_orthogonal_representations: already_left_orthogonal, through
        ut3svd's own sweep)."""
        for name, x in self._cases().items():
            with self.subTest(case=name):
                u = ut3.UniformTuckerTensorTrain.from_t3(x)
                p, _, _ = ubv.ut3svd_orthogonal_representations(u)
                frame = p.frame
                self.assertLess(float(np.max(np.asarray(frame.orthogonality_residual))), 1e-12)
                self.assertEqual(self._lost_directions(frame), 0)

    def test_shared_t3svd_gauge_frame(self):
        """The SF-T3 (shared) sweep on a numerically deficient tied warm start."""
        np.random.seed(0)
        y0 = t3.TuckerTensorTrain.randn((6, 6, 6), (2, 2, 2), (1, 2, 2, 1)).share((0, 0, 0))
        yB = y0.resize((6, 6, 6), (3, 3, 3), (1, 3, 3, 1)).share((0, 0, 0))
        u = ut3.UniformTuckerTensorTrain.from_t3(yB)
        p, _, _ = ubv.ut3svd_orthogonal_representations(u, sharing=(0, 0, 0))
        frame = p.frame
        self.assertLess(float(np.max(np.asarray(frame.orthogonality_residual))), 1e-12)
        self.assertEqual(self._lost_directions(frame), 0)

    def test_frame_gauge_equivalent_to_ragged(self):
        """Cross-representation: at a FULL-RANK point the down-core spans equal ragged's (projector
        comparison per mode -- the gauges legitimately differ, the subspaces cannot). At a
        numerically DEFICIENT point no such equality holds or should: the sigma~0 completion
        directions are a CHOICE (both layers' choices are valid escape directions -- ragged takes
        LAPACK's, uniform takes the pad-safe real-supported one), so only full-rank spans and
        gauge-invariant quantities are comparable across representations."""
        np.random.seed(0)
        x = t3.TuckerTensorTrain.randn((5, 6, 7), (3, 3, 3), (1, 3, 3, 1))   # numerically full rank
        rframe = bvf.t3_orthogonal_representations(x).frame
        uf = ubv.ut3_orthogonal_representations(ut3.UniformTuckerTensorTrain.from_t3(x)).frame
        mdown = ufv_masking.ufv_apply_frame_masks(uf.supercores, uf.shape, uf.masks.data)[0]
        for i, D_r in enumerate(rframe.data[0]):             # down_tucker_cores, (n_i, N_i) each
            D_u = np.asarray(mdown[i])[: D_r.shape[0], : D_r.shape[1]]
            self.assertTrue(np.allclose(D_r.T @ D_r, D_u.T @ D_u, atol=1e-10),
                            "mode %d down-space differs from ragged" % i)

    def test_deterministic(self):
        """The pad-safe sweep is deterministic (fixed sketch): same input -> bitwise same frame."""
        np.random.seed(0)
        x0 = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 2, 2), (1, 2, 2, 1))
        u = ut3.UniformTuckerTensorTrain.from_t3(x0.resize((5, 6, 7), (3, 3, 3), (1, 3, 3, 1)))
        p1 = ubv.ut3_orthogonal_representations(u)
        p2 = ubv.ut3_orthogonal_representations(u)
        for a, b in zip(p1.frame.data[:4] + p1.centers, p2.frame.data[:4] + p2.centers):
            self.assertTrue(np.array_equal(np.asarray(a), np.asarray(b)))


# ------------------------------------------------------------------- garbage-padded-input robustness
def _relerr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.linalg.norm((a - b).reshape(-1)) / max(np.linalg.norm(b.reshape(-1)), 1e-300))


def _corrupt(obj, scale=1e3):
    """Add ``scale`` * garbage to EVERY padded slot of a uniform train, frame, base point, tangent or cotangent (real
    region unchanged). A correct (mask-once) op must be UNAFFECTED (``docs/uniform_equivalence_contract.md``; the
    pattern of ``test_uniform_manifold.TestGarbageInputRobustness``)."""
    if isinstance(obj, ubv.UT3Frame) or isinstance(obj, ut3.UniformTuckerTensorTrain):
        scs = obj.supercores
        ind = type(obj)(*([np.ones_like(s) for s in scs] + [obj.shape, obj.masks])).apply_masks().supercores
        new = [sc + scale * (1.0 - i) for sc, i in zip(scs, ind)]
        return type(obj)(*(new + [obj.shape, obj.masks]))
    frame = _corrupt(obj.frame, scale)
    arrays = obj.centers if isinstance(obj, ubv.UT3BasePoint) else obj.coordinates
    masks = ufv_masking.ufv_coordinate_masks_over_stack(obj.frame.masks.data, obj.frame.stack_shape, arrays[0].shape[1:-2])
    ind = ufv_masking.ufv_apply_coordinates_masks(tuple(np.ones_like(a) for a in arrays), obj.frame.shape, masks)
    new = tuple(a + scale * (1.0 - i) for a, i in zip(arrays, ind))
    return type(obj)(frame, new)


class TestGarbageInputRobustness(unittest.TestCase):
    """The garbage prong of ``docs/contributor/testing_strategy.md`` for the frame/coordinates-format
    layer: garbage in the masked-out padding is don't-care, so every op must give the IDENTICAL result
    on a garbage-padded input as on a clean one (Phase D of the 2026-08-22 review; promoted from
    ``repros/H5/repro_tangent.py``)."""
    _CONFIGS = [((), False), ((2,), False), ((), True), ((2,), True), ((2, 3), False)]
    _STRUCT = ((5, 7, 6), (2, 3, 2), (1, 2, 2, 1))    # asymmetric mode sizes

    def setUp(self):
        np.random.seed(0)

    def _ux(self, ss, fp):
        x = t3.TuckerTensorTrain.randn(*self._STRUCT, stack_shape=ss)
        return ut3.UniformTuckerTensorTrain.from_t3(x, **(dict(N=9, n=5, r=5) if fp else {}))

    def _real(self, p):  # the real entries of a base point's centers
        return ufv_masking.ufv_apply_coordinates_masks(p.centers, p.frame.shape, ubv._coordinate_masks(p.frame, p.centers))

    def test_orthogonal_representations_garbage_robust(self):
        for ss, fp in self._CONFIGS:
            with self.subTest(ss=ss, fp=fp):
                ux = self._ux(ss, fp)
                p = ubv.ut3_orthogonal_representations(ux)
                pg = ubv.ut3_orthogonal_representations(_corrupt(ux))
                self.assertEqual(p.frame.masks, pg.frame.masks)
                for a, b in zip(pg.frame.apply_masks().supercores, p.frame.apply_masks().supercores):
                    self.assertLessEqual(_relerr(a, b), 1e-12)
                for a, b in zip(self._real(pg), self._real(p)):
                    self.assertLessEqual(_relerr(a, b), 1e-12)
                self.assertTrue(bool(np.all(pg.frame.is_orthogonal())))      # the outputs are a consistent point
                self.assertTrue(bool(np.all(pg.is_consistent())))

    def test_base_point_methods_garbage_robust(self):
        for ss, fp in self._CONFIGS:
            with self.subTest(ss=ss, fp=fp):
                p = ubv.ut3_orthogonal_representations(self._ux(ss, fp))
                pg = _corrupt(p)
                self.assertTrue(bool(np.asarray(pg.frame.is_orthogonal()).all()))
                self.assertTrue(bool(np.asarray(pg.is_consistent()).all()))
                self.assertLessEqual(_relerr(pg.to_ut3().to_dense(), p.to_ut3().to_dense()), 1e-9)
                for a, b in zip(pg.frame.apply_masks().supercores, p.frame.apply_masks().supercores):
                    self.assertLessEqual(_relerr(a, b), 1e-12)
                self.assertTrue(bool(np.all(pg.allclose(p))))
                if not ss:                                     # cross-layer converter on a dirty point
                    self.assertLessEqual(_relerr(_point_dense(pg.to_t3basepoint()), _point_dense(p.to_t3basepoint())), 1e-9)

    def test_base_point_to_t3basepoint_stacked_garbage_robust(self):
        p = ubv.ut3_orthogonal_representations(self._ux((2,), False))
        tree_c, tree_g = p.to_t3basepoint(), _corrupt(p).to_t3basepoint()
        for i in range(2):
            self.assertLessEqual(_relerr(_point_dense(tree_g[i]), _point_dense(tree_c[i])), 1e-9)

    def test_tangent_garbage_robust(self):
        for ss, fp in self._CONFIGS:
            with self.subTest(ss=ss, fp=fp):
                p = ubv.ut3_orthogonal_representations(self._ux(ss, fp))
                V = t3m.MANIFOLD.randn(p.frame, (2,), entrywise=True, zero_padding=False)
                Vg = _corrupt(V)
                self.assertTrue(bool(np.asarray(Vg.allclose(V)).all()))
                self.assertLessEqual(_relerr(Vg.to_dense(), V.to_dense()), 1e-9)
                for a, b in zip(ufv_masking.ufv_apply_coordinates_masks(Vg.coordinates, Vg.frame.shape, Vg._coordinate_masks),
                                ufv_masking.ufv_apply_coordinates_masks(V.coordinates, V.frame.shape, V._coordinate_masks)):
                    self.assertLessEqual(_relerr(a, b), 1e-12)
                # the same-frame check ignores the padding of the frame
                self.assertTrue(bool(np.asarray(ubv.UT3Tangent(_corrupt(p.frame), V.coordinates).allclose(V)).all()))


class TestCoordinatesSumStack(unittest.TestCase):
    """``ufv_coordinates_sum_stack`` against sums written out by hand: each stack element is read through its own
    masks before it is summed, and the result's masks are the union over the summed axes."""

    def test_stack_elements_with_different_masks(self):
        import t3toolbox.backend.algebra.ufv_operations as ufv_operations
        rng = np.random.default_rng(11)
        d, shape, N, nD, nU, rL, rR = 3, (4, 5, 3), 6, 4, 3, 3, 5
        for S in [(4,), (2, 3)]:
            V = rng.standard_normal((d,) + S + (nU, N))                   # junk in the padding included
            H = rng.standard_normal((d,) + S + (rL, nD, rR))
            down, up, left, right = (rng.random((d,) + S + (n,)) < 0.6 for n in (nD, nU, rL, rR))
            mode = np.arange(N)[None, :] < np.asarray(shape)[:, None]     # (d, N): the real mode slots
            Vm = V * up[..., :, None] * mode.reshape((d,) + (1,) * len(S) + (1, N))
            Hm = H * left[..., :, None, None] * down[..., None, :, None] * right[..., None, None, :]
            for axis in [None] + list(range(len(S))):
                axes = tuple(range(1, 1 + len(S))) if axis is None else (1 + axis,)
                (Vs, Hs), masks = ufv_operations.ufv_coordinates_sum_stack((V, H), shape, (down, up, left, right), axis)
                # read through the masks returned: every nonzero entry of the sum lies on them
                for got, want in zip(ufv_masking.ufv_apply_coordinates_masks((Vs, Hs), shape, masks), (Vm.sum(axis=axes), Hm.sum(axis=axes))):
                    np.testing.assert_allclose(got, want, rtol=1e-13, atol=1e-13)
                for got, m in zip(masks, (down, up, left, right)):
                    np.testing.assert_array_equal(got, m.any(axis=axes))



class TestTheClassesParseTheirParts(unittest.TestCase):
    """A uniform frame, base point or tangent whose parts do not fit together is refused when it is made, by name."""

    def setUp(self):
        np.random.seed(0)
        x = ut3.UniformTuckerTensorTrain.randn((5, 6, 7), np.array([[2, 3], [3, 2], [2, 2]]),
                                               np.array([[1, 1], [2, 3], [2, 1], [1, 1]]), stack_shape=(2,))
        self.p = ubv.ut3_orthogonal_representations(x)
        self.frame = self.p.frame
        self.v = t3m.MANIFOLD.randn(self.frame, (4,))

    def test_a_frame(self):
        D, U, L, R = self.frame.supercores
        shape, masks = self.frame.shape, self.frame.masks
        with self.assertRaisesRegex(ValueError, 'down_mask must have a bool dtype'):                    # the masks refuse, before the frame is made
            ubv.UT3FrameMasks(*(m.astype(int) for m in masks.data))
        for name, parts, refusal in (
                ('masks as a tuple', (D, U, L, R, shape, masks.data), (TypeError, 'masks must be a UT3FrameMasks')),
                ('a store of another width', (D, U[..., :-1, :], L, R, shape, masks), (ValueError, 'the padded width nU')),
                ('a store of another stack', (D, U, np.stack([L, L], axis=1), R, shape, masks), (ValueError, 'axes of C')),
                ('a mode size beyond N', (D, U, L, R, shape[:-1] + (self.frame.N + 1,), masks), (ValueError, 'padded')),
                ('one mode size short', (D, U, L, R, shape[:-1], masks), (ValueError, 'disagree on d'))):
            with self.subTest(name), self.assertRaisesRegex(*refusal):
                ubv.UT3Frame(*parts)

    def test_coordinates_and_centers(self):
        V, H = self.v.coordinates
        for name, make, refusal in (
                ('a ragged frame', lambda: ubv.UT3Tangent(self.frame.to_t3frame()[0], (V, H)), (TypeError, 'frame must be a UT3Frame')),
                ('V of another width', lambda: ubv.UT3Tangent(self.frame, (V[..., :-1], H)), (ValueError, 'the padded width N')),
                ('H of another width', lambda: ubv.UT3Tangent(self.frame, (V, H[..., :-1, :])), (ValueError, 'the padded width nD')),
                ('another frame stack', lambda: ubv.UT3Tangent(self.frame, (V[:, :, :1], H[:, :, :1])), (ValueError, 'disagree on C')),
                ('lists of slices', lambda: ubv.UT3Cotangent(self.frame, (list(V), list(H))), (TypeError, 'must be one array')),
                ('centers with a stack K', lambda: ubv.UT3BasePoint(self.frame, (V, H)), (ValueError, 'axes of C'))):
            with self.subTest(name), self.assertRaisesRegex(*refusal):
                make()
        self.assertEqual(ubv.UT3Tangent(self.frame, [V, H]).tangent_stack_shape, (4,))   # a list of the two supercores

    def test_two_tangents_with_other_stacks(self):
        with self.assertRaisesRegex(ValueError, 'disagree on K'):
            self.v + ubv.UT3Tangent.zeros(self.frame, (3,))

    def test_a_tensor_of_other_mode_sizes_is_refused(self):
        """By the frontend, where the frame and the tensor have a shape each."""
        import t3toolbox.backend.algebra.utv_operations as utv_operations
        z, (left, right) = self.v.to_ut3(), self.v.to_ut3_boundaries('open', 'open')
        other = ut3.UniformTuckerTensorTrain(*z.supercores, z.shape[:-1] + (z.shape[-1] - 1,), z.masks)
        with self.assertRaisesRegex(ValueError, r'z.shape and frame.shape disagree on N\[2\]|frame.shape and z.shape disagree on N\[2\]'):
            t3m.MANIFOLD.project_ambient(self.frame, other, left_boundary=left, right_boundary=right)
        V, H = utv_operations.utv_project_ut3_onto_tangent_space(
            self.frame.supercores, z.supercores, self.frame.shape, self.frame.masks.data, z.masks.data, left_boundary=left, right_boundary=right)
        self.assertEqual(V.shape, self.v.coordinates[0].shape)
