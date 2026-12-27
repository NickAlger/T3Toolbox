# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
"""Tests for the uniform tangent layer (UT3Tangent), uniform-fix slice 3b-1a.

The UT3Tangent skeleton: structural bundle + K/C inference, vector-space ops, raw coordinate
inner/norm/allclose/normalized, the delegating validity checkers, per-element tangent_space_dimension,
constructors, and reverse. Verified against the ragged tangent_vectors.T3Tangent (the equivalence contract:
for tangents the uniform layer is a *faster* ragged -- same representational power, so the real/masked
content matches per stack element; the K and C stacks are both carried by ragged too). The K (tangent)
stack here is exercised on the uniform side; an explicit K-stack-vs-ragged equivalence check lands in
3b-1b alongside the tangent stack/unstack conversions. No backend math yet (the stack/unstack tangent
conversions + to_dense/to_ut3 land in later slices)."""
import unittest
import numpy as np

from _uniform_legs import dense as dense_at_slots

from _masking_caller import retracted
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.uniform_tangent_vectors as ubv
import t3toolbox.tangent_vectors as bvf
import t3toolbox.manifold as t3m
import t3toolbox.corewise_vectors as cv
import t3toolbox.safety as safety
import t3toolbox.backend.algebra.utv_operations as utv_operations
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
import t3toolbox.backend.algebra.fv_operations as fv_operations
import t3toolbox.backend.base.common as common
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions

try:
    import jax
    HAS_JAX = True
except ImportError:
    HAS_JAX = False


_STRUCT = ((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))   # (shape, tucker_ranks, tt_ranks)


def _uniform_point(x):
    """The uniform base point (orthogonal frame and centers) of a (possibly stacked) TuckerTensorTrain."""
    return ubv.ut3_orthogonal_representations(ut3.UniformTuckerTensorTrain.from_t3(x))


def _uniform_frame(x):
    """Orthogonal uniform frame of a (possibly stacked) TuckerTensorTrain, and the point's centers: as coordinates they
    are an ungauged tangent at that frame."""
    p = _uniform_point(x)
    return p.frame, p.centers


def _K_coordinates(frame, K, seed=0):
    """Random K-stacked coordinates at ``frame`` (stack K + C), raw draw, junk in the padding."""
    np.random.seed(seed)
    return t3m.MANIFOLD.randn(frame, tuple(K), entrywise=True, zero_padding=False).coordinates


_HETERO = [((4, 5, 6), (2, 2, 2), (1, 2, 2, 1)),     # two models of DIFFERENT frame ranks (rank-sweep),
           ((4, 5, 6), (3, 3, 2), (1, 1, 2, 1))]     # padded to common dims so they stack on one C batch
_HETERO_PAD = dict(N=6, nD=4, nU=4, rL=3, rR=3)



def _ragged_dim(rt):
    """The tangent-space dimension at a ragged tangent's frame."""
    f = rt.frame
    return t3m.manifold_dim((f.shape, f.down_ranks, f.left_ranks))


def _ragged_riesz(rt):
    """``Π`` on a ragged tangent's coordinates: the Riesz map of the same arrays read as a covector."""
    return t3m.MANIFOLD.riesz(bvf.T3Cotangent(rt.frame, rt.coordinates))


def _uniform_riesz(v):
    """``Π`` on a uniform tangent's coordinates: the Riesz map of the same arrays read as a covector."""
    return t3m.MANIFOLD.riesz(ubv.UT3Cotangent(v.frame, v.coordinates))


def _shifted(x, v):
    """The tangent ``x + v``: the base point ``x`` (at ``v``'s frame, stack ``C``) as a tangent, added to every vector
    of ``v`` (``(x.as_tangent() + v).to_ut3()`` is the tensor ``x + v``)."""
    K = v.tangent_stack_shape
    bc = tuple(np.broadcast_to(c.reshape(c.shape[:1] + (1,) * len(K) + c.shape[1:]), c.shape[:1] + K + c.shape[1:])
               for c in x.as_tangent().coordinates)
    return v + ubv.UT3Tangent(v.frame, bc)


def _hetero_points(seed=0):
    """A list of single-frame (UT3BasePoint, UT3Tangent) pairs at DIFFERENT ranks (the varying-C rank-sweep case; the
    tangent is the point's centers read as coordinates), plus the matching ragged (T3BasePoint, T3Tangent)."""
    np.random.seed(seed)
    ps, us, rps, rs = [], [], [], []
    for s in _HETERO:
        x = t3.TuckerTensorTrain.randn(*s)
        rp = bvf.t3_orthogonal_representations(x)
        ps.append(ubv.UT3BasePoint.from_t3basepoint(rp, **_HETERO_PAD))
        us.append(ubv.UT3Tangent.from_t3tangent(bvf.T3Tangent(rp.frame, rp.centers), **_HETERO_PAD))
        rps.append(rp)
        rs.append(bvf.T3Tangent(rp.frame, rp.centers))
    return ps, us, rps, rs


def _hetero_tangents(seed=0):
    """The tangents of :func:`_hetero_points` and the matching ragged T3Tangents."""
    _, us, _, rs = _hetero_points(seed)
    return us, rs


# ------------------------------------------------------------------ 3b-4c hardening helpers
# Forced padding STRICTLY above the real max ranks of _STRUCT (nD=3, nU<=4, rL=rR=2; N=6) so EVERY core
# has a padded region (default from_t3 pads to max(ranks), leaving the max-rank core unpadded).
_PAD_T3   = dict(N=8, n=5, r=4)                                  # UniformTuckerTensorTrain.from_t3
_PAD_BV   = dict(N=8, nD=5, nU=5, rL=4, rR=4)                    # from_t3frame / from_t3tangent  


def _point(x, force_pad=False):
    """Orthogonal uniform base point of x; force_pad pads every core (vs the tight default)."""
    ux = ut3.UniformTuckerTensorTrain.from_t3(x, **_PAD_T3) if force_pad else ut3.UniformTuckerTensorTrain.from_t3(x)
    return ubv.ut3_orthogonal_representations(ux)


def _frame(x, force_pad=False):
    """Orthogonal uniform frame of x and the point's centers (as coordinates, an ungauged tangent at that frame)."""
    p = _point(x, force_pad)
    return p.frame, p.centers


def _masks(frame, coordinates):
    """The masks the coordinates at ``frame`` are read through: the frame's gauge-shifted masks, over K + C."""
    return ubv._coordinate_masks(frame, coordinates)


def _real_slots(frame, coordinates):
    """The real slots of bare coordinates at ``frame``, as booleans."""
    masks = _masks(frame, coordinates)
    return common._supercore_real_slots(
        lambda c: ufv_masking.ufv_apply_coordinates_masks(c, frame.shape, masks), tuple(coordinates))


def _corrupt(obj, scale=1e3):
    """Add ``scale`` * garbage to ``obj``'s masked-out (padding) region; the real region is unchanged.

    The contract says padding is garbage-don't-care, so a correct (mask-once) op must be UNAFFECTED by
    this; an op that reads raw padding -- or whose output mask is too permissive -- will leak the garbage.
    ``obj``: a UT3Frame, a UniformTuckerTensorTrain, or a UT3BasePoint / UT3Tangent (its frame corrupted too, and
    its coordinates or centers)."""
    if isinstance(obj, (ubv.UT3Frame, ut3.UniformTuckerTensorTrain)):
        scs = obj.supercores
        ind = type(obj)(*([np.ones_like(s) for s in scs] + [obj.shape, obj.masks])).apply_masks().supercores
        new = [sc + scale * (1.0 - i) for sc, i in zip(scs, ind)]
        return type(obj)(*(new + [obj.shape, obj.masks]))
    frame = _corrupt(obj.frame, scale)
    arrays = obj.centers if isinstance(obj, ubv.UT3BasePoint) else obj.coordinates
    return type(obj)(frame, _corrupt_coordinates(frame, arrays, scale))


def _corrupt_coordinates(frame, coordinates, scale=1e3):
    """Bare coordinates (or centers) at ``frame`` with ``scale`` * garbage in every padded slot."""
    ind = ufv_masking.ufv_apply_coordinates_masks(tuple(np.ones_like(a) for a in coordinates), frame.shape,
                                                  _masks(frame, coordinates))
    return tuple(a + scale * (1.0 - i) for a, i in zip(coordinates, ind))


def _expected_doubled_masks(frame):
    """Independently build the doubled (tucker_edge_mask, tt_edge_mask) from the BASE ranks + the block
    rule of the doubled-rank cores -- a different derivation than utv_to_ut3's concat, so the comparison is
    non-circular. Tucker = prefix-pair [down | up]; TT bond = [L-block | R-block] of
    ranks left_rank_i, right_rank_i; the left leg is in the L-block only, the right leg in the R-block only."""
    nD, nU, rL, rR = frame.nD, frame.nU, frame.rL, frame.rR
    down_r, up_r = np.asarray(frame.down_ranks), np.asarray(frame.up_ranks)        # (d,)  +C
    left_r, right_r = np.asarray(frame.left_ranks), np.asarray(frame.right_ranks)  # (d+1,)+C
    tucker = np.concatenate([np.arange(nD) < down_r[..., None],
                             np.arange(nU) < up_r[..., None]], axis=-1)            # (d,)+C+(nD+nU,)
    left_r, right_r = left_r.copy(), right_r.copy()
    left_r[-1], right_r[0] = 0, 0
    tt = np.concatenate([np.arange(rL) < left_r[..., None],
                         np.arange(rR) < right_r[..., None]], axis=-1)             # (d+1,)+C+(rL+rR,)  [L | R]
    return tucker, tt


def _bc_over_K(m, K):  # (lead,)+C+(size,) -> (lead,)+K+C+(size,): a frame mask broadcast over the tangent stack
    return np.broadcast_to(m.reshape(m.shape[:1] + (1,) * len(K) + m.shape[1:]),
                           m.shape[:1] + tuple(K) + m.shape[1:])


def _prefix(ranks, size):  # int ranks -> boolean prefix mask of width `size` (the canonical form)
    return np.arange(size) < np.asarray(ranks)[..., None]


def _is_prefix(mask):  # True if every edge of `mask` is a boolean prefix (canonical form), i.e. no gaps
    return bool(np.array_equal(mask, _prefix(mask.sum(axis=-1), mask.shape[-1])))


# (stack_shape, K, force_pad): unstacked / C / K / K+C / forced-pad / multi-axis C / multi-axis K
_CONFIGS = [((), (), False), ((2,), (), False), ((), (3,), False), ((2,), (3,), False),
            ((), (), True), ((2,), (), True), ((2, 3), (), False), ((), (2, 3), False)]


def _make_point_tangent(stack_shape=(), K=(), force_pad=False, seed=0):
    """A base point x and a (K-stacked) tangent at its frame."""
    np.random.seed(seed)
    p = _point(t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=stack_shape), force_pad=force_pad)
    return p, ubv.UT3Tangent(p.frame, _K_coordinates(p.frame, K) if K else p.centers)


def _make_tangent(stack_shape=(), K=(), force_pad=False, seed=0):
    return _make_point_tangent(stack_shape, K, force_pad, seed)[1]


class TestStructureAndInference(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_unstacked_structure(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        v = ubv.UT3Tangent(*_uniform_frame(x))
        self.assertEqual(v.shape, (4, 5, 6))
        self.assertEqual(v.d, 3)
        self.assertEqual((v.stack_shape, v.frame_stack_shape, v.tangent_stack_shape), ((), (), ()))

    def test_frame_stack_inference(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=(2,))
        v = ubv.UT3Tangent(*_uniform_frame(x))
        self.assertEqual((v.stack_shape, v.frame_stack_shape, v.tangent_stack_shape), ((2,), (2,), ()))

    def test_tangent_stack_inference(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        B, _ = _uniform_frame(x)
        v = ubv.UT3Tangent(B, _K_coordinates(B, (3,)))
        self.assertEqual((v.stack_shape, v.frame_stack_shape, v.tangent_stack_shape), ((3,), (), (3,)))

    def test_tangent_plus_frame_stack_inference(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=(2,))
        B, _ = _uniform_frame(x)
        v = ubv.UT3Tangent(B, _K_coordinates(B, (3,)))     # stack K+C = (3, 2)
        self.assertEqual((v.stack_shape, v.frame_stack_shape, v.tangent_stack_shape), ((3, 2), (2,), (3,)))

    def test_repr_and_data(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        B, V = _uniform_frame(x)
        v = ubv.UT3Tangent(B, V)
        self.assertIn('UT3Tangent', repr(v))
        self.assertIs(v.frame, B)
        self.assertEqual(len(v.data), 2)
        self.assertIs(v.data[0], B.data)                       # (frame.data, (V, H))
        self.assertTrue(all(a is b for a, b in zip(v.data[1], V)))

    def test_validate_rejects_incompatible_coordinates(self):
        # (the masks are the frame's, so there is no mask pair to mismatch: the old check_ufv_pair is gone)
        # coordinates whose padded shapes do not fit the frame's slots -> a structural ValueError.
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        B, V = _uniform_frame(x)
        with self.assertRaises(ValueError):
            ubv.UT3Tangent(B, (V[0][..., :-1], V[1]))
        with self.assertRaises(ValueError):
            ubv.UT3Tangent(B, (V[0], V[1][..., :-1]))


class TestVectorSpace(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def _v(self, stack_shape=(), K=()):
        x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=stack_shape)
        B, V = _uniform_frame(x)
        if K:
            V = _K_coordinates(B, K)
        return ubv.UT3Tangent(B, V)

    def test_add_sub_scale_neg(self):
        for stack_shape, K in [((), ()), ((2,), ()), ((), (3,)), ((2,), (3,))]:
            with self.subTest(stack_shape=stack_shape, K=K):
                v = self._v(stack_shape, K)
                self.assertTrue((2.0 * v - v).allclose(v).all())
                self.assertTrue((v + v).allclose(2.0 * v).all())
                self.assertTrue((-v).allclose(v * (-1.0)).all())
                self.assertTrue((v * 3.0).allclose(3.0 * v).all())   # __rmul__

    def test_add_requires_same_frame(self):
        x1 = t3.TuckerTensorTrain.randn(*_STRUCT)
        B, V = _uniform_frame(x1)
        v = ubv.UT3Tangent(B, V)
        # a DIFFERENT frame with the SAME masks/shape (perturb the supercores, keep masks) -> frames differ.
        B2 = ubv.UT3Frame(B.down_tucker_supercore + 0.1, B.up_tt_supercore + 0.1,
                          B.left_tt_supercore + 0.1, B.right_tt_supercore + 0.1, B.shape, B.masks)
        v2 = ubv.UT3Tangent(B2, tuple(c.copy() for c in V))
        with self.assertRaises(ValueError):
            v + v2
        with safety.unsafe():                                 # numerical check skipped -> no raise
            _ = v + v2

    def test_same_frame_ignores_padding(self):
        # review H5-5: the same-frame guard compares REAL (masked) content only -- two frames identical
        # up to don't-care padding are the same frame, so tangent arithmetic between them works.
        import t3toolbox.backend.algebra.ufv_masking as ufv_masking
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        B, V = _uniform_frame(x)
        ones = tuple(np.ones_like(c) for c in B.data[:4])
        ind = ufv_masking.ufv_apply_frame_masks(ones, B.shape, B.masks.data)   # 1 on real slots, 0 on pad
        garbage = tuple(c * i + 999.0 * (1.0 - i) for c, i in zip(B.data[:4], ind))
        B2 = ubv.UT3Frame(*garbage, B.shape, B.masks)
        v = ubv.UT3Tangent(B, V)
        v2 = ubv.UT3Tangent(B2, tuple(c.copy() for c in V))
        w = v + v2                                            # same real content -> same frame -> no raise
        self.assertTrue(w.allclose(2.0 * v).all())
        s = ubv.UT3Tangent.stack_tangents([v, v2])           # stack_tangents guard masked too
        self.assertEqual(s.tangent_stack_shape, (2,))

    def test_add_requires_same_stack(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        B, V = _uniform_frame(x)
        v = ubv.UT3Tangent(B, V)
        vK = ubv.UT3Tangent(B, _K_coordinates(B, (2,)))
        with self.assertRaises(ValueError):
            v + vK

    def test_add_requires_same_masks(self):
        # tangents at bases of DIFFERENT rank -> different masks (structural) -> raises (even unsafe).
        xa = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        xb = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 2, 2), (1, 2, 1, 1))
        va = ubv.UT3Tangent(*_uniform_frame(xa))
        vb = ubv.UT3Tangent(*_uniform_frame(xb))
        with self.assertRaises(ValueError):
            va + vb
        with self.assertRaises(ValueError), safety.unsafe():   # structural -> raises even unsafe
            va + vb


class TestCoordinateMetricVsRagged(unittest.TestCase):
    """The equivalence contract: uniform corewise inner/norm/dim == ragged on the real (masked) content."""
    def setUp(self):
        np.random.seed(0)

    def _pair(self, stack_shape=()):
        """A random ragged tangent (not gauged) and the same coordinates packed: one vector in both layers."""
        x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=stack_shape)
        rv = t3m.MANIFOLD.randn(bvf.t3_orthogonal_representations(x).frame, entrywise=True)
        return ubv.UT3Tangent.from_t3tangent(rv), rv

    def test_corewise_norm_matches_ragged(self):
        for stack_shape in [(), (2,)]:
            with self.subTest(stack_shape=stack_shape):
                uv, rv = self._pair(stack_shape)
                self.assertTrue(np.allclose(np.asarray(uv.coordinate_norm()),
                                            np.asarray(rv.coordinate_norm()), rtol=1e-12))

    def test_corewise_inner_matches_ragged(self):
        uv, rv = self._pair((2,))
        rw = t3m.MANIFOLD.randn(rv.frame, entrywise=True)                    # another vector at the same frame
        uw = ubv.UT3Tangent(uv.frame, ubv.UT3Tangent.from_t3tangent(rw).coordinates)
        self.assertTrue(np.allclose(np.asarray(uv.coordinate_dot(uw)), np.asarray(rv.coordinate_dot(rw)),
                                    rtol=1e-12))

    def test_normalized_unit_norm(self):
        for stack_shape in [(), (2,)]:
            with self.subTest(stack_shape=stack_shape):
                uv, _ = self._pair(stack_shape)
                self.assertTrue(np.allclose(np.asarray(t3m.MANIFOLD.norm(uv.normalized())), 1.0))   # the tensor's norm

    def test_coordinate_norm_ignores_garbage_padding(self):
        # the uniform layer is a faster ragged: garbage in the masked-out padding must not affect the norm.
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        B, V = _uniform_frame(x)
        clean = float(ubv.UT3Tangent(B, V).coordinate_norm())
        # clean real content (padding zeroed), then garbage ONLY in the padding
        real_only = tuple(np.where(r, c, 0.0) for c, r in zip(V, _real_slots(B, V)))
        corrupt = _corrupt_coordinates(B, real_only, 100.0)
        self.assertTrue(np.allclose(float(ubv.UT3Tangent(B, corrupt).coordinate_norm()), clean))

    def test_ufv_corewise_inner_backend_entry_point(self):
        # The raw-tuple backend twin `utv_corewise_inner` (which `coordinate_dot` delegates to) is a
        # first-class capability for raw-.data users; pin it directly for the unstacked (n_stack=0 scalar)
        # and frame-stacked (n_stack=1, keeps C) cases against the frontend delegate.
        for stack_shape in [(), (2,)]:
            with self.subTest(stack_shape=stack_shape):
                uv, _ = self._pair(stack_shape)
                back = np.asarray(utv_operations.utv_corewise_inner(
                    uv.coordinates, uv.coordinates, uv.frame.shape, uv._coordinate_masks, len(stack_shape)))
                front = np.asarray(uv.coordinate_dot(uv))
                self.assertEqual(back.shape, front.shape)          # () unstacked, (2,) frame-stacked
                self.assertTrue(np.allclose(back, front))

    def test_ufv_corewise_inner_garbage_robust(self):
        # Raw-tuple garbage-robustness: the backend masks internally, so big finite garbage in the
        # masked-out padding leaves the coordinate dot unchanged (never summed).
        uv, _ = self._pair()
        vd, shape, masks = uv.coordinates, uv.frame.shape, uv._coordinate_masks
        clean = float(utv_operations.utv_corewise_inner(vd, vd, shape, masks, 0))
        real_only = tuple(np.where(r, c, 0.0) for c, r in zip(uv.coordinates, _real_slots(uv.frame, uv.coordinates)))
        garb = _corrupt_coordinates(uv.frame, real_only, 1e6)
        self.assertTrue(np.allclose(float(utv_operations.utv_corewise_inner(garb, vd, shape, masks, 0)), clean))


class TestCheckersAndDimension(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_is_orthogonal_matches_frame(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=(2,))
        B, V = _uniform_frame(x)
        v = ubv.UT3Tangent(B, V)
        self.assertTrue(np.array_equal(np.asarray(v.frame.is_orthogonal()), np.asarray(B.is_orthogonal())))
        self.assertTrue(v.frame.is_orthogonal().all())

    def test_minimal_rank_checkers_delegate(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        B, V = _uniform_frame(x)
        v = ubv.UT3Tangent(B, V)
        self.assertEqual(bool(v.frame.has_minimal_ranks()), bool(B.has_minimal_ranks()))
        self.assertEqual(bool(v.frame.has_numerically_minimal_ranks()), bool(B.has_numerically_minimal_ranks()))

    def test_tangent_space_dimension_unstacked_int_matches_ragged(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        v = ubv.UT3Tangent(*_uniform_frame(x))
        _p = bvf.t3_orthogonal_representations(x)
        rb, rv = _p.frame, _p.centers
        d = v.frame.tangent_space_dimension()
        self.assertIsInstance(d, int)
        self.assertEqual(d, _ragged_dim(bvf.T3Tangent(rb, rv)))

    def test_tangent_space_dimension_stacked_array(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=(2,))
        v = ubv.UT3Tangent(*_uniform_frame(x))
        d = v.frame.tangent_space_dimension()
        self.assertEqual(np.asarray(d).shape, (2,))
        # each base point has the same structure here, so the per-element dims agree with the ragged dim.
        _p = bvf.t3_orthogonal_representations(x)
        rb, rv = _p.frame, _p.centers
        # ragged stacked dim is a single int (shared ranks); compare every uniform element to it.
        self.assertTrue(np.all(np.asarray(d) == _ragged_dim(bvf.T3Tangent(rb, rv))))

    def test_dimension_shared_with_K_is_frame_stack_shaped(self):
        # K vectors share the frame -> the tangent-space dimension is per base point (shape C), not K+C.
        x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=(2,))
        B, _ = _uniform_frame(x)
        v = ubv.UT3Tangent(B, _K_coordinates(B, (3,)))        # stack K+C=(3,2)
        self.assertEqual(np.asarray(v.frame.tangent_space_dimension()).shape, (2,))   # == frame stack C


class TestReverseAndDtype(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_reverse_reverses_both(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        B, V = _uniform_frame(x)
        v = ubv.UT3Tangent(B, V)
        r = v.reverse()
        self.assertEqual(r.shape, (6, 5, 4))
        # reversing twice is identity (on the real content)
        self.assertTrue(r.reverse().allclose(v).all())

    def test_copy_is_independent(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        v = ubv.UT3Tangent(*_uniform_frame(x))
        c = v.copy()
        self.assertTrue(c.allclose(v).all())
        self.assertIsNot(c.frame.down_tucker_supercore, v.frame.down_tucker_supercore)

    @unittest.skipUnless(HAS_JAX, "jax not installed")
    def test_to_jax_to_numpy_roundtrip(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        v = ubv.UT3Tangent(*_uniform_frame(x))
        vj = v.to_jax()
        self.assertTrue(vj.contains_jax)
        vn = vj.to_numpy()
        self.assertFalse(vn.contains_jax)
        # jax defaults to float32, so the round-trip is float32-precise: the recovered frame differs from
        # the float64 original by ~1e-7, which (correctly) trips the strict same-frame guard. Skip it
        # (unsafe) and compare the values loosely -- the point here is the dtype round-trip, not the metric.
        with safety.unsafe():
            self.assertTrue(vn.allclose(v, rtol=1e-5).all())


class TestConstructors(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_zeros_is_additive_identity(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        B, V = _uniform_frame(x)
        v = ubv.UT3Tangent(B, V)
        z = ubv.UT3Tangent.zeros(B)
        self.assertTrue((v + z).allclose(v).all())
        self.assertTrue(np.allclose(float(z.coordinate_norm()), 0.0))

    def test_zeros_K_stack_masks_match_frame(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=(2,))
        B, _ = _uniform_frame(x)
        z = ubv.UT3Tangent.zeros(B, tangent_stack_shape=(3,))
        self.assertEqual(z.stack_shape, (3, 2))
        self.assertEqual(z.tangent_stack_shape, (3,))          # validated against the frame at construction
        self.assertTrue(np.allclose(np.asarray(z.coordinate_norm()), 0.0))

    def test_zeros_like(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        B, _ = _uniform_frame(x)
        v = ubv.UT3Tangent(B, _K_coordinates(B, (3,)))
        z = ubv.UT3Tangent.zeros_like(v)
        self.assertEqual(z.stack_shape, v.stack_shape)
        self.assertTrue(np.allclose(np.asarray(z.coordinate_norm()), 0.0))

    def test_unit_is_nonzero_single_entry(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        B, _ = _uniform_frame(x)
        u = ubv.UT3Tangent.unit(B, (False, 0, (0, 0)))        # one tucker-coordinate entry
        self.assertGreater(float(u.coordinate_norm()), 0.0)


@unittest.skipUnless(HAS_JAX, "jax not installed")
class TestPytree(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_flatten_unflatten_roundtrip(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        v = ubv.UT3Tangent(*_uniform_frame(x)).to_jax()
        leaves, treedef = jax.tree_util.tree_flatten(v)
        v2 = jax.tree_util.tree_unflatten(treedef, leaves)
        self.assertTrue(all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in
                            zip(v2.frame.supercores + v2.coordinates, v.frame.supercores + v.coordinates)))
        self.assertIs(v2.frame.masks, v.frame.masks)

    def test_jit_identity_keeps_masks_concrete(self):
        # the frame flows as a traced leaf; the masks ride as static aux -> a jitted identity round-trips.
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        v = ubv.UT3Tangent(*_uniform_frame(x)).to_jax()
        out = jax.jit(lambda t: t * 2.0)(v)
        want = (v * 2.0)
        self.assertTrue(all(np.allclose(np.asarray(a), np.asarray(b)) for a, b in zip(out.coordinates, want.coordinates)))
        self.assertIs(out.frame.masks, v.frame.masks)

    def test_jit_corewise_norm(self):
        # the xnp reduction path under a trace: a stray np.* on a tracer would raise. Masks stay host.
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        v = ubv.UT3Tangent(*_uniform_frame(x)).to_jax()
        n = jax.jit(lambda t: t.coordinate_norm())(v)
        self.assertGreater(float(n), 0.0)


class TestStackUnstack(unittest.TestCase):
    """3b-1b: the tangent stack/unstack conversions (tree <-> stacked tangent) + sum_tangents over K."""
    def setUp(self):
        np.random.seed(0)

    def _v(self, stack_shape=(), K=()):
        x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=stack_shape)
        B, V = _uniform_frame(x)
        return ubv.UT3Tangent(B, _K_coordinates(B, K) if K else V)

    # ------- tangent (K) stack -------
    def test_unstack_stack_tangents_roundtrip(self):
        v = self._v(K=(3,))
        leaves = v.unstack_tangents()
        self.assertEqual(len(leaves), 3)
        self.assertTrue(all(t.tangent_stack_shape == () and t.frame_stack_shape == () for t in leaves))
        self.assertTrue(all(t.frame is v.frame for t in leaves))            # one shared frame across K
        self.assertTrue(ubv.UT3Tangent.stack_tangents(leaves).allclose(v).all())

    def test_unstack_stack_tangents_over_frame_stack(self):
        v = self._v(stack_shape=(2,), K=(3,))                               # K+C = (3, 2)
        leaves = v.unstack_tangents()                                       # peel K=3, each leaf frame_stack=(2,)
        self.assertEqual(len(leaves), 3)
        self.assertTrue(all(t.frame_stack_shape == (2,) and t.tangent_stack_shape == () for t in leaves))
        self.assertTrue(ubv.UT3Tangent.stack_tangents(leaves).allclose(v).all())

    def test_stack_tangents_requires_same_frame(self):
        v = self._v(K=())
        B2 = ubv.UT3Frame(v.frame.down_tucker_supercore + 0.1, v.frame.up_tt_supercore + 0.1,
                          v.frame.left_tt_supercore + 0.1, v.frame.right_tt_supercore + 0.1,
                          v.frame.shape, v.frame.masks)
        v2 = ubv.UT3Tangent(B2, tuple(c.copy() for c in v.coordinates))
        with self.assertRaises(ValueError):
            ubv.UT3Tangent.stack_tangents((v, v2))
        with safety.unsafe():                                              # numerical check skipped
            self.assertEqual(ubv.UT3Tangent.stack_tangents((v, v2)).tangent_stack_shape, (2,))

    # ------- frame (C) stack -------
    def test_unstack_stack_frame_roundtrip(self):
        v = self._v(stack_shape=(2,), K=(3,))
        leaves = v.unstack_frame()                                          # peel C=2, each leaf tangent_stack=(3,)
        self.assertEqual(len(leaves), 2)
        self.assertTrue(all(t.frame_stack_shape == () and t.tangent_stack_shape == (3,) for t in leaves))
        self.assertTrue(ubv.UT3Tangent.stack_frame(leaves).allclose(v).all())

    def test_stack_frame_requires_matching_padded_dims_and_K(self):
        a = self._v(stack_shape=(), K=())
        # different tangent stack K -> reject
        b = self._v(stack_shape=(), K=(2,))
        with self.assertRaises(ValueError):
            ubv.UT3Tangent.stack_frame((a, b))

    # ------- varying ranks across C (the rank-sweep use case) -------
    def test_stack_frame_varying_C_ranks(self):
        us, rs = _hetero_tangents()
        stacked = ubv.UT3Tangent.stack_frame(us)                          # different frame ranks in one C batch
        self.assertEqual(stacked.frame_stack_shape, (2,))
        # per-element tangent-space dims differ and match the per-model ragged dims
        dims = np.asarray(stacked.frame.tangent_space_dimension())
        self.assertEqual(dims.shape, (2,))
        self.assertEqual(list(dims), [_ragged_dim(rs[0]), _ragged_dim(rs[1])])
        self.assertNotEqual(dims[0], dims[1])                              # genuinely varying
        # unstack recovers each model
        back = stacked.unstack_frame()
        self.assertTrue(back[0].allclose(us[0]).all() and back[1].allclose(us[1]).all())

    def test_varying_C_corewise_norm_per_element_vs_ragged(self):
        us, rs = _hetero_tangents()
        stacked = ubv.UT3Tangent.stack_frame(us)
        un = np.asarray(stacked.coordinate_norm())
        self.assertTrue(np.allclose(un, [float(rs[0].coordinate_norm()), float(rs[1].coordinate_norm())]))

    # ------- K-stack equivalence vs the ragged T3Tangent (the deferred 3b-1a check) -------
    def test_K_stack_equivalence_vs_ragged(self):
        v = self._v(K=(3,))
        un = np.asarray(v.coordinate_norm())                                 # per-K uniform norms
        for k, leaf in enumerate(v.unstack_tangents()):
            rt = leaf.to_t3tangent()
            self.assertTrue(np.allclose(float(un[k]), float(rt.coordinate_norm())))

    # ------- sum over K -------
    def test_sum_tangents_all(self):
        v = self._v(K=(3,))
        leaves = v.unstack_tangents()
        summed = v.sum_tangents()
        self.assertEqual(summed.stack_shape, ())
        self.assertTrue(summed.allclose(leaves[0] + leaves[1] + leaves[2]).all())

    def test_sum_tangents_single_axis(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        B, _ = _uniform_frame(x)
        v = ubv.UT3Tangent(B, _K_coordinates(B, (2, 3)))                   # K = (2, 3)
        s = v.sum_tangents(axis=0)                                         # sum the outer K axis -> K=(3,)
        self.assertEqual(s.tangent_stack_shape, (3,))
        # cross-check against an explicit sum over that axis of the masked supercores
        tkv = np.asarray(ufv_masking.ufv_apply_coordinates_masks(v.coordinates, v.frame.shape, v._coordinate_masks)[0]).sum(axis=1)
        self.assertTrue(np.allclose(np.asarray(ufv_masking.ufv_apply_coordinates_masks(s.coordinates, s.frame.shape, s._coordinate_masks)[0]), tkv))

    @unittest.skipUnless(HAS_JAX, "jax not installed")
    def test_stack_frame_jax_supercores_host_masks(self):
        us, _ = _hetero_tangents()
        stacked = ubv.UT3Tangent.stack_frame([t.to_jax() for t in us])
        import t3toolbox.backend.base.common as common
        self.assertTrue(stacked.contains_jax)
        self.assertTrue(all(common.is_jax_ndarray(sc) for sc in stacked.coordinates + stacked.frame.supercores))
        self.assertTrue(all(common.is_numpy_ndarray(m) for m in stacked.frame.masks.data))


def _flatten(tree, cls):
    """The leaves of a nested tuple of objects of class ``cls``, row-major."""
    return [tree] if isinstance(tree, cls) else [leaf for sub in tree for leaf in _flatten(sub, cls)]


def _point_leaves(p):
    """The unstacked base points of ``p``, row-major over its stack C."""
    return [p] if not p.stack_shape else _flatten(p.unstack(), ubv.UT3BasePoint)


def _full_unstack(v):
    """Fully unstack a UT3Tangent into a FLAT list of single-element (unstacked) tangents, K-major then C.

    Handles multi-axis stacks: `unstack_tangents` / `unstack_frame` return a NESTED tree for a multi-axis
    stack, so flatten it (row-major, matching `reshape(d, -1)` order) before recursing."""
    if not v.stack_shape:
        return [v]
    sub = v.unstack_tangents() if v.tangent_stack_shape else v.unstack_frame()
    out = []
    for leaf in ubv._flatten_leaves(sub, ubv.UT3Tangent):        # flatten the (possibly nested) tree, row-major
        out.extend(_full_unstack(leaf))
    return out


def _ragged_points(x, v):
    """The ragged base point of each leaf of ``_full_unstack(v)``: ``x`` has the frame stack C only, so the leaf
    ``i`` (K-major, then C) is at the point ``i % size(C)``."""
    pts = [leaf.to_t3basepoint() for leaf in _point_leaves(x)]
    return [pts[i % len(pts)] for i in range(len(_full_unstack(v)))]


def _ragged_dense(leaf, shift, rx=None):  # leaf: an unstacked UT3Tangent -> ragged dense ground truth
    rt = leaf.to_t3tangent()
    return (rx.as_tangent() + rt if shift else rt).to_dense()


class TestDoubledRankToDense(unittest.TestCase):
    """3b-2: the doubled-rank keystone -- UT3Tangent.to_ut3 / to_dense verified per stack element against
    the ragged T3Tangent.to_dense (the equivalence contract), across structures / stacks / shift modes. The shifted
    tensor ``x + v`` is ``(x.as_tangent() + v).to_dense()``."""
    def setUp(self):
        np.random.seed(0)

    def _check(self, x, v, shift):
        dense = np.asarray((_shifted(x, v) if shift else v).to_dense())     # stack (K+C) + (N..)
        flat = _full_unstack(v)
        rpoints = _ragged_points(x, v)
        dflat = dense.reshape((-1,) + dense.shape[len(v.stack_shape):])
        for i, leaf in enumerate(flat):
            o = _ragged_dense(leaf, shift, rpoints[i])
            self.assertLess(float(np.linalg.norm(dflat[i] - o)) / (float(np.linalg.norm(o)) + 1e-30), 1e-10)

    def test_structures_and_stacks(self):
        structs = [((4, 5, 6), (2, 3, 2), (1, 2, 2, 1)),                    # d=3
                   ((4, 5), (2, 3), (1, 2, 1)),                             # d=2
                   ((4, 5, 6, 7), (2, 3, 2, 3), (1, 2, 3, 2, 1))]           # d=4, rL != rR per bond
        for s in structs:
            p = _uniform_point(t3.TuckerTensorTrain.randn(*s))
            for shift in (False, True):
                with self.subTest(s=s, shift=shift):
                    self._check(p, ubv.UT3Tangent(p.frame, p.centers), shift)

    def test_frame_and_tangent_stacks(self):
        # all of _CONFIGS: C / K / K+C / forced-pad / multi-axis C / multi-axis K (D, E)
        for ss, K, fp in _CONFIGS:
            x, v = _make_point_tangent(ss, K, fp)
            for shift in (False, True):
                with self.subTest(ss=ss, K=K, fp=fp, shift=shift):
                    self._check(x, v, shift)

    def test_varying_C_ranks(self):
        ps, us, _, _ = _hetero_points()
        x, v = ubv.UT3BasePoint.stack(ps), ubv.UT3Tangent.stack_frame(us)   # different ranks across C
        for shift in (False, True):
            with self.subTest(shift=shift):
                self._check(x, v, shift)

    def test_to_ut3_is_doubled_uniform_t3(self):
        B, V = _uniform_frame(t3.TuckerTensorTrain.randn(*_STRUCT))
        du = ubv.UT3Tangent(B, V).to_ut3()
        self.assertIsInstance(du, ut3.UniformTuckerTensorTrain)
        self.assertEqual(du.n, B.nD + B.nU)                                # doubled Tucker padding
        self.assertEqual(du.r, B.rL + B.rR)                                # doubled TT bond padding
        # honest masks (eqs 50-53): doubled Tucker rank = down + up; TT bonds = left + right INTERIOR, but
        # the two boundary bonds stay rank 1 (the global "1" is in one block; the free block has rank 0).
        lr, rr = np.asarray(B.left_ranks), np.asarray(B.right_ranks)       # (d+1,)
        expected_tt = lr + rr
        expected_tt[0] = lr[0]; expected_tt[-1] = rr[-1]                   # boundaries: free block has no rank
        self.assertTrue(np.array_equal(np.asarray(du.tt_ranks), expected_tt))
        self.assertTrue(np.array_equal(np.asarray(du.tucker_ranks),
                                       np.asarray(B.down_ranks) + np.asarray(B.up_ranks)))

    def test_one_mode(self):
        """``d = 1``: a tangent's tensor is ``H`` over ``D`` plus ``U`` over ``V``, and the retraction is the best
        approximation of rank ``n`` of the point plus the tangent, mode against the two legs together; per element of a
        stack, on legs of any size."""
        for (n, r) in ((2, (1, 1)), (2, (2, 3)), (3, (3, 1)), (5, (1, 1))):
            for C in ((), (4,)):
                with self.subTest(n=n, r=r, C=C):
                    x = t3.TuckerTensorTrain.randn((9,), (n,), r, stack_shape=C)
                    p = t3m.MANIFOLD.base_point(x)
                    v = t3m.MANIFOLD.randn(p.frame)
                    (D,), (U,), _, _ = p.frame.data
                    (V,), (H,) = v.coordinates
                    dense = np.einsum('...anb,...ni->...aib', H, D) + np.einsum('...anb,...ni->...aib', U, V)
                    up, uv = ubv.UT3BasePoint.from_t3basepoint(p), ubv.UT3Tangent.from_t3tangent(v)
                    np.testing.assert_allclose(dense_at_slots(uv, 'open', 'open'), dense, atol=1e-12)
                    y = t3m.MANIFOLD.retract(up, uv)
                    A = np.moveaxis(x.to_dense('open', 'open') + dense, -2, -3)                # C + (N, r0, r1)
                    L, s, Rt = np.linalg.svd(A.reshape(C + (9, -1)), full_matrices=False)
                    k = p.frame.down_ranks[0]
                    best = np.einsum('...ik,...k,...kj->...ij', L[..., :k], s[..., :k], Rt[..., :k, :]).reshape(A.shape)
                    np.testing.assert_allclose(dense_at_slots(y, 'open', 'open'), np.moveaxis(best, -3, -2), atol=1e-10)

    def test_the_zero_tensor(self):
        """A point whose every Tucker rank, or every TT rank, is 0: padded to width 1 by default, and the operations of
        a point run on it. The tangent space at the zero tensor of rank 0 is the zero space."""
        y = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 2, 2), (1, 2, 2, 1))
        for n, r in (((0, 0, 0), (1, 0, 0, 1)), ((0, 0, 0), (1, 1, 1, 1)), ((2, 2, 2), (0, 0, 0, 0))):
            with self.subTest(n=n, r=r):
                x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((4, 5, 6), n, r))
                self.assertGreater(min(x.n, x.r), 0)
                small = x.t3svd()[0]
                self.assertEqual(np.max(small.tucker_ranks), 0)
                self.assertEqual(np.max(np.abs(small.to_dense())), 0.0)
                p = t3m.MANIFOLD.base_point(x)
                self.assertEqual(np.max(p.frame.tangent_space_dimension()), 0)
                v = t3m.MANIFOLD.randn(p.frame)
                self.assertEqual(np.max(np.abs(t3m.MANIFOLD.retract(p, v).to_dense())), 0.0)
        zeros = ut3.UniformTuckerTensorTrain.zeros((4, 5, 6), (0, 0, 0), (1, 0, 0, 1))
        self.assertEqual((zeros.n, zeros.r), (1, 1))
        uy = ut3.UniformTuckerTensorTrain.from_t3(y)
        np.testing.assert_allclose(zeros.direct_sum(uy).t3svd()[0].to_dense(), y.to_dense(), atol=1e-12)

    @unittest.skipUnless(HAS_JAX, "jax not installed")
    def test_jit_to_dense(self):
        # the doubled build + dense under a trace: supercores flow through xnp, masks stay host constants.
        B, V = _uniform_frame(t3.TuckerTensorTrain.randn(*_STRUCT))
        v = ubv.UT3Tangent(B, V).to_jax()
        dense = jax.jit(lambda t: t.to_dense())(v)
        self.assertTrue(np.allclose(np.asarray(dense), np.asarray(v.to_numpy().to_dense()), atol=1e-5))


def _wrap_ut3(data):
    return ut3.UniformTuckerTensorTrain(data[0], data[1], data[2], ut3.UT3Masks(*data[3]))


class TestExactMasks(unittest.TestCase):
    """3b-4c (B): assert EXACT output masks (not just dense), so a too-permissive mask (phantom rank) is
    caught -- the bug class our dense-on-clean-padding tests are blind to. Expected masks are derived
    independently (frame ranks + the block rule), so the comparison is non-circular."""
    def setUp(self):
        np.random.seed(0)
        import t3toolbox.backend.algebra.utv_operations as utv_operations
        self.utv_operations = utv_operations

    def test_doubled_masks(self):
        for ss, K, fp in _CONFIGS:
            v = _make_tangent(ss, K, fp)
            du = v.to_ut3()
            exp_tk, exp_tt = _expected_doubled_masks(v.frame)
            with self.subTest(ss=ss, K=K, fp=fp):
                self.assertTrue(np.array_equal(du.masks.tucker_edge_mask, _bc_over_K(exp_tk, K)))
                self.assertTrue(np.array_equal(du.masks.tt_edge_mask, _bc_over_K(exp_tt, K)))

    def test_retract_masks_are_prefix(self):
        # the retracted ranks can drop BELOW the frame ranks (frame+tangent may have lower rank -- matches
        # ragged), so the ground truth is the ragged retract's ranks, checked per element in TestRetract.
        # Here we only assert the masks are canonical (prefix), which a garbage/non-prefix mask would fail.
        for ss, K, fp in _CONFIGS:
            x, v = _make_point_tangent(ss, K, fp)
            ru = _wrap_ut3(retracted(v.frame.data, x.centers, v.coordinates))
            with self.subTest(ss=ss, K=K, fp=fp):
                self.assertTrue(_is_prefix(ru.masks.tucker_edge_mask))
                self.assertTrue(_is_prefix(ru.masks.tt_edge_mask))

    def test_gauge_preserves_masks(self):
        for which in ('utv_orthogonal_gauge_projection', 'utv_oblique_gauge_projection'):
            for ss, K, fp in _CONFIGS:
                v = _make_tangent(ss, K, fp)
                gd = getattr(self.utv_operations, which)(v.frame.supercores, v.coordinates, v.frame.shape, v.frame.masks.data)
                with self.subTest(which=which, ss=ss, K=K, fp=fp):
                    # gauge stays at the frame: bare coordinates of the same shapes, read through its masks
                    self.assertEqual([np.shape(a) for a in gd], [np.shape(a) for a in v.coordinates])

    def test_project_masks_are_gauge_masks(self):
        for ss, _K, fp in [c for c in _CONFIGS if not c[1]]:                    # project is C-only (no K)
            B, _ = _frame(t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=ss), force_pad=fp)
            xu = (ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=ss), **_PAD_T3)
                  if fp else ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=ss)))
            pv = self.utv_operations.utv_project_ut3_onto_tangent_space(B.supercores, xu.supercores, B.shape, B.masks.data, xu.masks.data)
            with self.subTest(ss=ss, fp=fp):
                self.assertEqual([np.shape(a) for a in pv], [np.shape(a) for a in ubv.UT3Tangent.zeros(B).coordinates])

    def test_stack_unstack_preserves_masks(self):
        # full unstack then restack: the masks must round-trip exactly (array-level, not just dense)
        v = _make_tangent((2,), (3,))
        for leaf in _full_unstack(v):
            back = ubv.UT3Tangent.from_t3tangent(leaf.to_t3tangent())
            self.assertEqual(back.frame.masks, leaf.frame.masks)
        # varying-C stack_frame preserves each element's (different) masks
        us, _ = _hetero_tangents()
        stacked = ubv.UT3Tangent.stack_frame(us)
        for i, leaf in enumerate(stacked.unstack_frame()):
            self.assertEqual(leaf.frame.masks, us[i].frame.masks)

    def test_doubled_masks_varying_C(self):
        us, _ = _hetero_tangents()
        v = ubv.UT3Tangent.stack_frame(us)
        exp_tk, exp_tt = _expected_doubled_masks(v.frame)
        du = v.to_ut3()
        self.assertTrue(np.array_equal(du.masks.tucker_edge_mask, exp_tk))
        self.assertTrue(np.array_equal(du.masks.tt_edge_mask, exp_tt))


class TestGarbageInputRobustness(unittest.TestCase):
    """3b-4c (A): garbage in the masked-out padding is don't-care -- a correct (mask-once / tight-output-
    mask) op must give the IDENTICAL result on a garbage-padded input as on a clean one. Catches ops that
    read raw padding, and (for utv_to_ut3, which builds from raw supercores) a too-permissive output
    mask that leaks the garbage."""
    def setUp(self):
        np.random.seed(0)
        import t3toolbox.backend.algebra.utv_operations as utv_operations
        self.utv_operations = utv_operations

    def test_tangent_to_ut3(self):
        for ss, K, fp in _CONFIGS:
            x, v = _make_point_tangent(ss, K, fp)
            xc = _corrupt(x)
            vc = ubv.UT3Tangent(xc.frame, _corrupt_coordinates(xc.frame, v.coordinates))
            for shift in (False, True):
                clean = np.asarray((_shifted(x, v) if shift else v).to_dense())
                dirty = np.asarray((_shifted(xc, vc) if shift else vc).to_dense())
                with self.subTest(ss=ss, K=K, fp=fp, shift=shift):
                    self.assertTrue(np.allclose(clean, dirty, atol=1e-9))

    def test_retract(self):
        for ss, K, fp in _CONFIGS:
            x, v = _make_point_tangent(ss, K, fp)
            clean = np.asarray(_wrap_ut3(retracted(
                v.frame.data, x.centers, v.coordinates)).to_dense())
            xc = _corrupt(x)
            vc = _corrupt_coordinates(xc.frame, v.coordinates)
            dirty = np.asarray(_wrap_ut3(retracted(xc.frame.data, xc.centers, vc)).to_dense())
            with self.subTest(ss=ss, K=K, fp=fp):
                self.assertTrue(np.allclose(clean, dirty, atol=1e-9))

    def test_gauge(self):
        for which in ('utv_orthogonal_gauge_projection', 'utv_oblique_gauge_projection'):
            for ss, K, fp in _CONFIGS:
                v = _make_tangent(ss, K, fp)
                vc = _corrupt(v)
                proj = getattr(self.utv_operations, which)
                clean = np.asarray(ubv.UT3Tangent(v.frame, proj(v.frame.supercores, v.coordinates, v.frame.shape, v.frame.masks.data)).to_dense())
                dirty = np.asarray(ubv.UT3Tangent(
                    v.frame, proj(vc.frame.supercores, vc.coordinates, vc.frame.shape, vc.frame.masks.data)).to_dense())
                with self.subTest(which=which, ss=ss, K=K, fp=fp):
                    self.assertTrue(np.allclose(clean, dirty, atol=1e-9))

    def test_gauge_residual(self):
        for ss, K, fp in _CONFIGS:
            v = _make_tangent(ss, K, fp)
            vc = _corrupt(v)
            clean = np.asarray(self.utv_operations.utv_gauge_residual(v.frame.supercores, v.coordinates, v.frame.shape, v.frame.masks.data))
            dirty = np.asarray(self.utv_operations.utv_gauge_residual(vc.frame.supercores, vc.coordinates, vc.frame.shape, vc.frame.masks.data))
            with self.subTest(ss=ss, K=K, fp=fp):
                self.assertTrue(np.allclose(clean, dirty, atol=1e-9))

    def test_project(self):
        for ss, _K, fp in [c for c in _CONFIGS if not c[1]]:                    # project is C-only
            B, _ = _frame(t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=ss), force_pad=fp)
            xt = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=ss)
            xu = ut3.UniformTuckerTensorTrain.from_t3(xt, **_PAD_T3) if fp else ut3.UniformTuckerTensorTrain.from_t3(xt)
            clean = np.asarray(ubv.UT3Tangent(B, self.utv_operations.utv_project_ut3_onto_tangent_space(B.supercores, xu.supercores, B.shape, B.masks.data, xu.masks.data)[:2]).to_dense())
            Bc = _corrupt(B)
            dirty = np.asarray(ubv.UT3Tangent(Bc, self.utv_operations.utv_project_ut3_onto_tangent_space(Bc.supercores, _corrupt(xu).supercores, Bc.shape, Bc.masks.data, xu.masks.data)[:2]).to_dense())
            with self.subTest(ss=ss, fp=fp):
                self.assertTrue(np.allclose(clean, dirty, atol=1e-9))

    def test_metric_and_gauge_methods(self):
        # the frontend's own reductions and the geometry's metric, on a junk-padded tangent at a junk-padded frame
        for ss, K, fp in _CONFIGS:
            v = _make_tangent(ss, K, fp)
            vc = _corrupt(v)
            M = t3m.MANIFOLD
            with self.subTest(ss=ss, K=K, fp=fp):
                self.assertTrue(np.allclose(M.norm(vc), M.norm(v), rtol=1e-9, atol=0.0))
                self.assertTrue(np.allclose(M.inner(vc, vc), M.inner(v, v), rtol=1e-9, atol=0.0))
                self.assertTrue(np.allclose(vc.coordinate_norm(), v.coordinate_norm(), rtol=1e-12, atol=0.0))
                self.assertTrue(np.allclose(vc.gauge_residual(), v.gauge_residual(), atol=1e-9))
                self.assertTrue(bool(np.all(vc.gauged().is_gauged())))


class TestRetract(unittest.TestCase):
    """3b-2: backend retract (shifted doubled-rank -> mask-truncated T3-SVD back to the frame ranks),
    verified per stack element against the ragged tv_operations.tv_retract."""
    def setUp(self):
        np.random.seed(0)
        import t3toolbox.backend.algebra.utv_operations as utv_operations
        import t3toolbox.backend.algebra.tv_operations as tops
        self.utv_operations, self.tops = utv_operations, tops

    def _check(self, x, v):
        ru = _wrap_ut3(retracted(v.frame.data, x.centers, v.coordinates))
        self.assertEqual((ru.n, ru.r), (v.frame.nD, max(v.frame.rL, v.frame.rR)))    # the frame's padded widths
        self.assertTrue(_is_prefix(ru.masks.tucker_edge_mask) and _is_prefix(ru.masks.tt_edge_mask))  # canonical
        dense = np.asarray(ru.to_dense())
        flat = _full_unstack(v)
        rpoints = _ragged_points(x, v)
        dflat = dense.reshape((-1,) + dense.shape[len(v.stack_shape):])
        # per-element ranks, K-major-then-C (matches _full_unstack); ground truth = the ragged retract
        utk = np.asarray(ru.tucker_ranks).reshape(ru.d, -1)
        utt = np.asarray(ru.tt_ranks).reshape(ru.d + 1, -1)
        for i, leaf in enumerate(flat):
            rt = leaf.to_t3tangent()
            rT = t3.TuckerTensorTrain(*self.tops.tv_retract(rt.frame.data, rpoints[i].centers, rt.coordinates))
            rd = rT.to_dense()
            self.assertLess(float(np.linalg.norm(dflat[i] - rd)) / (float(np.linalg.norm(rd)) + 1e-30), 1e-9)
            # STRICTNESS: the retracted ranks/masks must match the ragged ground truth EXACTLY -- this is
            # what catches a phantom (too-permissive) mask that the dense check alone is blind to.
            self.assertEqual(tuple(int(x) for x in utk[:, i]), tuple(rT.tucker_ranks))
            self.assertEqual(tuple(int(x) for x in utt[:, i]), tuple(rT.tt_ranks))

    def test_stacks(self):
        for ss, K, fp in _CONFIGS:                                          # +forced-pad, +multi-axis (D, E)
            with self.subTest(ss=ss, K=K, fp=fp):
                self._check(*_make_point_tangent(ss, K, fp))

    def test_varying_C_ranks(self):
        ps, us, _, _ = _hetero_points()
        self._check(ubv.UT3BasePoint.stack(ps), ubv.UT3Tangent.stack_frame(us))

    @unittest.skipUnless(HAS_JAX, "jax not installed")
    def test_jit_retract(self):
        # retract under a trace: supercores flow through xnp; masks/shape stay host constants (closed over).
        x = _uniform_point(t3.TuckerTensorTrain.randn(*_STRUCT))
        B, V = x.frame, x.centers
        Bj, Vj, Cj = B.to_jax(), tuple(common.to_jax(c) for c in V), tuple(common.to_jax(c) for c in x.centers)
        bsh, bmk = Bj.data[4], Bj.data[5]

        def f(u, dn, lt, rt, tk, tt, ck, ct):
            fd = (u, dn, lt, rt, bsh, bmk)
            return _wrap_ut3(retracted(fd, (ck, ct), (tk, tt))).to_dense()

        dense = np.asarray(jax.jit(f)(Bj.data[0], Bj.data[1], Bj.data[2], Bj.data[3], Vj[0], Vj[1], Cj[0], Cj[1]))
        ref = np.asarray(_wrap_ut3(retracted(
            B.data, x.centers, ubv.UT3Tangent(B, V).coordinates)).to_dense())   # float64 ground truth
        self.assertTrue(np.allclose(dense, ref, rtol=1e-3, atol=1e-3))              # jit is float32


class TestGauge(unittest.TestCase):
    """3b-3: the gauge layer -- orthogonal / oblique gauge projection + gauge_residual / is_gauged,
    verified against the ragged tv_operations."""
    def setUp(self):
        np.random.seed(0)
        import t3toolbox.backend.algebra.utv_operations as utv_operations
        import t3toolbox.backend.algebra.tv_operations as tops
        self.utv_operations, self.tops = utv_operations, tops

    def _gauged_tangent(self, v, which):  # apply a backend gauge projection -> a new UT3Tangent
        proj = getattr(self.utv_operations, which)
        return ubv.UT3Tangent(v.frame, proj(v.frame.supercores, v.coordinates, v.frame.shape, v.frame.masks.data))

    def _ragged(self, leaf):
        return leaf.to_t3tangent()

    def test_gauge_residual_matches_ragged(self):
        for ss in [(), (2,)]:
            B, V = _uniform_frame(t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=ss))
            v = ubv.UT3Tangent(B, V)
            ures = np.asarray(v.gauge_residual()).reshape(-1)
            for i, leaf in enumerate(_full_unstack(v)):
                with self.subTest(ss=ss, i=i):
                    self.assertAlmostEqual(float(ures[i]), float(np.asarray(self._ragged(leaf).gauge_residual())), places=10)

    def test_is_gauged_false_then_true(self):
        B, V = _uniform_frame(t3.TuckerTensorTrain.randn(*_STRUCT))
        v = ubv.UT3Tangent(B, V)
        self.assertFalse(bool(v.is_gauged().all()))                         # random coordinates: ungauged
        for which in ('utv_orthogonal_gauge_projection', 'utv_oblique_gauge_projection'):
            with self.subTest(which=which):
                self.assertTrue(bool(self._gauged_tangent(v, which).is_gauged(atol=1e-9).all()))
        self.assertTrue(bool(v.gauged().is_gauged().all()))                 # and the frontend method

    def test_orthogonal_gauge_matches_ragged_dense(self):
        # orthogonal projection CHANGES the tangent vector -- compare the changed dense vs ragged per element
        for ss, K, fp in _CONFIGS:                                          # incl. K (item C), forced-pad, multi-axis
            v = _make_tangent(ss, K, fp)
            ug = self._gauged_tangent(v, 'utv_orthogonal_gauge_projection')
            dense = np.asarray(ug.to_dense()); dflat = dense.reshape((-1,) + dense.shape[len(v.stack_shape):])
            for i, leaf in enumerate(_full_unstack(v)):
                rt = self._ragged(leaf)
                rg = bvf.T3Tangent(rt.frame, tuple(self.tops.tv_orthogonal_gauge_projection(rt.frame.data, rt.coordinates)))
                with self.subTest(ss=ss, K=K, fp=fp, i=i):
                    self.assertLess(float(np.linalg.norm(dflat[i] - rg.to_dense())) / (float(np.linalg.norm(rg.to_dense())) + 1e-30), 1e-10)

    def test_oblique_gauge_preserves_tangent(self):
        # oblique projection PRESERVES the tangent vector (only the representation changes)
        for ss, K, fp in _CONFIGS:
            v = _make_tangent(ss, K, fp)
            ob = self._gauged_tangent(v, 'utv_oblique_gauge_projection')
            with self.subTest(ss=ss, K=K, fp=fp):
                self.assertLess(float(np.linalg.norm(np.asarray(ob.to_dense()) - np.asarray(v.to_dense())))
                                / (float(np.linalg.norm(np.asarray(v.to_dense()))) + 1e-30), 1e-10)
                self.assertTrue(bool(ob.is_gauged().all()))
                g = v.gauged()                                              # the frontend method is the same projection
                self.assertTrue(all(np.array_equal(a, b) for a, b in zip(ob.coordinates, g.coordinates)))

    def test_varying_C(self):
        us, rs = _hetero_tangents()
        v = ubv.UT3Tangent.stack_frame(us)
        # per-element residual matches each ragged model
        ures = np.asarray(v.gauge_residual())
        self.assertTrue(np.allclose(ures, [float(np.asarray(r.gauge_residual())) for r in rs]))
        # both projections gauge a varying-C stack; oblique preserves it
        self.assertTrue(bool(self._gauged_tangent(v, 'utv_orthogonal_gauge_projection').is_gauged().all()))
        ob = self._gauged_tangent(v, 'utv_oblique_gauge_projection')
        self.assertTrue(bool(ob.is_gauged().all()))
        self.assertLess(float(np.linalg.norm(np.asarray(ob.to_dense()) - np.asarray(v.to_dense())))
                        / (float(np.linalg.norm(np.asarray(v.to_dense()))) + 1e-30), 1e-10)

    @unittest.skipUnless(HAS_JAX, "jax not installed")
    def test_jit_gauge(self):
        B, V = _uniform_frame(t3.TuckerTensorTrain.randn(*_STRUCT))
        v = ubv.UT3Tangent(B, V).to_jax()
        res = jax.jit(lambda t: t.gauge_residual())(v)                        # gauge_residual under a trace
        self.assertTrue(np.allclose(float(res), float(ubv.UT3Tangent(B, V).gauge_residual()), atol=1e-4))

    @unittest.skipUnless(HAS_JAX, "jax not installed")
    def test_jit_oblique_scan(self):
        # the oblique TT step is an xscan (compile body once, not d unrolled copies); confirm it jits and
        # still preserves the tangent under a trace. d=4 so the scan iterates a few times.
        B, V = _uniform_frame(t3.TuckerTensorTrain.randn((4, 5, 6, 7), (2, 3, 2, 3), (1, 2, 3, 2, 1)))
        Bj, Vj = B.to_jax(), tuple(common.to_jax(c) for c in V)
        bsh, bmk = Bj.data[4], Bj.data[5]

        def f(u, dn, lt, rt, tk, tt):
            bd = (u, dn, lt, rt, bsh, bmk)
            vd = self.utv_operations.utv_oblique_gauge_projection(bd[:4], (tk, tt), bd[4], bd[5])
            return ubv.UT3Tangent(ubv._frame_of(bd), tuple(vd[:2])).to_dense()

        dense = np.asarray(jax.jit(f)(Bj.data[0], Bj.data[1], Bj.data[2], Bj.data[3], Vj[0], Vj[1]))
        ref = np.asarray(ubv.UT3Tangent(B, V).to_dense())                  # oblique preserves the tangent
        self.assertTrue(np.allclose(dense, ref, rtol=1e-3, atol=1e-3))


class TestProjectOntoTangent(unittest.TestCase):
    """3b-4: backend utv_project_ut3_onto_tangent_space (orthogonal projection of a UT3 onto the tangent space
    at an orthogonal frame), verified per element against ragged tv_project_t3_onto_tangent_space."""
    def setUp(self):
        np.random.seed(0)
        import t3toolbox.backend.algebra.utv_operations as utv_operations
        import t3toolbox.backend.algebra.tv_operations as tops
        self.utv_operations, self.tops = utv_operations, tops

    def _check_pair(self, p, x):  # p, x: ragged TuckerTensorTrains (same shape); project x onto tangent at p's frame
        B = ubv.ut3_orthogonal_representations(ut3.UniformTuckerTensorTrain.from_t3(p)).frame
        xu = ut3.UniformTuckerTensorTrain.from_t3(x)
        uv = ubv.UT3Tangent(B, self.utv_operations.utv_project_ut3_onto_tangent_space(B.supercores, xu.supercores, B.shape, B.masks.data, xu.masks.data)[:2])
        rb = B.to_t3frame()
        rvar = self.tops.tv_project_t3_onto_tangent_space(rb.data, x.data)
        rd = bvf.T3Tangent(rb, tuple(rvar)).to_dense()
        self.assertLess(float(np.linalg.norm(np.asarray(uv.to_dense()) - np.asarray(rd))) / (float(np.linalg.norm(rd)) + 1e-30), 1e-10)
        self.assertTrue(bool(uv.is_gauged().all()))

    def test_unstacked_same_and_different_ranks(self):
        S = (4, 5, 6)
        self._check_pair(t3.TuckerTensorTrain.randn(S, (2, 3, 2), (1, 2, 2, 1)),
                         t3.TuckerTensorTrain.randn(S, (2, 3, 2), (1, 2, 2, 1)))     # same ranks
        self._check_pair(t3.TuckerTensorTrain.randn(S, (2, 3, 2), (1, 2, 2, 1)),
                         t3.TuckerTensorTrain.randn(S, (3, 2, 3), (1, 1, 2, 1)))     # x has different ranks
        self._check_pair(t3.TuckerTensorTrain.randn((4, 5, 6, 7), (2, 3, 2, 3), (1, 2, 3, 2, 1)),
                         t3.TuckerTensorTrain.randn((4, 5, 6, 7), (2, 2, 2, 2), (1, 1, 2, 1, 1)))  # d=4

    def test_C_stacked(self):
        S = (4, 5, 6)
        B = ubv.ut3_orthogonal_representations(
            ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(S, (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,)))).frame
        xs = t3.TuckerTensorTrain.randn(S, (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,))
        xu = ut3.UniformTuckerTensorTrain.from_t3(xs)
        uv = ubv.UT3Tangent(B, self.utv_operations.utv_project_ut3_onto_tangent_space(B.supercores, xu.supercores, B.shape, B.masks.data, xu.masks.data)[:2])
        ud = np.asarray(uv.to_dense())
        rb_tree, x_tree = B.to_t3frame(), xs.unstack()
        for i in range(2):
            rvar = self.tops.tv_project_t3_onto_tangent_space(rb_tree[i].data, x_tree[i].data)
            rd = bvf.T3Tangent(rb_tree[i], tuple(rvar)).to_dense()
            self.assertLess(float(np.linalg.norm(ud[i] - rd)) / (float(np.linalg.norm(rd)) + 1e-30), 1e-10)
        self.assertTrue(bool(uv.is_gauged().all()))

    def test_varying_C(self):
        # varying-rank frame stack (the rank-sweep case) + a per-element x
        pad = dict(N=6, nD=4, nU=4, rL=3, rR=3)
        het = [((4, 5, 6), (2, 2, 2), (1, 2, 2, 1)), ((4, 5, 6), (3, 3, 2), (1, 1, 2, 1))]
        bases, xs = [], []
        for s in het:
            p = t3.TuckerTensorTrain.randn(*s); x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 2, 2), (1, 2, 1, 1))
            bases.append(ubv.UT3Frame.from_t3frame(bvf.t3_orthogonal_representations(p).frame, **pad))
            xs.append((ut3.UniformTuckerTensorTrain.from_t3(x, N=6, n=4, r=3), x))
        B = ubv.UT3Frame.stack(bases)
        xu = ut3.UniformTuckerTensorTrain.stack([xe[0] for xe in xs])
        uv = ubv.UT3Tangent(B, self.utv_operations.utv_project_ut3_onto_tangent_space(B.supercores, xu.supercores, B.shape, B.masks.data, xu.masks.data)[:2])
        ud = np.asarray(uv.to_dense())
        for i in range(2):
            rvar = self.tops.tv_project_t3_onto_tangent_space(bases[i].to_t3frame().data, xs[i][1].data)
            rd = bvf.T3Tangent(bases[i].to_t3frame(), tuple(rvar)).to_dense()
            self.assertLess(float(np.linalg.norm(ud[i] - rd)) / (float(np.linalg.norm(rd)) + 1e-30), 1e-10)
        self.assertTrue(bool(uv.is_gauged().all()))

    @unittest.skipUnless(HAS_JAX, "jax not installed")
    def test_jit_project(self):
        B = ubv.ut3_orthogonal_representations(
            ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(*_STRUCT))).frame.to_jax()
        xu = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(*_STRUCT)).to_jax()
        bsh, bmk, xsh, xmk = B.data[4], B.data[5], xu.data[2], xu.data[3]

        def f(u, dn, lt, rt, xtk, xtt):
            vd = self.utv_operations.utv_project_ut3_onto_tangent_space((u, dn, lt, rt), (xtk, xtt), bsh, bmk, xmk)
            return ubv.UT3Tangent(ubv._frame_of((u, dn, lt, rt, bsh, bmk)), tuple(vd[:2])).to_dense()

        dense = np.asarray(jax.jit(f)(B.data[0], B.data[1], B.data[2], B.data[3], xu.data[0], xu.data[1]))
        ref = np.asarray(ubv.UT3Tangent(B.to_numpy(), self.utv_operations.utv_project_ut3_onto_tangent_space(
            B.to_numpy().supercores, xu.to_numpy().supercores, B.shape, B.masks.data, xu.masks.data)[:2]).to_dense())
        self.assertTrue(np.allclose(dense, ref, rtol=1e-3, atol=1e-3))


class TestCrossLayerConverters(unittest.TestCase):
    """3b-4: UT3Tangent <-> T3Tangent (to_t3tangent / from_t3tangent)."""
    def setUp(self):
        np.random.seed(0)

    def test_to_t3tangent_unstacked(self):
        p = _uniform_point(t3.TuckerTensorTrain.randn(*_STRUCT))
        v = ubv.UT3Tangent(p.frame, p.centers)
        rt = v.to_t3tangent()
        self.assertIsInstance(rt, bvf.T3Tangent)
        rx = p.to_t3basepoint()
        for shift in (False, True):
            uv = (_shifted(p, v) if shift else v).to_dense()
            self.assertLess(float(np.linalg.norm(np.asarray(_ragged_dense(v, shift, rx)) - np.asarray(uv))), 1e-10)

    def test_roundtrip_preserves_tangent(self):
        for ss, K in [((), ()), ((2,), ()), ((), (3,))]:
            B, V = _uniform_frame(t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=ss))
            v = ubv.UT3Tangent(B, _K_coordinates(B, K) if K else V)
            # for a stacked v, to_t3tangent is a tree -> round-trip per leaf
            for leaf in _full_unstack(v):
                back = ubv.UT3Tangent.from_t3tangent(leaf.to_t3tangent())
                with self.subTest(ss=ss, K=K):
                    self.assertLess(float(np.linalg.norm(np.asarray(back.to_dense()) - np.asarray(leaf.to_dense()))), 1e-10)

    def test_to_t3tangent_stacked_tree(self):
        B, V = _uniform_frame(t3.TuckerTensorTrain.randn(*_STRUCT))
        v = ubv.UT3Tangent(B, _K_coordinates(B, (3,)))
        tree = v.to_t3tangent()
        self.assertEqual(len(tree), 3)
        vd = np.asarray(v.to_dense())
        for i in range(3):
            self.assertLess(float(np.linalg.norm(np.asarray(tree[i].to_dense()) - vd[i])), 1e-10)

    def test_from_t3tangent_K_stacked(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        rb = bvf.t3_orthogonal_representations(x).frame
        rt = t3m.MANIFOLD.randn(rb, tangent_stack_shape=(3,), entrywise=True)
        u = ubv.UT3Tangent.from_t3tangent(rt)
        self.assertEqual(u.stack_shape, (3,))
        ud = np.asarray(u.to_dense())
        self.assertTrue(np.allclose(ud, np.asarray(rt.to_dense()), atol=1e-10))

    def test_varying_C_to_t3tangent_tree(self):
        us, rs = _hetero_tangents()
        v = ubv.UT3Tangent.stack_frame(us)
        tree = v.to_t3tangent()                                             # different ranks per element
        self.assertEqual(len(tree), 2)
        for i in range(2):
            self.assertLess(float(np.linalg.norm(np.asarray(tree[i].to_dense()) - np.asarray(rs[i].to_dense()))), 1e-10)

    def test_from_t3tangent_widths_are_named_by_side(self):
        """from_t3tangent's same-spelling width keywords (plan section 5.2), at a frame whose stores and padded widths
        all differ: nD pads the down store (the Tucker factors, the TT coordinates' middle leg), nU the up store (the
        TT-shaped cores, the Tucker coordinates' rows), as the positional call (N, nD, nU, rL, rR) does."""
        np.random.seed(0)
        F = bvf.t3_orthogonal_representations(t3.TuckerTensorTrain.randn((5, 6, 7), (3, 6, 2), (1, 2, 5, 1))).frame
        v = t3m.MANIFOLD.project_ambient(F, t3.TuckerTensorTrain.randn((5, 6, 7), (5, 6, 7), (1, 5, 7, 1)))
        for name, uv in (('positional', ubv.UT3Tangent.from_t3tangent(v, 8, 7, 5, 6, 3)),
                         ('keywords', ubv.UT3Tangent.from_t3tangent(v, N=8, nD=7, nU=5, rL=6, rR=3))):
            with self.subTest(call=name):
                self.assertEqual((uv.frame.down_tucker_supercore.shape, uv.frame.up_tt_supercore.shape),
                                 ((3, 7, 8), (3, 6, 5, 3)))
                self.assertEqual((uv.tucker_coordinates.shape, uv.tt_coordinates.shape),
                                 ((3, 5, 8), (3, 6, 7, 3)))
                for i, (Di, g) in enumerate(zip(F.data[0], v.coordinates[0])):
                    self.assertTrue(np.array_equal(uv.frame.down_tucker_supercore[i][:Di.shape[0], :Di.shape[1]], Di))
                    self.assertTrue(np.array_equal(uv.tucker_coordinates[i][:g.shape[0], :g.shape[1]], g))
                dense = np.asarray(v.to_dense())
                self.assertLess(np.linalg.norm(np.asarray(uv.to_dense()) - dense), 1e-12 * np.linalg.norm(dense))


def _per_element_dense(testcase, v, uop, rop, x=None, atol=1e-10):
    """``uop(v)`` (a uniform geometry op returning an object with ``.to_dense()``) matches ``rop`` applied to
    each ragged leaf of ``v`` (via ``to_t3tangent``), per stack element -- the equivalence contract. ``x``, a uniform
    base point at ``v``'s frame, makes ``rop`` take the leaf's ragged base point as a second argument."""
    u = np.asarray(uop(v).to_dense())                       # stacked dense, stack (K+C) + (N..)
    uf = u.reshape((-1,) + u.shape[len(v.stack_shape):])
    rpoints = _ragged_points(x, v) if x is not None else None
    for i, leaf in enumerate(_full_unstack(v)):
        rt = leaf.to_t3tangent()
        r = np.asarray((rop(rt) if x is None else rop(rt, rpoints[i])).to_dense())
        testcase.assertLess(float(np.linalg.norm(uf[i] - r)) / (float(np.linalg.norm(r)) + 1e-30), atol)


def _per_element_scalar(testcase, v, u_arr, rop, atol=1e-9):
    """The stack-shaped array ``u_arr`` (e.g. inner/norm) matches the ragged scalar ``rop`` per leaf."""
    uf = np.asarray(u_arr).reshape(-1)
    for i, leaf in enumerate(_full_unstack(v)):
        testcase.assertTrue(np.allclose(uf[i], float(rop(leaf.to_t3tangent())), atol=atol))


def _make_corewise(stack_shape=(), K=(), force_pad=False, seed=0, zero_padding=None):
    """A (possibly stacked) random uniform point and a corewise vector at it, with a stack ``K``."""
    np.random.seed(seed)
    x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=stack_shape)
    xu = ut3.UniformTuckerTensorTrain.from_t3(x, **_PAD_T3) if force_pad else ut3.UniformTuckerTensorTrain.from_t3(x)
    return xu, t3m.COREWISE.randn(xu, K, zero_padding=zero_padding)


def _corewise_real(v):
    """The real entries of a uniform corewise vector, per element of its whole stack: a flat list of ragged
    ``(dB, dG)`` (row-major), read through its masks like the cores of a uniform T3."""
    data = ut3.UniformTuckerTensorTrain(v.coordinates[0], v.coordinates[1], v.shape, ut3.UT3Masks(*v._full_masks))
    out = [data] if not v.stack_shape else _flatten_tree(data.to_t3())
    return [y.data if isinstance(y, t3.TuckerTensorTrain) else y.to_t3().data for y in out]


def _flatten_tree(tree):
    if isinstance(tree, t3.TuckerTensorTrain):
        return [tree]
    return [leaf for sub in tree for leaf in _flatten_tree(sub)]


def _point_list(xu, K):
    """The ragged point of each element of a ``K + C`` stack at the uniform point ``xu`` (stack ``C``), row-major."""
    pts = [xu.to_t3()] if not xu.stack_shape else _flatten_tree(xu.to_t3())
    return [pts[i % len(pts)] for i in range(int(np.prod(K, dtype=int)) * len(pts))]


class TestUniformManifoldGeometry(unittest.TestCase):
    """3b-5: MANIFOLD on the uniform layer verified per stack element against the same geometry on the ragged
    layer -- base_point / riesz / gauged / inner / norm / retract / project_ambient / transport -- across _CONFIGS
    (incl. K / multi-axis / forced-pad) and the varying-C rank sweep, plus the per-element safe-mode
    orthonormal-frame precondition. The metric gauges its operands: it never refuses an ungauged tangent."""
    def setUp(self):
        np.random.seed(0)
        self.M, self.C, self.RM = t3m.MANIFOLD, t3m.COREWISE, t3m.MANIFOLD

    def _varying_C(self):
        ps, us, _, _ = _hetero_points()
        return ubv.UT3BasePoint.stack(ps), ubv.UT3Tangent.stack_frame(us)    # orthogonal frames, different ranks

    def test_base_point(self):
        for ss in [(), (2,), (2, 3)]:
            with self.subTest(ss=ss):
                x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=ss)
                bu = self.M.base_point(ut3.UniformTuckerTensorTrain.from_t3(x))
                self.assertIsInstance(bu, ubv.UT3BasePoint)
                self.assertTrue(bool(bu.frame.is_orthogonal().all()))
                self.assertTrue(bool(bu.is_consistent().all()))
                self.assertTrue(np.allclose(np.asarray(bu.to_ut3().to_dense()), np.asarray(x.to_dense())))

    def test_riesz(self):
        for ss, K, fp in _CONFIGS:
            with self.subTest(ss=ss, K=K, fp=fp):
                _per_element_dense(self, _make_tangent(ss, K, fp), _uniform_riesz, _ragged_riesz)
        with self.subTest('varying_C'):
            _per_element_dense(self, self._varying_C()[1], _uniform_riesz, _ragged_riesz)

    def test_gauged(self):
        for ss, K, fp in _CONFIGS:
            with self.subTest(ss=ss, K=K, fp=fp):
                _per_element_dense(self, _make_tangent(ss, K, fp), lambda v: v.gauged(), lambda r: r.gauged())
        with self.subTest('varying_C'):
            _per_element_dense(self, self._varying_C()[1], lambda v: v.gauged(), lambda r: r.gauged())

    def test_inner_and_norm(self):
        cfgs = list(_CONFIGS) + [('varying_C', None, None)]
        for cfg in cfgs:
            with self.subTest(cfg=cfg):
                v = self._varying_C()[1] if cfg[0] == 'varying_C' else _make_tangent(*cfg)
                v = _uniform_riesz(v)                                       # gauged
                _per_element_scalar(self, v, self.M.inner(v, v), lambda r: self.RM.inner(r, r))
                _per_element_scalar(self, v, self.M.norm(v), self.RM.norm)

    def test_inner_and_norm_gauge_their_operands(self):
        # (replaces the safe-mode refusal of ungauged input) the metric of an ungauged tangent is the tensor's
        for cfg in _CONFIGS:
            with self.subTest(cfg=cfg):
                v = _make_tangent(*cfg)
                self.assertFalse(bool(np.all(v.is_gauged())))
                dense = np.asarray(v.to_dense())
                nd = np.sqrt(np.sum(dense * dense, axis=tuple(range(len(v.stack_shape), dense.ndim))))
                self.assertTrue(np.allclose(self.M.norm(v), nd, rtol=1e-9, atol=0.0))
                self.assertTrue(np.allclose(self.M.inner(v, v), nd ** 2, rtol=1e-9, atol=0.0))

    def test_retract(self):
        for ss, K, fp in _CONFIGS:
            with self.subTest(ss=ss, K=K, fp=fp):
                x, v = _make_point_tangent(ss, K, fp)
                _per_element_dense(self, v, lambda v: self.M.retract(x, v), self._ragged_retract, x=x)
        with self.subTest('varying_C'):
            x, v = self._varying_C()
            _per_element_dense(self, v, lambda v: self.M.retract(x, v), self._ragged_retract, x=x)

    def _ragged_retract(self, r, rx):
        return self.RM.retract(rx, r)

    def test_project_ambient(self):
        for ss in [(), (2,), (2, 3)]:
            with self.subTest(ss=ss):
                np.random.seed(3)
                x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=ss)
                g = t3.TuckerTensorTrain.randn(_STRUCT[0], (1, 1, 1), (1, 1, 1, 1), stack_shape=ss)
                bu = self.M.base_point(ut3.UniformTuckerTensorTrain.from_t3(x)).frame
                gu = ut3.UniformTuckerTensorTrain.from_t3(g)
                pu = np.asarray(self.M.project_ambient(bu, gu).to_dense())
                pr = np.asarray(self.RM.project_ambient(self.RM.base_point(x).frame, g).to_dense())
                self.assertTrue(np.allclose(pu, pr, atol=1e-10))

    def test_project_ambient_dense_raises(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        bu = self.M.base_point(ut3.UniformTuckerTensorTrain.from_t3(x)).frame
        with self.assertRaises(TypeError):
            self.M.project_ambient(bu, np.zeros(_STRUCT[0]))

    def test_transport(self):
        # v and the destination frame share the C stack; compare the whole stacked dense directly (both sides
        # are identically C-stacked, the op is per-element). No K (a tangent stack does not ride a base point).
        for ss in [(), (2,)]:
            with self.subTest(ss=ss):
                np.random.seed(4)
                x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=ss)
                x2 = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=ss)
                gv_r = _ragged_riesz(t3m.MANIFOLD.randn(self.RM.base_point(x).frame, entrywise=True))   # gauged ragged tangent, stack ss
                v_u = ubv.UT3Tangent.from_t3tangent(gv_r)                     # same data, uniform-padded
                b2u = self.M.base_point(ut3.UniformTuckerTensorTrain.from_t3(x2)).frame
                tu = np.asarray(self.M.transport(v_u, b2u).to_dense())
                tr = np.asarray(self.RM.transport(gv_r, self.RM.base_point(x2).frame).to_dense())
                self.assertTrue(np.allclose(tu, tr, atol=1e-10))

    def test_randn_is_gauged(self):
        for ss, K in [((), ()), ((2,), ()), ((), (3,)), ((2,), (3,))]:
            with self.subTest(ss=ss, K=K):
                frame = self.M.base_point(ut3.UniformTuckerTensorTrain.from_t3(
                    t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=ss))).frame
                v = self.M.randn(frame, K)
                self.assertEqual(v.stack_shape, tuple(K) + tuple(ss))
                self.assertTrue(bool(v.is_gauged().all()))

    def test_requires_orthonormal_frame(self):
        # (the gauge is no precondition any more; an orthonormal frame is, checked in safe mode. retract needs none:
        # its result depends on the tensor x + v only)
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        cframe = ubv._frame_of(ufv_conversions.ut3_corewise_frame(ux.data))    # the non-orthogonal (B,G,G,G) frame
        self.assertFalse(bool(cframe.is_orthogonal().all()))
        v = ubv.UT3Tangent.zeros(cframe)
        ops = (lambda: self.M.riesz(ubv.UT3Cotangent(cframe, v.coordinates)), lambda: v.gauged(),
               lambda: self.M.inner(v, v), lambda: self.M.norm(v), lambda: self.M.randn(cframe))
        for op in ops:
            with self.assertRaises(ValueError):
                op()
        with safety.unsafe():                                                  # preconditions skipped -> no raise
            for op in ops:
                op()


class TestUniformManifoldRandnPadding(unittest.TestCase):

    def test_randn_zero_padding_keyword(self):
        """randn of the uniform manifold geometries (plain and shared): ``zero_padding`` does not change the real slots (for the
        plain manifold, the gauged values of the raw draw of the same seed); the frame is the given object. Ranks vary over C = (2,); the
        tangent stack is K = (3,)."""
        np.random.seed(0)
        x = ut3.UniformTuckerTensorTrain.randn((6, 6, 7), np.array([[3, 3], [3, 3], [2, 3]]),
                                               np.array([[1, 1], [2, 3], [2, 3], [1, 1]]), stack_shape=(2,))
        K = (3,)
        M, SM = t3m.MANIFOLD, t3m.shared(t3m.MANIFOLD, (0, 0, 1))
        point = M.base_point(x)
        with safety.unsafe():                       # x is not tied: the shared geometry's tie check is skipped
            spoint = SM.base_point(x)
        geoms = {'manifold': (point.frame, lambda **kw: M.randn(point.frame, K, **kw)),
                 'shared manifold': (spoint.frame, lambda **kw: SM.randn(spoint, K, **kw))}
        for gname, (frame, mk) in geoms.items():
            with self.subTest(geometry=gname):
                shapes = frame.coordinate_shapes
                np.random.seed(7)
                raw = tuple(np.random.randn(*((s[0],) + K + frame.stack_shape + tuple(s[1:]))) for s in shapes)
                with safety.unsafe() if gname.startswith('shared') else safety.safe():
                    np.random.seed(7); clean = mk()
                    np.random.seed(7); junk = mk(zero_padding=False)
                self.assertIs(clean.frame, frame)
                self.assertIs(junk.frame, frame)
                self.assertEqual(junk.stack_shape, K + (2,))
                real = _real_slots(frame, clean.coordinates)
                self.assertFalse(all(m.all() for m in real))                 # there is padding
                if gname == 'manifold':                                       # the gauged values
                    want = _uniform_riesz(ubv.UT3Tangent(frame, raw)).coordinates
                    self.assertTrue(bool(junk.is_gauged().all()))
                else:
                    want = clean.coordinates
                for c, j, w, m in zip(clean.coordinates, junk.coordinates, want, real):
                    self.assertTrue(np.array_equal(c[m], j[m]))              # the real slots: identical
                    self.assertTrue(np.array_equal(j[m], np.asarray(w)[m]))


class TestUniformCorewiseGeometry(unittest.TestCase):
    """COREWISE on the uniform layer against the same geometry on the ragged layer, per stack element, across _CONFIGS:
    base_point (the point), riesz (the identity), inner, norm, randn (the
    padding keyword) and the additive retraction."""
    def setUp(self):
        np.random.seed(0)
        self.C = t3m.COREWISE

    def test_base_point_is_the_point(self):
        xu, _ = _make_corewise((2,))
        self.assertIs(self.C.base_point(xu), xu)

    def test_riesz_is_the_identity(self):
        """On the real entries, as the ragged twin is."""
        xu, v = _make_corewise(force_pad=True, zero_padding=False)            # the raw draw: junk in the padding
        g = cv.UT3CorewiseCotangent(v.coordinates, v.shape, v.masks)
        r = self.C.riesz(g)
        self.assertIsInstance(r, cv.UT3CorewiseTangent)
        for a, b in zip(*(ut3_masking.ut3_apply_masks(c, v.shape, v.masks.data) for c in (r.coordinates, v.coordinates))):
            self.assertTrue(np.array_equal(a, b))

    def test_randn_zero_padding_keyword(self):
        """randn of the uniform corewise geometries (plain and shared): ``zero_padding`` does not change the real entries,
        for the plain one the raw draw's (the same seed). Ranks vary over C = (2,); the stack is K = (3,)."""
        x = ut3.UniformTuckerTensorTrain.randn((6, 6, 7), np.array([[3, 3], [3, 3], [2, 3]]),
                                               np.array([[1, 1], [2, 3], [2, 3], [1, 1]]), stack_shape=(2,))
        K = (3,)
        for gname, geom in (('corewise', self.C), ('shared corewise', t3m.shared(self.C, (0, 0, 1)))):
            with self.subTest(geometry=gname):
                np.random.seed(7)
                raw = (np.random.randn(*((x.d,) + K + x.stack_shape + (x.n, x.N))),
                       np.random.randn(*((x.d,) + K + x.stack_shape + (x.r, x.n, x.r))))
                np.random.seed(7); clean = geom.randn(x, K)
                np.random.seed(7); junk = geom.randn(x, K, zero_padding=False)
                self.assertEqual(junk.stack_shape, K + (2,))
                real = common._supercore_real_slots(lambda c: ufv_masking.ufv_apply_coordinates_masks(
                    c, clean.shape, clean._coordinate_masks), clean.coordinates)
                self.assertFalse(all(m.all() for m in real))                     # there is padding
                want = raw if gname == 'corewise' else clean.coordinates
                for c, j, w, m in zip(clean.coordinates, junk.coordinates, want, real):
                    self.assertTrue(np.array_equal(c[m], j[m]))                  # the real entries: identical
                    self.assertTrue(np.array_equal(j[m], np.asarray(w)[m]))

    def test_inner_and_norm(self):
        for ss, K, fp in _CONFIGS:
            with self.subTest(ss=ss, K=K, fp=fp):
                xu, v = _make_corewise(ss, K, fp, zero_padding=False)
                w = self.C.randn(xu, K, zero_padding=False)
                ip = np.asarray(self.C.inner(v, w)).reshape(-1)
                nv = np.asarray(self.C.norm(v)).reshape(-1)
                for i, (a, b) in enumerate(zip(_corewise_real(v), _corewise_real(w))):
                    ra, rb = cv.T3CorewiseTangent(a), cv.T3CorewiseTangent(b)
                    self.assertTrue(np.allclose(ip[i], float(self.C.inner(ra, rb))))
                    self.assertTrue(np.allclose(nv[i], float(self.C.norm(ra))))

    def test_retract(self):
        for ss, K, fp in _CONFIGS:
            with self.subTest(ss=ss, K=K, fp=fp):
                xu, v = _make_corewise(ss, K, fp, zero_padding=False)
                y = np.asarray(self.C.retract(xu, v).to_dense()).reshape((-1,) + xu.shape)
                for i, (a, p) in enumerate(zip(_corewise_real(v), _point_list(xu, K))):
                    r = np.asarray(self.C.retract(p, cv.T3CorewiseTangent(a)).to_dense())
                    self.assertLess(np.linalg.norm(y[i] - r) / np.linalg.norm(r), 1e-12)


class TestUniformGaugeResidualIsRelative(unittest.TestCase):
    """Review 2026-08-22 (C7): the uniform gauge residual is scale-free like the ragged one, so a large gauged tangent
    is gauged at every scale, and a tiny ungauged one is not."""

    def test_scale_invariance_and_tiny_ungauged(self):
        np.random.seed(42)
        ux = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1)))
        frame = t3m.MANIFOLD.base_point(ux).frame
        v = t3m.MANIFOLD.riesz(ubv.UT3Cotangent(frame, t3m.MANIFOLD.randn(frame, entrywise=True).coordinates))
        for s in (1e-8, 1.0, 1e8, 1e12):
            with self.subTest(scale=s):
                w = v * s
                self.assertTrue(bool(np.all(w.is_gauged())))
                t3m.MANIFOLD.norm(w)                                     # safe mode accepts it
                t3m.MANIFOLD.inner(w, w)
        u = t3m.MANIFOLD.randn(frame, entrywise=True) * 1e-12                    # tiny but NOT gauged
        self.assertFalse(bool(np.all(u.is_gauged())))
        self.assertAlmostEqual(float(t3m.MANIFOLD.norm(u)) / 1e-12, float(np.linalg.norm(u.to_dense())) / 1e-12)   # it gauges


class TestKStackedTransportAndProjection(unittest.TestCase):
    """Review 2026-08-22 (C3): a K-stack of tangents at one frame transports / projects like the ragged twin."""

    def test_k_stacked_transport_and_project_ambient_match_ragged(self):
        np.random.seed(71)
        M = t3m.MANIFOLD
        for C in [(), (2,)]:
            with self.subTest(stack=C):
                x = t3.TuckerTensorTrain.randn((4, 5, 3), (2, 2, 2), (1, 2, 2, 1), stack_shape=C)
                y = t3.TuckerTensorTrain.randn((4, 5, 3), (2, 2, 2), (1, 2, 2, 1), stack_shape=C)
                fr, fr2 = M.base_point(x).frame, M.base_point(y).frame
                ux, uy = ut3.UniformTuckerTensorTrain.from_t3(x), ut3.UniformTuckerTensorTrain.from_t3(y)
                ufr, ufr2 = M.base_point(ux).frame, M.base_point(uy).frame
                v = M.randn(fr, tangent_stack_shape=(3,))                              # K = 3 tangents at fr
                # the same K-stacked ambient gradient on both layers: projected, then transported
                grad = v.to_t3()                                                   # K+C stacked T3
                ugrad = ut3.UniformTuckerTensorTrain.from_t3(grad, N=ufr.N)
                p_r = M.project_ambient(fr, grad)
                p_u = M.project_ambient(ufr, ugrad)
                self.assertEqual(p_u.stack_shape, (3,) + C)
                self.assertLess(float(np.max(np.abs(np.asarray(p_u.to_dense()) - np.asarray(p_r.to_dense())))), 1e-9)
                t_r = M.transport(p_r, fr2)
                t_u = M.transport(p_u, ufr2)
                self.assertLess(float(np.max(np.abs(np.asarray(t_u.to_dense()) - np.asarray(t_r.to_dense())))), 1e-9)


    def test_frames_and_tensors_padded_to_different_mode_widths(self):
        """A tangent or a tensor padded to another mode width ``N`` than the new frame transports and projects as
        the ragged twin does: a padded width is not part of what the objects are. (It raised a numpy broadcasting
        error until 2026-12-18.) Under jit too."""
        np.random.seed(72)
        M = t3m.MANIFOLD
        x = t3.TuckerTensorTrain.randn((4, 5, 3), (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,))
        y = t3.TuckerTensorTrain.randn((4, 5, 3), (3, 2, 2), (1, 3, 2, 1), stack_shape=(2,))
        fr, fr2 = M.base_point(x).frame, M.base_point(y).frame
        v = M.randn(fr, tangent_stack_shape=(3,))
        want_transport = np.asarray(M.transport(v, fr2).to_dense())
        want_projection = np.asarray(M.project_ambient(fr2, v.to_t3()).to_dense())
        for N_v, N_frame in [(5, 5), (8, 5), (5, 7), (6, 9)]:
            with self.subTest(N_v=N_v, N_frame=N_frame):
                uv = ubv.UT3Tangent.from_t3tangent(v, N=N_v)
                ufr2 = ubv.UT3Frame.from_t3frame(fr2, N=N_frame)
                got = M.transport(uv, ufr2)
                self.assertEqual(got.frame.N, N_frame)
                self.assertLess(float(np.max(np.abs(np.asarray(got.to_dense()) - want_transport))), 1e-12)
                uz = ut3.UniformTuckerTensorTrain.from_t3(v.to_t3(), N=N_v)
                got = M.project_ambient(ufr2, uz)
                self.assertLess(float(np.max(np.abs(np.asarray(got.to_dense()) - want_projection))), 1e-12)
        if common.jax_available:
            import jax
            uv, ufr2 = ubv.UT3Tangent.from_t3tangent(v, N=8).to_jax(), ubv.UT3Frame.from_t3frame(fr2, N=5).to_jax()
            got = jax.jit(M.transport)(uv, ufr2)
            self.assertLess(float(np.max(np.abs(np.asarray(got.to_dense()) - want_transport))), 1e-4)   # float32


def _utv_gauge_residual_b6ad78b(frame_data, coordinates_data):
    """Reference implementation: the pre-S7b ``utv_gauge_residual`` body (b6ad78b, numpy branch). The
    ``scale=None`` path must match it to roundoff (bitwise at S7b, checked once out-of-tree; a permanent bitwise
    test would pin the float summation order and fail on any harmless refactor)."""
    down_sc, _up, left_sc, _right = ufv_masking.ufv_apply_frame_masks(frame_data[:4], frame_data[4], frame_data[5])
    tkv, ttv = ufv_masking.ufv_apply_coordinates_masks(coordinates_data, frame_data[4],
                                                       ufv_masking.ufv_coordinate_masks_over_stack(
                                                           frame_data[5], frame_data[0].shape[1:-2],
                                                           coordinates_data[0].shape[1:-2]))
    xnp = np
    g_tk = xnp.einsum('d...ia,d...ja->d...ij', down_sc, tkv)
    dev_tk = xnp.max(xnp.abs(g_tk), axis=(-2, -1))
    g_tt = xnp.einsum('d...abi,d...abj->d...ij', left_sc, ttv)
    dev_tt = xnp.max(xnp.abs(g_tt), axis=(-2, -1))
    norm_sq = xnp.sum(tkv * tkv, axis=(0, -2, -1)) + xnp.sum(ttv * ttv, axis=(0, -3, -2, -1))
    scale = xnp.maximum(xnp.sqrt(norm_sq), np.finfo(float).tiny)
    devs = xnp.concatenate([dev_tk, dev_tt[:-1]], axis=0)
    return xnp.max(devs, axis=0) / scale


class TestUniformGaugeResidualBackend(unittest.TestCase):
    """S7b (I-38), the backend half that remains: ``utv_gauge_residual(..., scale=None)`` is unchanged, and an explicit
    ``scale=`` is a floor on the relative residual's denominator, shape-checked. (The frontend no longer records an
    operand scale on a tangent built by arithmetic: those tests are gone, see ``TestUniformNoGaugePrecondition``.)"""

    def setUp(self):
        np.random.seed(0)

    def test_scale_none_is_the_pre_s7b_residual(self):
        for ss, K, fp in _CONFIGS:
            for which in ('manifold', 'corewise', 'zeros'):
                v = _make_tangent(ss, K, fp)
                if which == 'manifold':
                    v = _uniform_riesz(v)
                elif which == 'zeros':
                    v = ubv.UT3Tangent.zeros(v.frame, tangent_stack_shape=K)
                with self.subTest(ss=ss, K=K, fp=fp, which=which):
                    ref = _utv_gauge_residual_b6ad78b(v.frame.data, v.coordinates)
                    default = utv_operations.utv_gauge_residual(v.frame.supercores, v.coordinates, v.frame.shape, v.frame.masks.data)
                    self.assertEqual(np.shape(default), v.stack_shape)
                    self.assertTrue(np.allclose(default, ref, rtol=1e-13, atol=0.0))
                    for got in (utv_operations.utv_gauge_residual(v.frame.supercores, v.coordinates, v.frame.shape, v.frame.masks.data, scale=None),
                                v.gauge_residual()):                          # the frontend: the same code path
                        self.assertEqual(np.asarray(got).tobytes(), np.asarray(default).tobytes())

    def test_explicit_scale_floor_and_shape_check(self):
        v = _make_tangent((2,), (3,), True)                                      # K+C = (3, 2), forced pad
        fd, vd = v.frame.data, v.coordinates
        default = utv_operations.utv_gauge_residual(fd[:4], vd, fd[4], fd[5])
        own = np.asarray(v.coordinate_norm())
        self.assertTrue(np.array_equal(utv_operations.utv_gauge_residual(fd[:4], vd, fd[4], fd[5], scale=0.0), default))
        self.assertTrue(np.array_equal(utv_operations.utv_gauge_residual(fd[:4], vd, fd[4], fd[5], scale=0.5 * own), default))
        big = 1e6 * own
        self.assertTrue(np.allclose(utv_operations.utv_gauge_residual(fd[:4], vd, fd[4], fd[5], scale=big), default * own / big,
                                    rtol=1e-12, atol=0.0))
        self.assertTrue(np.array_equal(utv_operations.utv_gauge_residual(fd[:4], vd, fd[4], fd[5], scale=np.full((2,), 1e6)),
                                       utv_operations.utv_gauge_residual(fd[:4], vd, fd[4], fd[5], scale=np.full((3, 2), 1e6))))
        for bad in (np.ones(3), np.ones((4, 3, 2))):
            with self.subTest(shape=bad.shape):
                with self.assertRaises(ValueError):
                    utv_operations.utv_gauge_residual(fd[:4], vd, fd[4], fd[5], scale=bad)


class TestUniformNoGaugePrecondition(unittest.TestCase):
    """The uniform twin of the ragged ``TestNoGaugePrecondition`` (it replaces the tests of the recorded operand scale,
    which no longer exists): the metric gauges its operands, so a near-cancelling difference of two gauged tangents
    (a finite-difference check) and an ungauged tangent both give the norm and inner product of their tensors, per
    stack element, across the ``_CONFIGS`` structures (forced padding, ``K``, multi-axis stacks) and a varying-rank
    ``C`` stack; garbage in the padding is don't-care."""

    def setUp(self):
        np.random.seed(0)

    def _frames(self):  # (label, frame, K): the _CONFIGS structures + a varying-rank C stack
        out = []
        for ss, K, fp in _CONFIGS:
            np.random.seed(1)
            out.append(('%s/%s/%s' % (ss, K, fp), _frame(t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=ss), force_pad=fp)[0], K))
        out.append(('hetero-C', ubv.UT3Tangent.stack_frame(_hetero_tangents()[0]).frame, ()))
        out.append(('hetero-C/K', ubv.UT3Tangent.stack_frame(_hetero_tangents()[0]).frame, (2,)))
        return out

    def _dense_norm(self, v):
        D = np.asarray(v.to_dense())
        return np.sqrt(np.sum(D * D, axis=tuple(range(len(v.stack_shape), D.ndim))))

    def test_near_cancelling_difference(self):
        M = t3m.MANIFOLD
        for label, frame, K in self._frames():
            a = M.randn(frame, K)
            b = a + 1e-8 * M.randn(frame, K)
            d = b - a
            with self.subTest(case=label):
                self.assertTrue(np.allclose(M.norm(d), self._dense_norm(d), rtol=1e-6, atol=0.0))
                self.assertTrue(np.allclose(M.inner(d, d), self._dense_norm(d) ** 2, rtol=1e-6, atol=0.0))
                M.norm(-(d * 1e8))                                           # no raise, in safe mode

    def test_ungauged_tangents(self):
        M = t3m.MANIFOLD
        for label, frame, K in self._frames():
            a = M.randn(frame, K)
            u = 1e-6 * M.randn(frame, K, entrywise=True)
            with self.subTest(case=label):
                self.assertFalse(bool(np.any(u.is_gauged())))
                self.assertTrue(np.allclose(M.norm(u), self._dense_norm(u), rtol=1e-10, atol=0.0))
                dense_inner = np.sum(np.asarray(a.to_dense()) * np.asarray(u.to_dense()),
                                     axis=tuple(range(len(a.stack_shape), np.ndim(a.to_dense()))))
                self.assertTrue(np.allclose(M.inner(a, u), dense_inner, rtol=1e-8, atol=1e-20))

    def test_garbage_padding_is_dont_care(self):
        M = t3m.MANIFOLD
        for label, frame, K in self._frames():
            a = M.randn(frame, K)
            u = 1e-6 * M.randn(frame, K, entrywise=True)
            ac, uc = _corrupt(a), _corrupt(u)
            with self.subTest(case=label):
                self.assertTrue(np.allclose(M.norm(uc), M.norm(u), rtol=1e-9, atol=0.0))
                self.assertTrue(np.allclose(M.inner(ac, uc), M.inner(a, u), rtol=1e-8, atol=1e-20))

    @unittest.skipUnless(HAS_JAX, "jax not installed")
    def test_jax_round_trip(self):
        frame = self._frames()[3][1]
        d = t3m.MANIFOLD.randn(frame, (3,))
        leaves, treedef = jax.tree_util.tree_flatten(d)
        self.assertEqual(len(leaves), len(jax.tree_util.tree_leaves((frame.supercores, d.coordinates))))   # arrays only
        d2 = jax.tree_util.tree_unflatten(treedef, leaves)
        self.assertIsNot(d2, d)
        self.assertIs(type(d2), ubv.UT3Tangent)
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(jax.tree_util.tree_leaves((d2.frame.supercores, d2.coordinates)), leaves)))
        with self.assertRaises(TypeError):                                       # equality rules untouched
            d == d2
        with self.assertRaises(TypeError):
            hash(d)


if __name__ == '__main__':
    unittest.main()
