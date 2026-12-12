# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
"""Tests for the uniform tangent layer (UT3Tangent), uniform-fix slice 3b-1a.

The UT3Tangent skeleton: structural bundle + K/C inference, vector-space ops, raw coordinate
inner/norm/allclose/normalized, the delegating validity checkers, per-element tangent_space_dimension,
constructors, and reverse. Verified against the ragged manifold.T3Tangent (the equivalence contract:
for tangents the uniform layer is a *faster* ragged -- same representational power, so the real/masked
content matches per stack element; the K and C stacks are both carried by ragged too). The K (tangent)
stack here is exercised on the uniform side; an explicit K-stack-vs-ragged equivalence check lands in
3b-1b alongside the tangent stack/unstack conversions. No backend math yet (the stack/unstack tangent
conversions + to_dense/to_ut3 land in later slices)."""
import unittest
import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.uniform_frame_variations_format as ubv
import t3toolbox.uniform_manifold as ut3m
import t3toolbox.frame_variations_format as bvf
import t3toolbox.manifold as t3m
import t3toolbox.shared_geometry as sg
import t3toolbox.safety as safety
import t3toolbox.backend.algebra.utv_operations as utv_operations
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
import t3toolbox.backend.algebra.fv_operations as fv_operations
import t3toolbox.backend.base.common as common
import t3toolbox.backend.algebra.ufv_masking as ufv_masking

try:
    import jax
    HAS_JAX = True
except ImportError:
    HAS_JAX = False


_STRUCT = ((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))   # (shape, tucker_ranks, tt_ranks)


def _uniform_frame(x):
    """Orthogonal uniform frame + variations of a (possibly stacked) TuckerTensorTrain."""
    return ubv.ut3_orthogonal_representations(ut3.UniformTuckerTensorTrain.from_t3(x))


def _K_variations(frame, K, seed=0):
    """A random K-stacked variation at ``frame``: stack K + C, the frame's gauge masks broadcast along K."""
    np.random.seed(seed)
    gauge = ubv.UT3Variations._variation_masks_of(frame)
    masks = ut3m._broadcast_variation_masks_over_K(gauge, K)
    return ubv.UT3Variations.randn(frame.uniform_variation_shapes, frame.shape,
                                   stack_shape=tuple(K) + frame.stack_shape, masks=masks, zero_padding=False)


_HETERO = [((4, 5, 6), (2, 2, 2), (1, 2, 2, 1)),     # two models of DIFFERENT frame ranks (rank-sweep),
           ((4, 5, 6), (3, 3, 2), (1, 1, 2, 1))]     # padded to common dims so they stack on one C batch
_HETERO_PAD = dict(N=6, nD=4, nU=4, rL=3, rR=3)



def _ragged_base_point(rt):
    """The ragged base point of a ragged tangent converted from a uniform one: the uniform frames carry the point in
    their carriers, so its centers are read through them (``fv_centers_from_carrier_frame``)."""
    import t3toolbox.backend.algebra.fv_operations as fvo
    return bvf.T3BasePoint(rt.frame, fvo.fv_centers_from_carrier_frame(rt.frame.data))


def _ragged_dim(rt):
    """The tangent-space dimension at a ragged tangent's frame."""
    f = rt.frame
    return t3m.manifold_dim((f.shape, f.down_ranks, f.left_ranks))


def _ragged_riesz(rt):
    """``Π`` on a ragged tangent's coordinates: the Riesz map of the same arrays read as a covector."""
    return t3m.MANIFOLD.riesz(bvf.T3Cotangent(rt.frame, rt.coordinates))

def _hetero_tangents(seed=0):
    """A list of single-frame UT3Tangents at DIFFERENT ranks (the varying-C rank-sweep case), plus the
    matching ragged T3Tangents for the equivalence checks."""
    np.random.seed(seed)
    us, rs = [], []
    for s in _HETERO:
        x = t3.TuckerTensorTrain.randn(*s)
        _p = bvf.t3_orthogonal_representations(x)
        rb, rv = _p.frame, _p.centers
        ub = ubv.UT3Frame.from_t3frame(rb, **_HETERO_PAD)
        uv = ubv.UT3Variations.from_t3variations(rv, **_HETERO_PAD)
        us.append(ut3m.UT3Tangent(ub, uv))
        rs.append(t3m.T3Tangent(rb, rv))
    return us, rs


# ------------------------------------------------------------------ 3b-4c hardening helpers
# Forced padding STRICTLY above the real max ranks of _STRUCT (nD=3, nU<=4, rL=rR=2; N=6) so EVERY core
# has a padded region (default from_t3 pads to max(ranks), leaving the max-rank core unpadded).
_PAD_T3   = dict(N=8, n=5, r=4)                                  # UniformTuckerTensorTrain.from_t3
_PAD_BV   = dict(N=8, nD=5, nU=5, rL=4, rR=4)                    # from_t3frame / from_t3variations


def _frame(x, force_pad=False):
    """Orthogonal uniform frame + variations of x; force_pad pads every core (vs the tight default)."""
    ux = ut3.UniformTuckerTensorTrain.from_t3(x, **_PAD_T3) if force_pad else ut3.UniformTuckerTensorTrain.from_t3(x)
    return ubv.ut3_orthogonal_representations(ux)


def _corrupt(obj, scale=1e3):
    """Add ``scale`` * garbage to ``obj``'s masked-out (padding) region; the real region is unchanged.

    The contract says padding is garbage-don't-care, so a correct (mask-once) op must be UNAFFECTED by
    this; an op that reads raw padding -- or whose output mask is too permissive -- will leak the garbage.
    ``obj``: UT3Variations / UT3Frame / UniformTuckerTensorTrain (uses its own -- correct -- mask)."""
    scs = obj.supercores
    if isinstance(obj, ubv.UT3Variations):
        ind = ubv.UT3Variations(*[np.ones_like(s) for s in scs], obj.shape, obj.masks).apply_masks().supercores
        new = [sc + scale * (1.0 - i) for sc, i in zip(scs, ind)]
        return ubv.UT3Variations(new[0], new[1], obj.shape, obj.masks)
    if isinstance(obj, ubv.UT3Frame):
        ind = ubv.UT3Frame(*[np.ones_like(s) for s in scs], obj.shape, obj.masks).apply_masks().supercores
        new = [sc + scale * (1.0 - i) for sc, i in zip(scs, ind)]
        return ubv.UT3Frame(new[0], new[1], new[2], new[3], obj.shape, obj.masks)
    if isinstance(obj, ut3.UniformTuckerTensorTrain):
        ind = ut3.UniformTuckerTensorTrain(*[np.ones_like(s) for s in scs], obj.shape, obj.masks).apply_masks().supercores
        new = [sc + scale * (1.0 - i) for sc, i in zip(scs, ind)]
        return ut3.UniformTuckerTensorTrain(new[0], new[1], obj.shape, obj.masks)
    raise TypeError(type(obj))


def _expected_doubled_masks(frame):
    """Independently build the doubled (tucker_edge_mask, tt_edge_mask) from the BASE ranks + the block
    rule of the doubled-rank cores -- a different derivation than utv_to_ut3's concat, so the comparison is
    non-circular. Tucker = prefix-pair [down | up]; TT bond = [R-block | L-block] with honest boundaries
    (R0=0, Ri=right_rank_i; Ld=0, Li=left_rank_i)."""
    nD, nU, rL, rR = frame.nD, frame.nU, frame.rL, frame.rR
    down_r, up_r = np.asarray(frame.down_ranks), np.asarray(frame.up_ranks)        # (d,)  +C
    left_r, right_r = np.asarray(frame.left_ranks), np.asarray(frame.right_ranks)  # (d+1,)+C
    tucker = np.concatenate([np.arange(nD) < down_r[..., None],
                             np.arange(nU) < up_r[..., None]], axis=-1)            # (d,)+C+(nD+nU,)
    q = right_r.copy(); q[0] = 0                                                   # R honest at the left boundary
    p = left_r.copy();  p[-1] = 0                                                  # L honest at the right boundary
    tt = np.concatenate([np.arange(rR) < q[..., None],
                         np.arange(rL) < p[..., None]], axis=-1)                   # (d+1,)+C+(rR+rL,)  [R | L]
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


def _make_tangent(stack_shape=(), K=(), force_pad=False, seed=0):
    np.random.seed(seed)
    B, V = _frame(t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=stack_shape), force_pad=force_pad)
    return ut3m.UT3Tangent(B, _K_variations(B, K) if K else V)


class TestStructureAndInference(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_unstacked_structure(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        v = ut3m.UT3Tangent(*_uniform_frame(x))
        self.assertEqual(v.shape, (4, 5, 6))
        self.assertEqual(v.d, 3)
        self.assertEqual((v.stack_shape, v.frame_stack_shape, v.tangent_stack_shape), ((), (), ()))

    def test_frame_stack_inference(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=(2,))
        v = ut3m.UT3Tangent(*_uniform_frame(x))
        self.assertEqual((v.stack_shape, v.frame_stack_shape, v.tangent_stack_shape), ((2,), (2,), ()))

    def test_tangent_stack_inference(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        B, _ = _uniform_frame(x)
        v = ut3m.UT3Tangent(B, _K_variations(B, (3,)))
        self.assertEqual((v.stack_shape, v.frame_stack_shape, v.tangent_stack_shape), ((3,), (), (3,)))

    def test_tangent_plus_frame_stack_inference(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=(2,))
        B, _ = _uniform_frame(x)
        v = ut3m.UT3Tangent(B, _K_variations(B, (3,)))      # stack K+C = (3, 2)
        self.assertEqual((v.stack_shape, v.frame_stack_shape, v.tangent_stack_shape), ((3, 2), (2,), (3,)))

    def test_repr_and_data(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        B, V = _uniform_frame(x)
        v = ut3m.UT3Tangent(B, V)
        self.assertIn('UT3Tangent', repr(v))
        self.assertEqual(v.data, (B, V))

    def test_validate_rejects_incompatible_pair(self):
        # variations whose tangent stack is fine but masks mismatch the frame -> check_ufv_pair fails.
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        B, _ = _uniform_frame(x)
        bad = ubv.UT3Variations.randn(B.uniform_variation_shapes, B.shape)   # default all-True masks
        with self.assertRaises(ValueError):
            ut3m.UT3Tangent(B, bad)


class TestVectorSpace(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def _v(self, stack_shape=(), K=()):
        x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=stack_shape)
        B, V = _uniform_frame(x)
        if K:
            V = _K_variations(B, K)
        return ut3m.UT3Tangent(B, V)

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
        v = ut3m.UT3Tangent(B, V)
        # a DIFFERENT frame with the SAME masks/shape (perturb the supercores, keep masks) -> frames differ.
        B2 = ubv.UT3Frame(B.down_tucker_supercore + 0.1, B.up_tt_supercore + 0.1,
                          B.left_tt_supercore + 0.1, B.right_tt_supercore + 0.1, B.shape, B.masks)
        v2 = ut3m.UT3Tangent(B2, V.copy())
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
        ind = ufv_masking.ufv_apply_frame_masks(ones + (B.shape, B.masks.data))   # 1 on real slots, 0 on pad
        garbage = tuple(c * i + 999.0 * (1.0 - i) for c, i in zip(B.data[:4], ind))
        B2 = ubv.UT3Frame(*garbage, B.shape, B.masks)
        v = ut3m.UT3Tangent(B, V)
        v2 = ut3m.UT3Tangent(B2, V.copy())
        w = v + v2                                            # same real content -> same frame -> no raise
        self.assertTrue(w.allclose(2.0 * v).all())
        s = ut3m.UT3Tangent.stack_tangents([v, v2])           # stack_tangents guard masked too
        self.assertEqual(s.tangent_stack_shape, (2,))

    def test_add_requires_same_stack(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        B, V = _uniform_frame(x)
        v = ut3m.UT3Tangent(B, V)
        vK = ut3m.UT3Tangent(B, _K_variations(B, (2,)))
        with self.assertRaises(ValueError):
            v + vK

    def test_add_requires_same_masks(self):
        # tangents at bases of DIFFERENT rank -> different masks (structural) -> raises (even unsafe).
        xa = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        xb = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 2, 2), (1, 2, 1, 1))
        va = ut3m.UT3Tangent(*_uniform_frame(xa))
        vb = ut3m.UT3Tangent(*_uniform_frame(xb))
        with self.assertRaises(ValueError):
            va + vb
        with self.assertRaises(ValueError), safety.unsafe():   # structural -> raises even unsafe
            va + vb


class TestCoordinateMetricVsRagged(unittest.TestCase):
    """The equivalence contract: uniform corewise inner/norm/dim == ragged on the real (masked) content."""
    def setUp(self):
        np.random.seed(0)

    def _pair(self, stack_shape=()):
        x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=stack_shape)
        uv = ut3m.UT3Tangent(*_uniform_frame(x))
        _p = bvf.t3_orthogonal_representations(x)
        rb, rv = _p.frame, _p.centers
        return uv, t3m.T3Tangent(rb, rv)

    def test_corewise_norm_matches_ragged(self):
        for stack_shape in [(), (2,)]:
            with self.subTest(stack_shape=stack_shape):
                uv, rv = self._pair(stack_shape)
                self.assertTrue(np.allclose(np.asarray(uv.corewise_norm()),
                                            np.asarray(rv.coordinate_norm())))

    def test_corewise_inner_matches_ragged(self):
        uv, rv = self._pair()
        self.assertTrue(np.allclose(float(uv.corewise_inner(uv)), float(rv.coordinate_dot(rv))))

    def test_normalized_unit_norm(self):
        for stack_shape in [(), (2,)]:
            with self.subTest(stack_shape=stack_shape):
                uv, _ = self._pair(stack_shape)
                self.assertTrue(np.allclose(np.asarray(uv.normalized().corewise_norm()), 1.0))

    def test_corewise_norm_ignores_garbage_padding(self):
        # the uniform layer is a faster ragged: garbage in the masked-out padding must not affect the norm.
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        B, V = _uniform_frame(x)
        clean = float(ut3m.UT3Tangent(B, V).corewise_norm())
        # real-region indicator (1 in real slots, 0 in padding) = apply_masks on an all-ones variation.
        tkv, ttv = V.supercores
        ones = ubv.UT3Variations(np.ones_like(tkv), np.ones_like(ttv), V.shape, V.masks).apply_masks()
        m_tkv, m_ttv = ones.supercores
        ck_tkv, ck_ttv = V.apply_masks().supercores            # clean real content, padding already 0
        corrupt = ubv.UT3Variations(ck_tkv + 100.0 * (1.0 - m_tkv),  # garbage ONLY in the padding
                                    ck_ttv + 100.0 * (1.0 - m_ttv), V.shape, V.masks)
        self.assertTrue(np.allclose(float(ut3m.UT3Tangent(B, corrupt).corewise_norm()), clean))

    def test_ufv_corewise_inner_backend_entry_point(self):
        # The raw-tuple backend twin `utv_corewise_inner` (which `corewise_inner` delegates to) is a
        # first-class capability for raw-.data users; pin it directly for the unstacked (n_stack=0 scalar)
        # and frame-stacked (n_stack=1, keeps C) cases against the frontend delegate.
        for stack_shape in [(), (2,)]:
            with self.subTest(stack_shape=stack_shape):
                uv, _ = self._pair(stack_shape)
                back = np.asarray(utv_operations.utv_corewise_inner(
                    uv.variations.data, uv.variations.data, len(stack_shape)))
                front = np.asarray(uv.corewise_inner(uv))
                self.assertEqual(back.shape, front.shape)          # () unstacked, (2,) frame-stacked
                self.assertTrue(np.allclose(back, front))

    def test_ufv_corewise_inner_garbage_robust(self):
        # Raw-tuple garbage-robustness: the backend masks internally, so big finite garbage in the
        # masked-out padding leaves the coordinate dot unchanged (never summed).
        uv, _ = self._pair()
        V = uv.variations
        clean = float(utv_operations.utv_corewise_inner(V.data, V.data, 0))
        tkv, ttv = V.supercores
        m_tkv, m_ttv = ubv.UT3Variations(np.ones_like(tkv), np.ones_like(ttv),
                                         V.shape, V.masks).apply_masks().supercores
        ck_tkv, ck_ttv = V.apply_masks().supercores                # clean real content; padding already 0
        garb = (ck_tkv + 1e6 * (1.0 - m_tkv), ck_ttv + 1e6 * (1.0 - m_ttv), V.shape, V.masks.data)
        self.assertTrue(np.allclose(float(utv_operations.utv_corewise_inner(garb, V.data, 0)), clean))


class TestCheckersAndDimension(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_is_orthogonal_matches_frame(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=(2,))
        B, V = _uniform_frame(x)
        v = ut3m.UT3Tangent(B, V)
        self.assertTrue(np.array_equal(np.asarray(v.is_orthogonal()), np.asarray(B.is_orthogonal())))
        self.assertTrue(v.is_orthogonal().all())

    def test_minimal_rank_checkers_delegate(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        B, V = _uniform_frame(x)
        v = ut3m.UT3Tangent(B, V)
        self.assertEqual(bool(v.has_minimal_ranks), bool(B.has_minimal_ranks))
        self.assertEqual(bool(v.has_numerically_minimal_ranks()), bool(B.has_numerically_minimal_ranks()))

    def test_tangent_space_dimension_unstacked_int_matches_ragged(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        v = ut3m.UT3Tangent(*_uniform_frame(x))
        _p = bvf.t3_orthogonal_representations(x)
        rb, rv = _p.frame, _p.centers
        d = v.tangent_space_dimension
        self.assertIsInstance(d, int)
        self.assertEqual(d, _ragged_dim(t3m.T3Tangent(rb, rv)))

    def test_tangent_space_dimension_stacked_array(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=(2,))
        v = ut3m.UT3Tangent(*_uniform_frame(x))
        d = v.tangent_space_dimension
        self.assertEqual(np.asarray(d).shape, (2,))
        # each base point has the same structure here, so the per-element dims agree with the ragged dim.
        _p = bvf.t3_orthogonal_representations(x)
        rb, rv = _p.frame, _p.centers
        # ragged stacked dim is a single int (shared ranks); compare every uniform element to it.
        self.assertTrue(np.all(np.asarray(d) == _ragged_dim(t3m.T3Tangent(rb, rv))))

    def test_dimension_shared_with_K_is_frame_stack_shaped(self):
        # K vectors share the frame -> the tangent-space dimension is per base point (shape C), not K+C.
        x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=(2,))
        B, _ = _uniform_frame(x)
        v = ut3m.UT3Tangent(B, _K_variations(B, (3,)))         # stack K+C=(3,2)
        self.assertEqual(np.asarray(v.tangent_space_dimension).shape, (2,))   # == frame stack C


class TestReverseAndDtype(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_reverse_reverses_both(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        B, V = _uniform_frame(x)
        v = ut3m.UT3Tangent(B, V)
        r = v.reverse()
        self.assertEqual(r.shape, (6, 5, 4))
        # reversing twice is identity (on the real content)
        self.assertTrue(r.reverse().allclose(v).all())

    def test_copy_is_independent(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        v = ut3m.UT3Tangent(*_uniform_frame(x))
        c = v.copy()
        self.assertTrue(c.allclose(v).all())
        self.assertIsNot(c.frame.down_tucker_supercore, v.frame.down_tucker_supercore)

    @unittest.skipUnless(HAS_JAX, "jax not installed")
    def test_to_jax_to_numpy_roundtrip(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        v = ut3m.UT3Tangent(*_uniform_frame(x))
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
        v = ut3m.UT3Tangent(B, V)
        z = ut3m.UT3Tangent.zeros(B)
        self.assertTrue((v + z).allclose(v).all())
        self.assertTrue(np.allclose(float(z.corewise_norm()), 0.0))

    def test_zeros_K_stack_masks_match_frame(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=(2,))
        B, _ = _uniform_frame(x)
        z = ut3m.UT3Tangent.zeros(B, stack_shape=(3,))
        self.assertEqual(z.stack_shape, (3, 2))
        ubv.check_ufv_pair(z.frame, z.variations)              # masks broadcast over K stay consistent
        self.assertTrue(np.allclose(np.asarray(z.corewise_norm()), 0.0))

    def test_zeros_like(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        B, _ = _uniform_frame(x)
        v = ut3m.UT3Tangent(B, _K_variations(B, (3,)))
        z = ut3m.UT3Tangent.zeros_like(v)
        self.assertEqual(z.stack_shape, v.stack_shape)
        self.assertTrue(np.allclose(np.asarray(z.corewise_norm()), 0.0))

    def test_unit_is_nonzero_single_entry(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        B, _ = _uniform_frame(x)
        u = ut3m.UT3Tangent.unit(B, (False, 0, (0, 0)))        # one tucker-variation entry
        ubv.check_ufv_pair(u.frame, u.variations)
        self.assertGreater(float(u.corewise_norm()), 0.0)


@unittest.skipUnless(HAS_JAX, "jax not installed")
class TestPytree(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_flatten_unflatten_roundtrip(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        v = ut3m.UT3Tangent(*_uniform_frame(x)).to_jax()
        leaves, treedef = jax.tree_util.tree_flatten(v)
        v2 = jax.tree_util.tree_unflatten(treedef, leaves)
        self.assertTrue(v2.to_numpy().allclose(v.to_numpy()).all())

    def test_jit_identity_keeps_masks_concrete(self):
        # the frame flows as a traced leaf; the masks ride as static aux -> a jitted identity round-trips.
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        v = ut3m.UT3Tangent(*_uniform_frame(x)).to_jax()
        out = jax.jit(lambda t: t * 2.0)(v)
        self.assertTrue(out.to_numpy().allclose((v * 2.0).to_numpy()).all())

    def test_jit_corewise_norm(self):
        # the xnp reduction path under a trace: a stray np.* on a tracer would raise. Masks stay host.
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        v = ut3m.UT3Tangent(*_uniform_frame(x)).to_jax()
        n = jax.jit(lambda t: t.corewise_norm())(v)
        self.assertGreater(float(n), 0.0)


class TestStackUnstack(unittest.TestCase):
    """3b-1b: the tangent stack/unstack conversions (tree <-> stacked tangent) + sum_tangents over K."""
    def setUp(self):
        np.random.seed(0)

    def _v(self, stack_shape=(), K=()):
        x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=stack_shape)
        B, V = _uniform_frame(x)
        return ut3m.UT3Tangent(B, _K_variations(B, K) if K else V)

    # ------- tangent (K) stack -------
    def test_unstack_stack_tangents_roundtrip(self):
        v = self._v(K=(3,))
        leaves = v.unstack_tangents()
        self.assertEqual(len(leaves), 3)
        self.assertTrue(all(t.tangent_stack_shape == () and t.frame_stack_shape == () for t in leaves))
        self.assertTrue(all(t.frame is v.frame for t in leaves))            # one shared frame across K
        self.assertTrue(ut3m.UT3Tangent.stack_tangents(leaves).allclose(v).all())

    def test_unstack_stack_tangents_over_frame_stack(self):
        v = self._v(stack_shape=(2,), K=(3,))                               # K+C = (3, 2)
        leaves = v.unstack_tangents()                                       # peel K=3, each leaf frame_stack=(2,)
        self.assertEqual(len(leaves), 3)
        self.assertTrue(all(t.frame_stack_shape == (2,) and t.tangent_stack_shape == () for t in leaves))
        self.assertTrue(ut3m.UT3Tangent.stack_tangents(leaves).allclose(v).all())

    def test_stack_tangents_requires_same_frame(self):
        v = self._v(K=())
        B2 = ubv.UT3Frame(v.frame.down_tucker_supercore + 0.1, v.frame.up_tt_supercore + 0.1,
                          v.frame.left_tt_supercore + 0.1, v.frame.right_tt_supercore + 0.1,
                          v.frame.shape, v.frame.masks)
        v2 = ut3m.UT3Tangent(B2, v.variations.copy())
        with self.assertRaises(ValueError):
            ut3m.UT3Tangent.stack_tangents((v, v2))
        with safety.unsafe():                                              # numerical check skipped
            self.assertEqual(ut3m.UT3Tangent.stack_tangents((v, v2)).tangent_stack_shape, (2,))

    # ------- frame (C) stack -------
    def test_unstack_stack_frame_roundtrip(self):
        v = self._v(stack_shape=(2,), K=(3,))
        leaves = v.unstack_frame()                                          # peel C=2, each leaf tangent_stack=(3,)
        self.assertEqual(len(leaves), 2)
        self.assertTrue(all(t.frame_stack_shape == () and t.tangent_stack_shape == (3,) for t in leaves))
        self.assertTrue(ut3m.UT3Tangent.stack_frame(leaves).allclose(v).all())

    def test_stack_frame_requires_matching_padded_dims_and_K(self):
        a = self._v(stack_shape=(), K=())
        # different tangent stack K -> reject
        b = self._v(stack_shape=(), K=(2,))
        with self.assertRaises(ValueError):
            ut3m.UT3Tangent.stack_frame((a, b))

    # ------- varying ranks across C (the rank-sweep use case) -------
    def test_stack_frame_varying_C_ranks(self):
        us, rs = _hetero_tangents()
        stacked = ut3m.UT3Tangent.stack_frame(us)                          # different frame ranks in one C batch
        self.assertEqual(stacked.frame_stack_shape, (2,))
        # per-element tangent-space dims differ and match the per-model ragged dims
        dims = np.asarray(stacked.tangent_space_dimension)
        self.assertEqual(dims.shape, (2,))
        self.assertEqual(list(dims), [_ragged_dim(rs[0]), _ragged_dim(rs[1])])
        self.assertNotEqual(dims[0], dims[1])                              # genuinely varying
        # unstack recovers each model
        back = stacked.unstack_frame()
        self.assertTrue(back[0].allclose(us[0]).all() and back[1].allclose(us[1]).all())

    def test_varying_C_corewise_norm_per_element_vs_ragged(self):
        us, rs = _hetero_tangents()
        stacked = ut3m.UT3Tangent.stack_frame(us)
        un = np.asarray(stacked.corewise_norm())
        self.assertTrue(np.allclose(un, [float(rs[0].coordinate_norm()), float(rs[1].coordinate_norm())]))

    # ------- K-stack equivalence vs the ragged T3Tangent (the deferred 3b-1a check) -------
    def test_K_stack_equivalence_vs_ragged(self):
        v = self._v(K=(3,))
        un = np.asarray(v.corewise_norm())                                 # per-K uniform norms
        for k, leaf in enumerate(v.unstack_tangents()):
            rt = t3m.T3Tangent(leaf.frame.to_t3frame(), leaf.variations.to_t3variations())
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
        v = ut3m.UT3Tangent(B, _K_variations(B, (2, 3)))                   # K = (2, 3)
        s = v.sum_tangents(axis=0)                                         # sum the outer K axis -> K=(3,)
        self.assertEqual(s.tangent_stack_shape, (3,))
        # cross-check against an explicit sum over that axis of the masked supercores
        tkv = np.asarray(v.variations.apply_masks().tucker_variations).sum(axis=1)
        self.assertTrue(np.allclose(np.asarray(s.variations.apply_masks().tucker_variations), tkv))

    @unittest.skipUnless(HAS_JAX, "jax not installed")
    def test_stack_frame_jax_supercores_host_masks(self):
        us, _ = _hetero_tangents()
        stacked = ut3m.UT3Tangent.stack_frame([t.to_jax() for t in us])
        import t3toolbox.backend.base.common as common
        self.assertTrue(stacked.contains_jax)
        self.assertTrue(all(common.is_jax_ndarray(sc) for sc in stacked.variations.supercores))
        self.assertTrue(all(common.is_numpy_ndarray(m) for m in stacked.variations.masks.data))


def _full_unstack(v):
    """Fully unstack a UT3Tangent into a FLAT list of single-element (unstacked) tangents, K-major then C.

    Handles multi-axis stacks: `unstack_tangents` / `unstack_frame` return a NESTED tree for a multi-axis
    stack, so flatten it (row-major, matching `reshape(d, -1)` order) before recursing."""
    if not v.stack_shape:
        return [v]
    sub = v.unstack_tangents() if v.tangent_stack_shape else v.unstack_frame()
    out = []
    for leaf in ut3m._flatten_tangents(sub):        # flatten the (possibly nested) tree, row-major
        out.extend(_full_unstack(leaf))
    return out


def _ragged_dense(leaf, shift):  # leaf: an unstacked UT3Tangent -> ragged dense ground truth
    rt = leaf.to_t3tangent()
    return (_ragged_base_point(rt).as_tangent() + rt if shift else rt).to_dense()


class TestDoubledRankToDense(unittest.TestCase):
    """3b-2: the doubled-rank keystone -- UT3Tangent.to_ut3 / to_dense verified per stack element against
    the ragged T3Tangent.to_dense (the equivalence contract), across structures / stacks / shift modes."""
    def setUp(self):
        np.random.seed(0)

    def _check(self, v, shift):
        dense = np.asarray(v.to_dense(include_shift=shift))                 # stack (K+C) + (N..)
        flat = _full_unstack(v)
        dflat = dense.reshape((-1,) + dense.shape[len(v.stack_shape):])
        for i, leaf in enumerate(flat):
            o = _ragged_dense(leaf, shift)
            self.assertLess(float(np.linalg.norm(dflat[i] - o)) / (float(np.linalg.norm(o)) + 1e-30), 1e-10)

    def test_structures_and_stacks(self):
        structs = [((4, 5, 6), (2, 3, 2), (1, 2, 2, 1)),                    # d=3
                   ((4, 5), (2, 3), (1, 2, 1)),                             # d=2
                   ((4, 5, 6, 7), (2, 3, 2, 3), (1, 2, 3, 2, 1))]           # d=4, rL != rR per bond
        for s in structs:
            B, V = _uniform_frame(t3.TuckerTensorTrain.randn(*s))
            for shift in (False, True):
                with self.subTest(s=s, shift=shift):
                    self._check(ut3m.UT3Tangent(B, V), shift)

    def test_frame_and_tangent_stacks(self):
        # all of _CONFIGS: C / K / K+C / forced-pad / multi-axis C / multi-axis K (D, E)
        for ss, K, fp in _CONFIGS:
            v = _make_tangent(ss, K, fp)
            for shift in (False, True):
                with self.subTest(ss=ss, K=K, fp=fp, shift=shift):
                    self._check(v, shift)

    def test_varying_C_ranks(self):
        us, _ = _hetero_tangents()
        v = ut3m.UT3Tangent.stack_frame(us)                                # different ranks across C
        for shift in (False, True):
            with self.subTest(shift=shift):
                self._check(v, shift)

    def test_to_ut3_is_doubled_uniform_t3(self):
        B, V = _uniform_frame(t3.TuckerTensorTrain.randn(*_STRUCT))
        du = ut3m.UT3Tangent(B, V).to_ut3()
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

    def test_d1_not_implemented(self):
        import t3toolbox.backend.algebra.utv_operations as utv_operations
        B, V = _uniform_frame(t3.TuckerTensorTrain.randn(*_STRUCT))
        # call the backend with a faked d=1 by slicing to one core is fragile; instead assert the guard
        # message is reachable through a genuine d=1 build path is out of scope -- check the guard directly.
        with self.assertRaises(NotImplementedError):
            # craft a minimal d=1 .data pair (square bonds so shapes are valid) to hit the guard
            d1_frame = (np.random.randn(1, 2, 5), np.random.randn(1, 1, 2, 1), np.random.randn(1, 1, 2, 1),
                        np.random.randn(1, 1, 2, 1), (5,),
                        (np.ones((1, 2), bool), np.ones((1, 1), bool), np.ones((2, 1), bool), np.ones((2, 1), bool)))
            d1_var = (np.random.randn(1, 1, 5), np.random.randn(1, 1, 2, 1), (5,),
                      (np.ones((1, 2), bool), np.ones((1, 1), bool), np.ones((1, 1), bool), np.ones((1, 1), bool)))
            utv_operations.utv_to_ut3(d1_frame, d1_var)

    @unittest.skipUnless(HAS_JAX, "jax not installed")
    def test_jit_to_dense(self):
        # the doubled build + dense under a trace: supercores flow through xnp, masks stay host constants.
        B, V = _uniform_frame(t3.TuckerTensorTrain.randn(*_STRUCT))
        v = ut3m.UT3Tangent(B, V).to_jax()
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
            v = _make_tangent(ss, K, fp)
            ru = _wrap_ut3(self.utv_operations.utv_retract(
                v.frame.data, ufv_operations.ufv_centers_from_carrier_frame(v.frame.data), v.variations.data))
            with self.subTest(ss=ss, K=K, fp=fp):
                self.assertTrue(_is_prefix(ru.masks.tucker_edge_mask))
                self.assertTrue(_is_prefix(ru.masks.tt_edge_mask))

    def test_gauge_preserves_masks(self):
        for which in ('utv_orthogonal_gauge_projection', 'utv_oblique_gauge_projection'):
            for ss, K, fp in _CONFIGS:
                v = _make_tangent(ss, K, fp)
                gd = getattr(self.utv_operations, which)(v.frame.data, v.variations.data)
                with self.subTest(which=which, ss=ss, K=K, fp=fp):
                    self.assertEqual(_wrap_var(gd).masks, v.variations.masks)   # gauge must not change the masks

    def test_project_masks_are_gauge_masks(self):
        for ss, _K, fp in [c for c in _CONFIGS if not c[1]]:                    # project is C-only (no K)
            B, _ = _frame(t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=ss), force_pad=fp)
            xu = (ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=ss), **_PAD_T3)
                  if fp else ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=ss)))
            pv = _wrap_var(self.utv_operations.utv_project_ut3_onto_tangent_space(B.data, xu.data))
            with self.subTest(ss=ss, fp=fp):
                self.assertEqual(pv.masks, ubv.UT3Variations._variation_masks_of(B))

    def test_stack_unstack_preserves_masks(self):
        # full unstack then restack: the masks must round-trip exactly (array-level, not just dense)
        v = _make_tangent((2,), (3,))
        for leaf in _full_unstack(v):
            back = ut3m.UT3Tangent.from_t3tangent(leaf.to_t3tangent())
            self.assertEqual(back.variations.masks, leaf.variations.masks)
        # varying-C stack_frame preserves each element's (different) masks
        us, _ = _hetero_tangents()
        stacked = ut3m.UT3Tangent.stack_frame(us)
        for i, leaf in enumerate(stacked.unstack_frame()):
            self.assertEqual(leaf.variations.masks, us[i].variations.masks)

    def test_doubled_masks_varying_C(self):
        us, _ = _hetero_tangents()
        v = ut3m.UT3Tangent.stack_frame(us)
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

    def _bv(self, ss, K, fp):
        v = _make_tangent(ss, K, fp)
        return v.frame, v.variations

    def test_tangent_to_ut3(self):
        for ss, K, fp in _CONFIGS:
            B, V = self._bv(ss, K, fp)
            Bc, Vc = _corrupt(B), _corrupt(V)
            for shift in (False, True):
                clean = np.asarray(ut3m.UT3Tangent(B, V).to_dense(include_shift=shift))
                dirty = np.asarray(ut3m.UT3Tangent(Bc, Vc).to_dense(include_shift=shift))
                with self.subTest(ss=ss, K=K, fp=fp, shift=shift):
                    self.assertTrue(np.allclose(clean, dirty, atol=1e-9))

    def test_retract(self):
        for ss, K, fp in _CONFIGS:
            B, V = self._bv(ss, K, fp)
            clean = np.asarray(_wrap_ut3(self.utv_operations.utv_retract(
                B.data, ufv_operations.ufv_centers_from_carrier_frame(B.data), V.data)).to_dense())
            Bc = _corrupt(B)
            dirty = np.asarray(_wrap_ut3(self.utv_operations.utv_retract(
                Bc.data, ufv_operations.ufv_centers_from_carrier_frame(Bc.data), _corrupt(V).data)).to_dense())
            with self.subTest(ss=ss, K=K, fp=fp):
                self.assertTrue(np.allclose(clean, dirty, atol=1e-9))

    def test_gauge(self):
        for which in ('utv_orthogonal_gauge_projection', 'utv_oblique_gauge_projection'):
            for ss, K, fp in _CONFIGS:
                B, V = self._bv(ss, K, fp)
                proj = getattr(self.utv_operations, which)
                clean = np.asarray(ut3m.UT3Tangent(B, _wrap_var(proj(B.data, V.data))).to_dense())
                dirty = np.asarray(ut3m.UT3Tangent(B, _wrap_var(proj(_corrupt(B).data, _corrupt(V).data))).to_dense())
                with self.subTest(which=which, ss=ss, K=K, fp=fp):
                    self.assertTrue(np.allclose(clean, dirty, atol=1e-9))

    def test_gauge_residual(self):
        for ss, K, fp in _CONFIGS:
            B, V = self._bv(ss, K, fp)
            clean = np.asarray(self.utv_operations.utv_gauge_residual(B.data, V.data))
            dirty = np.asarray(self.utv_operations.utv_gauge_residual(_corrupt(B).data, _corrupt(V).data))
            with self.subTest(ss=ss, K=K, fp=fp):
                self.assertTrue(np.allclose(clean, dirty, atol=1e-9))

    def test_project(self):
        for ss, _K, fp in [c for c in _CONFIGS if not c[1]]:                    # project is C-only
            B, _ = _frame(t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=ss), force_pad=fp)
            xt = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=ss)
            xu = ut3.UniformTuckerTensorTrain.from_t3(xt, **_PAD_T3) if fp else ut3.UniformTuckerTensorTrain.from_t3(xt)
            clean = np.asarray(ut3m.UT3Tangent(B, _wrap_var(self.utv_operations.utv_project_ut3_onto_tangent_space(B.data, xu.data))).to_dense())
            dirty = np.asarray(ut3m.UT3Tangent(B, _wrap_var(self.utv_operations.utv_project_ut3_onto_tangent_space(_corrupt(B).data, _corrupt(xu).data))).to_dense())
            with self.subTest(ss=ss, fp=fp):
                self.assertTrue(np.allclose(clean, dirty, atol=1e-9))


class TestRetract(unittest.TestCase):
    """3b-2: backend retract (shifted doubled-rank -> mask-truncated T3-SVD back to the frame ranks),
    verified per stack element against the ragged tv_operations.tv_retract."""
    def setUp(self):
        np.random.seed(0)
        import t3toolbox.backend.algebra.utv_operations as utv_operations
        import t3toolbox.backend.algebra.tv_operations as tops
        self.utv_operations, self.tops = utv_operations, tops

    def _check(self, v):
        ru = _wrap_ut3(self.utv_operations.utv_retract(
                v.frame.data, ufv_operations.ufv_centers_from_carrier_frame(v.frame.data), v.variations.data))
        # retracted padded dims = max actual rank across the stack, never exceeding the frame padding
        self.assertLessEqual(ru.n, v.frame.nD)
        self.assertLessEqual(ru.r, v.frame.rL)
        self.assertTrue(_is_prefix(ru.masks.tucker_edge_mask) and _is_prefix(ru.masks.tt_edge_mask))  # canonical
        dense = np.asarray(ru.to_dense())
        flat = _full_unstack(v)
        dflat = dense.reshape((-1,) + dense.shape[len(v.stack_shape):])
        # per-element ranks, K-major-then-C (matches _full_unstack); ground truth = the ragged retract
        utk = np.asarray(ru.tucker_ranks).reshape(ru.d, -1)
        utt = np.asarray(ru.tt_ranks).reshape(ru.d + 1, -1)
        for i, leaf in enumerate(flat):
            rframe = leaf.frame.to_t3frame().data
            rT = t3.TuckerTensorTrain(*self.tops.tv_retract(rframe, fv_operations.fv_centers_from_carrier_frame(rframe),
                                                         leaf.variations.to_t3variations()))
            rd = rT.to_dense()
            self.assertLess(float(np.linalg.norm(dflat[i] - rd)) / (float(np.linalg.norm(rd)) + 1e-30), 1e-9)
            # STRICTNESS: the retracted ranks/masks must match the ragged ground truth EXACTLY -- this is
            # what catches a phantom (too-permissive) mask that the dense check alone is blind to.
            self.assertEqual(tuple(int(x) for x in utk[:, i]), tuple(rT.tucker_ranks))
            self.assertEqual(tuple(int(x) for x in utt[:, i]), tuple(rT.tt_ranks))

    def test_stacks(self):
        for ss, K, fp in _CONFIGS:                                          # +forced-pad, +multi-axis (D, E)
            with self.subTest(ss=ss, K=K, fp=fp):
                self._check(_make_tangent(ss, K, fp))

    def test_varying_C_ranks(self):
        us, _ = _hetero_tangents()
        self._check(ut3m.UT3Tangent.stack_frame(us))

    @unittest.skipUnless(HAS_JAX, "jax not installed")
    def test_jit_retract(self):
        # retract under a trace: supercores flow through xnp; masks/shape stay host constants (closed over).
        B, V = _uniform_frame(t3.TuckerTensorTrain.randn(*_STRUCT))
        Bj, Vj = B.to_jax(), V.to_jax()
        bsh, bmk = Bj.data[4], Bj.data[5]
        vsh, vmk = Vj.data[2], Vj.data[3]

        def f(u, dn, lt, rt, tk, tt):
            fd = (u, dn, lt, rt, bsh, bmk)
            rd = self.utv_operations.utv_retract(fd, ufv_operations.ufv_centers_from_carrier_frame(fd), (tk, tt, vsh, vmk))
            return _wrap_ut3(rd).to_dense()

        dense = np.asarray(jax.jit(f)(Bj.data[0], Bj.data[1], Bj.data[2], Bj.data[3], Vj.data[0], Vj.data[1]))
        ref = np.asarray(_wrap_ut3(self.utv_operations.utv_retract(
            B.data, ufv_operations.ufv_centers_from_carrier_frame(B.data), V.data)).to_dense())   # float64 ground truth
        self.assertTrue(np.allclose(dense, ref, rtol=1e-3, atol=1e-3))              # jit is float32


def _wrap_var(vd):
    return ubv.UT3Variations(vd[0], vd[1], vd[2], ubv.UT3VariationsMasks(*vd[3]))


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
        return ut3m.UT3Tangent(v.frame, _wrap_var(proj(v.frame.data, v.variations.data)))

    def _ragged(self, leaf):
        return leaf.to_t3tangent()

    def test_gauge_residual_matches_ragged(self):
        for ss in [(), (2,)]:
            B, V = _uniform_frame(t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=ss))
            v = ut3m.UT3Tangent(B, V)
            ures = np.asarray(v.gauge_residual).reshape(-1)
            for i, leaf in enumerate(_full_unstack(v)):
                with self.subTest(ss=ss, i=i):
                    self.assertAlmostEqual(float(ures[i]), float(np.asarray(self._ragged(leaf).gauge_residual)), places=10)

    def test_is_gauged_false_then_true(self):
        B, V = _uniform_frame(t3.TuckerTensorTrain.randn(*_STRUCT))
        v = ut3m.UT3Tangent(B, V)
        self.assertFalse(bool(v.is_gauged().all()))                         # random variations: ungauged
        for which in ('utv_orthogonal_gauge_projection', 'utv_oblique_gauge_projection'):
            with self.subTest(which=which):
                self.assertTrue(bool(self._gauged_tangent(v, which).is_gauged(atol=1e-9).all()))

    def test_orthogonal_gauge_matches_ragged_dense(self):
        # orthogonal projection CHANGES the tangent vector -- compare the changed dense vs ragged per element
        for ss, K, fp in _CONFIGS:                                          # incl. K (item C), forced-pad, multi-axis
            v = _make_tangent(ss, K, fp)
            ug = self._gauged_tangent(v, 'utv_orthogonal_gauge_projection')
            dense = np.asarray(ug.to_dense()); dflat = dense.reshape((-1,) + dense.shape[len(v.stack_shape):])
            for i, leaf in enumerate(_full_unstack(v)):
                rt = self._ragged(leaf)
                rg = t3m.T3Tangent(rt.frame, tuple(self.tops.tv_orthogonal_gauge_projection(rt.frame.data, rt.coordinates)))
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

    def test_varying_C(self):
        us, rs = _hetero_tangents()
        v = ut3m.UT3Tangent.stack_frame(us)
        # per-element residual matches each ragged model
        ures = np.asarray(v.gauge_residual)
        self.assertTrue(np.allclose(ures, [float(np.asarray(r.gauge_residual)) for r in rs]))
        # both projections gauge a varying-C stack; oblique preserves it
        self.assertTrue(bool(self._gauged_tangent(v, 'utv_orthogonal_gauge_projection').is_gauged().all()))
        ob = self._gauged_tangent(v, 'utv_oblique_gauge_projection')
        self.assertTrue(bool(ob.is_gauged().all()))
        self.assertLess(float(np.linalg.norm(np.asarray(ob.to_dense()) - np.asarray(v.to_dense())))
                        / (float(np.linalg.norm(np.asarray(v.to_dense()))) + 1e-30), 1e-10)

    @unittest.skipUnless(HAS_JAX, "jax not installed")
    def test_jit_gauge(self):
        B, V = _uniform_frame(t3.TuckerTensorTrain.randn(*_STRUCT))
        v = ut3m.UT3Tangent(B, V).to_jax()
        res = jax.jit(lambda t: t.gauge_residual)(v)                        # gauge_residual under a trace
        self.assertTrue(np.allclose(float(res), float(ut3m.UT3Tangent(B, V).gauge_residual), atol=1e-4))

    @unittest.skipUnless(HAS_JAX, "jax not installed")
    def test_jit_oblique_scan(self):
        # the oblique TT step is an xscan (compile body once, not d unrolled copies); confirm it jits and
        # still preserves the tangent under a trace. d=4 so the scan iterates a few times.
        B, V = _uniform_frame(t3.TuckerTensorTrain.randn((4, 5, 6, 7), (2, 3, 2, 3), (1, 2, 3, 2, 1)))
        Bj, Vj = B.to_jax(), V.to_jax()
        bsh, bmk, vsh, vmk = Bj.data[4], Bj.data[5], Vj.data[2], Vj.data[3]

        def f(u, dn, lt, rt, tk, tt):
            bd = (u, dn, lt, rt, bsh, bmk)
            vd = self.utv_operations.utv_oblique_gauge_projection(bd, (tk, tt, vsh, vmk))
            return ut3m.UT3Tangent(ut3m._ut3frame_from_data(bd), _wrap_var(vd)).to_dense()

        dense = np.asarray(jax.jit(f)(Bj.data[0], Bj.data[1], Bj.data[2], Bj.data[3], Vj.data[0], Vj.data[1]))
        ref = np.asarray(ut3m.UT3Tangent(B, V).to_dense())                  # oblique preserves the tangent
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
        B = ubv.ut3_orthogonal_representations(ut3.UniformTuckerTensorTrain.from_t3(p))[0]
        xu = ut3.UniformTuckerTensorTrain.from_t3(x)
        uv = ut3m.UT3Tangent(B, _wrap_var(self.utv_operations.utv_project_ut3_onto_tangent_space(B.data, xu.data)))
        rb = B.to_t3frame()
        rvar = self.tops.tv_project_t3_onto_tangent_space(rb.data, x.data)
        rd = t3m.T3Tangent(rb, tuple(rvar)).to_dense()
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
            ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(S, (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,))))[0]
        xs = t3.TuckerTensorTrain.randn(S, (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,))
        xu = ut3.UniformTuckerTensorTrain.from_t3(xs)
        uv = ut3m.UT3Tangent(B, _wrap_var(self.utv_operations.utv_project_ut3_onto_tangent_space(B.data, xu.data)))
        ud = np.asarray(uv.to_dense())
        rb_tree, x_tree = B.to_t3frame(), xs.unstack()
        for i in range(2):
            rvar = self.tops.tv_project_t3_onto_tangent_space(rb_tree[i].data, x_tree[i].data)
            rd = t3m.T3Tangent(rb_tree[i], tuple(rvar)).to_dense()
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
        uv = ut3m.UT3Tangent(B, _wrap_var(self.utv_operations.utv_project_ut3_onto_tangent_space(B.data, xu.data)))
        ud = np.asarray(uv.to_dense())
        for i in range(2):
            rvar = self.tops.tv_project_t3_onto_tangent_space(bases[i].to_t3frame().data, xs[i][1].data)
            rd = t3m.T3Tangent(bases[i].to_t3frame(), tuple(rvar)).to_dense()
            self.assertLess(float(np.linalg.norm(ud[i] - rd)) / (float(np.linalg.norm(rd)) + 1e-30), 1e-10)
        self.assertTrue(bool(uv.is_gauged().all()))

    @unittest.skipUnless(HAS_JAX, "jax not installed")
    def test_jit_project(self):
        B = ubv.ut3_orthogonal_representations(
            ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(*_STRUCT)))[0].to_jax()
        xu = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(*_STRUCT)).to_jax()
        bsh, bmk, xsh, xmk = B.data[4], B.data[5], xu.data[2], xu.data[3]

        def f(u, dn, lt, rt, xtk, xtt):
            vd = self.utv_operations.utv_project_ut3_onto_tangent_space((u, dn, lt, rt, bsh, bmk), (xtk, xtt, xsh, xmk))
            return ut3m.UT3Tangent(ut3m._ut3frame_from_data((u, dn, lt, rt, bsh, bmk)), _wrap_var(vd)).to_dense()

        dense = np.asarray(jax.jit(f)(B.data[0], B.data[1], B.data[2], B.data[3], xu.data[0], xu.data[1]))
        ref = np.asarray(ut3m.UT3Tangent(B.to_numpy(), _wrap_var(self.utv_operations.utv_project_ut3_onto_tangent_space(
            B.to_numpy().data, xu.to_numpy().data))).to_dense())
        self.assertTrue(np.allclose(dense, ref, rtol=1e-3, atol=1e-3))


class TestCrossLayerConverters(unittest.TestCase):
    """3b-4: UT3Tangent <-> T3Tangent (to_t3tangent / from_t3tangent)."""
    def setUp(self):
        np.random.seed(0)

    def test_to_t3tangent_unstacked(self):
        B, V = _uniform_frame(t3.TuckerTensorTrain.randn(*_STRUCT))
        v = ut3m.UT3Tangent(B, V)
        rt = v.to_t3tangent()
        self.assertIsInstance(rt, t3m.T3Tangent)
        for shift in (False, True):
            self.assertLess(float(np.linalg.norm(np.asarray(_ragged_dense(v, shift))
                                                 - np.asarray(v.to_dense(include_shift=shift)))), 1e-10)

    def test_roundtrip_preserves_tangent(self):
        for ss, K in [((), ()), ((2,), ()), ((), (3,))]:
            B, V = _uniform_frame(t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=ss))
            v = ut3m.UT3Tangent(B, _K_variations(B, K) if K else V)
            # for a stacked v, to_t3tangent is a tree -> round-trip per leaf
            for leaf in _full_unstack(v):
                back = ut3m.UT3Tangent.from_t3tangent(leaf.to_t3tangent())
                with self.subTest(ss=ss, K=K):
                    self.assertLess(float(np.linalg.norm(np.asarray(back.to_dense()) - np.asarray(leaf.to_dense()))), 1e-10)

    def test_to_t3tangent_stacked_tree(self):
        B, V = _uniform_frame(t3.TuckerTensorTrain.randn(*_STRUCT))
        v = ut3m.UT3Tangent(B, _K_variations(B, (3,)))
        tree = v.to_t3tangent()
        self.assertEqual(len(tree), 3)
        vd = np.asarray(v.to_dense())
        for i in range(3):
            self.assertLess(float(np.linalg.norm(np.asarray(tree[i].to_dense()) - vd[i])), 1e-10)

    def test_from_t3tangent_K_stacked(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        rb = bvf.t3_orthogonal_representations(x).frame
        rt = t3m.MANIFOLD.randn(rb, stack_shape=(3,), entrywise=True)
        u = ut3m.UT3Tangent.from_t3tangent(rt)
        self.assertEqual(u.stack_shape, (3,))
        ud = np.asarray(u.to_dense())
        self.assertTrue(np.allclose(ud, np.asarray(rt.to_dense()), atol=1e-10))

    def test_varying_C_to_t3tangent_tree(self):
        us, rs = _hetero_tangents()
        v = ut3m.UT3Tangent.stack_frame(us)
        tree = v.to_t3tangent()                                             # different ranks per element
        self.assertEqual(len(tree), 2)
        for i in range(2):
            self.assertLess(float(np.linalg.norm(np.asarray(tree[i].to_dense()) - np.asarray(rs[i].to_dense()))), 1e-10)

    def test_from_t3tangent_widths_are_named_by_side(self):
        """from_t3tangent's same-spelling width keywords (plan section 5.2), at a frame whose stores and padded widths
        all differ: nD pads the down store (the Tucker factors, the TT variations' middle leg), nU the up store (the
        TT-shaped cores, the Tucker variations' rows), as the positional call (N, nD, nU, rL, rR) does."""
        np.random.seed(0)
        F = bvf.t3_orthogonal_representations(t3.TuckerTensorTrain.randn((5, 6, 7), (3, 6, 2), (1, 2, 5, 1))).frame
        v = t3m.MANIFOLD.project_ambient(F, t3.TuckerTensorTrain.randn((5, 6, 7), (5, 6, 7), (1, 5, 7, 1)))
        for name, uv in (('positional', ut3m.UT3Tangent.from_t3tangent(v, 8, 7, 5, 6, 3)),
                         ('keywords', ut3m.UT3Tangent.from_t3tangent(v, N=8, nD=7, nU=5, rL=6, rR=3))):
            with self.subTest(call=name):
                self.assertEqual((uv.frame.down_tucker_supercore.shape, uv.frame.up_tt_supercore.shape),
                                 ((3, 7, 8), (3, 6, 5, 3)))
                self.assertEqual((uv.variations.tucker_variations.shape, uv.variations.tt_variations.shape),
                                 ((3, 5, 8), (3, 6, 7, 3)))
                for i, (Di, g) in enumerate(zip(F.data[0], v.tucker_coordinates)):
                    self.assertTrue(np.array_equal(uv.frame.down_tucker_supercore[i][:Di.shape[0], :Di.shape[1]], Di))
                    self.assertTrue(np.array_equal(uv.variations.tucker_variations[i][:g.shape[0], :g.shape[1]], g))
                dense = np.asarray(v.to_dense())
                self.assertLess(np.linalg.norm(np.asarray(uv.to_dense()) - dense), 1e-12 * np.linalg.norm(dense))


def _per_element_dense(testcase, v, uop, rop, atol=1e-10):
    """``uop(v)`` (a uniform geometry op returning an object with ``.to_dense()``) matches ``rop`` applied to
    each ragged leaf of ``v`` (via ``to_t3tangent``), per stack element -- the equivalence contract."""
    u = np.asarray(uop(v).to_dense())                       # stacked dense, stack (K+C) + (N..)
    uf = u.reshape((-1,) + u.shape[len(v.stack_shape):])
    for i, leaf in enumerate(_full_unstack(v)):
        r = np.asarray(rop(leaf.to_t3tangent()).to_dense())
        testcase.assertLess(float(np.linalg.norm(uf[i] - r)) / (float(np.linalg.norm(r)) + 1e-30), atol)


def _per_element_scalar(testcase, v, u_arr, rop, atol=1e-9):
    """The stack-shaped array ``u_arr`` (e.g. inner/norm) matches the ragged scalar ``rop`` per leaf."""
    uf = np.asarray(u_arr).reshape(-1)
    for i, leaf in enumerate(_full_unstack(v)):
        testcase.assertTrue(np.allclose(uf[i], float(rop(leaf.to_t3tangent())), atol=atol))


def _make_corewise_tangent(stack_shape=(), K=(), force_pad=False, seed=0):
    """A random tangent at the corewise ``(B, G, G, G)`` frame of a (possibly stacked) random point."""
    np.random.seed(seed)
    x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=stack_shape)
    xu = ut3.UniformTuckerTensorTrain.from_t3(x, **_PAD_T3) if force_pad else ut3.UniformTuckerTensorTrain.from_t3(x)
    return ut3m.UNIFORM_COREWISE.randn(ut3m.UNIFORM_COREWISE.frame(xu), stack_shape=K)


def _hetero_corewise(seed=0):
    """Corewise tangents at DIFFERENT frame ranks (the varying-C case), padded to common dims so they stack."""
    np.random.seed(seed)
    us = []
    for s in _HETERO:
        xu = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(*s),
                                                  N=_HETERO_PAD['N'], n=_HETERO_PAD['nD'], r=_HETERO_PAD['rL'])
        us.append(ut3m.UNIFORM_COREWISE.randn(ut3m.UNIFORM_COREWISE.frame(xu)))
    return us


class TestUniformManifoldGeometry(unittest.TestCase):
    """3b-5: UNIFORM_MANIFOLD (the Riemannian geometry) verified per stack element against the ragged
    t3m.MANIFOLD -- frame / project / project_oblique / inner / norm / retract / project_ambient / transport
    -- across _CONFIGS (incl. K / multi-axis / forced-pad) and the varying-C rank sweep, plus the per-element
    safe-mode ORTH preconditions."""
    def setUp(self):
        np.random.seed(0)
        self.M, self.C, self.RM = ut3m.UNIFORM_MANIFOLD, ut3m.UNIFORM_COREWISE, t3m.MANIFOLD

    def _varying_C(self):
        return ut3m.UT3Tangent.stack_frame(_hetero_tangents()[0])           # orthogonal frames, different ranks

    def test_frame(self):
        for ss in [(), (2,), (2, 3)]:
            with self.subTest(ss=ss):
                x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=ss)
                bu = self.M.frame(ut3.UniformTuckerTensorTrain.from_t3(x))
                self.assertTrue(bool(bu.is_orthogonal().all()))
                self.assertTrue(np.allclose(np.asarray(bu.to_dense()), np.asarray(x.to_dense())))

    def test_project(self):
        for ss, K, fp in _CONFIGS:
            with self.subTest(ss=ss, K=K, fp=fp):
                _per_element_dense(self, _make_tangent(ss, K, fp), self.M.project, _ragged_riesz)
        with self.subTest('varying_C'):
            _per_element_dense(self, self._varying_C(), self.M.project, _ragged_riesz)

    def test_project_oblique(self):
        for ss, K, fp in _CONFIGS:
            with self.subTest(ss=ss, K=K, fp=fp):
                _per_element_dense(self, _make_tangent(ss, K, fp), self.M.project_oblique, lambda r: r.gauged())
        with self.subTest('varying_C'):
            _per_element_dense(self, self._varying_C(), self.M.project_oblique, lambda r: r.gauged())

    def test_inner_and_norm(self):
        cfgs = list(_CONFIGS) + [('varying_C', None, None)]
        for cfg in cfgs:
            with self.subTest(cfg=cfg):
                v = self._varying_C() if cfg[0] == 'varying_C' else _make_tangent(*cfg)
                v = self.M.project(v)                                       # gauge (precondition for HS = coord)
                _per_element_scalar(self, v, self.M.inner(v, v), lambda r: self.RM.inner(r, r))
                _per_element_scalar(self, v, self.M.norm(v), self.RM.norm)

    def test_retract(self):
        for ss, K, fp in _CONFIGS:
            with self.subTest(ss=ss, K=K, fp=fp):
                _per_element_dense(self, _make_tangent(ss, K, fp), self.M.retract, self._ragged_retract)
        with self.subTest('varying_C'):
            _per_element_dense(self, self._varying_C(), self.M.retract, self._ragged_retract)

    def _ragged_retract(self, r):
        return self.RM.retract(_ragged_base_point(r), r)

    def test_project_ambient(self):
        for ss in [(), (2,), (2, 3)]:
            with self.subTest(ss=ss):
                np.random.seed(3)
                x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=ss)
                g = t3.TuckerTensorTrain.randn(_STRUCT[0], (1, 1, 1), (1, 1, 1, 1), stack_shape=ss)
                bu = self.M.frame(ut3.UniformTuckerTensorTrain.from_t3(x))
                gu = ut3.UniformTuckerTensorTrain.from_t3(g)
                pu = np.asarray(self.M.project_ambient(bu, gu).to_dense())
                pr = np.asarray(self.RM.project_ambient(self.RM.base_point(x).frame, g).to_dense())
                self.assertTrue(np.allclose(pu, pr, atol=1e-10))

    def test_project_ambient_dense_raises(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        bu = self.M.frame(ut3.UniformTuckerTensorTrain.from_t3(x))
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
                gv_r = _ragged_riesz(t3m.COREWISE.randn(self.RM.base_point(x).frame))   # gauged ragged tangent, stack ss
                v_u = ut3m.UT3Tangent.from_t3tangent(gv_r)                     # same data, uniform-padded
                b2u = self.M.frame(ut3.UniformTuckerTensorTrain.from_t3(x2))
                tu = np.asarray(self.M.transport(v_u, b2u).to_dense())
                tr = np.asarray(self.RM.transport(gv_r, self.RM.base_point(x2).frame).to_dense())
                self.assertTrue(np.allclose(tu, tr, atol=1e-10))

    def test_randn_is_gauged(self):
        for ss, K in [((), ()), ((2,), ()), ((), (3,)), ((2,), (3,))]:
            with self.subTest(ss=ss, K=K):
                frame = self.M.frame(ut3.UniformTuckerTensorTrain.from_t3(
                    t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=ss)))
                v = self.M.randn(frame, stack_shape=K)
                self.assertEqual(v.stack_shape, tuple(K) + tuple(ss))
                self.assertTrue(bool(v.is_gauged().all()))

    def test_safety_requires_orthogonal(self):
        x = t3.TuckerTensorTrain.randn(*_STRUCT)
        cframe = self.C.frame(ut3.UniformTuckerTensorTrain.from_t3(x))        # the non-orthogonal (B,G,G,G) frame
        self.assertFalse(bool(cframe.is_orthogonal().all()))
        v = ut3m.UT3Tangent.zeros(cframe)
        for op in (self.M.project, self.M.project_oblique, self.M.retract):
            with self.assertRaises(ValueError):
                op(v)
        with safety.unsafe():                                              # preconditions skipped -> no raise
            self.M.project(v); self.M.project_oblique(v); self.M.retract(v)


class TestUniformCorewiseGeometry(unittest.TestCase):
    """3b-5: UNIFORM_COREWISE (the Euclidean core-parameter geometry) verified against the ragged
    t3m.COREWISE -- frame (the (B,G,G,G) frame + EXACT masks) / project (identity) / inner / norm / additive
    retract -- across _CONFIGS and the varying-C rank sweep."""
    def setUp(self):
        np.random.seed(0)
        self.C, self.RC = ut3m.UNIFORM_COREWISE, t3m.COREWISE

    def test_frame_dense_and_masks(self):
        for ss in [(), (2,), (2, 3)]:
            with self.subTest(ss=ss):
                x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=ss)
                xu = ut3.UniformTuckerTensorTrain.from_t3(x)
                cb = self.C.frame(xu)
                self.assertTrue(np.allclose(np.asarray(cb.to_dense()), np.asarray(x.to_dense())))
                # EXACT masks: down == up == tucker_edge_mask; left == right == tt_edge_mask (no slicing)
                tkm, ttm = xu.masks.data
                self.assertTrue(np.array_equal(cb.masks.down_mask, tkm))
                self.assertTrue(np.array_equal(cb.masks.up_mask, tkm))
                self.assertTrue(np.array_equal(cb.masks.frame_left_mask, ttm))
                self.assertTrue(np.array_equal(cb.masks.frame_right_mask, ttm))

    def test_project_is_identity(self):
        """The identity on the real slots, at the SAME frame object."""
        frame = _make_corewise_tangent().frame
        v = ut3m.UT3Tangent(frame, ut3m._randn_variations_at(frame, ()))   # the raw draw: junk in the padding
        p = self.C.project(v)
        self.assertIs(p.frame, v.frame)
        real = common._supercore_real_slots(ufv_masking.ufv_apply_variations_masks, v.variations.data[:2],
                                            v.variations.data[2:])
        for a, b, r in zip(p.variations.data[:2], v.variations.data[:2], real):
            self.assertTrue(np.array_equal(a[r], b[r]))

    def test_randn_zero_padding_keyword(self):
        """randn / randn_like of the uniform geometries (plain and shared): by default the padding is exactly zero;
        with zero_padding=False it is the raw draw's (_randn_variations_at, the same seed); the real slots are
        identical in both (for the manifold, the gauged values); the frame is the given object. Ranks vary over
        C = (2,); the tangent stack is K = (3,)."""
        np.random.seed(0)
        x = ut3.UniformTuckerTensorTrain.randn((6, 6, 7), np.array([[3, 3], [3, 3], [2, 3]]),
                                               np.array([[1, 1], [2, 3], [2, 3], [1, 1]]), stack_shape=(2,))
        K = (3,)
        geoms = {'manifold': ut3m.UNIFORM_MANIFOLD, 'corewise': ut3m.UNIFORM_COREWISE,
                 'shared manifold': sg.shared(ut3m.UNIFORM_MANIFOLD, (0, 0, 1)),
                 'shared corewise': sg.shared(ut3m.UNIFORM_COREWISE, (0, 0, 1))}
        for gname, geom in geoms.items():
            frame = geom.frame(x)
            at = geom.randn(frame, stack_shape=K)
            makes = {'randn': lambda **kw: geom.randn(frame, stack_shape=K, **kw),
                     'randn_like': lambda **kw: geom.randn_like(at, **kw)}
            for fname, make in makes.items():
                with self.subTest(geometry=gname, function=fname):
                    np.random.seed(7); raw = ut3m._randn_variations_at(frame, K)
                    np.random.seed(7); clean = make()
                    np.random.seed(7); junk = make(zero_padding=False)
                    self.assertIs(clean.frame, frame)
                    self.assertIs(junk.frame, frame)
                    self.assertEqual(junk.stack_shape, K + (2,))
                    real = common._supercore_real_slots(ufv_masking.ufv_apply_variations_masks,
                                                        clean.variations.data[:2], clean.variations.data[2:])
                    self.assertFalse(all(m.all() for m in real))                 # there is padding
                    if geom is ut3m.UNIFORM_MANIFOLD:                             # the gauged values
                        want = geom.project(ut3m.UT3Tangent(frame, raw)).variations.data[:2]
                        self.assertTrue(bool(junk.is_gauged().all()))
                    elif geom is ut3m.UNIFORM_COREWISE:                           # the raw draw itself
                        want = raw.data[:2]
                    else:
                        want = clean.variations.data[:2]
                    for c, j, r, w, m in zip(clean.variations.data[:2], junk.variations.data[:2], raw.data[:2],
                                             want, real):
                        self.assertTrue(np.array_equal(c[m], j[m]))              # the real slots: identical
                        self.assertTrue(np.array_equal(j[m], np.asarray(w)[m]))
                        self.assertTrue(np.all(c[~m] == 0))                      # default: zero padding
                        self.assertTrue(np.array_equal(j[~m], r[~m]))            # False: the raw draw's padding
                        self.assertTrue(np.any(j[~m] != 0))

    def test_inner_and_norm(self):
        for ss, K, fp in _CONFIGS:
            with self.subTest(ss=ss, K=K, fp=fp):
                v = _make_corewise_tangent(ss, K, fp)
                _per_element_scalar(self, v, self.C.inner(v, v), lambda r: self.RC.inner(r, r))
                _per_element_scalar(self, v, self.C.norm(v), self.RC.norm)

    def test_retract(self):
        for ss, K, fp in _CONFIGS:
            with self.subTest(ss=ss, K=K, fp=fp):
                _per_element_dense(self, _make_corewise_tangent(ss, K, fp), self.C.retract, self.RC.retract)
        with self.subTest('varying_C'):
            v = ut3m.UT3Tangent.stack_frame(_hetero_corewise())
            _per_element_dense(self, v, self.C.retract, self.RC.retract)



class TestUniformGaugeResidualIsRelative(unittest.TestCase):
    """Review 2026-08-22 (C7): the uniform gauge residual is scale-free like the ragged one."""

    def test_scale_invariance_and_tiny_ungauged(self):
        import t3toolbox.tucker_tensor_train as t3
        import t3toolbox.uniform_tucker_tensor_train as ut3
        np.random.seed(42)
        ux = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1)))
        frame = ut3m.UNIFORM_MANIFOLD.frame(ux)
        v = ut3m.UNIFORM_MANIFOLD.project(ut3m.UNIFORM_COREWISE.randn(frame))
        for s in (1e-8, 1.0, 1e8, 1e12):
            with self.subTest(scale=s):
                w = v * s
                self.assertTrue(bool(np.all(w.is_gauged())))
                ut3m.UNIFORM_MANIFOLD.norm(w)
        u = ut3m.UNIFORM_COREWISE.randn(frame) * 1e-12
        self.assertFalse(bool(np.all(u.is_gauged())))
        with self.assertRaises(ValueError):
            ut3m.UNIFORM_MANIFOLD.norm(u)



class TestKStackedTransportAndProjection(unittest.TestCase):
    """Review 2026-08-22 (C3): a K-stack of tangents at one frame transports / projects like the ragged twin."""

    def test_k_stacked_transport_and_project_ambient_match_ragged(self):
        import t3toolbox.tucker_tensor_train as t3
        import t3toolbox.uniform_tucker_tensor_train as ut3
        np.random.seed(71)
        for C in [(), (2,)]:
            with self.subTest(stack=C):
                x = t3.TuckerTensorTrain.randn((4, 5, 3), (2, 2, 2), (1, 2, 2, 1), stack_shape=C)
                y = t3.TuckerTensorTrain.randn((4, 5, 3), (2, 2, 2), (1, 2, 2, 1), stack_shape=C)
                fr, fr2 = t3m.MANIFOLD.base_point(x).frame, t3m.MANIFOLD.base_point(y).frame
                ux, uy = ut3.UniformTuckerTensorTrain.from_t3(x), ut3.UniformTuckerTensorTrain.from_t3(y)
                ufr, ufr2 = ut3m.UNIFORM_MANIFOLD.frame(ux), ut3m.UNIFORM_MANIFOLD.frame(uy)
                v = t3m.MANIFOLD.randn(fr, stack_shape=(3,))                    # K = 3 tangents at fr
                # the same K-stacked ambient gradient on both layers: projected, then transported
                grad = v.to_t3()                                                   # K+C stacked T3
                ugrad = ut3.UniformTuckerTensorTrain.from_t3(grad, N=ufr.N)
                p_r = t3m.MANIFOLD.project_ambient(fr, grad)
                p_u = ut3m.UNIFORM_MANIFOLD.project_ambient(ufr, ugrad)
                self.assertEqual(p_u.variations.stack_shape, (3,) + C)
                self.assertLess(float(np.max(np.abs(np.asarray(p_u.to_dense()) - np.asarray(p_r.to_dense())))), 1e-9)
                t_r = t3m.MANIFOLD.transport(p_r, fr2)
                t_u = ut3m.UNIFORM_MANIFOLD.transport(p_u, ufr2)
                self.assertLess(float(np.max(np.abs(np.asarray(t_u.to_dense()) - np.asarray(t_r.to_dense())))), 1e-9)


def _utv_gauge_residual_b6ad78b(frame_data, variations_data):
    """Reference implementation: the pre-S7b ``utv_gauge_residual`` body (b6ad78b, numpy branch). The
    ``scale=None`` path must match it to roundoff (bitwise at S7b, checked once out-of-tree; a permanent bitwise
    test would pin the float summation order and fail on any harmless refactor)."""
    import t3toolbox.backend.algebra.ufv_masking as ufv_masking
    down_sc, _up, left_sc, _right = ufv_masking.ufv_apply_frame_masks(frame_data)
    tkv, ttv = ufv_masking.ufv_apply_variations_masks(variations_data)
    xnp = np
    g_tk = xnp.einsum('d...ia,d...ja->d...ij', down_sc, tkv)
    dev_tk = xnp.max(xnp.abs(g_tk), axis=(-2, -1))
    g_tt = xnp.einsum('d...abi,d...abj->d...ij', left_sc, ttv)
    dev_tt = xnp.max(xnp.abs(g_tt), axis=(-2, -1))
    norm_sq = xnp.sum(tkv * tkv, axis=(0, -2, -1)) + xnp.sum(ttv * ttv, axis=(0, -3, -2, -1))
    scale = xnp.maximum(xnp.sqrt(norm_sq), np.finfo(float).tiny)
    devs = xnp.concatenate([dev_tk, dev_tt[:-1]], axis=0)
    return xnp.max(devs, axis=0) / scale


def _u_leaf(frame, tkv, ttv, like):
    """A LEAF UT3Tangent (no recorded operand scale) from supercores, with ``like``'s shape and masks."""
    return ut3m.UT3Tangent(frame, ubv.UT3Variations(tkv, ttv, like.variations.shape, like.variations.masks))


def _u_stack_scale(sc, s, n_stack):  # supercore (d,)+stack+core scaled per stack element by s (shape = stack)
    s = np.asarray(s)
    return sc * s.reshape((1,) + s.shape + (1,) * (sc.ndim - 1 - n_stack))


def _u_near_pair(frame, K, agree=1e-8, eps=1e-15, seed=0):
    """Uniform twin of the ragged ``_near_pair``: two gauged LEAF tangents agreeing to ``agree``, each with
    ``eps``-level raw gauge noise (relative, per element)."""
    np.random.seed(seed)
    M, CW = ut3m.UNIFORM_MANIFOLD, ut3m.UNIFORM_COREWISE
    a0, w = M.randn(frame, stack_shape=K), M.randn(frame, stack_shape=K)
    n = len(a0.stack_shape)

    def noisy(t):
        z = CW.randn(frame, stack_shape=K).normalized()
        s = eps * np.asarray(t.corewise_norm())
        return _u_leaf(frame, *(x + _u_stack_scale(y, s, n) for x, y in zip(t.variations.supercores, z.variations.supercores)), t)

    b0 = _u_leaf(frame, *(x + agree * y for x, y in zip(a0.variations.supercores, w.variations.supercores)), a0)
    return noisy(a0), noisy(b0)


class TestUniformGaugeOperandScale(unittest.TestCase):
    """S7b (I-38), the uniform twin: ``utv_gauge_residual(..., scale=None)`` is bitwise unchanged; a
    ``UT3Tangent`` built by ``+``/``-``/scalar ``*``/``stack_tangents`` is gauge-checked against its operands'
    MASKED scale, per ``K+C`` element (varying ranks across ``C`` included); garbage padding is don't-care."""

    def setUp(self):
        np.random.seed(0)

    def _frames(self):  # (label, frame, K): the _CONFIGS structures + a varying-rank C stack
        out = []
        for ss, K, fp in _CONFIGS:
            np.random.seed(1)
            out.append(('%s/%s/%s' % (ss, K, fp), _frame(t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=ss), force_pad=fp)[0], K))
        out.append(('hetero-C', ut3m.UT3Tangent.stack_frame(_hetero_tangents()[0]).frame, ()))
        out.append(('hetero-C/K', ut3m.UT3Tangent.stack_frame(_hetero_tangents()[0]).frame, (2,)))
        return out

    def test_scale_none_is_the_pre_s7b_residual(self):
        for ss, K, fp in _CONFIGS:
            for which in ('manifold', 'corewise', 'zeros'):
                v = _make_tangent(ss, K, fp)
                if which == 'manifold':
                    v = ut3m.UNIFORM_MANIFOLD.project(v)
                elif which == 'zeros':
                    v = ut3m.UT3Tangent.zeros(v.frame, stack_shape=K)
                with self.subTest(ss=ss, K=K, fp=fp, which=which):
                    ref = _utv_gauge_residual_b6ad78b(v.frame.data, v.variations.data)
                    default = utv_operations.utv_gauge_residual(v.frame.data, v.variations.data)
                    self.assertEqual(np.shape(default), v.stack_shape)
                    self.assertTrue(np.allclose(default, ref, rtol=1e-13, atol=0.0))
                    for got in (utv_operations.utv_gauge_residual(v.frame.data, v.variations.data, scale=None),
                                v.gauge_residual):                          # a leaf tangent: the same code path
                        self.assertEqual(np.asarray(got).tobytes(), np.asarray(default).tobytes())

    def test_explicit_scale_floor_and_shape_check(self):
        v = _make_tangent((2,), (3,), True)                                      # K+C = (3, 2), forced pad
        fd, vd = v.frame.data, v.variations.data
        default = utv_operations.utv_gauge_residual(fd, vd)
        own = np.asarray(v.corewise_norm())
        self.assertTrue(np.array_equal(utv_operations.utv_gauge_residual(fd, vd, scale=0.0), default))
        self.assertTrue(np.array_equal(utv_operations.utv_gauge_residual(fd, vd, scale=0.5 * own), default))
        big = 1e6 * own
        self.assertTrue(np.allclose(utv_operations.utv_gauge_residual(fd, vd, scale=big), default * own / big,
                                    rtol=1e-12, atol=0.0))
        self.assertTrue(np.array_equal(utv_operations.utv_gauge_residual(fd, vd, scale=np.full((2,), 1e6)),
                                       utv_operations.utv_gauge_residual(fd, vd, scale=np.full((3, 2), 1e6))))
        for bad in (np.ones(3), np.ones((4, 3, 2))):
            with self.subTest(shape=bad.shape):
                with self.assertRaises(ValueError):
                    utv_operations.utv_gauge_residual(fd, vd, scale=bad)

    def test_near_cancelling_difference_passes_safe_mode(self):
        M = ut3m.UNIFORM_MANIFOLD
        for label, frame, K in self._frames():
            a, b = _u_near_pair(frame, K)
            d = a - b
            with self.subTest(case=label):
                self.assertGreater(float(np.min(utv_operations.utv_gauge_residual(frame.data, d.variations.data))), 1e-9)
                self.assertTrue(bool(np.all(d.is_gauged())))
                self.assertLess(float(np.max(d.gauge_residual)), 1e-13)
                self.assertTrue(np.allclose(M.norm(d), d.corewise_norm()))         # safe mode: no raise
                M.inner(d, d)
                M.norm(-(d * 1e8))

    def test_ungauged_difference_still_fails(self):
        M = ut3m.UNIFORM_MANIFOLD
        for label, frame, K in self._frames():
            a, _ = _u_near_pair(frame, K)
            u = 1e-6 * ut3m.UNIFORM_COREWISE.randn(frame, stack_shape=K)
            self.assertIsNone(u._gauge_scale)
            d = (a + u) - a
            with self.subTest(case=label):
                expected = utv_operations.utv_gauge_residual(frame.data, u.variations.data, scale=a.corewise_norm())
                self.assertTrue(np.allclose(d.gauge_residual, expected, rtol=1e-4, atol=0.0))
                self.assertFalse(bool(np.any(d.is_gauged())))
                with self.assertRaises(ValueError):
                    M.norm(d)
                self.assertFalse(bool(np.any((u * 1e-6).is_gauged())))           # a tiny ungauged leaf fails

    def test_propagation_rules_per_element_vs_ragged(self):
        for label, frame, K in self._frames():
            a, b = _u_near_pair(frame, K)
            na, nb = np.asarray(a.corewise_norm()), np.asarray(b.corewise_norm())   # MASKED norms
            d = a - b
            with self.subTest(case=label):
                self.assertTrue(np.array_equal(d._gauge_scale, np.maximum(na, nb)))
                self.assertTrue(np.array_equal((a + b)._gauge_scale, np.maximum(na, nb)))
                self.assertTrue(np.array_equal((-2.5 * d)._gauge_scale, 2.5 * d._gauge_scale))
                self.assertTrue(np.array_equal((d * 3.0)._gauge_scale, 3.0 * d._gauge_scale))
                self.assertTrue(np.array_equal((-d)._gauge_scale, d._gauge_scale))
                for leafy in (2.0 * a, -a):
                    self.assertIsNone(leafy._gauge_scale)
                # per element: the uniform scale == the ragged twin's (the masked norm == the ragged norm), and
                # an ungauged difference's residual matches the ragged one (the near-cancel residuals are noise)
                bad = (a + 1e-6 * ut3m.UNIFORM_COREWISE.randn(frame, stack_shape=K)) - a
                for (ua, ub, ubad), idx in zip(zip(_full_unstack(a), _full_unstack(b), _full_unstack(bad)),
                                               np.ndindex(*a.stack_shape)):
                    ra, rb = ua.to_t3tangent(), ub.to_t3tangent()
                    self.assertTrue(np.allclose(d._gauge_scale[idx],                     # max(||a||, ||b||)
                                                np.maximum(ra.coordinate_norm(), rb.coordinate_norm()),
                                                rtol=1e-12, atol=0.0))
                    rbad = ubad.to_t3tangent()
                    rd = _ragged_leaf_with_scale(rbad, bad._gauge_scale[idx])
                    self.assertTrue(np.allclose(np.asarray(bad.gauge_residual)[idx], rd, rtol=1e-8, atol=0.0))

    def test_stack_tangents_and_garbage_padding(self):
        for label, frame, K in self._frames():
            a, b = _u_near_pair(frame, K)
            d = a - b
            with self.subTest(case=label):
                self.assertIsNone(ut3m.UT3Tangent.stack_tangents([a, b])._gauge_scale)
                s = ut3m.UT3Tangent.stack_tangents([d, a])
                self.assertEqual(np.shape(s._gauge_scale), (2,) + a.stack_shape)
                self.assertTrue(np.array_equal(s._gauge_scale[0], d._gauge_scale))
                self.assertTrue(np.array_equal(s._gauge_scale[1], a.corewise_norm()))
                self.assertTrue(bool(np.all(s.is_gauged())))
                # garbage in the padding is don't-care: the recorded scale and the residual are unchanged
                ac, bc = ut3m.UT3Tangent(frame, _corrupt(a.variations)), ut3m.UT3Tangent(frame, _corrupt(b.variations))
                dc = ac - bc
                self.assertTrue(np.allclose(dc._gauge_scale, d._gauge_scale, rtol=1e-12, atol=0.0))
                self.assertTrue(bool(np.all(dc.is_gauged())))

    @unittest.skipUnless(HAS_JAX, "jax not installed")
    def test_jax_round_trip_reverts_to_self_relative(self):
        label, frame, K = self._frames()[3]
        a, b = _u_near_pair(frame, K)
        d = a - b
        self.assertTrue(bool(np.all(d.is_gauged())))
        d2 = jax.tree_util.tree_unflatten(*reversed(jax.tree_util.tree_flatten(d)))
        self.assertIsNone(d2._gauge_scale)
        self.assertFalse(bool(np.any(d2.is_gauged())))
        with safety.unsafe():
            self.assertIsNone((a - b)._gauge_scale)


def _ragged_leaf_with_scale(t, scale):  # a ragged leaf's backend residual at an explicit operand scale
    import t3toolbox.backend.algebra.tv_operations as tv_operations
    return float(tv_operations.tv_gauge_residual(t.frame.data, t.coordinates, scale=scale))


if __name__ == '__main__':
    unittest.main()
