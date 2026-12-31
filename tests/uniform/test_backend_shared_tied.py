# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The backend of shared Tucker factors, on raw arrays: the factors of a T3, and the tied coordinates at a frame.

A T3 has shared factors when its Tucker cores are equal within each group of modes, at the real slots. At a point with frame ``(D, U, L, R)`` and centers
``(Vc, Hc)``, Tucker coordinates ``V`` are tied when those of each group come from one motion ``D_g`` of its factor::

    V[i] = S[i] D_g   for i in g,        S[i]  =  U[i] and Hc[i], contracted over their two bonds:  (up edge) x (down edge)

``M_g`` is the matrices ``S[i]`` of a group on top of each other. The companion of the point holds an SVD of it, and the nearest tied coordinates are the
``V[i]`` of the group, on top of each other, projected onto the range of ``M_g``. A mode that is alone in its group is under no condition.
"""
import unittest

import numpy as np

import _uniform_reference as ref
import t3toolbox.uniform as ut3
from _uniform_reference import assert_close
from t3toolbox.backend.algebra.sharing import (ufv_companion_centers, ufv_share_tucker_coordinates, ufv_shared_frame_data, ufv_tied_coordinates_residual,
                                               ut3_sharing_residual, ut3_tie_tucker_factors, ut3_tucker_factors_shared)

RANKS = [  # of D, U, L, R at the edges of three modes. An orthonormal frame has them, and M_g of the group (0, 2) has more rows than columns
    ((3, 2, 3), (2, 3, 3), (2, 3, 4, 3), (4, 3, 5, 3)),
    ((2, 3, 2), (2, 2, 3), (3, 1, 2, 1), (2, 4, 2, 2)),
    ((1, 2, 1), (2, 1, 0), (2, 2, 2, 2), (2, 2, 2, 2)),      # V[2] has no entries
]
FIVE = ((2, 1, 2, 1, 2), (1, 2, 2, 1, 2), (2, 3, 2, 3, 2, 2), (2, 2, 2, 2, 3, 2))      # the same for five modes and the groups (0, 2, 4), (1, 3)


def shared_groups(groups):
    return [group for group in groups if len(group) > 1]


# --------------------------------------------------------------------------------------------------
# The factors of a T3
# --------------------------------------------------------------------------------------------------
def t3s_that_cannot_share(rng):
    """``name, x, masks, sharing``: the modes of a group differ in size, or in their real slots in one element of the stack, at the last mode of either
    group; or there is not one label for each mode. Nothing else is wrong."""
    x, masks = ref.random_t3(rng, (4, 3, 4, 3, 4), (2,), tucker_ranks=2)
    slots = masks.tucker_edge_mask[[0] * 5]
    yield 'sizes', x, (slots, masks.tt_edge_mask), (0, 1, 0, 1, 1)
    yield 'labels', x, (slots, masks.tt_edge_mask), (0, 1, 0, 1)
    for i in (3, 4):
        other = slots.copy()
        other[i, 1] = np.roll(other[i, 1], 1)
        yield 'slots of mode %d' % i, x, (other, masks.tt_edge_mask), (0, 1, 0, 1, 0)


class T3Case(unittest.TestCase):
    """T3s whose groups are (0, 2, 4) and (1, 3), over a stack."""
    sharing, groups = ('a', 'b', 'a', 'b', 'a'), ((0, 2, 4), (1, 3))
    inputs = [dict(), dict(stack=(2, 3)), dict(stack=(2,), n=6, tucker_ranks=(5, 4, 5, 4, 5))]              # the last: Tucker ranks above the modes

    def setUp(self):
        self.rng = np.random.default_rng(0)

    def random_t3(self, **options):
        """Unrelated factors, of which those of a group have the same real slots."""
        x, masks = ref.random_t3(self.rng, (4, 3, 4, 3, 4), junk=1.0, **options)
        return x, ref.tied(x, masks, self.sharing)[1]

    def assert_refuses_groups_that_cannot_share(self, function):
        for name, x, masks, sharing in t3s_that_cannot_share(self.rng):
            with self.subTest(name), self.assertRaises(ValueError):
                function(x.supercores, x.shape, masks, sharing)


class TestUt3TieTuckerFactors(T3Case):
    def test_definition(self):
        """Each factor is the mean over its group, and the TT cores are those of the input."""
        for options in self.inputs:
            x, masks = self.random_t3(**options)
            B, G = ut3_tie_tucker_factors(x.supercores, x.shape, masks.data, self.sharing)
            y = ut3.UT3Supercores(B, G, x.shape)
            for c in np.ndindex(*x.stack_shape):
                (old_B, old_G), (new_B, new_G) = (ref.real_blocks(z, masks, c) for z in (x, y))
                for group in self.groups:
                    for i in group:
                        with self.subTest(element=str(c), mode=i, **options):
                            assert_close(new_B[i], sum(old_B[j] for j in group) / len(group))
                            assert_close(new_G[i], old_G[i])

    def test_a_mode_alone_keeps_its_factor(self):
        x, masks = self.random_t3()
        B, _ = ut3_tie_tucker_factors(x.supercores, x.shape, masks.data, (0, 1, 0, 2, 0))
        new_B, _ = ref.real_blocks(ut3.UT3Supercores(B, x.tt_supercore, x.shape), masks)
        for i in (1, 3):
            assert_close(new_B[i], ref.real_blocks(x, masks)[0][i])

    def test_refuses_groups_that_cannot_share(self):
        self.assert_refuses_groups_that_cannot_share(ut3_tie_tucker_factors)


class TestUt3SharingResidual(T3Case):
    def test_definition(self):
        """The largest ``|B[i] - B[first]| / |B[first]|`` over the groups and their modes, for each element of the stack."""
        for options in self.inputs:
            x, masks = self.random_t3(**options)
            expected = np.zeros(x.stack_shape)
            for c in np.ndindex(*x.stack_shape):
                B, _ = ref.real_blocks(x, masks, c)
                expected[c] = max(np.linalg.norm(B[i] - B[group[0]]) / np.linalg.norm(B[group[0]]) for group in self.groups for i in group)
            with self.subTest(**options):
                assert_close(ut3_sharing_residual(x.supercores, x.shape, masks.data, self.sharing), expected)

    def test_each_mode_counts(self):
        """Element i has tied factors but for that of mode i, which is larger by the factor 1 + 0.01 (i + 1). Of a first mode that is relative to itself."""
        x, masks = ref.tied(*self.random_t3(stack=(5,)), self.sharing)
        B, t = x.tucker_supercore.copy(), 0.01 * np.arange(1, 6)
        for i in range(5):
            B[i, i] *= 1 + t[i]
        expected = np.where(np.isin(np.arange(5), (0, 1)), t / (1 + t), t)
        assert_close(ut3_sharing_residual((B, x.tt_supercore), x.shape, masks.data, self.sharing), expected)

    def test_zero(self):
        """0 for tied factors, for factors that are all zero, and where nothing is shared; infinite where only the first factor of a group is zero."""
        x, masks = ref.tied(*ref.random_t3(self.rng, (4, 3, 4, 3, 4), (3,)), self.sharing)
        real, _ = ref.real_slots(x.shape, x.N, masks)
        B = x.tucker_supercore.copy()
        B[:, 1][real[:, 1]] = 0.0
        B[0, 2][real[0, 2]] = 0.0
        self.assertTrue(np.any(real[0, 2]))
        residual = ut3_sharing_residual((B, x.tt_supercore), x.shape, masks.data, self.sharing)
        assert_close(residual[:2], np.zeros(2), scale=1.0)
        self.assertEqual(residual[2], np.inf)
        assert_close(ut3_sharing_residual((B, x.tt_supercore), x.shape, masks.data, range(5)), np.zeros(3), scale=1.0)

    def test_refuses_groups_that_cannot_share(self):
        self.assert_refuses_groups_that_cannot_share(ut3_sharing_residual)

    def test_nan(self):
        """A nan in the first factor of a group is not a residual of zero."""
        x, masks = ref.tied(*self.random_t3(), self.sharing)
        B = x.tucker_supercore.copy()
        B[0] = np.nan
        self.assertFalse(ut3_sharing_residual((B, x.tt_supercore), x.shape, masks.data, self.sharing) == 0.0)

    def test_very_small(self):
        """Factors of size 1e-200, one of them twice the others: the residual is 1."""
        x, masks = ref.tied(*self.random_t3(), self.sharing)
        B = 1e-200 * x.tucker_supercore
        B[2] *= 2.0
        assert_close(ut3_sharing_residual((B, x.tt_supercore), x.shape, masks.data, self.sharing), np.array(1.0))


class TestUt3TuckerFactorsShared(T3Case):
    def test_definition(self):
        """The residual is at most ``rtol``, by default 1e-9: in element 0 the factors are tied, and in the others the last is larger by 1 + t."""
        for ranks in [dict(), dict(n=6, tucker_ranks=(5, 4, 5, 4, 5))]:                 # the second: Tucker ranks above the modes
            x, masks = ref.tied(*ref.random_t3(self.rng, (4, 3, 4, 3, 4), (4,), **ranks), self.sharing)
            B = x.tucker_supercore.copy()
            B[4] *= np.reshape([1.0, 1 + 1e-11, 1 + 1e-7, 1 + 1e-3], (4, 1, 1))
            for options, expected in [(dict(), [True, True, False, False]), (dict(rtol=1e-5), [True, True, True, False])]:
                with self.subTest(**ranks, **options):
                    np.testing.assert_array_equal(ut3_tucker_factors_shared((B, x.tt_supercore), x.shape, masks.data, self.sharing, **options), expected)
            self.assertFalse(ut3_tucker_factors_shared((B, x.tt_supercore), x.shape, masks.data, self.sharing, rtol=0.0)[1])

    def test_refuses_groups_that_cannot_share(self):
        self.assert_refuses_groups_that_cannot_share(ut3_tucker_factors_shared)


# --------------------------------------------------------------------------------------------------
# The companion of a point
# --------------------------------------------------------------------------------------------------
def random_point(rng, shape, groups, ranks, stack=()):
    """A frame with any centers. ``ranks``: for D, U, L, R an array ``(edges,) + stack``. The down cores of a group have the same real slots, and are not
    equal: only the up cores and the centers are read here."""
    first = [min(group) for i in range(len(shape)) for group in groups if i in group]
    mD, mU, mL, mR = (ref.random_masks(rng, len(r), stack, width, np.asarray(r)) for r, width in zip(ranks, (5, 4, 5, 6)))
    masks = ut3.UT3FrameMasks(mD[first], mU, mL, mR)
    frame, _ = ref.random_frame(rng, shape, masks=masks, orthonormal=True)
    return ref.random_tangent(rng, frame, masks, cls=ut3.UT3BasePointSupercores), masks


def points(rng):
    """``name, groups, p, masks, K``."""
    two_axes = [np.moveaxis([[RANKS[k][family] for k in row] for row in [(0, 1, 2), (1, 2, 0)]], -1, 0) for family in range(4)]
    for name, shape, groups, ranks, stack, K in [
            ('no stack',                           (5, 4, 5),       ((0, 2), (1,)),      RANKS[0], (),     ()),
            ('two axes of vectors at one point',   (5, 4, 5),       ((0, 2), (1,)),      RANKS[1], (),     (4, 2)),
            ('vectors at each point of two axes',  (5, 4, 5),       ((0, 2), (1,)),      two_axes, (2, 3), (4,)),
            ('two groups, one of three modes',     (3, 2, 3, 2, 3), ((0, 2, 4), (1, 3)), FIVE,     (),     (2,)),
            ('nothing shared',                     (5, 4, 5),       ((0,), (1,), (2,)),  RANKS[0], (),     ())]:
        yield name, groups, *random_point(rng, shape, groups, ranks, stack), K


def companion_of(p, masks, groups):
    return ufv_shared_frame_data(p.frame.supercores, p.centers, p.shape, masks.data, groups)


def M_of(p, masks, group, c):
    """The matrices ``S[i]`` of the modes of a group on top of each other, at stack element ``c``."""
    U, Hc = ref.frame_blocks(p.frame, masks, c)[1], ref.coordinate_blocks(p, masks, c)[1]
    return np.concatenate([np.einsum('aub,anb->un', U[i], Hc[i]) for i in group])


class TestUfvSharedFrameData(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """A thin SVD of ``M_g`` for each group of two modes or more, at the real rows and columns. The rows of mode ``i`` of the group are those between
        two ``row_splits``."""
        for name, groups, p, masks, _ in points(self.rng):
            companion = companion_of(p, masks, groups)
            self.assertEqual(companion.groups, groups)
            for part in (companion.svd_U, companion.svd_s, companion.svd_Vt, companion.row_splits, companion.centers):
                self.assertEqual(len(part), len(shared_groups(groups)))
            for g, group in enumerate(shared_groups(groups)):
                for c in np.ndindex(*p.frame.stack_shape):
                    with self.subTest(name, group=str(group), element=str(c)):
                        M = M_of(p, masks, group, c)
                        rows = [companion.row_splits[g][k] + slot for k, i in enumerate(group) for slot in np.flatnonzero(masks.up_mask[(i,) + c])]
                        W, s, Zt = companion.svd_U[g][c][rows], companion.svd_s[g][c], companion.svd_Vt[g][c][:, masks.down_mask[(group[0],) + c]]
                        k = min(M.shape)
                        assert_close(W @ np.diag(s) @ Zt, M)
                        assert_close(s[:k], np.linalg.svd(M, compute_uv=False))
                        assert_close(W[:, :k].T @ W[:, :k], np.eye(k), scale=1.0)
                        assert_close(Zt[:k] @ Zt[:k].T, np.eye(k), scale=1.0)

    def test_refuses_groups_that_cannot_share(self):
        """Down cores of a group with different real slots, in one element of the stack, at the last mode of either group."""
        groups, ranks = ((0, 2, 4), (1, 3)), [np.stack([r, r], axis=-1) for r in FIVE]
        p, masks = random_point(self.rng, (3, 2, 3, 2, 3), groups, ranks, (2,))
        for i in (3, 4):
            down = masks.down_mask.copy()
            down[i, 1] = np.roll(down[i, 1], 1)
            with self.subTest(mode=i), self.assertRaises(ValueError):
                ufv_shared_frame_data(p.frame.supercores, p.centers, p.shape, (down, *masks.data[1:]), groups)


class TestUfvCompanionCenters(unittest.TestCase):
    def test_definition(self):
        """The TT centers of the modes of each group of two modes or more. They are there to be compared, so they are the same whatever the padding of the
        point holds, and those that the companion has."""
        rng = np.random.default_rng(2)
        for name, groups, p, masks, _ in points(rng):
            Hc = p.centers[1]
            _, real = ref.coordinate_real_slots(p.shape, p.frame.N, masks)
            other_junk = np.where(real, Hc, rng.standard_normal(Hc.shape))
            found = [ufv_companion_centers(H, masks.data, groups) for H in (Hc, other_junk)] + [companion_of(p, masks, groups).centers]
            for centers in found:
                self.assertEqual(len(centers), len(shared_groups(groups)))
                for group, of_group, of_first in zip(shared_groups(groups), centers, found[0]):
                    self.assertEqual(len(of_group), len(group))
                    for i, H, H_first in zip(group, of_group, of_first):
                        with self.subTest(name, mode=i):
                            assert_close(H[real[i]], Hc[i][real[i]])
                            assert_close(H, H_first)


# --------------------------------------------------------------------------------------------------
# Tied coordinates
# --------------------------------------------------------------------------------------------------
def coordinate_masks(masks, K):
    """The masks of the four legs of the coordinates, ``(d,) + K + C + (width,)``."""
    return tuple(np.broadcast_to(m.reshape(m.shape[:1] + (1,) * len(K) + m.shape[1:]), m.shape[:1] + K + m.shape[1:])
                 for m in (masks.down_mask, masks.up_mask, masks.frame_left_mask[:-1], masks.frame_right_mask[1:]))


def projected(p, masks, groups, V, c, rcond=1e-12):
    """The blocks ``V`` with those of each shared group projected onto the range of ``M_g``: of its left singular vectors, those whose singular value is
    more than ``rcond`` times the largest."""
    V = list(V)
    for group in shared_groups(groups):
        W, s, _ = np.linalg.svd(M_of(p, masks, group, c), full_matrices=False)
        W = W[:, s > rcond * s.max(initial=0.0)]
        rows = np.cumsum([0] + [len(V[i]) for i in group])
        PV = W @ (W.T @ np.concatenate([V[i] for i in group]))
        for k, i in enumerate(group):
            V[i] = PV[rows[k]:rows[k + 1]]
    return V


class TiedCase(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def point(self, name):
        """A point whose ``M_g`` of the group (0, 2) has three columns and is as named; it is made from an ordinary one by ``M_g (1 - (1 - size) z z^T)``,
        with a unit vector ``z`` across the real slots, so that a singular value is lost up to rounding and not exactly."""
        size, scale, rank = {'ordinary': (1.0, 1.0, 3), 'one singular value lost': (0.0, 1.0, 2), 'zero': (1.0, 0.0, 0),
                             'small, one singular value far smaller': (1e-7, 1e-7, 3)}[name]
        groups = ((0, 2), (1,))
        p, masks = random_point(self.rng, (5, 4, 5), groups, RANKS[0])
        slots, z = np.flatnonzero(masks.down_mask[0]), np.ones(3) / np.sqrt(3)
        for i in (0, 2):
            H = p.centers[1][i]
            H[:, slots] = scale * (H[:, slots] - (1 - size) * np.einsum('asb,s,t->atb', H[:, slots], z, z))
        self.assertEqual(np.linalg.matrix_rank(M_of(p, masks, (0, 2), ())), rank)
        return groups, p, masks

    def cases(self):
        """``name, groups, p, masks, K, rcond, rtol``. The clip ``rcond`` leaves out the smallest singular value of ``M_g``, or is the default."""
        for case in points(self.rng):
            yield *case, None, None
        for name in ('one singular value lost', 'zero'):
            yield name, *self.point(name), (2,), None, None
        name = 'small, one singular value far smaller'
        yield name, *self.point(name), (2,), None, 1e-7                                    # its singular vector is known to rounding / 1e-7
        groups, p, masks = self.point('ordinary')
        s = np.linalg.svd(M_of(p, masks, (0, 2), ()), compute_uv=False)
        yield 'a clip', groups, p, masks, (2,), np.sqrt(s[1] * s[2]) / s[0], None


def residuals(v, p, masks, groups, rcond=1e-12):
    """``|P V - V| / |(V, H)|``: the change of the coordinates ``V`` of all modes, against the size of the whole vector, for each vector."""
    out = np.zeros(v.stack_shape)
    for s in np.ndindex(*v.stack_shape):
        V, H = ref.coordinate_blocks(v, masks, s)
        PV = projected(p, masks, groups, V, s[len(v.tangent_stack_shape):], rcond)
        out[s] = np.sqrt(sum(np.sum((A - B) ** 2) for A, B in zip(PV, V)) / sum(np.sum(B ** 2) for B in tuple(V) + tuple(H)))
    return out


class TestUfvShareTuckerCoordinates(TiedCase):
    def test_definition(self):
        """The ``V[i]`` of a group, on top of each other, are projected onto the range of ``M_g``. ``H`` stays, and so does ``V`` at a mode alone."""
        for name, groups, p, masks, K, rcond, rtol in self.cases():
            v = ref.random_tangent(self.rng, p.frame, masks, K)
            new = ufv_share_tucker_coordinates(v.coordinates, p.shape, coordinate_masks(masks, K), companion_of(p, masks, groups), rcond=rcond)
            w = ut3.UT3TangentSupercores(p.frame, new)
            for s in np.ndindex(*v.stack_shape):
                (V, H), (new_V, new_H) = (ref.coordinate_blocks(u, masks, s) for u in (v, w))
                expected = projected(p, masks, groups, V, s[len(K):], rcond or 1e-12)
                with self.subTest(name, place=str(s)):
                    for A, B in zip(new_V + new_H, expected + H):
                        assert_close(A, B, rtol, scale=1.0)


class TestUfvTiedCoordinatesResidual(TiedCase):
    def test_definition(self):
        """``|P V - V| / |(V, H)|`` for each vector, with ``P`` the projection above: only ``V`` can be untied, and it is measured against the whole
        vector, since ``V`` alone is rounding where the Tucker ranks fill their modes."""
        for name, groups, p, masks, K, rcond, rtol in self.cases():
            v = ref.random_tangent(self.rng, p.frame, masks, K)
            expected = residuals(v, p, masks, groups, rcond or 1e-12)
            with self.subTest(name):
                self.assertTrue(name == 'nothing shared' or np.all(expected > 1e-3))
                found = ufv_tied_coordinates_residual(v.coordinates, p.shape, coordinate_masks(masks, K), companion_of(p, masks, groups), rcond=rcond)
                assert_close(found, expected, rtol, scale=1.0)

    def two_vectors(self, first):
        """``v, p, masks, groups``: two vectors at a point. At its real slots the ``V`` of one is as drawn, times ``first``."""
        groups, p, masks = self.point('ordinary')
        v = ref.random_tangent(self.rng, p.frame, masks, (2,))
        real, _ = ref.coordinate_real_slots(p.shape, p.frame.N, masks, (2,))
        v.tucker_coordinates[:, 0][real[:, 0]] *= first
        return v, p, masks, groups

    def residual(self, v, p, masks, groups):
        return ufv_tied_coordinates_residual(v.coordinates, p.shape, coordinate_masks(masks, (2,)), companion_of(p, masks, groups))

    def test_zero(self):
        """Coordinates ``V`` that are zero are tied, beside others that are not."""
        first, second = self.residual(*self.two_vectors(0.0))
        assert_close(first, 0.0, scale=1.0)
        self.assertGreater(second, 1e-3)

    def test_very_large_and_very_small(self):
        """The residual of s v is that of v, also where the square of the norm overflows or underflows."""
        v, *at = self.two_vectors(1.0)
        for s in (1e200, 1e-200):
            with self.subTest(s=s):
                assert_close(self.residual(ut3.UT3TangentSupercores(v.frame, tuple(s * A for A in v.coordinates)), *at), residuals(v, *at))

    def test_nan(self):
        """Coordinates with a nan have no residual of zero."""
        self.assertFalse(self.residual(*self.two_vectors(np.nan))[0] == 0.0)


if __name__ == '__main__':
    unittest.main()
