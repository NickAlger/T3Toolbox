# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Shared Tucker factors: a T3 whose factors are equal within groups of modes, and the tied vectors at it.

``sharing`` is a label for each mode, and the modes of one label are a group ``g``. At a point with frame ``(D, U, L, R)`` and centers ``(Vc, Hc)``, where
``D`` is equal within each group, a tangent vector ``(V, H)`` is tied when the Tucker coordinates of each group come from one motion ``D_g`` of its factor::

    V[i] = S[i] D_g   for i in g,        S[i]  =  U[i] and Hc[i], contracted over their two bonds:  (up edge) x (down edge)

``H`` is free, and so is ``V`` at a mode that is alone in its group. With ``M_g`` the matrices ``S[i]`` of a group on top of each other, the condition is
that the ``V[i]`` of the group on top of each other have their columns in the range of ``M_g``.

These are the derivatives of the T3s with tied factors, which ``TestProjectTied.test_the_tied_vectors_are_the_derivatives_of_tied_t3s`` checks at the
points of T3s. The other tests take any orthonormal frame with tied ``D``, and any centers.
"""
import dataclasses
import functools
import unittest

import numpy as np

import _uniform_reference as ref
import t3toolbox.manifold as ragged_manifold
import t3toolbox.safety as safety
import t3toolbox.uniform as ut3
from _uniform_reference import assert_close

POINT = ut3.UT3BasePointSupercores

RANKS = [  # of D, U, L, R at the edges of three modes. An orthonormal frame has them, and M_g of the group (0, 2) has more rows than columns
    ((3, 2, 3), (2, 3, 3), (2, 3, 4, 3), (4, 3, 5, 3)),
    ((2, 3, 2), (2, 2, 3), (3, 1, 2, 1), (2, 4, 2, 2)),
    ((1, 2, 1), (2, 1, 0), (2, 2, 2, 2), (2, 2, 2, 2)),      # V[2] has no entries
]
FIVE = ((2, 1, 2, 1, 2), (1, 2, 2, 1, 2), (2, 3, 2, 3, 2, 2), (2, 2, 2, 2, 3, 2))      # the same for five modes and the groups (0, 2, 4), (1, 3)


def groups_of(sharing):
    return [[i for i, other in enumerate(sharing) if other == label] for label in dict.fromkeys(sharing)]


def random_point(rng, shape, sharing, ranks, stack=(), widths=(5, 4, 5, 6), N=None):
    """An orthonormal frame whose down cores are tied, with any centers. ``ranks``: for D, U, L, R an array ``(edges,) + stack``."""
    first = [list(sharing).index(label) for label in sharing]
    mD, mU, mL, mR = (ref.random_masks(rng, len(r), stack, width, np.asarray(r)) for r, width in zip(ranks, widths))
    masks = ut3.UT3FrameMasks(mD[first], mU, mL, mR)
    frame, _ = ref.random_frame(rng, shape, masks=masks, orthonormal=True, N=N)
    D, *others = frame.supercores
    D = np.where(ref.frame_real_slots(shape, frame.N, masks)[0], D[first], D)
    return ref.random_tangent(rng, ut3.UT3FrameSupercores(D, *others, shape), masks, cls=POINT), masks


def points(rng):
    """``name, sharing, p, masks, K``."""
    two_axes = [np.moveaxis([[RANKS[k][family] for k in row] for row in [(0, 1, 2), (1, 2, 0)]], -1, 0) for family in range(4)]
    for name, shape, sharing, ranks, stack, K in [
            ('no stack',                           (5, 4, 5),       (0, 1, 0),                 RANKS[0], (),     ()),
            ('two axes of vectors at one point',   (5, 4, 5),       (0, 1, 0),                 RANKS[1], (),     (4, 2)),
            ('vectors at each point of two axes',  (5, 4, 5),       (0, 1, 0),                 two_axes, (2, 3), (4,)),
            ('two groups, one of three modes',     (3, 2, 3, 2, 3), ('a', 'b', 'a', 'b', 'a'), FIVE,     (),     (2,)),
            ('nothing shared',                     (5, 4, 5),       (0, 1, 2),                 RANKS[0], (),     ())]:
        yield name, sharing, *random_point(rng, shape, sharing, ranks, stack), K


def with_weak_direction(p, masks, size):
    """``p`` with the TT centers of modes 0 and 2, a group, changed so that ``M_g`` becomes ``M_g (1 - (1 - size) z z^T)``. The unit vector ``z`` lies
    across the real slots of the down edge, so for ``size = 0`` a singular value of ``M_g`` is lost up to rounding, and not exactly."""
    H, slots = p.centers[1].copy(), np.flatnonzero(masks.down_mask[0])
    z = np.ones(len(slots)) / np.sqrt(len(slots))
    for i in (0, 2):
        H[i][:, slots] -= (1 - size) * np.einsum('asb,s,t->atb', H[i][:, slots], z, z)
    return POINT(p.frame, (p.centers[0], H))


def M_of(p, masks, group, c):
    """``M_g`` at stack element ``c`` of the point: the matrices ``S[i]`` of the modes of a group on top of each other."""
    U, Hc = ref.frame_blocks(p.frame, masks, c)[1], ref.coordinate_blocks(p, masks, c)[1]
    return np.concatenate([np.einsum('aub,anb->un', U[i], Hc[i]) for i in group])


def basis_of_range(M):
    """Orthonormal columns that span the range of ``M``; a singular value of 1e-10 times the largest counts as zero."""
    W, s, _ = np.linalg.svd(M, full_matrices=False)
    return W[:, s > 1e-10 * s.max(initial=0.0)]


def tied_part(V, p, masks, sharing, c):
    """The blocks ``V`` with those of each group, on top of each other, projected onto the range of ``M_g``. ``V`` is tied when this is ``V``."""
    V = list(V)
    for group in groups_of(sharing):
        if len(group) > 1:
            W = basis_of_range(M_of(p, masks, group, c))
            V_g = W @ (W.T @ np.concatenate([V[i] for i in group]))
            for i, V_i in zip(group, np.split(V_g, np.cumsum([len(V[i]) for i in group])[:-1])):
                V[i] = V_i
    return V


def random_tied(rng, p, masks, sharing, K=()):
    """A tied vector at ``p``, or a stack ``K`` of them, by the definition, and gauged.

    Every tied vector can be written so. With ``D_g = A D + E``, ``E D^T = 0``, the chain with ``S[i] A D`` over ``U[i]`` is one with the TT core ``U[i] S[i] A``
    over ``D``, which is a change of ``H``. What is left of ``V[i]`` is ``S[i] E``, which is gauged and tied."""
    u = ref.random_tangent(rng, p.frame, masks, K)
    mU, mL, mD, mR = masks.up_mask, masks.frame_left_mask, masks.down_mask, masks.frame_right_mask
    for s in np.ndindex(*u.stack_shape):
        c = s[len(K):]
        D, _, L, _ = ref.frame_blocks(p.frame, masks, c)
        V, H = ref.coordinate_blocks(u, masks, s)
        V = tied_part(V, p, masks, sharing, c)
        for i in range(p.d):
            u.tucker_coordinates[(i,) + s][mU[(i,) + c], :p.shape[i]] = V[i] - (V[i] @ D[i].T) @ D[i]
            if i < p.d - 1:
                H_i = H[i] - np.einsum('anb,dmb,dmc->anc', L[i], L[i], H[i])
                u.tt_coordinates[(i,) + s][np.ix_(mL[(i,) + c], mD[(i,) + c], mR[(i + 1,) + c])] = H_i
    return u


def assert_gauged_and_tied(w, p, masks, sharing, rtol=None):
    """At the frame of ``p``: ``V[i] D[i]^T = 0``, ``L[i]^T H[i] = 0`` but at the last mode, and ``V`` is tied."""
    for A, B, real in zip(w.frame.supercores, p.frame.supercores, ref.frame_real_slots(p.shape, p.frame.N, masks)):
        assert_close(A[real], B[real])
    for s in np.ndindex(*w.stack_shape):
        c = s[len(s) - len(p.frame.stack_shape):]
        D, _, L, _ = ref.frame_blocks(p.frame, masks, c)
        V, H = ref.coordinate_blocks(w, masks, s)
        for product in [V_i @ D_i.T for V_i, D_i in zip(V, D)] + [np.einsum('anb,anc->bc', L_i, H_i) for L_i, H_i in zip(L[:-1], H[:-1])]:
            assert_close(product, np.zeros(product.shape), scale=1.0)
        for V_i, tied_V_i in zip(V, tied_part(V, p, masks, sharing, c)):
            assert_close(V_i, tied_V_i, rtol, scale=1.0)


def inner_products(u, v, masks):
    """Of the dense tensors of two vectors, with their boundary legs as axes, for each place of the stack."""
    out = np.zeros(u.stack_shape)
    for s in np.ndindex(*u.stack_shape):
        out[s] = np.sum(ref.dense_tangent_element(u, masks, s, 'open', 'open') * ref.dense_tangent_element(v, masks, s, 'open', 'open'))
    return out


def difference(v, w):
    return ut3.UT3TangentSupercores(v.frame, tuple(A - B for A, B in zip(v.coordinates, w.coordinates)))


def with_core(p, k, i, c, change):
    """``p`` with ``change`` applied to core ``i`` of family ``k`` (D, U, L, R) of its frame, in stack element ``c``."""
    cores = [A.copy() for A in p.frame.supercores]
    cores[k][(i,) + c] = change(cores[k][(i,) + c])
    return POINT(ut3.UT3FrameSupercores(*cores, p.shape), p.centers)


# --------------------------------------------------------------------------------------------------
# A T3 with shared factors, and the geometries
# --------------------------------------------------------------------------------------------------
def t3s_that_cannot_share(rng):
    """``name, x, masks, sharing``: the modes of a group differ in size, or in their real slots in one element of the stack, at the last mode of either
    group; or there is not one label for each mode. Nothing else is wrong."""
    x, masks = ref.random_t3(rng, (4, 3, 4, 3, 4), (2,), tucker_ranks=2)
    slots = masks.tucker_edge_mask[[0] * 5]
    yield 'sizes', x, ut3.UT3Masks(slots, masks.tt_edge_mask), (0, 1, 0, 1, 1)
    yield 'labels', x, ut3.UT3Masks(slots, masks.tt_edge_mask), (0, 1, 0, 1)
    for i in (3, 4):
        other = slots.copy()
        other[i, 1] = np.roll(other[i, 1], 1)
        yield 'slots of mode %d' % i, x, ut3.UT3Masks(other, masks.tt_edge_mask), (0, 1, 0, 1, 0)


class TestHasSharedTuckerFactors(unittest.TestCase):
    sharing = ('a', 'b', 'a', 'b', 'a')

    def setUp(self):
        self.rng = np.random.default_rng(0)

    def tied_t3(self, **options):
        return ref.tied(*ref.random_t3(self.rng, (4, 3, 4, 3, 4), **options), self.sharing)

    def assert_shared(self, expected, B, x, masks, **options):
        y = ut3.UT3Supercores(B, x.tt_supercore, x.shape)
        np.testing.assert_array_equal(ut3.has_shared_tucker_factors(y, masks, self.sharing, **options), expected)

    def test_each_factor_of_each_group(self):
        """Factors that are equal at the real slots, with junk elsewhere, are shared. One that is larger by the factor 1 + 1e-4, at any mode of a group and in
        one element of the stack, is not, in that element."""
        x, masks = self.tied_t3(stack=(2, 3))
        self.assert_shared(np.ones((2, 3), dtype=bool), x.tucker_supercore, x, masks)
        for i in range(5):
            B = x.tucker_supercore.copy()
            B[i, 1, 0] *= 1 + 1e-4
            with self.subTest(mode=i):
                self.assert_shared([[True, True, True], [False, True, True]], B, x, masks)

    def test_rtol(self):
        """Relative to the size of the cores. By default 1e-9, or what ``safety.safe`` sets, and 1e-9 in unsafe mode; zero is not the default."""
        x, masks = self.tied_t3(stack=(3,))
        for size in (1.0, 1e6, 1e-6):
            B = size * x.tucker_supercore
            B[2] *= np.reshape([1.0, 1 + 1e-11, 1 + 1e-6], (3, 1, 1))
            with self.subTest(size=size):
                self.assert_shared([True, True, False], B, x, masks)
                self.assert_shared([True, True, False], B, x, masks, rtol=0.5e-6)
                self.assert_shared([True, True, True], B, x, masks, rtol=2e-6)
                self.assertFalse(ut3.has_shared_tucker_factors(ut3.UT3Supercores(B, x.tt_supercore, x.shape), masks, self.sharing, rtol=0.0)[1])
                with safety.unsafe():
                    self.assert_shared([True, True, False], B, x, masks)
                with safety.safe(rtol_double=1e-4):
                    self.assert_shared([True, True, True], B, x, masks)

    def test_without_masks_every_slot_is_real(self):
        """What differs in the slots that the masks leave out counts with None. What is stored past the mode sizes is never part of the T3."""
        x, masks = self.tied_t3(N=6)
        self.assert_shared(True, x.tucker_supercore, x, masks)
        self.assert_shared(False, x.tucker_supercore, x, None)
        B = np.where(np.arange(6) < np.reshape(x.shape, (5, 1, 1)), x.tucker_supercore[[0, 1, 0, 1, 0]], x.tucker_supercore)
        self.assert_shared(True, B, x, None)

    def test_nothing_shared(self):
        """Labels that all differ ask nothing."""
        x, masks = ref.random_t3(self.rng, stack=(2,))
        np.testing.assert_array_equal(ut3.has_shared_tucker_factors(x, masks, 'abc'), [True, True])

    def test_refuses_groups_that_cannot_share(self):
        """Modes of different sizes, or of different real slots in one element of the stack, and labels that are not one for each mode."""
        for name, x, masks, sharing in t3s_that_cannot_share(self.rng):
            with self.subTest(name), safety.unsafe(), self.assertRaises(ValueError):
                ut3.has_shared_tucker_factors(x, masks, sharing)

    @unittest.expectedFailure        # the residual of a first factor with a nan is 0: finding 1 of the report
    def test_nan(self):
        """A factor with a nan is not equal to another, whichever of the two has it."""
        x, masks = self.tied_t3(stack=(2,))
        B = x.tucker_supercore.copy()
        B[0, 1] = np.nan
        self.assert_shared([True, False], B, x, masks)

    @unittest.expectedFailure        # the squares underflow, and the residual is 0: finding 2 of the report
    def test_very_small(self):
        """Factors of size 1e-200 of which one is twice the other are not equal."""
        x, masks = self.tied_t3()
        B = 1e-200 * x.tucker_supercore
        B[2] *= 2.0
        self.assert_shared(False, B, x, masks)


class TestSharingLabels(unittest.TestCase):
    """What a shared geometry is, of either base geometry: the base and the partition of the modes."""
    bases = (ut3.MANIFOLD, ut3.COREWISE)

    def test_equal_by_the_grouping(self):
        """Labels that group the modes alike give equal geometries of equal hash, and others do not."""
        for base in self.bases:
            geometry = ut3.shared(base, (0, 0, 1))
            for same in [('a', 'a', 'b'), [1, 1, 0], ((1, 2), (1, 2), None)]:
                with self.subTest(base=repr(base), same=str(same)):
                    self.assertTrue(geometry == ut3.shared(base, same))
                    self.assertEqual(hash(geometry), hash(ut3.shared(base, same)))
            for other in [(0, 1, 1), (0, 1, 0), (0, 0, 0), (0, 1, 2), (0, 0), (0, 0, 1, 2)]:
                with self.subTest(base=repr(base), other=str(other)):
                    self.assertFalse(geometry == ut3.shared(base, other))

    def test_the_base_counts(self):
        """The two bases with one sharing differ from each other, and a geometry with nothing shared, or no sharing, is not one with a group."""
        a, b = (ut3.shared(base, (0, 0, 1)) for base in self.bases)
        self.assertFalse(a == b)
        self.assertFalse(a == ut3.MANIFOLD or b == ut3.COREWISE or a == (0, 0, 1))


class TestShared(unittest.TestCase):
    def test_gives_the_geometry_of_the_base(self):
        """The class goes with the base, and the labels are kept in order."""
        for base, cls in [(ut3.MANIFOLD, ut3.UT3SharedManifoldGeometry), (ut3.COREWISE, ut3.UT3CorewiseGeometry)]:
            geometry = ut3.shared(base, ['a', 'b', 'a'])
            self.assertIs(type(geometry), cls)
            self.assertEqual(geometry.sharing, ('a', 'b', 'a'))

    def test_refuses(self):
        """A geometry that is shared already, labels that cannot be compared by hash, and what is not a geometry of this layer."""
        for base in (ut3.MANIFOLD, ut3.COREWISE):
            with self.subTest(base=repr(base)):
                with self.assertRaises(ValueError):
                    ut3.shared(ut3.shared(base, (0, 0, 1)), (0, 0, 1))
                with self.assertRaises(ValueError):
                    ut3.shared(base, ([0], [0], 1))
        for other in (ragged_manifold.MANIFOLD, 'manifold'):
            with self.subTest(other=repr(other)), self.assertRaises(TypeError):
                ut3.shared(other, (0, 0, 1))


class TestRepr(unittest.TestCase):
    def test_is_the_call_that_makes_it(self):
        geometry = ut3.shared(ut3.MANIFOLD, ('a', 'b', 'a'))
        self.assertTrue(eval(repr(geometry), {'ut3': ut3}) == geometry)
        self.assertIn("('a', 'b', 'a')", repr(geometry))


class TestGroups(unittest.TestCase):
    def test_definition(self):
        """The partition of the modes by label: each group ascending, the groups by their first mode, and those of one mode among them."""
        geometry = ut3.shared(ut3.MANIFOLD, ('b', 'a', 'b', 'c', 'a', 'b'))
        self.assertEqual(geometry.groups((4, 5, 4, 4, 5, 4)), ((0, 2, 5), (1, 4), (3,)))
        self.assertEqual(ut3.shared(ut3.MANIFOLD, 'abc').groups((4, 5, 6)), ((0,), (1,), (2,)))

    def test_refuses_a_shape_that_does_not_fit(self):
        """A group whose modes differ in size, at its third mode only, and a shape of another length."""
        geometry = ut3.shared(ut3.MANIFOLD, (0, 0, 1, 0))
        for shape in [(4, 4, 5, 5), (4, 4, 5), (4, 4, 5, 4, 4)]:
            with self.subTest(shape=str(shape)), safety.unsafe(), self.assertRaises(ValueError):
                geometry.groups(shape)


# --------------------------------------------------------------------------------------------------
# The point, and its companion
# --------------------------------------------------------------------------------------------------
def t3_with_equal_masks(rng, shape, sharing, tucker_ranks=None, **options):
    """A T3 whose factors are unrelated, with the same real slots within each group."""
    x, masks = ref.random_t3(rng, shape, junk=1.0, tucker_ranks=tucker_ranks, **options)
    return x, ref.tied(x, masks, sharing)[1]


def mean_tensor(x, masks, c, sharing):
    """The tensor, legs open, of element ``c`` of ``x`` with each factor replaced by the mean over its group."""
    B, G = ref.real_blocks(x, masks, c)
    return ref.chain([np.mean([B[j] for j in group], axis=0) for i in range(x.d) for group in groups_of(sharing) if i in group], G)


class TestBasePoint(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def assert_definition(self, x, given, masks, sharing):
        """An orthonormal frame with tied down cores and the legs of ``x``, and ``2d`` centers that each give the tensor of the means."""
        p, frame_masks = ut3.shared(ut3.MANIFOLD, sharing).base_point(x, given)
        self.assertIs(type(p), POINT)
        np.testing.assert_array_equal(frame_masks.frame_left_mask[0], masks.tt_edge_mask[0])
        np.testing.assert_array_equal(frame_masks.frame_right_mask[-1], masks.tt_edge_mask[-1])
        for c in np.ndindex(*x.stack_shape):
            T = mean_tensor(x, masks, c, sharing)
            D, U, L, R = ref.frame_blocks(p.frame, frame_masks, c)
            V, H = ref.coordinate_blocks(p, frame_masks, c)
            for cores, axis in ((D, 0), (U, 1), (L, 2), (R, 0)):
                for core in cores:
                    M = np.moveaxis(core, axis, 0).reshape(core.shape[axis], -1)
                    assert_close(M @ M.T, np.eye(len(M)), scale=1.0)
            for j in range(x.d):
                assert_close(ref.chain(D, L[:j] + [H[j]] + R[j + 1:]), T)
                assert_close(ref.chain(D[:j] + [V[j]] + D[j + 1:], L[:j] + [U[j]] + R[j + 1:]), T)
            for group in groups_of(sharing):
                for i in group:
                    np.testing.assert_array_equal(frame_masks.down_mask[(i,) + c], frame_masks.down_mask[(group[0],) + c])
                    assert_close(D[i], D[group[0]])

    def test_definition(self):
        """The point of the T3 whose factors are the means over the groups."""
        for name, shape, sharing, options in [('a stack',         (5, 4, 5),       (0, 1, 0),       dict(stack=(2, 3))),
                                              ('two groups',      (4, 3, 4, 3, 4), (0, 1, 0, 1, 0), dict()),
                                              ('ranks above N',   (3, 4, 3),       (0, 1, 0),       dict(n=6, tucker_ranks=[5, 2, 5])),
                                              ('nothing shared',  (4, 5, 6),       (0, 1, 2),       dict())]:
            with self.subTest(name):
                x, masks = t3_with_equal_masks(self.rng, shape, sharing, **options)
                self.assert_definition(x, masks, masks, sharing)

    def test_without_masks_every_slot_is_real(self):
        x, _ = ref.random_t3(self.rng, (5, 4, 5), (2,), n=3, r=4, N=6, junk=1.0)
        masks = ut3.UT3Masks(np.ones((3, 2, 3), dtype=bool), np.ones((4, 2, 4), dtype=bool))
        self.assert_definition(x, None, masks, (0, 1, 0))

    def test_refuses_groups_that_cannot_share(self):
        """Modes of different sizes, or of different real slots in one element of the stack, and labels that are not one for each mode."""
        for name, x, masks, sharing in t3s_that_cannot_share(self.rng):
            with self.subTest(name), safety.unsafe(), self.assertRaises(ValueError):
                ut3.shared(ut3.MANIFOLD, sharing).base_point(x, masks)


class TestSharedFrameData(unittest.TestCase):
    """That the companion serves the other members is tested with them. Here, what its docstring says of the spectra."""

    def setUp(self):
        self.rng = np.random.default_rng(2)

    def assert_spectra(self, p, given, masks, sharing, tensor):
        spectra = ut3.shared(ut3.MANIFOLD, sharing).shared_frame_data(p, given).svd_s
        groups = [group for group in groups_of(sharing) if len(group) > 1]
        self.assertEqual(len(spectra), len(groups))
        for c in np.ndindex(*p.frame.stack_shape):
            at_modes, _ = ref.edge_singular_values(tensor(c), groups)
            for s, group in zip(spectra, groups):
                rank = np.sum(masks.down_mask[(group[0],) + c])
                assert_close(s[c][:rank], at_modes[group[0]][:rank])

    def test_spectra(self):
        """The singular values of the unfoldings of the tensor along the modes of a group, side by side, for each group of two modes or more."""
        for name, shape, sharing, stack in [('a stack', (5, 4, 5), (0, 1, 0), (2, 3)), ('two groups', (4, 3, 4, 3, 4), (0, 1, 0, 1, 0), ()),
                                            ('nothing shared', (4, 5, 6), (0, 1, 2), ())]:
            with self.subTest(name):
                x, x_masks = ref.tied(*ref.random_t3(self.rng, shape, stack, junk=1.0), sharing)
                p, masks = ut3.shared(ut3.MANIFOLD, sharing).base_point(x, x_masks)
                self.assert_spectra(p, masks, masks, sharing, lambda c: ref.dense_element(x, x_masks, c, 'open', 'open'))

    def test_without_masks_every_slot_is_real(self):
        """A point that stores no padding, since all its ranks are the widths."""
        x, _ = ref.random_t3(self.rng, (5, 5, 5), n=2, r=3, legs=(3, 3), tucker_ranks=2, tt_ranks=3, junk=1.0)
        x = ut3.UT3Supercores(x.tucker_supercore[[0, 1, 0]], x.tt_supercore, x.shape)
        p, masks = ut3.shared(ut3.MANIFOLD, (0, 1, 0)).base_point(x, None)
        self.assertTrue(all(m.all() for m in masks.data))
        self.assert_spectra(p, None, masks, (0, 1, 0), lambda c: ref.dense_element(x, None, c, 'open', 'open'))

    def test_refuses(self):
        """In safe mode a frame that is not orthonormal, in one core and one element of the stack. In every mode, down cores of a group with
        different real slots."""
        geometry = ut3.shared(ut3.MANIFOLD, (0, 1, 0))
        ranks = [np.stack([a, b], axis=-1) for a, b in zip(RANKS[0], RANKS[1])]
        p, masks = random_point(self.rng, (5, 4, 5), (0, 1, 0), ranks, (2,))
        for k, i in np.ndindex(4, 3):
            bad = with_core(p, k, i, (1,), lambda A: 1.1 * A)
            with self.subTest(family='DULR'[k], mode=i):
                with self.assertRaisesRegex(ValueError, 'shared_frame_data'):
                    geometry.shared_frame_data(bad, masks)
                with safety.unsafe():
                    geometry.shared_frame_data(bad, masks)
        down = masks.down_mask.copy()
        down[2, 1] = np.roll(down[2, 1], 1)
        with safety.unsafe(), self.assertRaises(ValueError):
            geometry.shared_frame_data(p, ut3.UT3FrameMasks(down, *masks.data[1:]))


# --------------------------------------------------------------------------------------------------
# The projection onto the tied vectors, and the metric
# --------------------------------------------------------------------------------------------------
class TestProjectTied(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def assert_definition(self, p, v, given, masks, sharing, rtol=None, **options):
        """``w`` is a tied vector at ``p``, and ``<v - w, u> = 0`` for a random tied ``u``: a normal draw is orthogonal to a part of ``v - w`` along the
        tied vectors with probability zero."""
        w = ut3.shared(ut3.MANIFOLD, sharing).project_tied(p, v, given, **options)
        self.assertIs(type(w), ut3.UT3TangentSupercores)
        self.assertEqual(w.stack_shape, v.stack_shape)
        assert_gauged_and_tied(w, p, masks, sharing, rtol)
        u = random_tied(self.rng, p, masks, sharing, v.tangent_stack_shape)
        size = np.sqrt(inner_products(v, v, masks) * inner_products(u, u, masks))
        assert_close(inner_products(difference(v, w), u, masks) / size, np.zeros(v.stack_shape), rtol, scale=1.0)
        return w

    def test_definition(self):
        """With the companion of the point given, and without. ``v`` is not tied before."""
        for name, sharing, p, masks, K in points(self.rng):
            v = ref.random_tangent(self.rng, p.frame, masks, K)
            companion = ut3.shared(ut3.MANIFOLD, sharing).shared_frame_data(p, masks)
            for given in (None, companion):
                with self.subTest(name, companion=given is not None):
                    w = self.assert_definition(p, v, masks, masks, sharing, shared_data=given)
                    if name != 'nothing shared':
                        moved = difference(v, w)
                        self.assertTrue(np.all(inner_products(moved, moved, masks) > 1e-3))

    def test_the_tied_vectors_are_the_derivatives_of_tied_t3s(self):
        """At the point of a tied T3 ``x``, ``w`` is the projection of ``v`` onto the span of the derivatives of the tensor along every change of the cores of
        ``x`` that keeps the factors tied, one for each number in a core."""
        sharing = (0, 1, 0)
        x, x_masks = ref.tied(*ref.random_t3(self.rng, (5, 4, 5), (2,), junk=1.0, tucker_ranks=np.array([[2, 3], [3, 1], [2, 3]]),
                                             tt_ranks=np.array([[2, 1], [4, 3], [3, 4], [3, 2]])), sharing)
        geometry = ut3.shared(ut3.MANIFOLD, sharing)
        p, masks = geometry.base_point(x, x_masks)
        v = ref.random_tangent(self.rng, p.frame, masks)
        w = geometry.project_tied(p, v, masks)
        for c in range(2):
            B, G = ref.real_blocks(x, x_masks, (c,))
            derivatives = [sum(ref.chain(B[:i] + [e.reshape(B[i].shape)] + B[i + 1:], G) for i in group)
                           for group in groups_of(sharing) for e in np.eye(B[group[0]].size)]
            derivatives += [ref.chain(B, G[:i] + [e.reshape(G[i].shape)] + G[i + 1:]) for i in range(3) for e in np.eye(G[i].size)]
            W = basis_of_range(np.stack([dX.ravel() for dX in derivatives], axis=1))
            T_v, T_w = (ref.dense_tangent_element(u, masks, (c,), 'open', 'open').ravel() for u in (v, w))
            self.assertGreater(np.linalg.norm(T_v - T_w), 1e-3)
            assert_close(W @ (W.T @ T_v), T_w)

    def test_a_point_where_a_factor_is_badly_determined(self):
        """``M_g`` has lost one of its three singular values up to rounding; or it is zero; or it is small, with a singular value that is far smaller and
        still counts."""
        q, masks = random_point(self.rng, (5, 4, 5), (0, 1, 0), RANKS[0])
        weak = with_weak_direction(q, masks, 1e-7)
        for name, p, rank, rtol in [('one lost', with_weak_direction(q, masks, 0.0),                          2, None),
                                    ('zero',     POINT(q.frame, (q.centers[0], 0.0 * q.centers[1])),          0, None),
                                    ('small',    POINT(q.frame, (q.centers[0], 1e-7 * weak.centers[1])),      3, 1e-7)]:      # rounding / 1e-7, with room
            with self.subTest(name):
                self.assertEqual(np.linalg.matrix_rank(M_of(p, masks, (0, 2), ())), rank)
                self.assert_definition(p, ref.random_tangent(self.rng, p.frame, masks), masks, masks, (0, 1, 0), rtol)

    def test_without_masks_every_slot_is_real(self):
        """None is the masks that are true everywhere. What is stored past the mode sizes is still no part of the vector."""
        p, masks = random_point(self.rng, (5, 4, 5), (0, 1, 0), ((3, 3, 3), (2, 2, 2), (3,) * 4, (4,) * 4), widths=(3, 2, 3, 4), N=7)
        self.assertTrue(all(m.all() for m in masks.data))
        self.assert_definition(p, ref.random_tangent(self.rng, p.frame, masks, (3,)), None, masks, (0, 1, 0))


class TestRiesz(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)

    def assert_definition(self, p, g, given, masks, sharing, **options):
        """``w`` is a tied vector at ``p``, and ``<w, u> = g(u)`` for a random tied ``u``, where ``g(u)`` is the dot of the coordinates of ``g`` with the
        gauged ones of ``u``."""
        w = ut3.shared(ut3.MANIFOLD, sharing).riesz(p, g, given, **options)
        self.assertIs(type(w), ut3.UT3TangentSupercores)
        self.assertEqual(w.stack_shape, g.stack_shape)
        assert_gauged_and_tied(w, p, masks, sharing)
        u = random_tied(self.rng, p, masks, sharing, g.tangent_stack_shape)
        value = np.zeros(g.stack_shape)
        for s in np.ndindex(*g.stack_shape):
            (g_V, g_H), (u_V, u_H) = (ref.coordinate_blocks(a, masks, s) for a in (g, u))
            value[s] = sum(np.sum(a * b) for a, b in zip(g_V + g_H, u_V + u_H))
        assert_close(inner_products(w, u, masks), value)

    def test_definition(self):
        """With the companion of the point given, and without."""
        for name, sharing, p, masks, K in points(self.rng):
            g = ref.random_tangent(self.rng, p.frame, masks, K, cls=ut3.UT3CotangentSupercores)
            companion = ut3.shared(ut3.MANIFOLD, sharing).shared_frame_data(p, masks)
            for given in (None, companion):
                with self.subTest(name, companion=given is not None):
                    self.assert_definition(p, g, masks, masks, sharing, shared_data=given)

    def test_without_masks_every_slot_is_real(self):
        """None is the masks that are true everywhere. What is stored past the mode sizes is still no part of the covector."""
        p, masks = random_point(self.rng, (5, 4, 5), (0, 1, 0), ((3, 3, 3), (2, 2, 2), (3,) * 4, (4,) * 4), widths=(3, 2, 3, 4), N=7)
        self.assertTrue(all(m.all() for m in masks.data))
        self.assert_definition(p, ref.random_tangent(self.rng, p.frame, masks, (3,), cls=ut3.UT3CotangentSupercores), None, masks, (0, 1, 0))


class TestWhatRieszAndProjectTiedRefuse(unittest.TestCase):
    sharing = (0, 1, 0)

    def setUp(self):
        self.rng = np.random.default_rng(5)
        self.geometry = ut3.shared(ut3.MANIFOLD, self.sharing)
        self.ranks = [np.stack([a, b], axis=-1) for a, b in zip(RANKS[0], RANKS[1])]
        self.p, self.masks = random_point(self.rng, (5, 4, 5), self.sharing, self.ranks, (2,))

    def calls(self, p, *masks, frame=None, geometry=None, **options):
        """``name, call``: ``riesz`` and ``project_tied`` at ``p``, each with a covector or a vector at the frame of ``p``, or at ``frame``."""
        geometry, frame = geometry or self.geometry, frame or p.frame
        coordinates = ref.random_tangent(self.rng, self.p.frame, self.masks, (3,)).coordinates
        yield 'riesz', functools.partial(geometry.riesz, p, ut3.UT3CotangentSupercores(frame, coordinates), *masks, **options)
        yield 'project_tied', functools.partial(geometry.project_tied, p, ut3.UT3TangentSupercores(frame, coordinates), *masks, **options)

    def assert_refused(self, error, calls, names=None, unsafe_mode_too=True):
        """Each call raises an error that names the function, or ``names``. In unsafe mode it does too, or it computes."""
        for name, call in calls:
            with self.subTest(name):
                with self.assertRaisesRegex(error, names or name):
                    call()
                with safety.unsafe():
                    if unsafe_mode_too:
                        self.assertRaisesRegex(error, names or name, call)
                    else:
                        call()

    def test_a_frame_that_is_not_orthonormal(self):
        """One core in one element of the stack, the down cores of the group both, so that they stay tied."""
        longer = lambda A: 1.1 * A
        for k, i in [(0, 1), *((k, i) for k in (1, 2, 3) for i in range(3))]:
            with self.subTest(family='DULR'[k], mode=i):
                self.assert_refused(ValueError, self.calls(with_core(self.p, k, i, (1,), longer), self.masks), unsafe_mode_too=False)
        both = with_core(with_core(self.p, 0, 0, (1,), longer), 0, 2, (1,), longer)
        self.assert_refused(ValueError, self.calls(both, self.masks), unsafe_mode_too=False)

    def test_down_cores_that_are_not_tied(self):
        """The down core of one mode of the group has the other sign in one element of the stack: still orthonormal, and not equal."""
        self.assert_refused(ValueError, self.calls(with_core(self.p, 0, 2, (1,), lambda A: -A), self.masks), unsafe_mode_too=False)

    def test_a_vector_at_another_frame(self):
        """An up core has the other sign: a frame of the same tangent space, at which the coordinates mean another vector."""
        frame = with_core(self.p, 1, 0, (1,), lambda A: -A).frame
        self.assert_refused(ValueError, self.calls(self.p, self.masks, frame=frame), unsafe_mode_too=False)

    def test_the_companion_of_another_point(self):
        """At the same frame, with other centers in one element of the stack."""
        H = self.p.centers[1].copy()
        H[2, 1] *= 2.0
        other = self.geometry.shared_frame_data(POINT(self.p.frame, (self.p.centers[0], H)), self.masks)
        self.assert_refused(ValueError, self.calls(self.p, self.masks, shared_data=other), names='shared_data', unsafe_mode_too=False)

    def test_the_companion_of_another_geometry(self):
        """One made for other groups, for one point where there is a stack of them, or by the ragged layer is refused in every mode."""
        one, one_masks = random_point(self.rng, (5, 4, 5), self.sharing, RANKS[0])
        for case, other in [('groups', ut3.shared(ut3.MANIFOLD, (0, 1, 2)).shared_frame_data(self.p, self.masks)),
                            ('stack', self.geometry.shared_frame_data(one, one_masks)),
                            ('layer', dataclasses.replace(self.geometry.shared_frame_data(self.p, self.masks), layout='ragged'))]:
            with self.subTest(case=case):
                self.assert_refused(ValueError, self.calls(self.p, self.masks, shared_data=other), names='shared_data')

    def test_groups_that_cannot_share(self):
        """In unsafe mode too: down cores of a group with different real slots in one element of the stack, and a group of modes of different sizes, whose
        real slots are the same."""
        same = self.masks.down_mask[[0, 0, 0]]
        rolled = same.copy()
        rolled[2, 1] = np.roll(rolled[2, 1], 1)
        for case, down, geometry in [('slots', rolled, self.geometry), ('sizes', same, ut3.shared(ut3.MANIFOLD, (0, 0, 1)))]:
            for name, call in self.calls(self.p, ut3.UT3FrameMasks(down, *self.masks.data[1:]), geometry=geometry):
                with self.subTest(name, case=case), safety.unsafe(), self.assertRaises(ValueError):
                    call()

    def test_masks_left_out_or_that_do_not_fit(self):
        """In every mode. That every slot is real is said with ``None``."""
        self.assert_refused(TypeError, self.calls(self.p))
        arrays = self.masks.data
        for k, family in enumerate('DULR'):
            with self.subTest(narrower=family):
                self.assert_refused(ValueError, self.calls(self.p, ut3.UT3FrameMasks(*arrays[:k], arrays[k][..., 1:], *arrays[k + 1:])))


class TestInnerAndNorm(unittest.TestCase):
    """The metric is that of the tensors, whether or not the vectors are tied, and whatever their gauges."""

    def setUp(self):
        self.rng = np.random.default_rng(6)

    def test_inner(self):
        for name, sharing, p, masks, K in points(self.rng):
            geometry = ut3.shared(ut3.MANIFOLD, sharing)
            u, v = (ref.random_tangent(self.rng, p.frame, masks, K) for _ in range(2))
            for case, a, b in [('two', u, v), ('one with itself', u, u)]:
                with self.subTest(name, case=case):
                    assert_close(geometry.inner(a, b, masks), inner_products(a, b, masks))

    def test_norm(self):
        for name, sharing, p, masks, K in points(self.rng):
            v = ref.random_tangent(self.rng, p.frame, masks, K)
            with self.subTest(name):
                assert_close(ut3.shared(ut3.MANIFOLD, sharing).norm(v, masks), np.sqrt(inner_products(v, v, masks)))

    def test_without_masks_every_slot_is_real(self):
        p, masks = random_point(self.rng, (5, 4, 5), (0, 1, 0), ((3, 3, 3), (2, 2, 2), (3,) * 4, (4,) * 4), widths=(3, 2, 3, 4), N=7)
        u, v = (ref.random_tangent(self.rng, p.frame, masks, (3,)) for _ in range(2))
        geometry = ut3.shared(ut3.MANIFOLD, (0, 1, 0))
        assert_close(geometry.inner(u, v, None), inner_products(u, v, masks))
        assert_close(geometry.norm(v, None), np.sqrt(inner_products(v, v, masks)))

    def test_refuse_a_wrong_frame(self):
        """In safe mode a frame that is not orthonormal, and for ``inner`` two vectors at different frames."""
        geometry = ut3.shared(ut3.MANIFOLD, (0, 1, 0))
        p, masks = random_point(self.rng, (5, 4, 5), (0, 1, 0), RANKS[0])
        v = ref.random_tangent(self.rng, p.frame, masks)
        longer = ut3.UT3TangentSupercores(with_core(p, 2, 1, (), lambda A: 1.1 * A).frame, v.coordinates)
        other = ut3.UT3TangentSupercores(with_core(p, 1, 1, (), lambda A: -A).frame, v.coordinates)
        for name, call in [('norm',                  lambda: geometry.norm(longer, masks)),
                           ('inner',                 lambda: geometry.inner(longer, longer, masks)),
                           ('inner, another frame',  lambda: geometry.inner(v, other, masks))]:
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    call()
                with safety.unsafe():
                    call()


if __name__ == '__main__':
    unittest.main()
