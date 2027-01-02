# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The T3-SVD of a uniform T3, :py:func:`t3toolbox.uniform.t3svd`.

``T`` is the tensor of one stack element with its boundary legs open, of shape ``(left leg, N_0, ..., N_{d-1}, right leg)``. An edge of the network
cuts its axes in two: a Tucker edge separates one mode from the rest, a bond what is left of it from what is right of it. The singular values at an
edge are those of ``T`` as a matrix between the two sides.

A truncated T3-SVD is not unique, so it is tested by what each good one has: ranks within the caps, and an error between two bounds.
"""
import dataclasses
import unittest

import numpy as np

import t3toolbox.safety as safety
import t3toolbox.uniform as ut3
from _uniform_reference import assert_close, chain_of_vectors, dense_element, dense_tangent_element, random_t3, real_blocks, real_slots


def singular_values(T, group=()):
    """The singular values of ``T`` at its Tucker edges, ``d`` arrays, and at its bonds, ``d + 1`` arrays with the two legs. Modes of a ``group`` share one
    edge: the matrix there is their unfoldings side by side."""
    d = T.ndim - 2
    unfoldings = [np.moveaxis(T, i + 1, 0).reshape(T.shape[i + 1], -1) for i in range(d)]
    at_modes = [np.concatenate([unfoldings[j] for j in group], axis=1) if i in group else unfoldings[i] for i in range(d)]
    at_bonds = [T.reshape(np.prod(T.shape[:i + 1]), -1) for i in range(d + 1)]
    return [np.linalg.svd(M, compute_uv=False) for M in at_modes], [np.linalg.svd(M, compute_uv=False) for M in at_bonds]


def rank(s):
    return int(np.sum(s > 1e-10 * s[0]))


def tail(s, k):
    """The norm of what is left of ``s`` without its ``k`` largest: the least error of a matrix of rank ``k``."""
    return np.linalg.norm(s[k:])


def assert_left_orthogonal(x, masks, c=()):
    tucker_cores, tt_cores = real_blocks(x, masks, c)
    for B in tucker_cores:
        assert_close(B @ B.T, np.eye(B.shape[0]), scale=1.0)
    for G in tt_cores[:-1]:
        assert_close(np.einsum('anb,anc->bc', G, G), np.eye(G.shape[2]), scale=1.0)


def stacked_t3(rng):
    """Two elements of different ranks, neither of them minimal. In the first a Tucker rank is above its mode size. In the second bond 1 is above what its
    left side allows, and bond 2 above what its right side does."""
    return random_t3(rng, (4, 5, 6), (2,), n=6, r=6, tucker_ranks=np.array([[5, 2], [3, 4], [4, 3]]),
                     tt_ranks=np.array([[2, 1], [4, 5], [5, 4], [3, 1]]))


TWO_AXES = dict(                            # ranks for a stack (2, 3), other ones in each element. The tensor needs all of each boundary leg
    tucker_ranks=np.array([[[5, 2, 3], [3, 2, 4]], [[3, 4, 2], [1, 3, 5]], [[4, 3, 2], [5, 4, 2]]]),
    tt_ranks=np.array([[[2, 1, 3], [1, 2, 2]], [[4, 5, 3], [2, 4, 5]], [[5, 4, 2], [3, 2, 5]], [[3, 1, 2], [2, 3, 1]]]))


SHARING, GROUP = ('a', 'b', 'a', 'a'), (0, 2, 3)


def tied_t3(rng):
    """Two elements of different ranks, in which modes 0, 2 and 3 have one Tucker factor on its real slots, and different numbers beside it. In the first
    element the factor has rank 4, and mode 0 alone needs only 2 of it."""
    x, masks = random_t3(rng, (4, 5, 4, 4), (2,), n=5, r=6, tucker_ranks=np.array([[4, 3], [3, 4], [4, 3], [4, 3]]),
                         tt_ranks=np.array([[1, 2], [2, 4], [4, 5], [5, 3], [3, 2]]), junk=1.0)
    masks = ut3.UT3Masks(masks.tucker_edge_mask[[0, 1, 0, 0]], masks.tt_edge_mask)
    real_B, _ = real_slots(x.shape, x.N, masks)
    return dataclasses.replace(x, tucker_supercore=np.where(real_B, x.tucker_supercore[[0, 1, 0, 0]], x.tucker_supercore)), masks


def right_orthogonal(x, masks, elements):
    """``x`` with these elements of its stack made right-orthogonal: Tucker cores with orthonormal rows, and TT cores with orthonormal rows as matrices
    ``r_i x (n_i r_{i+1})``, all but the first. Equal Tucker cores stay equal."""
    B, G = x.tucker_supercore.copy(), x.tt_supercore.copy()
    for c in elements:
        for i, (B_i, G_i) in enumerate(zip(*real_blocks(x, masks, c))):
            mn, ml, mr = masks.tucker_edge_mask[(i,) + c], masks.tt_edge_mask[(i,) + c], masks.tt_edge_mask[(i + 1,) + c]
            B[(i,) + c][mn, :x.shape[i]] = np.linalg.qr(B_i.T)[0].T
            if i > 0:
                G[(i,) + c][np.ix_(ml, mn, mr)] = np.linalg.qr(G_i.reshape(G_i.shape[0], -1).T)[0].T.reshape(G_i.shape)
    return ut3.UT3Supercores(B, G, x.shape)


class TestT3svd(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    # ---- without caps: the same tensor, and its singular values
    def assert_exact(self, x, masks, result, group=()):
        """The tensor is that of ``x``, the cores are left-orthogonal, and at each edge stand the singular values of the tensor, as many as its rank. The
        modes of a ``group`` still share their Tucker core."""
        y, y_masks, ss_tucker, ss_tt = result
        for c in np.ndindex(*x.stack_shape):
            T = dense_element(x, masks, c, 'open', 'open')
            assert_close(dense_element(y, y_masks, c, 'open', 'open'), T)
            assert_left_orthogonal(y, y_masks, c)
            for ss, mask, expected in zip((ss_tucker, ss_tt), y_masks.data, singular_values(T, group)):
                for i, s in enumerate(expected):
                    assert_close(ss[(i,) + c][mask[(i,) + c]], s[:rank(s)])
            tucker_cores, _ = real_blocks(y, y_masks, c)
            for i in group:
                assert_close(tucker_cores[i], tucker_cores[group[0]])

    def test_without_caps(self):
        """The same tensor, left-orthogonal, with the singular values and the ranks of its unfoldings."""
        for name, (x, masks) in [('a stack of different ranks', stacked_t3(self.rng)),
                                 ('no stack', random_t3(self.rng, n=6, r=6, tucker_ranks=[5, 3, 4], tt_ranks=[2, 4, 5, 3])),
                                 ('a stack of two axes', random_t3(self.rng, stack=(2, 3), n=6, r=6, **TWO_AXES)),
                                 ('a stack of two axes, all ranks 1', random_t3(self.rng, stack=(2, 3), tucker_ranks=1, tt_ranks=1)),
                                 ('one mode', random_t3(self.rng, (5,), tucker_ranks=3)),
                                 ('no padding', (random_t3(self.rng, N=6, junk=1.0)[0], None))]:
            with self.subTest(name):
                self.assert_exact(x, masks, ut3.t3svd(x, masks))

    def test_sharing_without_caps(self):
        """The same, and the factor stays shared. Each mode of the group reports the singular values of ``[T_(0) | T_(2) | T_(3)]``, the unfoldings side by
        side (docs/sharing.md)."""
        x, masks = tied_t3(self.rng)
        self.assert_exact(x, masks, ut3.t3svd(x, masks, sharing=SHARING), GROUP)

    def test_assume_orthogonal(self):
        """On right-orthogonal cores the first sweep can be skipped: the result is as exact."""
        x, masks = tied_t3(self.rng)
        x = right_orthogonal(x, masks, [(0,), (1,)])
        self.assert_exact(x, masks, ut3.t3svd(x, masks, assume_orthogonal=True))
        self.assert_exact(x, masks, ut3.t3svd(x, masks, assume_orthogonal=True, sharing=SHARING), GROUP)

    def test_tensor_of_lower_rank_than_its_cores(self):
        """Singular values that are zero do no harm: the tensor is kept, and the cores are orthonormal in their real slots, zero directions included."""
        x, masks = tied_t3(self.rng)
        G = x.tt_supercore.copy()
        for c in range(2):
            k, l = np.flatnonzero(masks.tt_edge_mask[2, c])[:2]
            G[1, c][:, :, k] = G[1, c][:, :, l]
        for name, G in [('two equal slots', G), ('zero', np.zeros_like(G))]:
            z = dataclasses.replace(x, tt_supercore=G)
            for sharing in (None, SHARING):
                y, y_masks, _, ss_tt = ut3.t3svd(z, masks, sharing=sharing)
                for c in range(2):
                    with self.subTest(name, sharing=sharing, element=c):
                        T = dense_element(z, masks, (c,), 'open', 'open')
                        assert_close(dense_element(y, y_masks, (c,), 'open', 'open'), T, scale=1.0 + np.abs(T).max())
                        assert_left_orthogonal(y, y_masks, (c,))
                        s, expected = ss_tt[2, c][y_masks.tt_edge_mask[2, c]], singular_values(T)[1][2]
                        assert_close(s, expected[:len(s)], scale=1.0 + expected[0])

    def test_rank_zero(self):
        """An edge of rank 0, given or by a cap, makes the tensor zero, in cores that are still left-orthogonal. The boundary legs stay."""
        x, masks = random_t3(self.rng, tucker_ranks=3, tt_ranks=np.array([2, 3, 3, 3]))
        for name, args, caps in [('a bond', random_t3(self.rng, tt_ranks=np.array([2, 3, 0, 3])), {}),
                                 ('a Tucker edge', random_t3(self.rng, tucker_ranks=np.array([3, 0, 3]), tt_ranks=np.array([2, 3, 4, 3])), {}),
                                 ('a cap on the bonds', (x, masks), dict(max_tt_ranks=0)),
                                 ('a cap on the Tucker edges', (x, masks), dict(max_tucker_ranks=0))]:
            with self.subTest(name):
                y, y_masks, _, _ = ut3.t3svd(*args, **caps)
                assert_close(dense_element(y, y_masks, (), 'open', 'open'), np.zeros((2, 4, 5, 6, 3)), scale=1.0)
                assert_left_orthogonal(y, y_masks)

    def test_at_any_size(self):
        """``t3svd(c x)`` is ``c t3svd(x)``, also where ``c ** 2`` overflows or underflows."""
        x, masks = tied_t3(self.rng)
        for c in (1e-200, 1e200):
            for sharing in (None, SHARING):
                with self.subTest(c=c, sharing=sharing):
                    G = x.tt_supercore * np.array([c, 1.0, 1.0, 1.0])[:, None, None, None, None]
                    cx = ut3.UT3Supercores(x.tucker_supercore, G, x.shape)
                    y, y_masks, _, ss_tt = ut3.t3svd(cx, masks, sharing=sharing)
                    for e in range(2):
                        T = dense_element(x, masks, (e,), 'open', 'open')
                        assert_close(dense_element(y, y_masks, (e,), 'open', 'open') / c, T)
                        s = singular_values(T)[1][1]
                        assert_close(ss_tt[1, e][y_masks.tt_edge_mask[1, e]] / c, s[:rank(s)])

    def test_vector_of_any_size(self):
        """The T3 of a tangent vector ``c v`` and of a pushforward have blocks of size 1 beside blocks of size ``c``. Without caps the tensor and its
        singular values are ``c`` times those of ``v``, to all digits. With caps the error is within the bounds of ``test_truncation_bounds``."""
        sizes = np.array([1e-17, 1e-8, 1.0, 1e8, 1e17])
        for kind in ('tangent', 'pushforward'):
            x, masks, v, v_masks = chain_of_vectors(self.rng, sizes, kind)
            y, y_masks, ss_tucker, ss_tt = ut3.t3svd(x, masks)
            z, z_masks, _, _ = ut3.t3svd(x, masks, max_tucker_ranks=2, max_tt_ranks=2)
            for k, c in np.ndindex(len(sizes), 2):
                with self.subTest(kind, size=float(sizes[k]), element=c):
                    T = dense_tangent_element(v, v_masks, (c,), 'open', 'open')
                    s_tucker, s_tt = singular_values(T)
                    assert_close(dense_element(y, y_masks, (k, c), 'open', 'open') / sizes[k], T)
                    assert_left_orthogonal(y, y_masks, (k, c))
                    for ss, mask, expected in zip((ss_tucker, ss_tt), y_masks.data, (s_tucker, s_tt)):
                        for i, s in enumerate(expected):
                            m = min(len(s), int(mask[i, k, c].sum()))
                            assert_close(ss[i, k, c][mask[i, k, c]][:m] / sizes[k], s[:m], scale=s[0])
                    self.assertTrue(np.all(z_masks.tucker_ranks[:, k, c] <= 2) and np.all(z_masks.tt_ranks[1:-1, k, c] <= 2))
                    tails = [tail(s, 2) for s in s_tucker + s_tt[1:-1]]
                    error, room = np.linalg.norm(dense_element(z, z_masks, (k, c), 'open', 'open') / sizes[k] - T), 1e-9 * np.linalg.norm(T)
                    self.assertGreaterEqual(error, max(tails) - room)
                    self.assertLessEqual(error, np.linalg.norm(tails) + room)

    def test_a_negligible_slot_takes_no_rank(self):
        """A bond and a Tucker edge of rank 3 with one slot that holds zeros, or numbers far below rounding of the others: capped at 2, the tensor stays."""
        x, masks = random_t3(self.rng, tucker_ranks=np.array([4, 3, 4]), tt_ranks=np.array([2, 3, 4, 3]), n=5)
        k, j = np.flatnonzero(masks.tt_edge_mask[1])[0], np.flatnonzero(masks.tucker_edge_mask[1])[0]
        for size in (0.0, 1e-300, 1e-17):
            with self.subTest(size=size):
                B, G = x.tucker_supercore.copy(), x.tt_supercore.copy()
                G[0][:, :, k] *= size
                B[1][j] *= size
                z = dataclasses.replace(x, tucker_supercore=B, tt_supercore=G)
                y, y_masks, _, _ = ut3.t3svd(z, masks, max_tt_ranks=(None, 2, None, None), max_tucker_ranks=(None, 2, None))
                self.assertEqual((int(y_masks.tt_ranks[1]), int(y_masks.tucker_ranks[1])), (2, 2))
                assert_close(dense_element(y, y_masks, (), 'open', 'open'), dense_element(z, masks, (), 'open', 'open'))
                assert_left_orthogonal(y, y_masks)

    # ---- the representation
    def test_masks(self):
        """The real slots come first, but on the boundary legs, which keep theirs."""
        x, masks = stacked_t3(self.rng)
        _, y_masks, _, _ = ut3.t3svd(x, masks, max_tt_ranks=3)
        for mask in (y_masks.tucker_edge_mask, y_masks.tt_edge_mask[1:-1]):
            self.assertFalse(np.any(mask[..., 1:] & ~mask[..., :-1]))
        np.testing.assert_array_equal(y_masks.tt_edge_mask[[0, -1]], masks.tt_edge_mask[[0, -1]])

    def test_widths(self):
        """The widths stay, also where the ranks fall."""
        x, masks = tied_t3(self.rng)
        for sharing in (None, SHARING):
            with self.subTest(sharing=sharing):
                y, _, _, _ = ut3.t3svd(x, masks, max_tt_ranks=2, sharing=sharing)
                self.assertEqual((y.shape, y.n, y.r, y.N), (x.shape, x.n, x.r, x.N))

    # ---- with caps: bounds
    def test_one_cap_is_optimal(self):
        """With one edge capped at 2, the error is the tail of the singular values there beyond the two largest. It cannot be less (Eckart-Young), and one
        truncated SVD makes no more. No other rank falls with the capped one."""
        x, masks = random_t3(self.rng, n=5, tucker_ranks=np.array([3, 4, 3]), tt_ranks=np.array([2, 3, 4, 3]))
        T = dense_element(x, masks, (), 'open', 'open')
        s_tucker, s_tt = singular_values(T)
        for name, caps, s in [('max_tucker_ranks', (2, None, None), s_tucker[0]), ('max_tucker_ranks', (None, 2, None), s_tucker[1]),
                              ('max_tucker_ranks', (None, None, 2), s_tucker[2]), ('max_tt_ranks', (None, 2, None, None), s_tt[1]),
                              ('max_tt_ranks', (None, None, 2, None), s_tt[2])]:
            with self.subTest(name, caps=caps):
                y, y_masks, _, _ = ut3.t3svd(x, masks, **{name: caps})
                ranks = y_masks.tucker_ranks if name == 'max_tucker_ranks' else y_masks.tt_ranks
                self.assertEqual(ranks[caps.index(2)], 2)
                assert_close(np.linalg.norm(dense_element(y, y_masks, (), 'open', 'open') - T), tail(s, 2))

    def test_a_cap_for_each_element(self):
        """A bond of rank 3 gets the rank of its own cap in each element of a stack of two axes."""
        tt_ranks = np.broadcast_to(np.array([2, 3, 3, 3])[:, None, None], (4, 2, 3))
        x, masks = random_t3(self.rng, stack=(2, 3), tucker_ranks=3, tt_ranks=tt_ranks)
        caps = np.array([[1, 2, 3], [3, 1, 2]])
        _, y_masks, _, _ = ut3.t3svd(x, masks, max_tt_ranks=(None, caps, None, None))
        np.testing.assert_array_equal(y_masks.tt_ranks[1], caps)

    def test_truncation_bounds(self):
        """With caps on many edges, the ranks are at most the caps and at most the ranks of the unfoldings of ``T``. The error is at least the largest tail
        that one cap forces (Eckart-Young), and at most the root of the sum of the squares of all of them (docs/contributor/t3svd_verification.md, section
        1; what a step discards for a cap lies beyond that cap)."""
        x, masks = stacked_t3(self.rng)
        by_element = np.array([[3, 1], [2, 2], [2, 3]]), np.array([[1, 1], [3, 1], [2, 2], [1, 1]])
        for name, max_tucker_ranks, max_tt_ranks, tucker_caps, bond_caps in [        # the arguments, and the caps they mean at each mode or inner bond
                ('one for all edges', 2, 3, [[2, 2]] * 3, [[3, 3]] * 2),
                ('one for each edge', (3, None, 2), (None, 2, 3, None), [[3, 3], [9, 9], [2, 2]], [[2, 2], [3, 3]]),
                ('one for each edge and element', *by_element, by_element[0], by_element[1][1:3])]:
            y, y_masks, _, _ = ut3.t3svd(x, masks, max_tucker_ranks=max_tucker_ranks, max_tt_ranks=max_tt_ranks)
            for c in range(2):
                with self.subTest(name, element=c):
                    T, S = dense_element(x, masks, (c,), 'open', 'open'), dense_element(y, y_masks, (c,), 'open', 'open')
                    assert_left_orthogonal(y, y_masks, (c,))
                    s_tucker, s_tt = singular_values(T)
                    spectra = s_tucker + s_tt[1:3]
                    caps = [int(row[c]) for row in (*tucker_caps, *bond_caps)]
                    ranks = [*y_masks.tucker_ranks[:, c], *y_masks.tt_ranks[1:3, c]]
                    for s, cap, new_rank in zip(spectra, caps, ranks):
                        self.assertLessEqual(new_rank, min(cap, rank(s)))
                    tails = [tail(s, cap) for s, cap in zip(spectra, caps)]
                    error, room = np.linalg.norm(S - T), 1e-9 * np.linalg.norm(T)
                    self.assertGreater(max(tails), 0.01 * np.linalg.norm(T))         # the caps do truncate
                    self.assertGreaterEqual(error, max(tails) - room)
                    self.assertLessEqual(error, np.linalg.norm(tails) + room)

    def test_caps_that_cut_nothing(self):
        """A cap on a boundary leg, here 1 on legs of rank 1 to 3, and a cap above the rank, and above the width: the tensor stays."""
        x, masks = tied_t3(self.rng)
        for sharing in (None, SHARING):
            y, y_masks, _, _ = ut3.t3svd(x, masks, max_tt_ranks=(1, 50, 50, 50, 1), max_tucker_ranks=50, sharing=sharing)
            for c in range(2):
                with self.subTest(sharing=sharing, element=c):
                    assert_close(dense_element(y, y_masks, (c,), 'open', 'open'), dense_element(x, masks, (c,), 'open', 'open'))

    def test_singular_values_under_truncation(self):
        """The values reported at an edge are at most those of ``T`` and at least those of the result ``S``. They are found on the way from ``T`` to ``S``,
        and no step on it raises a singular value: it truncates the SVD of a matrix ``M``, and ``U_k U_k^T M = M V_k V_k^T`` is a projection of either side
        of its own edge, one of which lies on one side only of any other edge."""
        x, masks = stacked_t3(self.rng)
        y, y_masks, ss_tucker, ss_tt = ut3.t3svd(x, masks, max_tucker_ranks=2, max_tt_ranks=2)
        for c in range(2):
            s_T = singular_values(dense_element(x, masks, (c,), 'open', 'open'))
            s_S = singular_values(dense_element(y, y_masks, (c,), 'open', 'open'))
            for ss, mask, above, below in zip((ss_tucker, ss_tt), y_masks.data, s_T, s_S):
                for i in range(len(ss)):
                    reported = ss[i, c][mask[i, c]]
                    m, room = len(reported), 1e-9 * above[i][0]
                    self.assertTrue(np.all(reported <= above[i][:m] + room))
                    self.assertTrue(np.all(reported >= below[i][:m] - room))

    def test_sharing_truncation_bounds(self):
        """The bounds of ``test_truncation_bounds``, with one tail ``g`` for the group, that of ``[T_(0) | T_(2) | T_(3)]``.

        From below: ``[S_(0) | S_(2) | S_(3)]`` has the capped rank and is ``sqrt(3)`` times the error away, so the error is at least ``g / sqrt(3)``.

        From above, the group alone: projecting all its modes makes an error whose square is at most the sum of the squares for each, which is ``g^2``.

        From above, with the bonds, whose tails together are ``b``: the root of ``g^2 + b^2``, which holds without sharing, holds if the group is truncated
        first and not if the bonds are (a 4 x 4 matrix shows it: ``dev/units/uniform_masks/tests/findings.md``, row 89). What holds either way is
        ``g + b``. With the bonds first the tensor has moved by at most ``b``. Truncating a bond projects each mode's matrix on the side of its other
        modes, so the matrix ``M M^T`` of each mode only loses, and the group's tail is still at most ``g``; then the triangle inequality."""
        x, masks = tied_t3(self.rng)
        n_caps, r_caps = np.array([3, 1]), np.array([1, 2])
        for name, group_caps, max_tt_ranks, bond_caps in [              # the caps as they are given, and for the bonds what they mean in each element
                ('the group alone', 2, None, (9, 9)), ('the group and the bonds', 2, 2, (2, 2)), ('other caps in each element', n_caps, (None, r_caps, r_caps, r_caps, None), r_caps)]:
            y, y_masks, _, _ = ut3.t3svd(x, masks, max_tucker_ranks=(group_caps, None, group_caps, group_caps), max_tt_ranks=max_tt_ranks, sharing=SHARING)
            for c in range(2):
                group_cap, bond_cap = np.broadcast_to(group_caps, 2)[c], bond_caps[c]
                with self.subTest(name, element=c):
                    T, S = dense_element(x, masks, (c,), 'open', 'open'), dense_element(y, y_masks, (c,), 'open', 'open')
                    assert_left_orthogonal(y, y_masks, (c,))
                    tucker_cores, _ = real_blocks(y, y_masks, (c,))
                    for i in GROUP:
                        self.assertLessEqual(len(tucker_cores[i]), group_cap)
                        assert_close(tucker_cores[i], tucker_cores[0])
                    self.assertTrue(np.all(y_masks.tt_ranks[1:-1, c] <= bond_cap))
                    s_tucker, s_tt = singular_values(T, GROUP)
                    group_tail, bond_tails = tail(s_tucker[0], group_cap), [tail(s, bond_cap) for s in s_tt[1:-1]]
                    error, room = np.linalg.norm(S - T), 1e-9 * np.linalg.norm(T)
                    self.assertGreater(group_tail, 0.01 * np.linalg.norm(T))         # the cap does truncate
                    self.assertGreaterEqual(error, max(group_tail / np.sqrt(3), *bond_tails) - room)
                    self.assertLessEqual(error, group_tail + np.linalg.norm(bond_tails) + room)

    def test_sharing_factors_tied_to_rounding(self):
        """Factors that differ by rounding are tied, and the tensor is kept, also where the factors are orthonormal: their singular values are then equal,
        and an SVD of each would give bases that differ by a rotation."""
        x, masks = random_t3(self.rng, (5, 6, 5), tucker_ranks=4, tt_ranks=np.array([2, 3, 3, 2]))     # every Tucker slot real
        B = x.tucker_supercore.copy()
        B[0, :, :5] = np.linalg.qr(self.rng.standard_normal((5, 4)))[0].T
        B[2, :, :5] = B[0, :, :5] + 1e-13 * self.rng.standard_normal((4, 5))
        x = dataclasses.replace(x, tucker_supercore=B)
        y, y_masks, _, _ = ut3.t3svd(x, masks, sharing=(0, 1, 0))
        assert_close(dense_element(y, y_masks, (), 'open', 'open'), dense_element(x, masks, (), 'open', 'open'))

    # ---- what is refused
    def test_assume_orthogonal_is_checked(self):
        """In safe mode every element must be right-orthogonal. Left-orthogonal, as a first ``t3svd`` leaves it, is not enough. In unsafe
        mode nothing is refused."""
        x, masks = tied_t3(self.rng)
        ut3.t3svd(right_orthogonal(x, masks, [(0,), (1,)]), masks, assume_orthogonal=True)
        y, y_masks, _, _ = ut3.t3svd(x, masks)
        for name, args in [('one element is', (right_orthogonal(x, masks, [(0,)]), masks)), ('left-orthogonal', (y, y_masks))]:
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    ut3.t3svd(*args, assume_orthogonal=True)
                with safety.unsafe():
                    ut3.t3svd(*args, assume_orthogonal=True)

    def test_tied_factors_are_checked(self):
        """In safe mode the factors of a group must be equal in every element. In unsafe mode nothing is refused."""
        x, masks = tied_t3(self.rng)
        B = x.tucker_supercore.copy()
        B[2, 1] *= 2.0                                                               # mode 2, element 1
        untied = dataclasses.replace(x, tucker_supercore=B)
        with self.assertRaises(ValueError):
            ut3.t3svd(untied, masks, sharing=SHARING)
        with safety.unsafe():
            ut3.t3svd(untied, masks, sharing=SHARING)

    def test_structural_refusals(self):
        """Arguments that do not fit raise in both modes."""
        x, masks = tied_t3(self.rng)
        mn = masks.tucker_edge_mask.copy()
        mn[2] = np.roll(mn[2], 1, axis=-1)                                           # as many real slots as mode 0, in other places
        moved = ut3.UT3Masks(mn, masks.tt_edge_mask)
        narrow = ut3.UT3Masks(masks.tucker_edge_mask[..., :4], masks.tt_edge_mask)
        for name, args, options in [('masks of another width', (x, narrow), {}),
                                    ('a cap for each of d bonds', (x, masks), dict(max_tt_ranks=(2, 2, 2, 2))),
                                    ('a cap for each of d+1 modes', (x, masks), dict(max_tucker_ranks=(2, 2, 2, 2, 2))),
                                    ('caps for a stack that x does not have', (x, masks), dict(max_tt_ranks=np.full((5, 1), 2))),
                                    ('unequal caps in a group', (x, masks), dict(sharing=SHARING, max_tucker_ranks=(2, 2, 3, 2))),
                                    ('real slots of a group in different places', (x, moved), dict(sharing=SHARING)),
                                    ('a group of modes of different sizes', random_t3(self.rng, tucker_ranks=4), dict(sharing=(0, 0, 1)))]:
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    ut3.t3svd(*args, **options)
                with safety.unsafe(), self.assertRaises(ValueError):
                    ut3.t3svd(*args, **options)

    def test_refuses_a_negative_cap(self):
        """A rank is at least 0, so a cap below that is refused."""
        x, masks = random_t3(self.rng)
        with self.assertRaises(ValueError):
            ut3.t3svd(x, masks, max_tt_ranks=-1)
        with self.assertRaises(ValueError):
            ut3.t3svd(x, masks, max_tucker_ranks=(2, -1, 2))


if __name__ == '__main__':
    unittest.main()
