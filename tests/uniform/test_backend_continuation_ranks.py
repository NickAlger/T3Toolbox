# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The ranks to go on with in a rank continuation, on raw arrays: :py:func:`~t3toolbox.backend.algebra.ut3_svd.ut3_continuation_ranks`.

``T`` is the tensor with its boundary legs open, of shape ``(left leg, N_0, ..., N_{d-1}, right leg)``. The condition number ``kappa`` of an edge of rank
``k`` is ``s[0] / s[k-1]``, where ``s`` are the singular values of ``T`` as a matrix between the two sides of the edge. The edges that can grow are the
Tucker edges and the inner bonds (docs/rank_continuation.md):

- an edge grows by ``n_chunk`` if its ``kappa`` is less than ``kappa_max / tau`` and less than ``kappa_guard``, where ``kappa_max`` is the largest
  ``kappa`` of these edges;
- with ``max_grow``, only so many of these grow, the best conditioned first, and an edge without room is passed over;
- what no tensor of these sizes could use is taken away again;
- if nothing has grown by this rule, every edge below ``kappa_guard`` does.
"""
import unittest

import numpy as np

import t3toolbox.backend.algebra.ut3_svd as ut3_svd
from _uniform_reference import assert_close, chain, dense_element, edge_ranks, edge_singular_values, random_t3, tied

SHAPE, TUCKER_RANKS, TT_RANKS = (6, 7, 8), [3, 4, 3], [2, 3, 4, 3]       # every edge that can grow has room for 2 more, whichever others grow
CAN_GROW = np.array([True, True, True, False, True, True, False])       # the Tucker edges, then the bonds with the two legs


def ranks_of(masks):
    """The ranks in one array, the Tucker edges first."""
    return np.concatenate([masks.tucker_ranks, masks.tt_ranks])


def usable(shape, ranks, groups=()):
    """``ranks`` without what no tensor of these sizes can use, as the function returns them. They are measured: cores of these ranks are drawn at random, and
    the ranks of their dense tensor are the largest there can be (docs/t3svd_minimal_ranks.md). The boundary legs keep their sizes."""
    rng, d = np.random.default_rng(0), len(shape)
    n, r = [int(k) for k in ranks[:d]], [int(k) for k in ranks[d:]]
    B = [rng.standard_normal((n[i], shape[i])) for i in range(d)]
    for group in groups:
        for i in group:
            B[i] = B[group[0]]
    tucker_ranks, tt_ranks = edge_ranks(chain(B, [rng.standard_normal((r[i], n[i], r[i + 1])) for i in range(d)]), groups)
    return tuple(tucker_ranks), (r[0], *tt_ranks[1:-1], r[-1])


def spectra(x, masks, groups=()):
    """The singular values of ``T`` at each edge, the Tucker edges first."""
    tucker, tt = edge_singular_values(dense_element(x, masks, (), 'open', 'open'), groups)
    return tucker + tt


def condition_numbers(x, masks, groups=()):
    return np.array([s[0] / s[k - 1] for s, k in zip(spectra(x, masks, groups), ranks_of(masks))])


def uneven_t3(rng):
    """A T3 whose left leg has the largest condition number and mode 1 the next. The leg's factor is mild: with a leg of almost rank one, mode 0 and bond 1
    would have almost the same singular values."""
    x, masks = random_t3(rng, SHAPE, n=6, r=6, tucker_ranks=TUCKER_RANKS, tt_ranks=TT_RANKS)
    x.tucker_supercore[1, np.flatnonzero(masks.tucker_edge_mask[1])[0]] *= 0.05
    x.tt_supercore[0, np.flatnonzero(masks.tt_edge_mask[0])[0]] *= 0.002
    return x, masks


class TestUt3ContinuationRanks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_which_edges_grow(self):
        """The best conditioned edges, as many as ``tau``, ``kappa_guard`` or ``max_grow`` lets through. A boundary leg never grows, and the others are not
        compared with it."""
        x, masks = uneven_t3(self.rng)
        ranks, kappa = ranks_of(masks), condition_numbers(x, masks)
        in_order = np.sort(kappa[CAN_GROW])
        worst, cuts = in_order[-1], np.sqrt(in_order[:-1] * in_order[1:])                # cuts[k-1] lets through k edges
        self.assertTrue(kappa[3] > worst and kappa[6] < cuts[-1])                        # the left leg is the worst edge, the right leg not a bad one
        for k, cut in enumerate(cuts, start=1):
            for name, options in [('tau', dict(tau=worst / cut)), ('kappa_guard', dict(tau=1.0, kappa_guard=cut)), ('max_grow', dict(tau=1.0, max_grow=k)),
                                  ('tau before max_grow', dict(tau=worst / cut, max_grow=5)),
                                  ('kappa_guard before tau', dict(tau=worst / cuts[-1], kappa_guard=cut))]:
                for n_chunk in (1, 2):
                    with self.subTest(name, k=k, n_chunk=n_chunk):
                        new = ut3_svd.ut3_continuation_ranks(x.supercores, SHAPE, masks.data, n_chunk=n_chunk, **options)
                        np.testing.assert_array_equal(np.concatenate(new), ranks + n_chunk * (CAN_GROW & (kappa < cut)))

    def test_defaults(self):
        """One more on every edge that is more than ten times better conditioned than the worst one."""
        x, masks = uneven_t3(self.rng)
        x.tucker_supercore[1, np.flatnonzero(masks.tucker_edge_mask[1])[0]] *= 0.1       # so that some edges are ten times better than mode 1
        kappa = condition_numbers(x, masks)
        grow = CAN_GROW & (kappa < kappa[CAN_GROW].max() / 10)
        self.assertTrue(np.any(grow))
        self.assertEqual(ut3_svd.ut3_continuation_ranks(x.supercores, SHAPE, masks.data), usable(SHAPE, ranks_of(masks) + grow))

    def test_edges_without_room(self):
        """Modes 0 and 1 have all of their mode size. ``max_grow`` passes over them, and ``n_chunk`` goes as far as there is room."""
        shape = (3, 4, 5)
        x, masks = random_t3(self.rng, shape, n=6, r=6, tucker_ranks=TUCKER_RANKS, tt_ranks=TT_RANKS)
        x.tucker_supercore[2, np.flatnonzero(masks.tucker_edge_mask[2])[0]] *= 1e-5      # mode 2 is the worst edge, and bond 2 the next
        x.tt_supercore[1][:, :, np.flatnonzero(masks.tt_edge_mask[2])[0]] *= 1e-3
        ranks, kappa = ranks_of(masks), condition_numbers(x, masks)
        self.assertEqual([i for i in np.argsort(kappa) if CAN_GROW[i]][-2:], [5, 2])     # the full modes come before bond 2
        for max_grow, grow in [(1, [4]), (2, [4, 5])]:
            with self.subTest(max_grow=max_grow):
                grown = ranks.copy()
                grown[grow] += 1
                self.assertEqual(ut3_svd.ut3_continuation_ranks(x.supercores, shape, masks.data, tau=1.0, max_grow=max_grow), usable(shape, grown))
        with self.subTest('n_chunk'):
            grown = ranks + 4 * (CAN_GROW & (np.arange(7) != 2))
            self.assertNotEqual(sum(usable(shape, grown), ()), tuple(grown))
            self.assertEqual(ut3_svd.ut3_continuation_ranks(x.supercores, shape, masks.data, tau=1.0, n_chunk=4), usable(shape, grown))

    def test_when_nothing_grows_by_the_rule(self):
        """Then every edge below ``kappa_guard`` grows, however many ``max_grow`` allows."""
        x, masks = uneven_t3(self.rng)
        kappa = condition_numbers(x, masks)
        guard = np.sqrt(np.prod(np.sort(kappa[CAN_GROW])[2:4]))
        for options, limit in [({}, np.inf), (dict(max_grow=1), np.inf), (dict(kappa_guard=guard), guard)]:
            for n_chunk in (1, 2):
                with self.subTest(n_chunk=n_chunk, **{name: float(value) for name, value in options.items()}):
                    self.assertEqual(ut3_svd.ut3_continuation_ranks(x.supercores, SHAPE, masks.data, tau=1e6, n_chunk=n_chunk, **options),
                                     usable(SHAPE, ranks_of(masks) + n_chunk * (CAN_GROW & (kappa < limit))))

    def test_an_edge_that_the_tensor_does_not_fill(self):
        """Mode 1 has one rank more than ``T`` needs, so its last singular value is 0, and its ``kappa`` infinite: it is the worst edge, and all others grow. The
        same in another basis at mode 1, where rounding may leave a tiny number in place of the 0."""
        x, masks = uneven_t3(self.rng)
        real = np.flatnonzero(masks.tucker_edge_mask[1])
        x.tucker_supercore[1, real[-1]] = 0.0
        x.tt_supercore[1][:, real[-1]] = 0.0
        y = type(x)(x.tucker_supercore.copy(), x.tt_supercore.copy(), SHAPE)
        Q = np.linalg.qr(self.rng.standard_normal((4, 4)))[0]
        y.tucker_supercore[1, real] = Q @ x.tucker_supercore[1, real]
        y.tt_supercore[1][:, real] = np.einsum('mn,anb->amb', Q, x.tt_supercore[1][:, real])
        assert_close(dense_element(y, masks), dense_element(x, masks))
        for name, z in [('zero', x), ('rounding', y)]:
            with self.subTest(name):
                self.assertEqual(ut3_svd.ut3_continuation_ranks(z.supercores, SHAPE, masks.data, tau=1.5), usable(SHAPE, ranks_of(masks) + [1, 0, 1, 0, 1, 1, 0]))

    def test_from_rank_one(self):
        """All edges grow, whatever ``max_grow`` allows: a Tucker rank and the bond next to it can only grow together."""
        x, masks = random_t3(self.rng, SHAPE, tucker_ranks=1, tt_ranks=1)
        self.assertEqual(ut3_svd.ut3_continuation_ranks(x.supercores, SHAPE, masks.data, max_grow=1), ((2, 2, 2), (1, 2, 2, 1)))

    def test_one_mode(self):
        """The one edge that can grow does, as far as there is room."""
        x, masks = random_t3(self.rng, (5,), tucker_ranks=2)
        for n_chunk, rank in [(1, 3), (4, 5)]:
            with self.subTest(n_chunk=n_chunk):
                self.assertEqual(ut3_svd.ut3_continuation_ranks(x.supercores, (5,), masks.data, n_chunk=n_chunk), ((rank,), (2, 3)))

    def test_zero_tensor(self):
        """The first start of a continuation: every edge of a zero tensor counts as well conditioned, and grows."""
        _, masks = random_t3(self.rng, SHAPE, n=5, r=6, tucker_ranks=TUCKER_RANKS, tt_ranks=TT_RANKS)
        zero = np.zeros((3, 5, 8)), np.zeros((3, 6, 5, 6))
        self.assertEqual(ut3_svd.ut3_continuation_ranks(zero, SHAPE, masks.data), usable(SHAPE, ranks_of(masks) + CAN_GROW))

    def test_rank_zero(self):
        """One edge of rank 0 makes the tensor zero and leaves no use for the others. All of them grow to 1."""
        x, masks = random_t3(self.rng, tucker_ranks=[2, 0, 2], tt_ranks=[2, 3, 2, 3])
        self.assertEqual(ut3_svd.ut3_continuation_ranks(x.supercores, x.shape, masks.data), ((1, 1, 1), (2, 1, 1, 3)))

    def test_nothing_to_go_on_with(self):
        """The ranks stay where every edge has the largest rank it can use, and where every edge is above ``kappa_guard``."""
        full, full_masks = random_t3(self.rng, (2, 3, 2), n=4, r=5, tucker_ranks=[2, 3, 2], tt_ranks=[2, 4, 2, 1])
        for name, x, masks, options in [('maximal', full, full_masks, {}), ('above the guard', *uneven_t3(self.rng), dict(kappa_guard=1.0))]:
            with self.subTest(name):
                np.testing.assert_array_equal(np.concatenate(ut3_svd.ut3_continuation_ranks(x.supercores, x.shape, masks.data, **options)), ranks_of(masks))

    def test_surplus_ranks_are_not_counted(self):
        """The ranks start from those that a tensor of these sizes can use. Here no edge may grow, so they are what comes back."""
        x, masks = random_t3(self.rng, (4, 5, 6), n=8, r=8, tucker_ranks=[6, 4, 7], tt_ranks=[2, 7, 5, 1])
        self.assertEqual(ut3_svd.ut3_continuation_ranks(x.supercores, x.shape, masks.data, kappa_guard=1.0), ((4, 4, 5), (2, 7, 5, 1)))

    def test_numerical_ranks(self):
        """With a tolerance the ranks start from the least that leave a tail ``||s[k:]||`` below it: ``atol``, or ``rtol ||s||``, or the larger of the two.
        Here no edge may grow, so these ranks are what comes back.

        The last two singular values of one edge are small, and the tolerance is above each of them and below the norm of the two: one rank goes. Every other
        singular value is far above it."""
        for edge, sharing, groups in [(1, None, ()), (5, None, ()), (0, (0, 1, 0), ((0, 2),))]:
            ranks = np.array([3, 4, 3, 2, 3, 4, 3])
            same = [0, 2] if sharing else [edge]                                         # the edges with this spectrum
            ranks[same] = 5
            x, masks = tied(*random_t3(self.rng, (6, 7, 6), n=6, r=6, tucker_ranks=ranks[:3], tt_ranks=ranks[3:], junk=1.0), sharing or range(3))
            if edge == 5:
                x.tt_supercore[1][:, :, np.flatnonzero(masks.tt_edge_mask[2])[:2]] *= 1e-4
            else:
                x.tucker_supercore[same, np.flatnonzero(masks.tucker_edge_mask[edge])[:2, None]] *= 1e-4
            ss = spectra(x, masks, groups)
            s = ss[edge][:5]
            norm, tolerance = np.linalg.norm(s), 0.99 * s[3] + 0.01 * np.linalg.norm(s[3:])
            self.assertLess(tolerance * s[0] / norm, s[3])                               # relative to s[0] in place of the norm, no rank would go
            self.assertTrue(all(ss[i][ranks[i] - 1] > 30 * tolerance for i in range(7) if i not in same) and s[2] > 30 * tolerance)
            for name, rtol, atol in [('rtol', tolerance / norm, None), ('atol', None, tolerance),
                                     ('rtol is larger', tolerance / norm, tolerance / 1e3), ('atol is larger', tolerance / norm / 1e3, tolerance)]:
                with self.subTest(name, edge=edge, sharing=sharing):
                    expected = ranks.copy()
                    expected[same] = 4
                    new = ut3_svd.ut3_continuation_ranks(x.supercores, x.shape, masks.data, kappa_guard=1.0, rtol=rtol, atol=atol, sharing=sharing)
                    np.testing.assert_array_equal(np.concatenate(new), expected)

    def test_every_edge_is_read_from_the_full_tensor(self):
        """The tolerance takes ranks from most edges, and at each one the numerical rank and ``kappa`` are those of the singular values of ``T`` itself, whatever
        is cut at the others. The legs are not cut."""
        x, masks = random_t3(self.rng, SHAPE, n=7, r=7, tucker_ranks=[5, 6, 5], tt_ranks=[2, 5, 6, 3], junk=1.0)
        for i in range(3):
            real = np.flatnonzero(masks.tucker_edge_mask[i])
            x.tucker_supercore[i, real] *= np.logspace(0, -2, len(real))[:, None]
        ss = spectra(x, masks)
        for rtol in (0.03, 0.05, 0.1):
            ranks = np.array([sum(np.linalg.norm(s[k:]) >= rtol * np.linalg.norm(s) for k in range(len(s))) for s in ss])
            ranks[[3, 6]] = 2, 3
            self.assertGreater(np.sum(ranks < ranks_of(masks)), 3)
            kappa = np.array([s[0] / s[k - 1] for s, k in zip(ss, ranks)])
            in_order = np.sort(kappa[CAN_GROW])
            with self.subTest('the ranks', rtol=rtol):
                self.assertEqual(ut3_svd.ut3_continuation_ranks(x.supercores, SHAPE, masks.data, kappa_guard=1.0, rtol=rtol), usable(SHAPE, ranks))
            for k, cut in enumerate(np.sqrt(in_order[:-1] * in_order[1:]), start=1):
                with self.subTest('the growth', rtol=rtol, k=k):
                    self.assertEqual(ut3_svd.ut3_continuation_ranks(x.supercores, SHAPE, masks.data, tau=in_order[-1] / cut, rtol=rtol), usable(SHAPE, ranks + (CAN_GROW & (kappa < cut))))

    def test_numerical_ranks_of_zero(self):
        """They are 1, though a tensor of zeros has no singular value above the tolerance. No edge may grow here, so they are what comes back."""
        x, masks = random_t3(self.rng, SHAPE)
        zero = type(x)(0.0 * x.tucker_supercore, 0.0 * x.tt_supercore, SHAPE)
        for tolerance in (dict(rtol=0.1), dict(atol=0.1)):
            with self.subTest(**tolerance):
                self.assertEqual(ut3_svd.ut3_continuation_ranks(zero.supercores, SHAPE, masks.data, kappa_guard=1.0, **tolerance), ((1, 1, 1), (2, 1, 1, 3)))

    def test_growth_from_numerical_ranks(self):
        """A T3 plus a perturbation of size 1e-7 that needs a rank more at mode 0 and at bond 2: with a tolerance between, its new ranks are those of the T3
        alone, from the condition numbers of the T3 alone."""
        x, masks = random_t3(self.rng, SHAPE, n=6, r=6, tucker_ranks=[4, 4, 3], tt_ranks=[2, 3, 5, 3])
        mn, mr = (m.copy() for m in masks.data)
        k, l = np.flatnonzero(mn[0])[1], np.flatnonzero(mr[2])[1]
        x.tucker_supercore[0, k] *= 1e-7
        x.tt_supercore[1][:, :, l] *= 1e-7
        mn[0, k], mr[2, l] = False, False
        alone = type(masks)(mn, mr)
        kappa = condition_numbers(x, alone)
        in_order = np.sort(kappa[CAN_GROW])
        for k, cut in enumerate(np.sqrt(in_order[:-1] * in_order[1:]), start=1):
            with self.subTest(k=k):
                self.assertEqual(ut3_svd.ut3_continuation_ranks(x.supercores, SHAPE, masks.data, tau=in_order[-1] / cut, rtol=1e-4),
                                 usable(SHAPE, ranks_of(alone) + (CAN_GROW & (kappa < cut))))

    def test_sharing(self):
        """Modes 0 and 2 share one factor. They are one edge, with the singular values of ``[T_(0) | T_(2)]``: one condition number, one decision, one of
        ``max_grow``."""
        shape, sharing, groups = (6, 7, 6), (0, 1, 0), ((0, 2),)
        x, masks = tied(*random_t3(self.rng, shape, n=6, r=6, tucker_ranks=TUCKER_RANKS, tt_ranks=TT_RANKS, junk=1.0), sharing)
        x.tucker_supercore[1, np.flatnonzero(masks.tucker_edge_mask[1])[0]] *= 1e-2      # so that mode 1 is the worst edge
        ranks, kappa = ranks_of(masks), condition_numbers(x, masks, groups)
        in_order = np.sort(kappa[[0, 1, 4, 5]])
        for k, cut in enumerate(np.sqrt(in_order[:-1] * in_order[1:]), start=1):
            for name, options in [('tau', dict(tau=in_order[-1] / cut)), ('max_grow', dict(tau=1.0, max_grow=k))]:
                with self.subTest(name, k=k):
                    self.assertEqual(ut3_svd.ut3_continuation_ranks(x.supercores, shape, masks.data, sharing=sharing, **options),
                                     usable(shape, ranks + (CAN_GROW & (kappa < cut)), groups))
        with self.subTest('when nothing grows by the rule'):
            self.assertEqual(ut3_svd.ut3_continuation_ranks(x.supercores, shape, masks.data, tau=1e6, n_chunk=2, sharing=sharing),
                             usable(shape, ranks + 2 * CAN_GROW, groups))

    def test_a_group_of_three(self):
        """One direction of the shared factor is weak in modes 0 and 1 and not in mode 2. So the group is well conditioned, and grows."""
        shape, sharing, groups = (6, 6, 6), (0, 0, 0), ((0, 1, 2),)
        x, masks = tied(*random_t3(self.rng, shape, n=6, r=6, tucker_ranks=3, tt_ranks=TT_RANKS, junk=1.0), sharing)
        x.tt_supercore[:2, :, np.flatnonzero(masks.tucker_edge_mask[0])[0]] *= 1e-4
        kappa = condition_numbers(x, masks, groups)
        guard = 10 * kappa[0]
        self.assertTrue(np.all(condition_numbers(x, masks, ((0, 1),))[:2] > 10 * guard))
        self.assertEqual(ut3_svd.ut3_continuation_ranks(x.supercores, shape, masks.data, tau=1e20, kappa_guard=guard, sharing=sharing),
                         usable(shape, ranks_of(masks) + (CAN_GROW & (kappa < guard)), groups))

    def test_each_mode_in_its_own_group(self):
        """That is no sharing."""
        x, masks = uneven_t3(self.rng)
        kappa = condition_numbers(x, masks)
        best = np.argmin(np.where(CAN_GROW, kappa, np.inf))
        self.assertEqual(ut3_svd.ut3_continuation_ranks(x.supercores, SHAPE, masks.data, tau=1.0, max_grow=1, sharing=('a', 'b', 'c')),
                         usable(SHAPE, ranks_of(masks) + (np.arange(7) == best)))

    def test_a_group_can_use_more_than_its_modes(self):
        """Both bonds are ill conditioned, and so is each of the modes 0 and 2 beside them. Together the two modes are not: their factor grows, to a rank that
        neither mode alone could use."""
        shape, sharing, groups = (6, 7, 6), (0, 1, 0), ((0, 2),)
        x, masks = tied(*random_t3(self.rng, shape, tucker_ranks=2, tt_ranks=[1, 2, 2, 1], junk=1.0), sharing)
        for i in (0, 1):
            x.tt_supercore[i][:, :, np.flatnonzero(masks.tt_edge_mask[i + 1])[0]] *= 1e-3
        grown = ranks_of(masks) + [1, 0, 1, 0, 0, 0, 0]
        self.assertEqual(usable(shape, grown, groups)[0], (3, 2, 3))
        self.assertEqual(usable(shape, grown)[0], (2, 2, 2))
        self.assertEqual(np.argmin(condition_numbers(x, masks, groups)[[0, 1, 4, 5]]), 0)
        self.assertEqual(ut3_svd.ut3_continuation_ranks(x.supercores, shape, masks.data, tau=1.0, max_grow=1, sharing=sharing), usable(shape, grown, groups))

    def test_a_group_above_its_modes_grows_with_the_others(self):
        """The same where every edge grows: the group has rank 3, and goes to 4 where a mode alone could use 3."""
        shape, sharing, groups = (6, 7, 6), (0, 1, 0), ((0, 2),)
        x, masks = tied(*random_t3(self.rng, shape, tucker_ranks=[3, 2, 3], tt_ranks=[1, 2, 2, 1], junk=1.0), sharing)
        self.assertEqual(usable(shape, [4, 3, 4, 1, 3, 3, 1], groups), ((4, 3, 4), (1, 3, 3, 1)))
        self.assertEqual(ut3_svd.ut3_continuation_ranks(x.supercores, shape, masks.data, tau=1e6, sharing=sharing), ((4, 3, 4), (1, 3, 3, 1)))

    def test_structural_refusals(self):
        """No stack: a limitation. ``max_grow`` is at least 1. A group has one mode size, one rank and one set of real slots."""
        x, masks = random_t3(self.rng, (5, 6, 5), tucker_ranks=[3, 3, 2])
        z, z_masks = tied(*random_t3(self.rng, (5, 6, 5), tucker_ranks=3, junk=1.0), (0, 1, 0))
        mn = z_masks.tucker_edge_mask.copy()
        mn[2] = np.roll(mn[0], 1)                                                    # as many real slots as mode 0, in other places
        for name, (y, y_masks), options in [('a stack', random_t3(self.rng, stack=(2,)), {}), ('max_grow', (x, masks), dict(max_grow=0)),
                                            ('unequal ranks in a group', (x, masks), dict(sharing=(0, 1, 0))),
                                            ('other real slots in a group', (z, type(z_masks)(mn, z_masks.tt_edge_mask)), dict(sharing=(0, 1, 0))),
                                            ('unequal mode sizes in a group', (x, masks), dict(sharing=(0, 0, 1)))]:
            with self.subTest(name), self.assertRaises(ValueError):
                ut3_svd.ut3_continuation_ranks(y.supercores, y.shape, y_masks.data, **options)


if __name__ == '__main__':
    unittest.main()
