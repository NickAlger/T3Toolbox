# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The padded widths of a uniform T3, and its ranks within them, and the padded widths of a frame and of coordinates at it, on raw arrays.

- ``ut3_widened``, ``ufv_widened`` and ``utv_widened`` append zero slots to every edge. They take no masks: every slot of what they return is real, so the zeros
  are part of the result. ``ut3_widened_masks`` and ``ufv_widened_masks`` are for a caller who has masks.
- ``ut3_narrowed`` drops slots at the end of every edge, which must be padding. The slots that stay keep their places.
- ``ut3_resized`` changes the ranks and keeps the widths. An edge keeps its first real slots, as many as the new rank allows, and any further ones are zero.
"""
import unittest

import numpy as np

import t3toolbox.uniform as ut3
from t3toolbox.backend.algebra.ufv_masking import ufv_widened_masks
from t3toolbox.backend.algebra.ufv_operations import ufv_widened
from t3toolbox.backend.algebra.ut3_masking import ut3_widened_masks
from t3toolbox.backend.algebra.ut3_operations import ut3_narrowed, ut3_resized, ut3_widened
from t3toolbox.backend.algebra.utv_operations import utv_widened
from _uniform_reference import assert_close, dense, random_frame, random_t3, random_tangent, real_blocks, real_slots

INPUTS = {
    'no stack':       dict(),
    'two stack axes': dict(stack=(2, 3)),
    'one mode':       dict(shape=(4,), stack=(2,)),
    'Tucker ranks above the modes': dict(shape=(2, 5, 6), tucker_ranks=(3, 2, 3)),
}


def masks_at(masks, n, r):
    """The same real slots at the widths ``n`` and ``r``: slots are added, or dropped, at the end."""
    def at(mask, width):
        out = np.zeros(mask.shape[:-1] + (width,), dtype=bool)
        k = min(width, mask.shape[-1])
        out[..., :k] = mask[..., :k]
        return out
    return at(masks[0], n), at(masks[1], r)


def with_room(rng, x, masks, n, r):
    """``(cores, masks)`` of the same T3 at the larger widths ``n`` and ``r``, with junk in the new slots."""
    B, G = (1e3 * rng.standard_normal(x.tt_supercore.shape[:-3] + core) for core in ((n, x.N), (r, n, r)))
    B[..., :x.n, :] = x.tucker_supercore
    G[..., :x.r, :x.n, :x.r] = x.tt_supercore
    return (B, G), masks_at(masks.data, n, r)


def assert_same_t3(cores, masks, new_cores, new_masks, shape):
    """The real blocks of every stack element are the same, and with them the tensor, its open legs and the orthogonality of the cores."""
    x, y = ut3.UT3Supercores(*cores, shape), ut3.UT3Supercores(*new_cores, shape)
    assert x.stack_shape == y.stack_shape
    for c in np.ndindex(*x.stack_shape):
        for x_cores, y_cores in zip(real_blocks(x, ut3.UT3Masks(*masks), c), real_blocks(y, ut3.UT3Masks(*new_masks), c)):
            for a, b in zip(x_cores, y_cores):
                assert_close(b, a)


def assert_same_slots(actual, expected):
    """The same slots are real; the widths may differ."""
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(np.argwhere(a), np.argwhere(b))


def widths_of(cores):
    """``(n, r)``."""
    return cores[0].shape[-2], cores[1].shape[-1]


class TestUt3Widened(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """The arrays of the widths asked for, with every entry in its place and zeros in the new slots. A width not given stays."""
        for name, options in INPUTS.items():
            x, _ = random_t3(self.rng, n=4, r=5, N=7, **options)
            for widths, (n, r, N) in [(dict(n=6, r=9, N=8), (6, 9, 8)), (dict(n=6), (6, 5, 7)), (dict(r=9), (4, 9, 7)), (dict(N=8), (4, 5, 8)), ({}, (4, 5, 7))]:
                with self.subTest(name, **widths):
                    B, G = (np.zeros(x.tt_supercore.shape[:-3] + core) for core in ((n, N), (r, n, r)))
                    B[..., :4, :7] = x.tucker_supercore
                    G[..., :5, :4, :5] = x.tt_supercore
                    new_B, new_G = ut3_widened(x.supercores, **widths)
                    assert_close(new_B, B)
                    assert_close(new_G, G)

    def test_refusals(self):
        """A width below the present one."""
        x, _ = random_t3(self.rng, n=4, r=5, N=8)
        for widths in (dict(n=3), dict(r=4), dict(N=7), dict(n=3, r=9), dict(n=6, r=4)):
            with self.subTest(**widths), self.assertRaises(ValueError):
                ut3_widened(x.supercores, **widths)


class TestUt3WidenedMasks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """The same slots are real, among as many as asked for; a width not given stays."""
        for name, options in INPUTS.items():
            _, masks = random_t3(self.rng, n=4, r=5, **options)
            for widths, (n, r) in [(dict(n=6, r=9), (6, 9)), (dict(n=6), (6, 5)), (dict(r=9), (4, 9)), ({}, (4, 5))]:
                with self.subTest(name, **widths):
                    wide = ut3_widened_masks(masks.data, **widths)
                    self.assertEqual((wide[0].shape[-1], wide[1].shape[-1]), (n, r))
                    assert_same_slots(wide, masks.data)

    def test_refusals(self):
        """A width below the present one."""
        _, masks = random_t3(self.rng, n=4, r=5)
        for widths in (dict(n=3), dict(r=4), dict(n=3, r=9), dict(n=6, r=4)):
            with self.subTest(**widths), self.assertRaises(ValueError):
                ut3_widened_masks(masks.data, **widths)


FRAME_WIDTHS = dict(nD=4, nU=3, rL=5, rR=6, N=7)
WIDER = [dict(nD=6, nU=7, rL=8, rR=9, N=10), dict(nD=5), dict(nU=5), dict(rL=7), dict(rR=8), dict(N=9), {}]


def wide_frame(frame, nD, nU, rL, rR, N):
    """The four arrays of ``frame`` at larger widths, every entry in its place and zeros in the new slots."""
    D, U, L, R = (np.zeros((frame.d,) + frame.stack_shape + core) for core in ((nD, N), (rL, nU, rR), (rL, nD, rL), (rR, nD, rR)))
    D[..., :4, :7] = frame.down_tucker_supercore
    U[..., :5, :3, :6] = frame.up_tt_supercore
    L[..., :5, :4, :5] = frame.left_tt_supercore
    R[..., :6, :4, :6] = frame.right_tt_supercore
    return D, U, L, R


def assert_arrays_close(actual, expected):
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected):
        assert_close(a, e)


class TestUfvWidened(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(6)

    def test_definition(self):
        """The arrays of the widths asked for, with every entry in its place and zeros in the new slots. A width not given stays."""
        for shape, stack in [((4, 5, 6), ()), ((4, 5, 6), (2, 3)), ((1, 2, 6), (2, 3))]:         # the last: down ranks above the modes
            frame, _ = random_frame(self.rng, shape, stack, **FRAME_WIDTHS)
            for widths in WIDER:
                with self.subTest(stack=stack, **widths):
                    assert_arrays_close(ufv_widened(frame.supercores, **widths), wide_frame(frame, **{**FRAME_WIDTHS, **widths}))

    def test_refusals(self):
        """A width below the present one."""
        frame, _ = random_frame(self.rng, **FRAME_WIDTHS)
        for name, width in FRAME_WIDTHS.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, r'ufv_widened.*\b%s=%d\b' % (name, width - 1)):
                ufv_widened(frame.supercores, **{name: width - 1})


class TestUtvWidened(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def test_definition(self):
        """The frame widened, and V and H on the same edges and modes, with every entry in its place and zeros in the new slots."""
        for shape, C, K in [((4, 5, 6), (), ()), ((4, 5, 6), (), (4, 2)), ((4, 5, 6), (2, 3), ()), ((4, 5, 6), (2, 3), (4, 2)),
                            ((1, 2, 6), (2, 3), ())]:                                   # down ranks above the modes
            frame, masks = random_frame(self.rng, shape, C, **FRAME_WIDTHS)
            v = random_tangent(self.rng, frame, masks, K)
            for widths in WIDER:
                with self.subTest(shape=shape, C=C, K=K, **widths):
                    new = {**FRAME_WIDTHS, **widths}
                    V, H = (np.zeros((frame.d,) + K + C + core) for core in ((new['nU'], new['N']), (new['rL'], new['nD'], new['rR'])))
                    V[..., :3, :7] = v.tucker_coordinates
                    H[..., :5, :4, :6] = v.tt_coordinates
                    wide, coordinates = utv_widened(frame.supercores, v.coordinates, **widths)
                    assert_arrays_close(wide, wide_frame(frame, **new))
                    assert_arrays_close(coordinates, (V, H))

    def test_refusals(self):
        """A width below the present one."""
        frame, masks = random_frame(self.rng, **FRAME_WIDTHS)
        v = random_tangent(self.rng, frame, masks)
        for name, width in FRAME_WIDTHS.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, r'\b%s=%d\b' % (name, width - 1)):
                utv_widened(frame.supercores, v.coordinates, **{name: width - 1})


class TestUfvWidenedMasks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(8)

    def test_definition(self):
        """The same slots are real, among as many as asked for; a width not given stays. The modes have no mask."""
        present = {name: width for name, width in FRAME_WIDTHS.items() if name != 'N'}
        for stack in ((), (2, 3)):
            _, masks = random_frame(self.rng, stack=stack, **present)
            for widths in (dict(nD=6, nU=7, rL=8, rR=9), dict(nD=5), dict(nU=5), dict(rL=7), dict(rR=8), {}):
                with self.subTest(stack=stack, **widths):
                    wide = ufv_widened_masks(masks.data, **widths)
                    self.assertEqual([m.shape[-1] for m in wide], list({**present, **widths}.values()))
                    assert_same_slots(wide, masks.data)

    def test_refusals(self):
        """A width below the present one."""
        _, masks = random_frame(self.rng, **FRAME_WIDTHS)
        for name in ('nD', 'nU', 'rL', 'rR'):
            with self.subTest(name), self.assertRaisesRegex(ValueError, r'ufv_widened_masks.*\b%s=%d\b' % (name, FRAME_WIDTHS[name] - 1)):
                ufv_widened_masks(masks.data, **{name: FRAME_WIDTHS[name] - 1})


class TestUt3Narrowed(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """The same T3 with the same real slots, at the widths asked for; a width not given stays."""
        for name, options in INPUTS.items():
            x, x_masks = random_t3(self.rng, n=4, r=5, **options)
            cores, masks = with_room(self.rng, x, x_masks, n=6, r=9)
            for widths, (n, r) in [(dict(n=4, r=5), (4, 5)), (dict(n=5, r=7), (5, 7)), (dict(n=4), (4, 9)), (dict(r=5), (6, 5)), ({}, (6, 9))]:
                with self.subTest(name, **widths):
                    new_cores, new_masks = ut3_narrowed(cores, masks, **widths)
                    self.assertEqual(widths_of(new_cores), (n, r))
                    self.assertEqual((new_masks[0].shape[-1], new_masks[1].shape[-1]), (n, r))
                    assert_same_slots(new_masks, masks)
                    assert_same_t3(cores, masks, new_cores, new_masks, x.shape)

    def test_a_real_slot_is_not_dropped(self):
        """One real slot past the new width, at any edge of any stack element, the boundary legs among them, is refused, and the edge is named."""
        cores, masks = with_room(self.rng, *random_t3(self.rng, (4, 5), stack=(2, 3), n=4, r=5), n=6, r=9)
        for k, (kind, widths) in enumerate([('Tucker', dict(n=4)), ('TT', dict(r=5))]):
            for edge in np.ndindex(*masks[k].shape[:-1]):
                wrong = [m.copy() for m in masks]
                wrong[k][edge][-2] = True
                with self.subTest(kind, edge=edge), self.assertRaisesRegex(ValueError, '%s edge %d' % (kind, edge[0])):
                    ut3_narrowed(cores, tuple(wrong), **widths)

    def test_refusals(self):
        """A width above the present one, a negative one, also where no real slot would be dropped, and masks of other widths than the arrays."""
        cores, masks = with_room(self.rng, *random_t3(self.rng, n=4, r=5), n=6, r=9)
        for widths in (dict(n=7), dict(r=10), dict(n=-1), dict(r=-1)):
            with self.subTest(**widths), self.assertRaises(ValueError):
                ut3_narrowed(cores, masks, **widths)
        x, x_masks = random_t3(self.rng, n=4, r=5)
        for name, wrong in [('Tucker', masks_at(x_masks.data, 6, 5)), ('TT', masks_at(x_masks.data, 4, 9))]:
            with self.subTest('%s masks of another width' % name), self.assertRaises(ValueError):
                ut3_narrowed(x.supercores, wrong, n=4, r=5)

    def test_width_zero(self):
        """Where every rank is 0 a width can be 0, which is not the same as a width not given. A real slot is not dropped."""
        y, y_masks = random_t3(self.rng, n=4, r=5)
        for widths in (dict(n=0), dict(r=0)):
            with self.subTest('real slots', **widths), self.assertRaises(ValueError):
                ut3_narrowed(y.supercores, y_masks.data, **widths)
        x, masks = random_t3(self.rng, n=4, r=5, tucker_ranks=0, tt_ranks=0)
        for widths, expected in [(dict(n=0), (0, 5)), (dict(r=0), (4, 0))]:
            with self.subTest(**widths):
                new_cores, new_masks = ut3_narrowed(x.supercores, masks.data, **widths)
                self.assertEqual(widths_of(new_cores), expected)
                self.assertEqual((new_masks[0].shape[-1], new_masks[1].shape[-1]), expected)


class TestUt3Resized(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def test_definition(self):
        """At each edge the result has the new rank and, among its real slots, the first ones of the input, as many as fit. There the cores are the input's; at
        the other real slots they are zero. The new ranks are one for each edge, or one for each edge of each stack element, some above the present ones and
        some below, 0 and the width among them."""
        x, masks = random_t3(self.rng, tucker_ranks=[2, 3, 1], tt_ranks=[2, 3, 3, 2])
        z, z_masks = random_t3(self.rng, stack=(2, 3))
        w, w_masks = random_t3(self.rng, (4,), stack=(2,))
        o, o_masks = random_t3(self.rng, tucker_ranks=[2, 0, 1], tt_ranks=[2, 3, 0, 2])
        a, a_masks = random_t3(self.rng, (2, 5, 6), tucker_ranks=[3, 2, 3])
        for name, (x, masks), new_ranks in [
            ('no stack',              (x, masks),   ((4, 2, 3), (3, 5, 2, 1))),
            ('from rank 0 and to it', (o, o_masks), ((2, 3, 0), (1, 2, 3, 0))),
            ('one for all elements',  (z, z_masks), ((4, 2, 1), (3, 2, 5, 1))),
            ('one for each element',  (z, z_masks), (self.rng.integers(0, 5, (3, 2, 3)), self.rng.integers(0, 6, (4, 2, 3)))),
            ('one mode',              (w, w_masks), ((2,), (4, 1))),
            ('Tucker ranks above the modes, old and new', (a, a_masks), ((4, 3, 2), (3, 5, 2, 1))),
        ]:
            with self.subTest(name):
                new_cores, new_masks = ut3_resized(x.supercores, x.shape, masks.data, *new_ranks)
                self.assertEqual(widths_of(new_cores), (x.n, x.r))
                kept = []
                for mask, new_mask, k in zip(masks.data, new_masks, new_ranks):
                    k = np.reshape(k, np.shape(k) + (1,) * (mask.ndim - np.ndim(k)))                             # (edges,) + stack or ones + (1,)
                    kept.append(mask & (np.cumsum(mask, axis=-1) <= k))                                          # the first k real slots
                    self.assertTrue(np.all(new_mask.sum(axis=-1, keepdims=True) == k))
                    self.assertTrue(np.all(new_mask[kept[-1]]))
                real, real_in_both = (real_slots(x.shape, x.N, ut3.UT3Masks(*m)) for m in (new_masks, kept))
                for k, (A, B) in enumerate(zip(x.supercores, new_cores)):
                    assert_close(B * real[k], A * real_in_both[k])

    def test_growing_keeps_the_tensor(self):
        """Larger ranks, at the boundary legs too: the same tensor, whatever closes the legs."""
        x, masks = random_t3(self.rng, stack=(2,))
        cores, new_masks = ut3_resized(x.supercores, x.shape, masks.data, masks.tucker_ranks + 1, masks.tt_ranks + 1)
        y, y_masks = ut3.UT3Supercores(*cores, x.shape), ut3.UT3Masks(*new_masks)
        left, right = self.rng.standard_normal((2, x.r))
        assert_close(dense(y, y_masks), dense(x, masks))
        assert_close(dense(y, y_masks, left, right), dense(x, masks, left, right))

    def test_prefix_masks_stay_prefix_masks(self):
        """Where the real slots of every edge come first, so do those of the result."""
        x, _ = random_t3(self.rng, junk=1.0)
        masks = np.arange(x.n) < np.array([[2], [3], [1]]), np.arange(x.r) < np.array([[2], [3], [3], [2]])
        _, new_masks = ut3_resized(x.supercores, x.shape, masks, (4, 2, 3), (3, 5, 2, 1))
        for mask in new_masks:
            self.assertFalse(np.any(mask[..., 1:] & ~mask[..., :-1]))

    def test_refusals(self):
        """New ranks that do not fit, and masks of other widths than the arrays."""
        x, masks = random_t3(self.rng, stack=(2,), n=4, r=5)
        tucker_ranks, tt_ranks = np.full((3, 2), 2), np.full((4, 2), 2)
        ut3_resized(x.supercores, x.shape, masks.data, tucker_ranks, tt_ranks)

        def but(ranks, edge, value):                                                 # element 1 alone is wrong
            out = ranks.copy()
            out[edge, 1] = value
            return out
        for name, args in [
            ('a Tucker rank above the width',   (masks, but(tucker_ranks, 1, 5), tt_ranks)),
            ('a TT rank above the width',       (masks, tucker_ranks, but(tt_ranks, 1, 6))),
            ('a leg above the width',           (masks, tucker_ranks, but(tt_ranks, 3, 6))),
            ('a negative Tucker rank',          (masks, but(tucker_ranks, 1, -1), tt_ranks)),
            ('a negative TT rank',              (masks, tucker_ranks, but(tt_ranks, 1, -1))),
            ('Tucker ranks for another stack',  (masks, np.full((3, 3), 2), tt_ranks)),
            ('TT ranks for another stack',      (masks, tucker_ranks, np.full((4, 1), 2))),
            ('a Tucker rank too few',           (masks, tucker_ranks[:2], tt_ranks)),
            ('a TT rank too few',               (masks, tucker_ranks, tt_ranks[:3])),
            ('Tucker masks of another width',   (ut3.UT3Masks(*masks_at(masks.data, 6, 5)), tucker_ranks, tt_ranks)),
            ('TT masks of another width',       (ut3.UT3Masks(*masks_at(masks.data, 4, 9)), tucker_ranks, tt_ranks)),
        ]:
            with self.subTest(name), self.assertRaises(ValueError):
                ut3_resized(x.supercores, x.shape, args[0].data, *args[1:])

    def test_refuses_an_array_of_ranks_that_are_not_integers(self):
        """One for each edge, or one for each edge and element: the dtype is refused, whatever the numbers."""
        x, masks = random_t3(self.rng, stack=(2,), n=4, r=5)
        for stack in ((), (2,)):
            tucker_ranks, tt_ranks = np.full((3,) + stack, 2), np.full((4,) + stack, 2)
            ut3_resized(x.supercores, x.shape, masks.data, tucker_ranks, tt_ranks)
            with self.subTest('Tucker ranks', stack=stack), self.assertRaisesRegex(ValueError, 'tucker_ranks'):
                ut3_resized(x.supercores, x.shape, masks.data, 1.0 * tucker_ranks, tt_ranks)
            with self.subTest('TT ranks', stack=stack), self.assertRaisesRegex(ValueError, 'tt_ranks'):
                ut3_resized(x.supercores, x.shape, masks.data, tucker_ranks, 1.0 * tt_ranks)

    def test_refuses_a_rank_that_is_not_an_integer(self):
        """A rank is an integer."""
        x, masks = random_t3(self.rng, n=4, r=5)
        ut3_resized(x.supercores, x.shape, masks.data, (3, 2, 2), (2, 3, 2, 2))
        with self.assertRaises((TypeError, ValueError)):
            ut3_resized(x.supercores, x.shape, masks.data, (2.5, 2, 2), (2, 3, 2, 2))
        with self.assertRaises((TypeError, ValueError)):
            ut3_resized(x.supercores, x.shape, masks.data, (3, 2, 2), (2, 2.5, 2, 2))


if __name__ == '__main__':
    unittest.main()
