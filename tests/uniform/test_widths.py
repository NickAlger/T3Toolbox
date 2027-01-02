# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The padded widths of a uniform T3, and its ranks within them; and the padded widths of a frame, and of a point, vectors or covectors at one.

- ``widened`` and ``narrowed`` change how much padding is stored behind the slots of every edge. Each slot keeps its place, and the real ones their
  numbers, so the T3 is the same. Each is a method of the arrays and one of the masks. In the tests of the arrays, the masks of the result are written out
  in numpy.
- ``compact`` moves the real slots to the front of every edge but the boundary legs, and keeps the widths.
- ``UT3Masks.augmented`` adds real slots to the masks of a T3. Through them, arrays with zeros in the old padding are the same tensor.
"""
import unittest

import numpy as np

import t3toolbox.safety as safety
import t3toolbox.uniform as ut3
from _uniform_reference import assert_close, coordinate_blocks, dense, frame_blocks, random_frame, random_t3, random_tangent, real_blocks, tied

INPUTS = {
    'no stack':       dict(),
    'two stack axes': dict(stack=(2, 3)),
    'one mode':       dict(shape=(4,), stack=(2,)),
}


def masks_at(masks, n, r):
    """The same real slots at the widths ``n`` and ``r``: slots are added, or dropped, at the end."""
    def at(mask, width):
        out = np.zeros(mask.shape[:-1] + (width,), dtype=bool)
        k = min(width, mask.shape[-1])
        out[..., :k] = mask[..., :k]
        return out
    return ut3.UT3Masks(at(masks.tucker_edge_mask, n), at(masks.tt_edge_mask, r))


def with_room(rng, x, masks, n, r):
    """The same T3 at the larger widths ``n`` and ``r``, with junk in the new slots."""
    B, G = (1e3 * rng.standard_normal(x.tt_supercore.shape[:-3] + core) for core in ((n, x.N), (r, n, r)))
    B[..., :x.n, :] = x.tucker_supercore
    G[..., :x.r, :x.n, :x.r] = x.tt_supercore
    return ut3.UT3Supercores(B, G, x.shape), masks_at(masks, n, r)


def assert_same_t3(x, x_masks, y, y_masks):
    """The real blocks of every stack element are the same, and with them the tensor, its open legs and the orthogonality of the cores."""
    assert (x.shape, x.stack_shape) == (y.shape, y.stack_shape)
    for c in np.ndindex(*x.stack_shape):
        for x_cores, y_cores in zip(real_blocks(x, x_masks, c), real_blocks(y, y_masks, c)):
            for a, b in zip(x_cores, y_cores):
                assert_close(b, a)


def assert_same_slots(actual, expected):
    """The same slots are real; the widths may differ."""
    for a, b in zip(actual.data, expected.data):
        np.testing.assert_array_equal(np.argwhere(a), np.argwhere(b))


class TestSupercoresWidened(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """The same T3 at the widths asked for; a width not given stays."""
        for name, options in INPUTS.items():
            x, masks = random_t3(self.rng, n=4, r=5, N=7, **options)
            for widths, (n, r, N) in [(dict(n=6, r=9, N=8), (6, 9, 8)), (dict(n=6), (6, 5, 7)), (dict(r=9), (4, 9, 7)), (dict(N=8), (4, 5, 8)), ({}, (4, 5, 7))]:
                with self.subTest(name, **widths):
                    y = x.widened(**widths)
                    self.assertEqual((y.n, y.r, y.N), (n, r, N))
                    assert_same_t3(x, masks, y, masks_at(masks, n, r))

    def test_refusals(self):
        """A width below the present one, for the modes also where every mode size would fit."""
        x, _ = random_t3(self.rng, n=4, r=5, N=8)
        for widths in (dict(n=3), dict(r=4), dict(N=7), dict(n=3, r=9), dict(n=6, r=4)):
            with self.subTest(**widths), self.assertRaises(ValueError):
                x.widened(**widths)


class TestSupercoresNarrowed(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """The same T3 at the widths asked for, where the slots dropped are padding; a width not given stays."""
        for name, options in INPUTS.items():
            x, masks = with_room(self.rng, *random_t3(self.rng, n=4, r=5, **options), n=6, r=9)
            for widths, (n, r) in [(dict(n=4, r=5), (4, 5)), (dict(n=5, r=7), (5, 7)), (dict(n=4), (4, 9)), (dict(r=5), (6, 5)), ({}, (6, 9))]:
                with self.subTest(name, **widths):
                    y = x.narrowed(**widths)
                    self.assertEqual((y.n, y.r, y.N), (n, r, x.N))
                    assert_same_t3(x, masks, y, masks_at(masks, n, r))

    def test_refusals(self):
        """A width above the present one, and a negative one, which as the end of a slice would count from the back."""
        x, _ = random_t3(self.rng, n=4, r=5)
        for widths in (dict(n=5), dict(r=6), dict(n=-1), dict(r=-1)):
            with self.subTest(**widths), self.assertRaises(ValueError):
                x.narrowed(**widths)


class TestMasksWidened(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """The same slots are real, among as many as asked for; a width not given stays."""
        for name, options in INPUTS.items():
            _, masks = random_t3(self.rng, n=4, r=5, **options)
            for widths, (n, r) in [(dict(n=6, r=9), (6, 9)), (dict(n=6), (6, 5)), (dict(r=9), (4, 9)), ({}, (4, 5))]:
                with self.subTest(name, **widths):
                    wide = masks.widened(**widths)
                    self.assertEqual((wide.n, wide.r), (n, r))
                    assert_same_slots(wide, masks)

    def test_refusals(self):
        """A width below the present one."""
        _, masks = random_t3(self.rng, n=4, r=5)
        for widths in (dict(n=3), dict(r=4), dict(n=3, r=9), dict(n=6, r=4)):
            with self.subTest(**widths), self.assertRaises(ValueError):
                masks.widened(**widths)


FRAME_WIDTHS = dict(nD=4, nU=3, rL=5, rR=6, N=7)
WIDER = [dict(nD=6, nU=7, rL=8, rR=9, N=10), dict(nD=5), dict(nU=5), dict(rL=7), dict(rR=8), dict(N=9), {}]
STACKS = [((), ()), ((), (4, 2)), ((2, 3), ()), ((2, 3), (4, 2))]               # C and K; a point has no K


def widths_of(frame):
    return dict(nD=frame.nD, nU=frame.nU, rL=frame.rL, rR=frame.rR, N=frame.N)


def frame_masks_at(masks, nD, nU, rL, rR, N=None):
    """The same real slots at larger widths."""
    return ut3.UT3FrameMasks(*(np.pad(m, [(0, 0)] * (m.ndim - 1) + [(0, width - m.shape[-1])]) for m, width in zip(masks.data, (nD, nU, rL, rR))))


def assert_same_frame(frame, masks, wide, wide_masks):
    """The cores without their padding are the same, in every element of the stack."""
    assert (wide.shape, wide.stack_shape) == (frame.shape, frame.stack_shape)
    for c in np.ndindex(*frame.stack_shape):
        for cores, wide_cores in zip(frame_blocks(frame, masks, c), frame_blocks(wide, wide_masks, c)):
            for a, b in zip(cores, wide_cores):
                assert_close(b, a)


class TestFrameWidened(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def test_definition(self):
        """The same frame at the widths asked for; a width not given stays."""
        for stack in ((), (2, 3)):
            frame, masks = random_frame(self.rng, stack=stack, **FRAME_WIDTHS)
            for widths in WIDER:
                with self.subTest(stack=stack, **widths):
                    wide, expected = frame.widened(**widths), {**FRAME_WIDTHS, **widths}
                    self.assertEqual(widths_of(wide), expected)
                    assert_same_frame(frame, masks, wide, frame_masks_at(masks, **expected))

    def test_refusals(self):
        """A width below the present one."""
        frame, _ = random_frame(self.rng, **FRAME_WIDTHS)
        for name, width in FRAME_WIDTHS.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, r'\b%s=%d\b' % (name, width - 1)):
                frame.widened(**{name: width - 1})


class TestAtAFrameWidened(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(8)

    def test_definition(self):
        """At the frame widened, the same centers or coordinates, for each element of the stack ``K + C``."""
        for cls in (ut3.UT3BasePointSupercores, ut3.UT3TangentSupercores, ut3.UT3CotangentSupercores):
            for C, K in STACKS:
                frame, masks = random_frame(self.rng, stack=C, **FRAME_WIDTHS)
                p = random_tangent(self.rng, frame, masks, () if cls is ut3.UT3BasePointSupercores else K, cls=cls)
                for widths in WIDER:
                    wide, expected = p.widened(**widths), {**FRAME_WIDTHS, **widths}
                    wide_masks = frame_masks_at(masks, **expected)
                    self.assertIs(type(wide), cls)
                    self.assertEqual(wide.stack_shape, p.stack_shape)
                    self.assertEqual(widths_of(wide.frame), expected)
                    assert_same_frame(frame, masks, wide.frame, wide_masks)
                    for s in np.ndindex(*p.stack_shape):
                        with self.subTest(cls.__name__, element=s, **widths):
                            for cores, wide_cores in zip(coordinate_blocks(p, masks, s), coordinate_blocks(wide, wide_masks, s)):
                                for a, b in zip(cores, wide_cores):
                                    assert_close(b, a)

    def test_refusals(self):
        """A width below the present one."""
        frame, masks = random_frame(self.rng, **FRAME_WIDTHS)
        for cls in (ut3.UT3BasePointSupercores, ut3.UT3TangentSupercores, ut3.UT3CotangentSupercores):
            p = random_tangent(self.rng, frame, masks, cls=cls)
            for name, width in FRAME_WIDTHS.items():
                with self.subTest(cls.__name__, width=name), self.assertRaisesRegex(ValueError, r'\b%s=%d\b' % (name, width - 1)):
                    p.widened(**{name: width - 1})


class TestFrameMasksWidened(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(9)

    def test_definition(self):
        """The same slots are real, among as many as asked for; a width not given stays. The modes have no mask."""
        present = {name: width for name, width in FRAME_WIDTHS.items() if name != 'N'}
        for stack in ((), (2, 3)):
            _, masks = random_frame(self.rng, stack=stack, **present)
            for widths in (dict(nD=6, nU=7, rL=8, rR=9), dict(nD=5), dict(nU=5), dict(rL=7), dict(rR=8), {}):
                with self.subTest(stack=stack, **widths):
                    wide = masks.widened(**widths)
                    self.assertEqual([m.shape[-1] for m in wide.data], list({**present, **widths}.values()))
                    assert_same_slots(wide, masks)

    def test_refusals(self):
        """A width below the present one."""
        _, masks = random_frame(self.rng, **FRAME_WIDTHS)
        for name in ('nD', 'nU', 'rL', 'rR'):
            with self.subTest(name), self.assertRaisesRegex(ValueError, r'\b%s=%d\b' % (name, FRAME_WIDTHS[name] - 1)):
                masks.widened(**{name: FRAME_WIDTHS[name] - 1})


class TestMasksNarrowed(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def test_definition(self):
        """The same slots are real, among as many as asked for; a width not given stays."""
        for name, options in INPUTS.items():
            _, masks = random_t3(self.rng, n=4, r=5, **options)
            masks = masks_at(masks, 6, 9)
            for widths, (n, r) in [(dict(n=4, r=5), (4, 5)), (dict(n=5, r=7), (5, 7)), (dict(n=4), (4, 9)), (dict(r=5), (6, 5)), ({}, (6, 9))]:
                with self.subTest(name, **widths):
                    narrow = masks.narrowed(**widths)
                    self.assertEqual((narrow.n, narrow.r), (n, r))
                    assert_same_slots(narrow, masks)

    def test_width_zero(self):
        """Where every rank is 0 a width can be 0, of the masks and of the supercores. A real slot is not dropped."""
        x, masks = random_t3(self.rng, n=4, r=5, tucker_ranks=0, tt_ranks=0)
        _, with_real_slots = random_t3(self.rng, n=4, r=5)
        for widths, expected in [(dict(n=0), (0, 5)), (dict(r=0), (4, 0))]:
            with self.subTest(**widths):
                for part in (x, masks):
                    narrow = part.narrowed(**widths)
                    self.assertEqual((narrow.n, narrow.r), expected)
                with self.assertRaises(ValueError):
                    with_real_slots.narrowed(**widths)

    def test_a_real_slot_is_not_dropped(self):
        """One real slot past the new width, at any edge of any stack element, the boundary legs among them, is refused."""
        _, masks = random_t3(self.rng, (4, 5), stack=(2, 3), n=4, r=5)
        for k, widths in enumerate([dict(n=4), dict(r=5)]):
            for edge in np.ndindex(*masks.data[k].shape[:-1]):
                data = [m.copy() for m in masks_at(masks, 6, 9).data]
                data[k][edge][-2] = True
                with self.subTest(edge=edge, **widths), self.assertRaises(ValueError):
                    ut3.UT3Masks(*data).narrowed(**widths)

    def test_refusals(self):
        """A width above the present one, and a negative one, also where no real slot would be dropped."""
        _, masks = random_t3(self.rng, n=4, r=5)
        masks = masks_at(masks, 6, 9)
        for widths in (dict(n=7), dict(r=10), dict(n=-1), dict(r=-1)):
            with self.subTest(**widths), self.assertRaises(ValueError):
                masks.narrowed(**widths)


class TestAStoredWidthOfZero(unittest.TestCase):
    """Allowed and not promised. The steps that fail at it refuse it: each names itself."""

    def test_refusals(self):
        rng = np.random.default_rng(5)
        for step, call, sizes in [('tt_squash_tails', ut3.squash_tails, dict(r=0, tt_ranks=0)),
                                  ('tt_squash_tails', ut3.norm, dict(r=0, tt_ranks=0)),
                                  ('tt_left_orthogonalize', ut3.norm, dict(n=0, tucker_ranks=0)),
                                  ('ut3svd', ut3.t3svd, dict(n=0, tucker_ranks=0)),
                                  ('ut3svd', lambda x, masks: ut3.rank_adjustment_sweep(x, masks, sharing='aaa'),
                                   dict(shape=(4, 4, 4), n=0, tucker_ranks=0)),
                                  ('pad_safe_svd', ut3.up_orthogonalize_tt_cores, dict(n=0, tucker_ranks=0, r=0, tt_ranks=0))]:
            x, masks = random_t3(rng, **sizes)
            with self.subTest(step, **sizes), self.assertRaisesRegex(ValueError, step + ' does not take a stored width of 0'):
                call(x, masks)


class TestCompact(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(9)

    def test_definition(self):
        """The real cores are those of the input, number by number, at the first slots of every Tucker edge and interior bond. The boundary legs keep their slots,
        so the same vectors close them."""
        for name, options in [('no stack', dict()), ('two stack axes', dict(stack=(2, 3))), ('one mode', dict(shape=(4,), stack=(2,))),
                              ('a rank of 0', dict(tucker_ranks=[2, 0, 1], tt_ranks=[2, 3, 0, 2]))]:
            with self.subTest(name):
                x, masks = random_t3(self.rng, **options)
                y, y_masks = ut3.compact(x, masks)
                for c in np.ndindex(*x.stack_shape):
                    for cores, y_cores in zip(real_blocks(x, masks, c), real_blocks(y, y_masks, c)):
                        for A, B in zip(cores, y_cores):
                            np.testing.assert_array_equal(A, B)
                first = lambda mask: np.arange(mask.shape[-1]) < mask.sum(axis=-1, keepdims=True)
                np.testing.assert_array_equal(y_masks.tucker_edge_mask, first(masks.tucker_edge_mask))
                np.testing.assert_array_equal(y_masks.tt_edge_mask[1:-1], first(masks.tt_edge_mask[1:-1]))
                for end in (0, -1):
                    np.testing.assert_array_equal(y_masks.tt_edge_mask[end], masks.tt_edge_mask[end])
                if name != 'a rank of 0':                                                # its tensor is zero
                    left, right = self.rng.standard_normal((2, x.r))
                    assert_close(dense(y, y_masks, left, right), dense(x, masks, left, right))

    def test_masks_none(self):
        """Every slot is real: nothing moves."""
        x, _ = random_t3(self.rng, junk=1.0)
        y, y_masks = ut3.compact(x, None)
        self.assertTrue(all(mask.all() for mask in y_masks.data))
        assert_close(y.tt_supercore, x.tt_supercore)


class TestMasksAugmented(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)

    def test_the_tensor_stays_and_comes_back(self):
        """Larger ranks, at the boundary legs too, with the padding set to zero: the same tensor through the new masks, and again through the old ones."""
        x, masks = random_t3(self.rng, tucker_ranks=[2, 3, 1], tt_ranks=[2, 3, 3, 2])
        z, z_masks = random_t3(self.rng, stack=(2, 3))
        w, w_masks = random_t3(self.rng, (4,), stack=(2,))
        for name, x, masks, more in [
            ('no stack',               x, masks,   ((2, 0, 1), (1, 2, 0, 3))),
            ('for each element',       z, z_masks, (self.rng.integers(0, 4, (3, 2, 3)), self.rng.integers(0, 4, (4, 2, 3)))),
            ('one mode',               w, w_masks, ((2,), (0, 1))),
        ]:
            more = [np.reshape(k, np.shape(k) + (1,) * (m.ndim - 1 - np.ndim(k))) for k, m in zip(more, masks.data)]
            new_ranks = masks.tucker_ranks + more[0], masks.tt_ranks + more[1]
            with self.subTest(name):
                new_masks = masks.augmented(*new_ranks, n=x.n + 3, r=x.r + 3)
                y = ut3.apply_masks(x, masks).widened(n=x.n + 3, r=x.r + 3)
                left, right = self.rng.standard_normal((2, x.r + 3))
                np.testing.assert_array_equal(new_masks.tucker_ranks, new_ranks[0])
                np.testing.assert_array_equal(new_masks.tt_ranks, new_ranks[1])
                for through in (new_masks, masks.widened(n=x.n + 3, r=x.r + 3)):
                    assert_close(dense(y, through, left, right), dense(x, masks, left[:x.r], right[:x.r]))

    def test_tied_modes_keep_one_mask(self):
        """Modes that have one mask and are given one rank have one mask afterwards, so tied factors stay tied."""
        x, masks = tied(*random_t3(self.rng, (4, 5, 4, 4), stack=(2,), junk=1.0), 'abaa')
        new_masks = masks.augmented(masks.tucker_ranks + [1, 2], masks.tt_ranks, n=x.n + 2)
        for i in (2, 3):
            np.testing.assert_array_equal(new_masks.tucker_edge_mask[i], new_masks.tucker_edge_mask[0])

    def test_refusals(self):
        """In safe and in unsafe mode."""
        masks = ut3.UT3Masks(np.array([[1, 0, 0, 1], [1, 1, 1, 0], [0, 1, 0, 0]], dtype=bool), np.array([[1, 1, 0, 0, 0], [1, 1, 0, 1, 0], [1, 1, 1, 0, 0], [0, 1, 1, 0, 0]], dtype=bool))
        masks.augmented((2, 4, 3), (2, 4, 5, 4))                                     # these fit
        for name, args, options in [
            ('a Tucker rank below the old one',   ((1, 3, 1), (2, 3, 3, 2)), {}),
            ('a TT rank below the old one',       ((2, 3, 1), (2, 2, 3, 2)), {}),
            ('no room for a Tucker rank',         ((2, 3, 1), (2, 3, 3, 2)), dict(n=3)),
            ('no room after the last real slot',  ((4, 3, 1), (2, 3, 3, 2)), {}),
            ('no room at a leg',                  ((2, 3, 1), (2, 3, 3, 9)), {}),
            ('a width below the present one',     ((2, 3, 1), (2, 3, 3, 2)), dict(r=4)),
            ('ranks for a stack there is not',    (np.full((3, 2), 3), (2, 3, 3, 2)), dict(n=9)),
            ('a Tucker rank too few',             ((2, 3), (2, 3, 3, 2)), {}),
            ('a TT rank too few',                 ((2, 3, 1), (2, 3, 3)), {}),
            ('Tucker ranks that are not integers', (np.array([2., 3., 1.]), (2, 3, 3, 2)), {}),
            ('TT ranks that are not integers',    ((2, 3, 1), np.array([2., 3., 3., 2.])), {}),
        ]:
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    masks.augmented(*args, **options)
                with safety.unsafe(), self.assertRaises(ValueError):
                    masks.augmented(*args, **options)
        for name, ranks in [('tucker_ranks', (2, (2, 3, 3, 2))), ('tt_ranks', ((2, 3, 1), 3))]:
            with self.subTest('one number for all', name=name), self.assertRaisesRegex(TypeError, name):
                masks.augmented(*ranks)


if __name__ == '__main__':
    unittest.main()
