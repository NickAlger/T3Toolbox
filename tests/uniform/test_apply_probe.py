# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""A uniform T3 contracted with vectors: in every mode (``apply``), and in every mode but one (``probe``).

Let ``T_ab`` be the tensor at slot ``a`` of the left boundary leg and slot ``b`` of the right one, and ``T = sum_ab u_a T_ab v_b`` with ``u, v`` what
closes the legs. With one vector ``w_i`` for each mode:

- ``apply`` is the number ``T(w_0, ..., w_{d-1})``;
- ``probe`` is, for each mode ``i``, the vector ``T(w_0, ..., w_{i-1}, . , w_{i+1}, ..., w_{d-1})``;
- where the ``w_i`` are polynomials in ``s = (s_1, ..., s_m)``, so is each result, and ``order`` says which Taylor coefficients to return.

This holds for each sample and for each element of the stack. The expected values are those of the library's dense definitions, given the real blocks.
"""
import unittest

import numpy as np

import t3toolbox.backend.reference.sampling_definitions as sampling_definitions
import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage

INPUTS = {                                  # the T3, and the stack W of the samples
    'no stack, one sample':          (dict(), ()),
    'no stack, two sample axes':     (dict(), (4, 2)),
    'no samples':                    (dict(stack=(2,)), (0,)),
    'two stack axes, one sample':    (dict(stack=(2, 3)), ()),
    'two axes of each':              (dict(stack=(2, 3)), (4, 2)),
    'one mode':                      (dict(shape=(4,), stack=(2,), N=6), (3,)),
    'Tucker ranks above the modes':  (dict(shape=(3, 2, 4), n=7, tucker_ranks=6), (3,)),
    'a bond and a leg of rank 0':    (dict(stack=(2,), tt_ranks=np.array([[2, 0], [0, 3], [3, 2], [3, 1]])), (3,)),        # one in each element
    'a Tucker edge of rank 0':       (dict(stack=(2,), tucker_ranks=np.array([[2, 2], [0, 3], [3, 2]])), (3,)),            # in element 0
}

JETS = {                                    # order, the stored jet sizes of the vectors, and the stacks C and W
    'a point and a direction':          ((1,), (2,), (3,), (4,)),
    'fewer coefficients than returned': ((3,), (2,), (3,), (4,)),
    'more coefficients than returned':  ((1,), (3,), (3,), (4,)),
    'two variables, one sample':        ((2, 1), (2, 3), (3,), ()),
    'two variables, two sample axes':   ((1, 2), (2, 3), (3,), (4, 2)),
    'order zero, which keeps its axis': ((0,), (2,), (3,), (4,)),
    'one T3, samples':                  ((2,), (2,), (), (4,)),
    'one T3, one sample':               ((2, 1), (2, 3), (), ()),
}

CLOSED = {                                  # where a leg is closed with vectors: the shape, the stacks C and W, and the order
    'two axes of each, jets':  ((4, 5, 6), (2, 3), (4, 2), (1,)),
    'a stack, one sample':     ((4, 5, 6), (2,), (), ()),
    'no stack, samples':       ((4, 5, 6), (), (4,), ()),
    'one mode':                ((4,), (2,), (4,), ()),
}


def random_vectors(rng, x, lead):
    """Vectors to sample ``x`` with, ``lead`` their jet and sample axes, with junk past the size of each mode."""
    real = np.arange(x.N) < np.reshape(x.shape, (-1,) + (1,) * (len(lead) + 1))
    return ut3.PackedVectors(np.where(real, 1.0, 1e3) * rng.standard_normal((x.d,) + lead + (x.N,)), x.shape)


def at(boundary, c, real):
    """What closes a leg of stack element ``c``, at its real slots: a word, one vector ``(r,)`` for all, or one for each, ``W + C + (r,)``."""
    if isinstance(boundary, str):
        return boundary
    return boundary[real] if boundary.ndim == 1 else boundary[(...,) + c + (slice(None),)][..., real]


def definition(kind, x, ww, masks, c=(), order=(), left='ones', right='ones'):
    """``'apply'`` or ``'probe'`` of stack element ``c`` by the dense definitions. An open leg is an axis over its real slots.

    The definitions take a frame ``(D, U, L, R)`` and the centers of its base point; a T3 with cores ``(B, G)`` is the frame ``(B, G, G, G)`` with
    the centers ``(B, G)``."""
    B, G = ref.real_blocks(x, masks, c)
    _, mr = ref.element_masks(x, masks, c)
    vectors = [w[..., :N_i] for w, N_i in zip(ww.array, x.shape)]
    return sampling_definitions.z(kind, (B, G, G, G), vectors, order=order, centers=(B, G),
                                  incoming_left=at(left, c, mr[0]), incoming_right=at(right, c, mr[-1]))


def cut_in_three(rng, order):
    """A stack of T3s of four modes, vectors for it, its two middle modes as a T3 of their own, and what the two outer modes send to those: the
    polynomials ``left`` and ``right``, ``F + W + C + (r,)``, a vector over the cut bond for each Taylor coefficient, with junk where a slot is not
    real. Each message has a dot part as well, which these functions do not read."""
    x, masks = ref.random_t3(rng, shape=(4, 3, 5, 2), stack=(3,))
    ww = random_vectors(rng, x, tuple(n + 1 for n in order) + (4,))
    middle = ut3.UT3Supercores(x.tucker_supercore[1:3], x.tt_supercore[1:3], x.shape[1:3])
    middle_masks = ut3.UT3Masks(masks.tucker_edge_mask[1:3], masks.tt_edge_mask[1:4])
    left, right = 1e3 * rng.standard_normal((2,) + tuple(n + 1 for n in order) + (4, 3, x.r))
    for c in range(3):
        B, G = ref.real_blocks(x, masks, (c,))
        first, last = (B[:1], G[:1], G[:1], G[:1]), (B[3:], G[3:], G[3:], G[3:])
        left[..., c, :][..., masks.tt_edge_mask[1, c]] = sampling_definitions.z(
            'apply', first, [ww.array[0][..., :4]], order=order, centers=first[:2], incoming_right='open')
        right[..., c, :][..., masks.tt_edge_mask[3, c]] = sampling_definitions.z(
            'apply', last, [ww.array[3][..., :2]], order=order, centers=last[:2], incoming_left='open')
    middle_ww = ut3.PackedVectors(ww.array[1:3], middle.shape)
    return x, ww, masks, middle, middle_ww, middle_masks, BoundaryMessage(left, dot=left), BoundaryMessage(right, dot=right)


def misfits(rng, x, masks):
    """Arguments ``(ww, masks, options)`` for a T3 ``x`` with a stack ``(2,)``, each wrong in one respect, and the error and the name it is refused
    with."""
    ww = random_vectors(rng, x, (3,))
    jets = random_vectors(rng, x, (2, 3))
    message = BoundaryMessage(np.ones((2, 1, 2, x.r)))                              # for one sample, where there are three
    size, width = x.shape[:-1] + (x.shape[-1] - 1,), x.N + 1
    no_stack, other_n, other_r = (ref.random_t3(rng, x.shape, stack, n, r)[1]
                                  for stack, n, r in [((), x.n, x.r), ((2,), x.n + 1, x.r), ((2,), x.n, x.r + 1)])
    return {
        'other mode sizes':            (ut3.PackedVectors(ww.array, size), masks, {}, ValueError, 'ww'),
        'another width':               (ut3.PackedVectors(np.ones((x.d, 3, width)), x.shape), masks, {}, ValueError, 'ww'),
        'vectors not packed':          (list(ww.unpack()), masks, {}, TypeError, 'ww'),
        'masks without a stack':       (ww, no_stack, {}, ValueError, 'masks'),
        'masks of another n':          (ww, other_n, {}, ValueError, 'masks'),
        'masks of another r':          (ww, other_r, {}, ValueError, 'masks'),
        'order not a tuple':           (jets, masks, dict(order=1), TypeError, '^(apply|probe): order'),
        'jets with no slots':          (ut3.PackedVectors(np.ones((x.d, 0, 3, x.N)), x.shape), masks, dict(order=(1,)), ValueError, '^(apply|probe): ww'),
        'left vector too short':       (ww, masks, dict(incoming_left=np.ones(x.r - 1)), ValueError, 'incoming_left'),
        'right vector too short':      (ww, masks, dict(incoming_right=np.ones(x.r - 1)), ValueError, 'incoming_right'),
        'left vectors without W':      (ww, masks, dict(incoming_left=np.ones((2, x.r))), ValueError, 'incoming_left'),
        'right vectors without C':     (ww, masks, dict(incoming_right=np.ones((3, x.r))), ValueError, 'incoming_right'),
        'left message of one sample':  (jets, masks, dict(order=(1,), incoming_left=message), ValueError, 'incoming_left'),
        'right message of one sample': (jets, masks, dict(order=(1,), incoming_right=message), ValueError, 'incoming_right'),
    }


class TestApply(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """apply(x, w) = T(w_0, ..., w_{d-1}), shape W + C."""
        for name, (options, W) in INPUTS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, **options)
                ww = random_vectors(self.rng, x, W)
                z = ut3.apply(x, ww, masks)
                self.assertEqual(z.shape, W + x.stack_shape)
                for c in np.ndindex(*x.stack_shape):
                    assert_close(z[(...,) + c], definition('apply', x, ww, masks, c), scale=1.0)       # zero where an edge has rank 0

    def test_jets(self):
        """The Taylor coefficients of T(w_0(s), ..., w_{d-1}(s)) up to the order in each variable, shape F + W + C."""
        for name, (order, F_in, C, W) in JETS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, stack=C)
                ww = random_vectors(self.rng, x, F_in + W)
                z = ut3.apply(x, ww, masks, order=order)
                for c in np.ndindex(*C):
                    assert_close(z[(...,) + c], definition('apply', x, ww, masks, c, order))

    def test_boundary_vectors(self):
        """Each leg is closed with one vector, or with one for each sample and stack element; with jets it is the same at every s."""
        for case, (shape, C, W, order) in CLOSED.items():
            x, masks = ref.random_t3(self.rng, shape, C)
            ww = random_vectors(self.rng, x, (2,) * len(order) + W)
            a, a_WC, b_WC = (self.rng.standard_normal(stack + (x.r,)) for stack in ((), W + C, W + C))
            for name, left, right in [('left vector', a, 'ones'), ('right vector', 'ones', a), ('a vector for each', a_WC, b_WC)]:
                with self.subTest(case, closed_with=name):
                    z = ut3.apply(x, ww, masks, order=order, incoming_left=left, incoming_right=right)
                    for c in np.ndindex(*C):
                        assert_close(z[(...,) + c], definition('apply', x, ww, masks, c, order, left, right))

    def test_open_legs(self):
        """An open leg is an axis at the end, the left one first, whose slot a is slot a of the leg."""
        x, masks = ref.random_t3(self.rng, stack=(2, 3), legs=(np.array([[2, 3, 1], [4, 2, 3]]), np.array([[3, 1, 2], [2, 4, 1]])))
        a_WC = self.rng.standard_normal((4, 2, 3, x.r))
        for order in [(), (1,)]:
            ww = random_vectors(self.rng, x, (2,) * len(order) + (4,))
            left_open, right_open, both_open = (ut3.apply(x, ww, masks, order=order, incoming_left=left, incoming_right=right)
                                                for left, right in [('open', a_WC), (a_WC, 'open'), ('open', 'open')])
            for c in np.ndindex(2, 3):
                left_real, right_real = masks.tt_edge_mask[(0,) + c], masks.tt_edge_mask[(-1,) + c]
                with self.subTest(order=order, c=c):
                    assert_close(left_open[(...,) + c + (left_real,)], definition('apply', x, ww, masks, c, order, 'open', a_WC))
                    assert_close(right_open[(...,) + c + (right_real,)], definition('apply', x, ww, masks, c, order, a_WC, 'open'))
                    assert_close(both_open[(...,) + c + (slice(None),) * 2][..., left_real, :][..., right_real],
                                 definition('apply', x, ww, masks, c, order, 'open', 'open'))

    def test_messages(self):
        """A chain cut in three: the middle piece, given what the outer two send, has the value of the whole."""
        for order in [(), (2,), (1, 1)]:
            with self.subTest(order=order):
                x, ww, masks, y, vv, y_masks, left, right = cut_in_three(self.rng, order)
                z = ut3.apply(y, vv, y_masks, order=order, incoming_left=left, incoming_right=right)
                for c in range(3):
                    assert_close(z[..., c], definition('apply', x, ww, masks, (c,), order))

    def test_empty_message(self):
        """A message without a plain part is zero, and so is the value."""
        x, masks = ref.random_t3(self.rng)
        ww = random_vectors(self.rng, x, (4,))
        for side in ('incoming_left', 'incoming_right'):
            with self.subTest(side):
                assert_close(ut3.apply(x, ww, masks, **{side: BoundaryMessage()}), np.zeros(4), scale=1.0)

    def test_without_masks_every_slot_is_real(self):
        """masks=None: the tensor of the whole supercores."""
        x, _ = ref.random_t3(self.rng, junk=1.0)
        ww = random_vectors(self.rng, x, (3,))
        assert_close(ut3.apply(x, ww, None), definition('apply', x, ww, None))

    def test_refuses_what_does_not_fit(self):
        """Vectors, masks and boundary vectors of other shapes than x and the samples ask for."""
        x, masks = ref.random_t3(self.rng, stack=(2,))
        for name, (ww, its_masks, options, error, named) in misfits(self.rng, x, masks).items():
            with self.subTest(name), self.assertRaisesRegex(error, named):
                ut3.apply(x, ww, its_masks, **options)


class TestProbe(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """probe(x, w)_i = T(w_0, ..., w_{i-1}, . , w_{i+1}, ..., w_{d-1}), shape W + C + (N_i,)."""
        for name, (options, W) in INPUTS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, **options)
                ww = random_vectors(self.rng, x, W)
                z = ut3.probe(x, ww, masks)
                self.assertEqual(z.array.shape, (x.d,) + W + x.stack_shape + (x.N,))
                self.assertEqual(z.mode_sizes, x.shape)
                for c in np.ndindex(*x.stack_shape):
                    for z_i, expected in zip(z.unpack(), definition('probe', x, ww, masks, c)):
                        assert_close(z_i[(...,) + c + (slice(None),)], expected, scale=1.0)            # zero where an edge has rank 0

    def test_jets(self):
        """The Taylor coefficients of each probe up to the order in each variable, shape F + W + C + (N_i,)."""
        for name, (order, F_in, C, W) in JETS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, stack=C)
                ww = random_vectors(self.rng, x, F_in + W)
                z = ut3.probe(x, ww, masks, order=order)
                for c in np.ndindex(*C):
                    for z_i, expected in zip(z.unpack(), definition('probe', x, ww, masks, c, order)):
                        assert_close(z_i[(...,) + c + (slice(None),)], expected)

    def test_boundary_vectors(self):
        """Each leg is closed with one vector, or with one for each sample and stack element; with jets it is the same at every s."""
        for case, (shape, C, W, order) in CLOSED.items():
            x, masks = ref.random_t3(self.rng, shape, C)
            ww = random_vectors(self.rng, x, (2,) * len(order) + W)
            a, a_WC, b_WC = (self.rng.standard_normal(stack + (x.r,)) for stack in ((), W + C, W + C))
            for name, left, right in [('left vector', a, 'ones'), ('right vector', 'ones', a), ('a vector for each', a_WC, b_WC)]:
                with self.subTest(case, closed_with=name):
                    z = ut3.probe(x, ww, masks, order=order, incoming_left=left, incoming_right=right)
                    for c in np.ndindex(*C):
                        for z_i, expected in zip(z.unpack(), definition('probe', x, ww, masks, c, order, left, right)):
                            assert_close(z_i[(...,) + c + (slice(None),)], expected)

    def test_open_left_leg(self):
        """An open left leg is an axis before the mode, whose slot a is slot a of the leg."""
        x, masks = ref.random_t3(self.rng, stack=(2, 3), legs=(np.array([[2, 3, 1], [4, 2, 3]]), 3))
        b_WC = self.rng.standard_normal((4, 2, 3, x.r))
        for order in [(), (1,)]:
            ww = random_vectors(self.rng, x, (2,) * len(order) + (4,))
            z = ut3.probe(x, ww, masks, order=order, incoming_left='open', incoming_right=b_WC)
            for c in np.ndindex(2, 3):
                with self.subTest(order=order, c=c):
                    for z_i, expected in zip(z.unpack(), definition('probe', x, ww, masks, c, order, 'open', b_WC)):
                        assert_close(z_i[(...,) + c + (slice(None),) * 2][..., masks.tt_edge_mask[(0,) + c], :], expected)

    def test_refuses_an_open_right_leg(self):
        """A limitation: a PackedVectors has its mode axis last, and an open right leg would come after it."""
        x, masks = ref.random_t3(self.rng)
        with self.assertRaisesRegex(TypeError, 'incoming_right'):
            ut3.probe(x, random_vectors(self.rng, x, (3,)), masks, incoming_right='open')

    def test_messages(self):
        """A chain cut in three: the middle piece, given what the outer two send, has the probes of the whole there."""
        for order in [(), (2,), (1, 1)]:
            with self.subTest(order=order):
                x, ww, masks, y, vv, y_masks, left, right = cut_in_three(self.rng, order)
                z = ut3.probe(y, vv, y_masks, order=order, incoming_left=left, incoming_right=right)
                for c in range(3):
                    for z_i, expected in zip(z.unpack(), definition('probe', x, ww, masks, (c,), order)[1:3]):
                        assert_close(z_i[..., c, :], expected)

    def test_empty_message(self):
        """A message without a plain part is zero, and so is the value."""
        x, masks = ref.random_t3(self.rng)
        ww = random_vectors(self.rng, x, (4,))
        for side in ('incoming_left', 'incoming_right'):
            with self.subTest(side):
                for z_i, N_i in zip(ut3.probe(x, ww, masks, **{side: BoundaryMessage()}).unpack(), x.shape):
                    assert_close(z_i, np.zeros((4, N_i)), scale=1.0)

    def test_without_masks_every_slot_is_real(self):
        """masks=None: the tensor of the whole supercores."""
        x, _ = ref.random_t3(self.rng, junk=1.0)
        ww = random_vectors(self.rng, x, (3,))
        for z_i, expected in zip(ut3.probe(x, ww, None).unpack(), definition('probe', x, ww, None)):
            assert_close(z_i, expected)

    def test_refuses_what_does_not_fit(self):
        """Vectors, masks and boundary vectors of other shapes than x and the samples ask for."""
        x, masks = ref.random_t3(self.rng, stack=(2,))
        for name, (ww, its_masks, options, error, named) in misfits(self.rng, x, masks).items():
            with self.subTest(name), self.assertRaisesRegex(error, named):
                ut3.probe(x, ww, its_masks, **options)


if __name__ == '__main__':
    unittest.main()
