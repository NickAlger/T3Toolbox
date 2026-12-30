# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The derivative of sampling a uniform T3, as its cores move: ``entries_corewise_tangent``, ``apply_corewise_tangent``, ``probe_corewise_tangent``.

Let ``S(x)`` be the entries of the tensor of ``x`` at some multi-indices, or that tensor contracted with a vector in every mode (``apply``), or in every
mode but one (``probe``). It is linear in each of the ``2 d`` cores of ``x``. So its derivative ``J v``, as the cores move along ``v = (dB, dG)``, is the
sum of the ``2 d`` values of ``S`` with one core of ``x`` replaced by its direction. This holds for each sample (stack ``W``), each vector ``v`` at a
point (``K``) and each point (``C``), and for each Taylor coefficient where the vectors of the sample are polynomials.

What closes a boundary leg can move as well: a ``BoundaryMessage`` has a ``plain`` part ``a`` and its derivative ``dot``, and the derivative of ``S``
closed by ``a`` has one term more, ``S`` closed by ``dot``. Such messages come from cutting a chain. Write it as a product ``X M Y`` of three pieces,
matrices over the two cut bonds. Then ``(X M Y)' = X' M Y + X M' Y + X M Y'``, and the middle piece computes this from its own cores and the messages
``(X, X')`` and ``(Y, Y')``.

The expected values are those of the library's dense definitions, given the real blocks.
"""
import unittest
from itertools import product

import numpy as np

import t3toolbox.backend.reference.sampling_definitions as sampling_definitions
import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage

INPUTS = {                                  # the T3 with its stack C, the stack K of the vectors v, and the stack W of the samples
    'no stack, one sample':         (dict(), (), ()),
    'vectors at one point':         (dict(), (3,), (4,)),
    'one vector at each point':     (dict(stack=(2, 3)), (), (4,)),
    'two axes of each':             (dict(stack=(2, 4)), (3, 2), (2, 3)),
    'no samples':                   (dict(stack=(2,)), (3,), (0,)),
    'one mode':                     (dict(shape=(4,), stack=(2,), N=6), (3,), (4,)),
    'Tucker ranks above the modes': (dict(shape=(3, 2, 4), n=7, tucker_ranks=6), (), (4,)),
    'a bond and a leg of rank 0':   (dict(stack=(2,), tt_ranks=np.array([[2, 0], [0, 3], [3, 2], [3, 1]])), (3,), (4,)),       # one in each element
    'a Tucker edge of rank 0':      (dict(stack=(2,), tucker_ranks=np.array([[2, 2], [0, 3], [3, 2]])), (3,), (4,)),           # in element 0
}

JETS = {                                    # order, the stored jet sizes of the vectors, and the stacks C, K and W
    'a point and a direction':           ((1,), (2,), (2,), (3,), (4,)),
    'fewer coefficients than returned':  ((3,), (2,), (2,), (3,), (4,)),
    'more coefficients than returned':   ((1,), (3,), (2,), (3,), (4,)),
    'two variables, one sample':         ((2, 1), (2, 3), (2,), (3,), ()),
    'two variables, two sample axes':    ((1, 2), (2, 3), (2,), (3,), (4, 2)),
    'order zero, which keeps its axis':  ((0,), (2,), (2,), (3,), (4,)),
    'one point, one vector, samples':    ((2,), (2,), (), (), (4,)),
    'one point, one vector, one sample': ((2, 1), (2, 3), (), (), ()),
    'vectors at one point':              ((1,), (2,), (), (3,), (4,)),
    'one vector at each point':          ((1,), (2,), (3,), (), (4,)),
}

CLOSED = {                                  # where a leg is closed with vectors: the shape, and the stacks C, K and W
    'two axes of each':      ((4, 5, 6), (2, 4), (3, 2), (2, 3)),
    'one sample':            ((4, 5, 6), (2,), (3,), ()),
    'one point, one vector': ((4, 5, 6), (), (), (4,)),
    'one mode':              ((4,), (2,), (3,), (4,)),
}

CUTS = {                                    # a chain to cut after its first and before its last mode: its shape, the order, `still`
    'two modes between':                 ((4, 3, 5, 2), (), False),
    'one mode between, jets':            ((4, 3, 2), (2,), False),
    'two modes between, two variables':  ((4, 3, 5, 2), (1, 1), False),
    'jets, and the ends do not move':    ((4, 3, 5, 2), (2,), True),
}


# --------------------------------------------------------------------------------------------------
# The definitions, at place s of the stack K + C
# --------------------------------------------------------------------------------------------------
def at(boundary, c, real):
    """What closes a leg of the point ``c``, at its real slots: a word, one vector ``(r,)`` for all, or one for each, ``W + C + (r,)``."""
    if isinstance(boundary, str):
        return boundary
    return boundary[real] if boundary.ndim == 1 else boundary[(...,) + c + (slice(None),)][..., real]


def plain_sample(kind, x, sample):
    """The sample as the definitions take it: for each mode its row of the index, or its vectors without their padding."""
    return list(sample) if kind == 'entries' else [w[..., :N_i] for w, N_i in zip(sample.array, x.shape)]


def value(kind, x, sample, masks, c=(), order=(), left='ones', right='ones'):
    """``S(x)`` of the point ``c``. An open leg is an axis over its real slots."""
    B, G = ref.real_blocks(x, masks, c)
    _, mr = ref.element_masks(x, masks, c)
    return sampling_definitions.z(kind, (B, G, G, G), plain_sample(kind, x, sample), order=order, centers=(B, G),
                                  incoming_left=at(left, c, mr[0]), incoming_right=at(right, c, mr[-1]))


def derivative(kind, x, sample, v, masks, s=(), order=(), left='ones', right='ones'):
    """``J v`` of the vector at place ``s = k + c``: the sum over the cores of ``S`` with that core replaced by its direction.

    The definitions take a frame ``(D, U, L, R)`` and coordinates ``(V, H)``; a T3 with cores ``(B, G)`` is the frame ``(B, G, G, G)``, and ``v`` is the
    coordinates ``(dB, dG)``."""
    K_axes = len(v.stack_shape) - len(x.stack_shape)
    k, c = s[:K_axes], s[K_axes:]
    B, G = ref.real_blocks(x, masks, c)
    dB, dG = ref.real_blocks(ut3.UT3Supercores(*(A[(slice(None),) + k] for A in v.coordinates), x.shape), masks, c)
    _, mr = ref.element_masks(x, masks, c)
    return sampling_definitions.Jp(kind, (B, G, G, G), plain_sample(kind, x, sample), order=order, coordinates=(dB, dG),
                                   incoming_left=at(left, c, mr[0]), incoming_right=at(right, c, mr[-1]))


# --------------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------------
def random_index(rng, shape, W):
    """Multi-indices into a tensor of this shape, one integer array ``(d,) + W``."""
    return np.stack([rng.integers(0, N_i, W) for N_i in shape])


def cut_in_three(rng, kind, shape, order=(), still=False):
    """A chain, its modes but the first and the last, each as arguments ``(x, sample, v, masks)``, and the messages of those two: over the cut bond the
    value of ``S`` and its derivative along ``v``, for each Taylor coefficient, with junk where a slot is not real. ``still``: the first and the last mode
    do not move, and send no ``dot`` part."""
    K, C, W, F = (2,), (3,), (4,), tuple(n + 1 for n in order)
    x, masks = ref.random_t3(rng, shape, C)
    v = ref.random_corewise_vector(rng, x, masks, K)
    sample = random_index(rng, shape, W) if kind == 'entries' else ref.random_vectors(rng, shape, x.N, F + W)
    if still:
        for A in v.coordinates:
            A[[0, -1]] = 0.0

    def modes(i, j):
        return (ut3.UT3Supercores(x.tucker_supercore[i:j], x.tt_supercore[i:j], shape[i:j]),
                sample[i:j] if kind == 'entries' else ut3.PackedVectors(sample.array[i:j], shape[i:j]),
                ut3.UT3CorewiseTangentSupercores([A[i:j] for A in v.coordinates], shape[i:j]),
                ut3.UT3Masks(masks.tucker_edge_mask[i:j], masks.tt_edge_mask[i:j + 1]))

    def message(piece, bond, **open_leg):
        y, y_sample, y_v, y_masks = piece
        plain, dot = 1e3 * rng.standard_normal(F + W + C + (x.r,)), 1e3 * rng.standard_normal(F + W + K + C + (x.r,))
        contracted = 'entries' if kind == 'entries' else 'apply'                        # also for a probe of the modes between
        for k, c in np.ndindex(*K, *C):
            real = masks.tt_edge_mask[bond, c]
            plain[..., c, real] = value(contracted, y, y_sample, y_masks, (c,), order, **open_leg)
            dot[..., k, c, real] = derivative(contracted, y, y_sample, y_v, y_masks, (k, c), order, **open_leg)
        return BoundaryMessage(plain) if still else BoundaryMessage(plain, dot=dot)

    d = len(shape)
    return (x, sample, v, masks), modes(1, d - 1), message(modes(0, 1), 1, right='open'), message(modes(d - 1, d), d - 1, left='open')


def misfits(x, v, masks):
    """Arguments that do not fit a T3 ``x`` with ``C = (2,)``, a vector ``v`` with ``K = (3,)`` and samples ``W = (4,)``, each wrong in one respect:
    what replaces the good argument, and the error and the name it is refused with."""
    (dB, dG), vector, r = v.coordinates, ut3.UT3CorewiseTangentSupercores, x.r
    mn, mr = masks.tucker_edge_mask, masks.tt_edge_mask
    smaller = x.shape[:-1] + (x.shape[-1] - 1,)
    out = {
        'a covector':               (dict(v=ut3.UT3CorewiseCotangentSupercores((dB, dG), x.shape)), TypeError, 'v'),
        'bare arrays':              (dict(v=(dB, dG)), TypeError, 'v'),
        'v of other mode sizes':    (dict(v=vector((dB, dG), smaller)), ValueError, 'v'),
        'v of other modes':         (dict(v=vector((dB[:2], dG[:2]), x.shape[:2])), ValueError, 'v'),
        'v of another N':           (dict(v=vector((np.zeros(dB.shape[:-1] + (x.N + 1,)), dG), x.shape)), ValueError, 'v'),
        'v of another n':           (dict(v=vector((dB[..., :3, :], dG[..., :3, :]), x.shape)), ValueError, 'v'),
        'v of another r':           (dict(v=vector((dB, dG[..., :4, :, :4]), x.shape)), ValueError, 'v'),
        'v without C':              (dict(v=vector((dB[:, :, 0], dG[:, :, 0]), x.shape)), ValueError, 'v'),
        'v with C before K':        (dict(v=vector((np.moveaxis(dB, 1, 2), np.moveaxis(dG, 1, 2)), x.shape)), ValueError, 'v'),
        'masks of another n':       (dict(masks=ut3.UT3Masks(mn[..., :3], mr)), ValueError, 'masks'),
        'masks of another r':       (dict(masks=ut3.UT3Masks(mn, mr[..., :4])), ValueError, 'masks'),
        'masks of other modes':     (dict(masks=ut3.UT3Masks(mn[:2], mr[:3])), ValueError, 'masks'),
        'masks without a stack':    (dict(masks=ut3.UT3Masks(mn[:, 0], mr[:, 0])), ValueError, 'masks'),
    }
    for side in ('incoming_left', 'incoming_right'):
        for name, wrong in [('too short', np.ones(r - 1)), ('without W', np.ones((2, r))), ('without C', np.ones((4, r))),
                            ('for each v', np.ones((4, 3, 2, r))), ('a message for each v', BoundaryMessage(np.ones((4, 3, 2, r)))),
                            ('a dot part without K', BoundaryMessage(np.ones((4, 2, r)), dot=np.ones((4, 2, r))))]:
            out['%s: %s' % (side, name)] = (dict([(side, wrong)]), ValueError, side)
    return out


def misfits_of_vectors(x, ww):
    """The same for the vectors ``ww`` of ``apply`` and ``probe``, and for the order."""
    return {
        'ww of other mode sizes':    (dict(ww=ut3.PackedVectors(ww.array, x.shape[:-1] + (x.shape[-1] - 1,))), ValueError, 'ww'),
        'ww of another width':       (dict(ww=ut3.PackedVectors(np.ones((x.d, 4, x.N + 1)), x.shape)), ValueError, 'ww'),
        'ww not packed':             (dict(ww=list(ww.array)), TypeError, 'ww'),
        'fewer axes than the order': (dict(order=(1, 1)), ValueError, '(ww|order)'),
        'order not a tuple':         (dict(order=1), TypeError, '^(apply|probe)_corewise_tangent: order'),
        'jets with no slots':        (dict(ww=ut3.PackedVectors(np.ones((x.d, 0, 4, x.N)), x.shape), order=(1,)), ValueError, '^(apply|probe)_corewise_tangent: ww'),
    }


class TestEntriesCorewiseTangent(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """J v, shape W + K + C."""
        for name, (options, K, W) in INPUTS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, **options)
                v, index = ref.random_corewise_vector(self.rng, x, masks, K), random_index(self.rng, x.shape, W)
                Jv = ut3.entries_corewise_tangent(x, index, v, masks)
                self.assertEqual(Jv.shape, W + K + x.stack_shape)
                for s in np.ndindex(*v.stack_shape):
                    assert_close(Jv[(...,) + s], derivative('entries', x, index, v, masks, s), scale=1.0)       # zero where an edge has rank 0

    def test_without_masks_every_slot_is_real(self):
        """masks=None: the derivative at the whole supercores, along the whole of v."""
        x, masks = ref.random_t3(self.rng, junk=1.0)
        v, index = ref.random_corewise_vector(self.rng, x, masks, junk=1.0), random_index(self.rng, x.shape, (4,))
        assert_close(ut3.entries_corewise_tangent(x, index, v, None), derivative('entries', x, index, v, None))

    def test_negative_coordinates_count_from_the_end_of_the_mode(self):
        """Coordinate i - N_i is coordinate i, with N_i the size of the mode and not the width stored."""
        x, masks = ref.random_t3(self.rng, N=8)
        v, index = ref.random_corewise_vector(self.rng, x, masks), random_index(self.rng, x.shape, (4,))
        from_the_end = index - np.reshape(x.shape, (3, 1))
        assert_close(ut3.entries_corewise_tangent(x, from_the_end, v, masks), derivative('entries', x, index, v, masks))

    def test_boundary_vectors(self):
        """Each leg is closed with one vector, or with one for each sample and point, which stay as the cores move."""
        for case, (shape, C, K, W) in CLOSED.items():
            x, masks = ref.random_t3(self.rng, shape, C)
            v, index = ref.random_corewise_vector(self.rng, x, masks, K), random_index(self.rng, shape, W)
            a, a_WC, b_WC = (self.rng.standard_normal(stack + (x.r,)) for stack in ((), W + C, W + C))
            for name, left, right in [('left vector', a, 'ones'), ('right vector', 'ones', a), ('a vector for each', a_WC, b_WC)]:
                with self.subTest(case, closed_with=name):
                    Jv = ut3.entries_corewise_tangent(x, index, v, masks, left, right)
                    for s in np.ndindex(*K, *C):
                        assert_close(Jv[(...,) + s], derivative('entries', x, index, v, masks, s, (), left, right))

    def test_open_legs(self):
        """An open leg is an axis at the end, the left one first, whose slot a is slot a of the leg."""
        x, masks = ref.random_t3(self.rng, stack=(2,), legs=([2, 4], [3, 1]))
        v, index = ref.random_corewise_vector(self.rng, x, masks, (3,)), random_index(self.rng, x.shape, (4,))
        a_WC = self.rng.standard_normal((4, 2, x.r))
        left_open, right_open, both_open = (ut3.entries_corewise_tangent(x, index, v, masks, left, right)
                                            for left, right in [('open', a_WC), (a_WC, 'open'), ('open', 'open')])
        for k, c in np.ndindex(3, 2):
            left_real, right_real = masks.tt_edge_mask[0, c], masks.tt_edge_mask[-1, c]
            of_definition = lambda left, right: derivative('entries', x, index, v, masks, (k, c), (), left, right)
            assert_close(left_open[:, k, c, left_real], of_definition('open', a_WC))
            assert_close(right_open[:, k, c, right_real], of_definition(a_WC, 'open'))
            assert_close(both_open[:, k, c][:, left_real][..., right_real], of_definition('open', 'open'))

    def test_messages(self):
        """A chain cut in three: the modes between, given what the first and the last send, have the derivative of the whole."""
        for shape, still in [((4, 3, 5, 2), False), ((4, 3, 2), False), ((4, 3, 5, 2), True)]:
            with self.subTest(d=len(shape), still=still):
                whole, middle, left, right = cut_in_three(self.rng, 'entries', shape, still=still)
                Jv = ut3.entries_corewise_tangent(*middle, left, right)
                for s in np.ndindex(2, 3):
                    assert_close(Jv[(...,) + s], derivative('entries', *whole, s))

    def test_a_message_without_a_plain_part(self):
        """The leg is closed by zero, which moves along the dot part da: J v is S(x) closed by da. The other leg is open."""
        x, masks = ref.random_t3(self.rng, stack=(2,))
        v, index = ref.random_corewise_vector(self.rng, x, masks, (3,)), random_index(self.rng, x.shape, (4,))
        da = self.rng.standard_normal((4, 3, 2, x.r))
        for end, side, other in [(-1, 'left', 'right'), (0, 'right', 'left')]:
            Jv = ut3.entries_corewise_tangent(x, index, v, masks, **{'incoming_' + side: BoundaryMessage(dot=da), 'incoming_' + other: 'open'})
            for k, c in np.ndindex(3, 2):
                real = masks.tt_edge_mask[end, c]
                with self.subTest(side=side, k=k, c=c):
                    assert_close(Jv[:, k, c, real], value('entries', x, index, masks, (c,), **{side: da[:, k], other: 'open'}))

    def test_refuses_what_does_not_fit(self):
        """v is a vector, not a covector, of the layout of x, with the stack K + C; the masks are those of x; a leg is closed once for all vectors v."""
        x, masks = ref.random_t3(self.rng, stack=(2,))
        good = dict(index=np.zeros((3, 4), dtype=int), v=ref.random_corewise_vector(self.rng, x, masks, (3,)), masks=masks)
        ut3.entries_corewise_tangent(x, **good)
        too_large, too_small = good['index'].copy(), good['index'].copy()
        too_large[0, 3], too_small[0, 3] = x.shape[0], -x.shape[0] - 1                  # past the mode, but within the width stored
        of_index = {'a row too few':    (dict(index=good['index'][:2]), ValueError, 'index'),
                    'real numbers':     (dict(index=np.zeros((3, 4))), ValueError, 'index'),
                    'a tuple':          (dict(index=tuple(good['index'])), TypeError, 'index'),
                    'too large':        (dict(index=too_large), IndexError, '^entries_corewise_tangent: index'),
                    'too small':        (dict(index=too_small), IndexError, '^entries_corewise_tangent: index')}
        for name, (wrong, error, named) in {**misfits(x, good['v'], masks), **of_index}.items():
            with self.subTest(name), self.assertRaisesRegex(error, r'\b%s\b' % named):
                ut3.entries_corewise_tangent(x, **{**good, **wrong})


class TestApplyCorewiseTangent(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """J v, shape W + K + C."""
        for name, (options, K, W) in INPUTS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, **options)
                v, ww = ref.random_corewise_vector(self.rng, x, masks, K), ref.random_vectors(self.rng, x.shape, x.N, W)
                Jv = ut3.apply_corewise_tangent(x, ww, v, masks)
                self.assertEqual(Jv.shape, W + K + x.stack_shape)
                for s in np.ndindex(*v.stack_shape):
                    assert_close(Jv[(...,) + s], derivative('apply', x, ww, v, masks, s), scale=1.0)            # zero where an edge has rank 0

    def test_jets(self):
        """The Taylor coefficients of J v up to the order in each variable, where the vectors are polynomials: shape F + W + K + C."""
        for name, (order, F_in, C, K, W) in JETS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, stack=C)
                v, ww = ref.random_corewise_vector(self.rng, x, masks, K), ref.random_vectors(self.rng, x.shape, x.N, F_in + W)
                Jv = ut3.apply_corewise_tangent(x, ww, v, masks, order)
                for s in np.ndindex(*K, *C):
                    assert_close(Jv[(...,) + s], derivative('apply', x, ww, v, masks, s, order))

    def test_without_masks_every_slot_is_real(self):
        """masks=None: the derivative at the whole supercores, along the whole of v."""
        x, masks = ref.random_t3(self.rng, junk=1.0)
        v, ww = ref.random_corewise_vector(self.rng, x, masks, junk=1.0), ref.random_vectors(self.rng, x.shape, x.N, (4,))
        assert_close(ut3.apply_corewise_tangent(x, ww, v, None), derivative('apply', x, ww, v, None))

    def test_boundary_vectors(self):
        """Each leg is closed with one vector, or with one for each sample and point, which stay as the cores move and are constant in the
        jet variables."""
        for order, (case, (shape, C, K, W)) in product([(), (1,)], CLOSED.items()):
            x, masks = ref.random_t3(self.rng, shape, C)
            v, ww = ref.random_corewise_vector(self.rng, x, masks, K), ref.random_vectors(self.rng, shape, x.N, (2,) * len(order) + W)
            a, a_WC, b_WC = (self.rng.standard_normal(stack + (x.r,)) for stack in ((), W + C, W + C))
            for name, left, right in [('left vector', a, 'ones'), ('right vector', 'ones', a), ('a vector for each', a_WC, b_WC)]:
                with self.subTest(case, order=order, closed_with=name):
                    Jv = ut3.apply_corewise_tangent(x, ww, v, masks, order, left, right)
                    for s in np.ndindex(*K, *C):
                        assert_close(Jv[(...,) + s], derivative('apply', x, ww, v, masks, s, order, left, right))

    def test_open_legs(self):
        """An open leg is an axis at the end, the left one first, whose slot a is slot a of the leg."""
        x, masks = ref.random_t3(self.rng, stack=(2,), legs=([2, 4], [3, 1]))
        v, a_WC = ref.random_corewise_vector(self.rng, x, masks, (3,)), self.rng.standard_normal((4, 2, x.r))
        for order in [(), (1,)]:
            ww = ref.random_vectors(self.rng, x.shape, x.N, (2,) * len(order) + (4,))
            left_open, right_open, both_open = (ut3.apply_corewise_tangent(x, ww, v, masks, order, left, right)
                                                for left, right in [('open', a_WC), (a_WC, 'open'), ('open', 'open')])
            for k, c in np.ndindex(3, 2):
                left_real, right_real = masks.tt_edge_mask[0, c], masks.tt_edge_mask[-1, c]
                of_definition = lambda left, right: derivative('apply', x, ww, v, masks, (k, c), order, left, right)
                with self.subTest(order=order, k=k, c=c):
                    assert_close(left_open[..., k, c, left_real], of_definition('open', a_WC))
                    assert_close(right_open[..., k, c, right_real], of_definition(a_WC, 'open'))
                    assert_close(both_open[..., k, c, :, :][..., left_real, :][..., right_real], of_definition('open', 'open'))

    def test_messages(self):
        """A chain cut in three: the modes between, given what the first and the last send, have the derivative of the whole."""
        for name, (shape, order, still) in CUTS.items():
            with self.subTest(name):
                whole, middle, left, right = cut_in_three(self.rng, 'apply', shape, order, still)
                Jv = ut3.apply_corewise_tangent(*middle, order, left, right)
                for s in np.ndindex(2, 3):
                    assert_close(Jv[(...,) + s], derivative('apply', *whole, s, order))

    def test_a_message_without_a_plain_part(self):
        """The leg is closed by zero, which moves along the dot part da: J v is S(x) closed by da. The other leg is open."""
        x, masks = ref.random_t3(self.rng, stack=(2,))
        v, ww = ref.random_corewise_vector(self.rng, x, masks, (3,)), ref.random_vectors(self.rng, x.shape, x.N, (4,))
        da = self.rng.standard_normal((4, 3, 2, x.r))
        for end, side, other in [(-1, 'left', 'right'), (0, 'right', 'left')]:
            Jv = ut3.apply_corewise_tangent(x, ww, v, masks, **{'incoming_' + side: BoundaryMessage(dot=da), 'incoming_' + other: 'open'})
            for k, c in np.ndindex(3, 2):
                real = masks.tt_edge_mask[end, c]
                with self.subTest(side=side, k=k, c=c):
                    assert_close(Jv[:, k, c, real], value('apply', x, ww, masks, (c,), **{side: da[:, k], other: 'open'}))

    def test_refuses_what_does_not_fit(self):
        """v is a vector, not a covector, of the layout of x, with the stack K + C; the masks are those of x; a leg is closed once for all vectors v."""
        x, masks = ref.random_t3(self.rng, stack=(2,))
        good = dict(ww=ref.random_vectors(self.rng, x.shape, x.N, (4,)), v=ref.random_corewise_vector(self.rng, x, masks, (3,)), masks=masks)
        ut3.apply_corewise_tangent(x, **good)
        for name, (wrong, error, named) in {**misfits(x, good['v'], masks), **misfits_of_vectors(x, good['ww'])}.items():
            with self.subTest(name), self.assertRaisesRegex(error, r'\b%s\b' % named):
                ut3.apply_corewise_tangent(x, **{**good, **wrong})


class TestProbeCorewiseTangent(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """J v, for each mode i a vector of shape W + K + C + (N_i,)."""
        for name, (options, K, W) in INPUTS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, **options)
                v, ww = ref.random_corewise_vector(self.rng, x, masks, K), ref.random_vectors(self.rng, x.shape, x.N, W)
                Jv = ut3.probe_corewise_tangent(x, ww, v, masks)
                self.assertEqual((Jv.array.shape, Jv.mode_sizes), ((x.d,) + W + K + x.stack_shape + (x.N,), x.shape))
                for s in np.ndindex(*v.stack_shape):
                    for Jv_i, expected in zip(Jv.unpack(), derivative('probe', x, ww, v, masks, s)):
                        assert_close(Jv_i[(...,) + s + (slice(None),)], expected, scale=1.0)                    # zero where an edge has rank 0

    def test_jets(self):
        """The Taylor coefficients of J v up to the order in each variable, where the vectors are polynomials: shape F + W + K + C + (N_i,)."""
        for name, (order, F_in, C, K, W) in JETS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, stack=C)
                v, ww = ref.random_corewise_vector(self.rng, x, masks, K), ref.random_vectors(self.rng, x.shape, x.N, F_in + W)
                Jv = ut3.probe_corewise_tangent(x, ww, v, masks, order)
                for s in np.ndindex(*K, *C):
                    for Jv_i, expected in zip(Jv.unpack(), derivative('probe', x, ww, v, masks, s, order)):
                        assert_close(Jv_i[(...,) + s + (slice(None),)], expected)

    def test_without_masks_every_slot_is_real(self):
        """masks=None: the derivative at the whole supercores, along the whole of v."""
        x, masks = ref.random_t3(self.rng, junk=1.0)
        v, ww = ref.random_corewise_vector(self.rng, x, masks, junk=1.0), ref.random_vectors(self.rng, x.shape, x.N, (4,))
        for Jv_i, expected in zip(ut3.probe_corewise_tangent(x, ww, v, None).unpack(), derivative('probe', x, ww, v, None)):
            assert_close(Jv_i, expected)

    def test_boundary_vectors(self):
        """Each leg is closed with one vector, or with one for each sample and point, which stay as the cores move and are constant in the
        jet variables."""
        for order, (case, (shape, C, K, W)) in product([(), (1,)], CLOSED.items()):
            x, masks = ref.random_t3(self.rng, shape, C)
            v, ww = ref.random_corewise_vector(self.rng, x, masks, K), ref.random_vectors(self.rng, shape, x.N, (2,) * len(order) + W)
            a, a_WC, b_WC = (self.rng.standard_normal(stack + (x.r,)) for stack in ((), W + C, W + C))
            for name, left, right in [('left vector', a, 'ones'), ('right vector', 'ones', a), ('a vector for each', a_WC, b_WC)]:
                with self.subTest(case, order=order, closed_with=name):
                    Jv = ut3.probe_corewise_tangent(x, ww, v, masks, order, left, right)
                    for s in np.ndindex(*K, *C):
                        for Jv_i, expected in zip(Jv.unpack(), derivative('probe', x, ww, v, masks, s, order, left, right)):
                            assert_close(Jv_i[(...,) + s + (slice(None),)], expected)

    def test_open_left_leg(self):
        """An open left leg is an axis before the mode, whose slot a is slot a of the leg."""
        x, masks = ref.random_t3(self.rng, stack=(2,), legs=([2, 4], 3))
        v, b_WC = ref.random_corewise_vector(self.rng, x, masks, (3,)), self.rng.standard_normal((4, 2, x.r))
        for order in [(), (1,)]:
            ww = ref.random_vectors(self.rng, x.shape, x.N, (2,) * len(order) + (4,))
            Jv = ut3.probe_corewise_tangent(x, ww, v, masks, order, 'open', b_WC)
            for k, c in np.ndindex(3, 2):
                with self.subTest(order=order, k=k, c=c):
                    for Jv_i, expected in zip(Jv.unpack(), derivative('probe', x, ww, v, masks, (k, c), order, 'open', b_WC)):
                        assert_close(Jv_i[..., k, c, :, :][..., masks.tt_edge_mask[0, c], :], expected)

    def test_refuses_an_open_right_leg(self):
        """A limitation: a PackedVectors has its mode axis last, and an open right leg would come after it."""
        x, masks = ref.random_t3(self.rng)
        v, ww = ref.random_corewise_vector(self.rng, x, masks), ref.random_vectors(self.rng, x.shape, x.N, (4,))
        with self.assertRaisesRegex(TypeError, 'incoming_right'):
            ut3.probe_corewise_tangent(x, ww, v, masks, incoming_right='open')

    def test_messages(self):
        """A chain cut in three: the modes between, given what the first and the last send, have the derivatives of the whole at its modes."""
        for name, (shape, order, still) in CUTS.items():
            with self.subTest(name):
                whole, middle, left, right = cut_in_three(self.rng, 'probe', shape, order, still)
                Jv = ut3.probe_corewise_tangent(*middle, order, left, right)
                for k, c in np.ndindex(2, 3):
                    for Jv_i, expected in zip(Jv.unpack(), derivative('probe', *whole, (k, c), order)[1:-1]):
                        assert_close(Jv_i[..., k, c, :], expected)

    def test_a_message_without_a_plain_part(self):
        """The leg is closed by zero, which moves along the dot part da: J v is S(x) closed by da."""
        x, masks = ref.random_t3(self.rng, stack=(2,))
        v, ww = ref.random_corewise_vector(self.rng, x, masks, (3,)), ref.random_vectors(self.rng, x.shape, x.N, (4,))
        da = self.rng.standard_normal((4, 3, 2, x.r))
        for side in ('left', 'right'):
            Jv = ut3.probe_corewise_tangent(x, ww, v, masks, **{'incoming_' + side: BoundaryMessage(dot=da)}).unpack()
            for k, c in np.ndindex(3, 2):
                with self.subTest(side=side, k=k, c=c):
                    for Jv_i, expected in zip(Jv, value('probe', x, ww, masks, (c,), **{side: da[:, k]})):
                        assert_close(Jv_i[:, k, c], expected)

    def test_refuses_what_does_not_fit(self):
        """v is a vector, not a covector, of the layout of x, with the stack K + C; the masks are those of x; a leg is closed once for all vectors v."""
        x, masks = ref.random_t3(self.rng, stack=(2,))
        good = dict(ww=ref.random_vectors(self.rng, x.shape, x.N, (4,)), v=ref.random_corewise_vector(self.rng, x, masks, (3,)), masks=masks)
        ut3.probe_corewise_tangent(x, **good)
        for name, (wrong, error, named) in {**misfits(x, good['v'], masks), **misfits_of_vectors(x, good['ww'])}.items():
            with self.subTest(name), self.assertRaisesRegex(error, r'\b%s\b' % named):
                ut3.probe_corewise_tangent(x, **{**good, **wrong})


if __name__ == '__main__':
    unittest.main()
