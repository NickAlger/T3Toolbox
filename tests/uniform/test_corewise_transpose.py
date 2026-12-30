# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The transposes of the derivatives of ``entries``, ``apply`` and ``probe`` in the cores of a uniform T3.

Let ``S(x)`` be one of the three, and ``J`` its derivative as the cores of ``x`` move. For ``c`` of the form of a value of ``S``, ``J^T c`` is the covector
of the core space with ``<J^T c, v> = <c, J v>`` for every ``v``. On the left the products of real entries are summed over the cores; on the right the
products of numbers over the samples, the Taylor coefficients, the open legs and, for ``probe``, the modes. The tests take ``J v`` from the library's
dense definitions, and one random ``v`` at each point: two covectors that agree there are equal, with probability one.

``c`` can hold a stack ``K``, with a covector for each element, and ``x`` a stack ``C``: the result has the stack ``K + C``. With
``sum_over_samples=False`` the sum over the samples is left out, and the stack is ``W + K + C``.
"""
import unittest
from itertools import product

import numpy as np

import t3toolbox.backend.reference.sampling_definitions as sampling_definitions
import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage

INPUTS = {                                  # the T3 with its stack C, the samples W, and the stack K in c
    'no stack, one sample':          (dict(), (), ()),
    'no samples':                    (dict(stack=(2,)), (0,), ()),
    'K alone, one sample':           (dict(), (), (3,)),
    'C alone, two sample axes':      (dict(stack=(2, 3)), (4, 2), ()),
    'two axes of each':              (dict(stack=(2, 3)), (4, 2), (3, 2)),
    'one mode':                      (dict(shape=(4,), stack=(2,), N=6), (5,), (3,)),
    'Tucker ranks above the modes':  (dict(shape=(3, 2, 4), n=7, tucker_ranks=6), (3,), ()),
    'a bond and a leg of rank 0':    (dict(stack=(2,), tt_ranks=np.array([[2, 0], [0, 3], [3, 2], [3, 1]])), (3,), ()),    # one in each element
    'a Tucker edge of rank 0':       (dict(stack=(2,), tucker_ranks=np.array([[2, 2], [0, 3], [3, 2]])), (3,), ()),        # in element 0
}

JETS = {                                    # order, the stored jet sizes of the vectors, the stack C, the samples W, and the stack K in c
    'a point and a direction':             ((1,), (2,), (3,), (4,), (2,)),
    'fewer coefficients than returned':    ((3,), (2,), (3,), (4,), (2,)),
    'more coefficients than returned':     ((1,), (3,), (3,), (4,), (2,)),
    'two variables, one sample':           ((2, 1), (2, 3), (3,), (), (2,)),
    'two variables, two sample axes':      ((1, 2), (2, 3), (3,), (4, 2), (2,)),
    'order zero, which keeps its axis':    ((0,), (2,), (3,), (4,), (2,)),
    'one point, one covector, samples':    ((2,), (2,), (), (4,), ()),
    'one point, one covector, one sample': ((2, 1), (2, 3), (), (), ()),
    'covectors at one point':              ((1,), (2,), (), (4,), (3,)),
    'one covector at each point':          ((1,), (2,), (3,), (4,), ()),
}

CLOSED = {                                  # where a leg is closed with vectors: the shape, the stack C, W, K, and the order
    'two axes of each, jets':  ((4, 5, 6), (2, 3), (4, 2), (2,), (1,)),
    'a stack, one sample':     ((4, 5, 6), (2,), (), (3,), ()),
    'no stack, samples':       ((4, 5, 6), (), (4,), (), ()),
    'one mode':                ((4,), (2,), (4,), (), ()),
}


def sizes(order):
    """The jet axes F of a value: orders 0 to n in each variable."""
    return tuple(n + 1 for n in order)


def random_index(rng, shape, W):
    """Multi-indices ``(d,) + W``. With eight samples or more, some of them share a coordinate in a mode of size 6 or less."""
    return np.stack([rng.integers(0, N_i, W) for N_i in shape])


def every_slot(x):
    """The masks that ``None`` stands for."""
    return ut3.UT3Masks(np.ones((x.d,) + x.stack_shape + (x.n,), dtype=bool), np.ones((x.d + 1,) + x.stack_shape + (x.r,), dtype=bool))


# --------------------------------------------------------------------------------------------------
# <J^T c, v> and <c, J v>
# --------------------------------------------------------------------------------------------------
def is_open(leg):
    return isinstance(leg, str) and leg == 'open'


def dense_arguments(kind, x, sample, masks, p, order=(), left='ones', right='ones'):
    """What the dense definitions take for element ``p`` of the stack ``C``: the arguments, and the options.

    They have no stack and no padding, and an open leg has its real slots only. A T3 with cores ``(B, G)`` is the frame ``(B, G, G, G)`` there."""
    def closing(vector, real):                                                  # a word, one vector for all, or W + C + (r,)
        if isinstance(vector, str):
            return vector
        return vector[real] if vector.ndim == 1 else vector[(...,) + p + (real,)]

    B, G = ref.real_blocks(x, masks, p)
    mr = masks.tt_edge_mask[(slice(None),) + p]
    vectors = list(sample) if kind == 'entries' else [w[..., :N_i] for w, N_i in zip(sample.array, x.shape)]
    return (kind, (B, G, G, G), vectors), dict(order=order, incoming_left=closing(left, mr[0]), incoming_right=closing(right, mr[-1]))


def pair_with_derivative(kind, x, v, sample, c, masks, K=(), order=(), left='ones', right='ones', sum_over_samples=True):
    """``<c, J v>``, ``K + C``, or without the sum over the samples ``W + K + C``. ``v`` has the stack ``C``."""
    F, C = sizes(order), x.stack_shape
    W = sample.shape[1:] if kind == 'entries' else sample.array.shape[1 + len(F):-1]
    out = np.zeros((() if sum_over_samples else W) + K + C)
    for p in np.ndindex(*C):
        arguments, options = dense_arguments(kind, x, sample, masks, p, order, left, right)
        direction = ref.real_blocks(ut3.UT3Supercores(*v.coordinates, x.shape), masks, p)
        Jv = sampling_definitions.Jp(*arguments, coordinates=direction, **options)
        for c_i, Jv_i in zip(c.array, Jv) if kind == 'probe' else [(c, Jv)]:
            c_i = c_i[(slice(None),) * len(F + W + K) + p]                      # F + W + K + E, with E the open legs and the mode
            if kind == 'probe':
                c_i = c_i[..., :Jv_i.shape[-1]]
            if is_open(left):
                c_i = np.compress(masks.tt_edge_mask[(0,) + p], c_i, axis=len(F + W + K))
            if is_open(right):
                c_i = np.compress(masks.tt_edge_mask[(-1,) + p], c_i, axis=-1)
            f, w, k, e = (int(np.prod(axes)) for axes in (F, W, K, Jv_i.shape[len(F + W):]))
            products = np.einsum('fwke,fwe->' + ('k' if sum_over_samples else 'wk'), c_i.reshape(f, w, k, e), Jv_i.reshape(f, w, e))
            out[(...,) + p] += products.reshape(out.shape[:out.ndim - len(C)])
    return out


def assert_pairs(g, v, expected):
    """``<g, v> = expected`` for each element of the stack of ``g``. ``v`` is zero at the slots that are not real."""
    assert isinstance(g, ut3.UT3CorewiseCotangentSupercores)
    (dB, dG), (vB, vG) = g.coordinates, v.coordinates
    got = np.einsum('i...ab,i...ab->...', dB, vB) + np.einsum('i...abc,i...abc->...', dG, vG)
    assert_close(got, expected, scale=max(1.0, np.abs(expected).max(initial=0.0)))          # zero where there are no samples


def assert_transpose(rng, kind, g, x, sample, c, masks, K=(), **options):
    """``g`` is ``J^T c``: ``<g, v> = <c, J v>`` for a random ``v`` at each element of ``C``."""
    v = ref.random_corewise_vector(rng, x, masks, junk=0.0)
    assert_pairs(g, v, pair_with_derivative(kind, x, v, sample, c, masks, K, **options))


# --------------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------------
def cut_in_three(rng, kind, order=()):
    """A stack of T3s of four modes, a sample and a ``c`` with a stack ``K = (3,)``; the same for the two middle modes alone; and what the two outer
    modes send to those.

    ``<c, S(x)>`` depends on the middle cores through the outer sides. ``plain`` is a side contracted with its vectors, ``F + W + C + (r,)``. For
    ``probe`` the values at the outer modes depend on the middle cores too, through their side with ``c`` in place of one of its vectors: ``tilde`` is
    the sum of those, ``F + W + K + C + (r,)``. Each term of ``<c, S(x)>`` has ``c`` once, so none has a ``tilde`` on both sides. The parts that the
    functions do not read hold junk, and so do the slots that are not real."""
    F, W, K, C = sizes(order), (4,), (3,), (2,)
    x, masks = ref.random_t3(rng, shape=(4, 3, 5, 2), stack=C, n=3, r=4)
    sample = random_index(rng, x.shape, W) if kind == 'entries' else ref.random_vectors(rng, x.shape, x.N, F + W)
    c = ref.random_vectors(rng, x.shape, x.N, F + W + K + C) if kind == 'probe' else rng.standard_normal(F + W + K + C)
    plain = 1e3 * rng.standard_normal((2,) + F + W + C + (x.r,))
    dot, tilde = 1e3 * rng.standard_normal((2, 2) + F + W + K + C + (x.r,))
    for p in np.ndindex(*C):
        arguments, options = dense_arguments(kind, x, sample, masks, p, order)
        left_real, right_real = masks.tt_edge_mask[(1,) + p], masks.tt_edge_mask[(3,) + p]
        plain[0][(...,) + p + (left_real,)] = sampling_definitions.mu(*arguments, 1, **options)         # what arrives at mode 1 from the left
        plain[1][(...,) + p + (right_real,)] = sampling_definitions.nu(*arguments, 2, **options)        # what arrives at mode 2 from the right
        for k in np.ndindex(*K) if kind == 'probe' else ():
            seed = [np.flip(c_i[(slice(None),) * len(F + W) + k + p][..., :N_i], range(len(F))) for c_i, N_i in zip(c.array, x.shape)]
            tilde[0][(...,) + k + p + (left_real,)] = sampling_definitions.mu_tilde(*arguments, 1, w_tilde=seed, **options)
            tilde[1][(...,) + k + p + (right_real,)] = sampling_definitions.nu_tilde(*arguments, 2, w_tilde=seed, **options)

    def middle(a):
        return a[1:3] if kind == 'entries' else ut3.PackedVectors(a.array[1:3], x.shape[1:3])

    y = ut3.UT3Supercores(x.tucker_supercore[1:3], x.tt_supercore[1:3], x.shape[1:3])
    y_masks = ut3.UT3Masks(masks.tucker_edge_mask[1:3], masks.tt_edge_mask[1:4])
    messages = {side: BoundaryMessage(plain[i], dot=dot[i], tilde=tilde[i]) for i, side in enumerate(('incoming_left', 'incoming_right'))}
    return (x, sample, c, masks), (y, middle(sample), middle(c) if kind == 'probe' else c, y_masks), messages


def assert_middle_of_the_whole(rng, kind, g, whole, order=(), sum_over_samples=True):
    """``g`` is the part of ``J^T c`` of the whole chain at its two middle modes: ``<g, v> = <c, J v>`` where ``v`` moves the middle cores only."""
    x, sample, c, masks = whole
    v = ref.random_corewise_vector(rng, x, masks, junk=0.0)
    for A in v.coordinates:
        A[[0, 3]] = 0.0
    v_middle = ut3.UT3CorewiseTangentSupercores(tuple(A[1:3] for A in v.coordinates), x.shape[1:3])
    assert_pairs(g, v_middle, pair_with_derivative(kind, x, v, sample, c, masks, (3,), order, sum_over_samples=sum_over_samples))


def misfits(rng, x, masks):
    """Masks and closing vectors that do not fit a T3 ``x`` with the stack ``(2,)`` and samples ``(3,)``, each wrong in one respect: the masks, the
    options, and the name of the argument that is refused."""
    no_stack, other_n, other_r = (ref.random_t3(rng, x.shape, stack, n, r)[1]
                                  for stack, n, r in [((), x.n, x.r), ((2,), x.n + 1, x.r), ((2,), x.n, x.r + 1)])
    message = BoundaryMessage(np.ones((1, 2, x.r)))                                                 # for one sample
    return {
        'masks without a stack':       (no_stack, {}, 'masks'),
        'masks of another n':          (other_n, {}, 'masks'),
        'masks of another r':          (other_r, {}, 'masks'),
        'left vector too short':       (masks, dict(incoming_left=np.ones(x.r - 1)), 'incoming_left'),
        'right vector too short':      (masks, dict(incoming_right=np.ones(x.r - 1)), 'incoming_right'),
        'left vectors without W':      (masks, dict(incoming_left=np.ones((2, x.r))), 'incoming_left'),
        'right vectors without C':     (masks, dict(incoming_right=np.ones((3, x.r))), 'incoming_right'),
        'left message of one sample':  (masks, dict(incoming_left=message), 'incoming_left'),
        'right message of one sample': (masks, dict(incoming_right=message), 'incoming_right'),
    }


# --------------------------------------------------------------------------------------------------
# The tests
# --------------------------------------------------------------------------------------------------
class TestEntriesCorewiseTranspose(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """J^T c, summed over the samples, for each element of K + C."""
        for name, (options, W, K) in INPUTS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, **options)
                index, c = random_index(self.rng, x.shape, W), self.rng.standard_normal(W + K + x.stack_shape)
                assert_transpose(self.rng, 'entries', ut3.entries_corewise_transpose(x, index, c, masks), x, index, c, masks, K)

    def test_each_sample(self):
        """sum_over_samples=False: the covector of each sample, W + K + C."""
        for W in [(4, 2), ()]:
            with self.subTest(W=W):
                x, masks = ref.random_t3(self.rng, stack=(2,))
                index, c = random_index(self.rng, x.shape, W), self.rng.standard_normal(W + (3, 2))
                g = ut3.entries_corewise_transpose(x, index, c, masks, sum_over_samples=False)
                assert_transpose(self.rng, 'entries', g, x, index, c, masks, (3,), sum_over_samples=False)

    def test_negative_coordinates_count_from_the_end_of_the_mode(self):
        """Coordinate i - N_i is coordinate i, with N_i the size of the mode and not the width stored."""
        x, masks = ref.random_t3(self.rng, N=8)
        index, c = random_index(self.rng, x.shape, (5,)), self.rng.standard_normal(5)
        g = ut3.entries_corewise_transpose(x, index - np.reshape(x.shape, (3, 1)), c, masks)
        assert_transpose(self.rng, 'entries', g, x, index, c, masks)

    def test_boundary_vectors(self):
        """Each leg is closed with one vector, or with one for each sample and element of C."""
        for case, (shape, C, W, K, _) in CLOSED.items():
            x, masks = ref.random_t3(self.rng, shape, C)
            index, c = random_index(self.rng, shape, W), self.rng.standard_normal(W + K + C)
            a, a_WC, b_WC = (self.rng.standard_normal(stack + (x.r,)) for stack in ((), W + C, W + C))
            for name, left, right in [('left vector', a, 'ones'), ('right vector', 'ones', a), ('a vector for each', a_WC, b_WC)]:
                with self.subTest(case, closed_with=name):
                    g = ut3.entries_corewise_transpose(x, index, c, masks, incoming_left=left, incoming_right=right)
                    assert_transpose(self.rng, 'entries', g, x, index, c, masks, K, left=left, right=right)

    def test_open_legs(self):
        """An open leg is an axis at the end of c, the left one first, and is summed over its real slots; also for each sample."""
        x, masks = ref.random_t3(self.rng, stack=(2, 3), legs=(np.array([[2, 3, 1], [4, 2, 3]]), np.array([[3, 1, 2], [2, 4, 1]])))
        index, b_WC = random_index(self.rng, x.shape, (4,)), self.rng.standard_normal((4, 2, 3, x.r))
        at_left, at_right = (np.where(masks.tt_edge_mask[end], 1.0, 1e3) for end in (0, -1))        # junk in c at the slots that are not real
        for name, left, right, size in [('left', 'open', b_WC, at_left), ('right', b_WC, 'open', at_right),
                                        ('both', 'open', 'open', at_left[..., :, None] * at_right[..., None, :])]:
            c = size * self.rng.standard_normal((4, 2) + size.shape)
            legs = dict(incoming_left=left, incoming_right=right)
            for summed in (True, False):
                with self.subTest(name, sum_over_samples=summed):
                    g = ut3.entries_corewise_transpose(x, index, c, masks, sum_over_samples=summed, **legs)
                    assert_transpose(self.rng, 'entries', g, x, index, c, masks, (2,), left=left, right=right, sum_over_samples=summed)

    def test_messages(self):
        """A chain cut in three: the middle piece, given what the outer two send, has the covector of the whole there; also for each sample."""
        whole, middle, messages = cut_in_three(self.rng, 'entries')
        for summed in (True, False):
            with self.subTest(sum_over_samples=summed):
                g = ut3.entries_corewise_transpose(*middle, sum_over_samples=summed, **messages)
                assert_middle_of_the_whole(self.rng, 'entries', g, whole, sum_over_samples=summed)

    def test_empty_message(self):
        """A message without a plain part is zero, and so is the covector."""
        x, masks = ref.random_t3(self.rng)
        index, c = random_index(self.rng, x.shape, (4,)), self.rng.standard_normal(4)
        for side in ('left', 'right'):
            with self.subTest(side):
                g = ut3.entries_corewise_transpose(x, index, c, masks, **{'incoming_' + side: BoundaryMessage()})
                assert_transpose(self.rng, 'entries', g, x, index, c, masks, **{side: np.zeros(x.r)})

    def test_without_masks_every_slot_is_real(self):
        """masks=None: the covector at the whole supercores, within the mode sizes."""
        x, _ = ref.random_t3(self.rng, stack=(2,), N=8, junk=1.0)
        index, c = random_index(self.rng, x.shape, (4,)), self.rng.standard_normal((4, 2))
        assert_transpose(self.rng, 'entries', ut3.entries_corewise_transpose(x, index, c, None), x, index, c, every_slot(x))

    def test_refuses_what_does_not_fit(self):
        """c has the form of a value; the index, the masks and the closing vectors are those of x and the samples."""
        x, masks = ref.random_t3(self.rng, stack=(2,), N=8)
        index, c = np.zeros((3, 3), dtype=int), np.ones((3, 2))
        for name, wrong, options in [
            ('c without samples',           c[0],                 {}),
            ('c of fewer samples',          c[:2],                {}),
            ('c without the stack of x',    c[:, 0],              {}),
            ('c of another stack',          c[:, :1],             {}),
            ('c without the open leg',      c,                    dict(incoming_left='open')),
            ('c with a leg that is closed', np.ones((3, 2, x.r)), {}),
        ]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, r'\bc\b'):
                ut3.entries_corewise_transpose(x, index, wrong, masks, **options)
        for name, wrong, error in [('one row for all modes', index[:1], ValueError), ('real numbers', index.astype(float), ValueError),
                                   ('booleans', index.astype(bool), ValueError), ('a tuple of arrays', tuple(index), TypeError)]:
            with self.subTest('index', given=name), self.assertRaisesRegex(error, 'index'):
                ut3.entries_corewise_transpose(x, wrong, c, masks)
        for name, (its_masks, options, named) in misfits(self.rng, x, masks).items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, named):
                ut3.entries_corewise_transpose(x, index, c, its_masks, **options)

    def test_refuses_a_coordinate_out_of_range(self):
        """In each mode -N_i <= i < N_i, also where the arrays store more than N_i."""
        x, masks = ref.random_t3(self.rng, N=8)
        for mode, N_i in enumerate(x.shape):
            for coordinate in (N_i, -N_i - 1):
                index = np.zeros((3, 4), dtype=int)
                index[mode, 2] = coordinate
                with self.subTest(mode=mode, coordinate=coordinate), self.assertRaisesRegex(IndexError, '^entries_corewise_transpose: index'):
                    ut3.entries_corewise_transpose(x, index, np.ones(4), masks)


class TestApplyCorewiseTranspose(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """J^T c, summed over the samples, for each element of K + C."""
        for name, (options, W, K) in INPUTS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, **options)
                ww, c = ref.random_vectors(self.rng, x.shape, x.N, W), self.rng.standard_normal(W + K + x.stack_shape)
                assert_transpose(self.rng, 'apply', ut3.apply_corewise_transpose(x, ww, c, masks), x, ww, c, masks, K)

    def test_jets(self):
        """c has a number for each Taylor coefficient up to the order in each variable, F + W + K + C."""
        for name, (order, F_in, C, W, K) in JETS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, stack=C)
                ww, c = ref.random_vectors(self.rng, x.shape, x.N, F_in + W), self.rng.standard_normal(sizes(order) + W + K + C)
                assert_transpose(self.rng, 'apply', ut3.apply_corewise_transpose(x, ww, c, masks, order=order), x, ww, c, masks, K, order=order)

    def test_each_sample(self):
        """sum_over_samples=False: the covector of each sample, W + K + C."""
        for W, order in [((4, 2), ()), ((4,), (1, 2)), ((), ())]:
            with self.subTest(W=W, order=order):
                x, masks = ref.random_t3(self.rng, stack=(2,))
                ww, c = ref.random_vectors(self.rng, x.shape, x.N, sizes(order) + W), self.rng.standard_normal(sizes(order) + W + (3, 2))
                g = ut3.apply_corewise_transpose(x, ww, c, masks, order=order, sum_over_samples=False)
                assert_transpose(self.rng, 'apply', g, x, ww, c, masks, (3,), order=order, sum_over_samples=False)

    def test_boundary_vectors(self):
        """Each leg is closed with one vector, or with one for each sample and element of C; with jets it is the same at every s."""
        for case, (shape, C, W, K, order) in CLOSED.items():
            x, masks = ref.random_t3(self.rng, shape, C)
            ww, c = ref.random_vectors(self.rng, shape, x.N, sizes(order) + W), self.rng.standard_normal(sizes(order) + W + K + C)
            a, a_WC, b_WC = (self.rng.standard_normal(stack + (x.r,)) for stack in ((), W + C, W + C))
            for name, left, right in [('left vector', a, 'ones'), ('right vector', 'ones', a), ('a vector for each', a_WC, b_WC)]:
                with self.subTest(case, closed_with=name):
                    g = ut3.apply_corewise_transpose(x, ww, c, masks, order=order, incoming_left=left, incoming_right=right)
                    assert_transpose(self.rng, 'apply', g, x, ww, c, masks, K, order=order, left=left, right=right)

    def test_open_legs(self):
        """An open leg is an axis at the end of c, the left one first, and is summed over its real slots; also for each sample."""
        x, masks = ref.random_t3(self.rng, stack=(2, 3), legs=(np.array([[2, 3, 1], [4, 2, 3]]), np.array([[3, 1, 2], [2, 4, 1]])))
        b_WC = self.rng.standard_normal((4, 2, 3, x.r))
        at_left, at_right = (np.where(masks.tt_edge_mask[end], 1.0, 1e3) for end in (0, -1))        # junk in c at the slots that are not real
        for name, left, right, size in [('left', 'open', b_WC, at_left), ('right', b_WC, 'open', at_right),
                                        ('both', 'open', 'open', at_left[..., :, None] * at_right[..., None, :])]:
            legs = dict(incoming_left=left, incoming_right=right)
            for order, summed in product([(), (1,)], (True, False)):
                with self.subTest(name, order=order, sum_over_samples=summed):
                    ww = ref.random_vectors(self.rng, x.shape, x.N, sizes(order) + (4,))
                    c = size * self.rng.standard_normal(sizes(order) + (4, 2) + size.shape)
                    g = ut3.apply_corewise_transpose(x, ww, c, masks, order=order, sum_over_samples=summed, **legs)
                    assert_transpose(self.rng, 'apply', g, x, ww, c, masks, (2,), order=order, left=left, right=right, sum_over_samples=summed)

    def test_messages(self):
        """A chain cut in three: the middle piece, given what the outer two send, has the covector of the whole there; also for each sample."""
        for order, summed in [((), True), ((2,), False), ((1, 1), True)]:
            with self.subTest(order=order, sum_over_samples=summed):
                whole, middle, messages = cut_in_three(self.rng, 'apply', order)
                g = ut3.apply_corewise_transpose(*middle, order=order, sum_over_samples=summed, **messages)
                assert_middle_of_the_whole(self.rng, 'apply', g, whole, order, summed)

    def test_empty_message(self):
        """A message without a plain part is zero, and so is the covector."""
        x, masks = ref.random_t3(self.rng)
        ww, c = ref.random_vectors(self.rng, x.shape, x.N, (4,)), self.rng.standard_normal(4)
        for side in ('left', 'right'):
            with self.subTest(side):
                g = ut3.apply_corewise_transpose(x, ww, c, masks, **{'incoming_' + side: BoundaryMessage()})
                assert_transpose(self.rng, 'apply', g, x, ww, c, masks, **{side: np.zeros(x.r)})

    def test_without_masks_every_slot_is_real(self):
        """masks=None: the covector at the whole supercores, within the mode sizes."""
        x, _ = ref.random_t3(self.rng, stack=(2,), N=8, junk=1.0)
        ww, c = ref.random_vectors(self.rng, x.shape, x.N, (4,)), self.rng.standard_normal((4, 2))
        assert_transpose(self.rng, 'apply', ut3.apply_corewise_transpose(x, ww, c, None), x, ww, c, every_slot(x))

    def test_refuses_what_does_not_fit(self):
        """c has the form of a value; the vectors, the masks and the closing vectors are those of x and the samples."""
        x, masks = ref.random_t3(self.rng, stack=(2,))
        ww, c = ref.random_vectors(self.rng, x.shape, x.N, (3,)), np.ones((3, 2))
        jets, other_sizes = ref.random_vectors(self.rng, x.shape, x.N, (2, 3)), x.shape[:-1] + (x.shape[-1] - 1,)
        for name, its_ww, its_c, options, error, named in [
            ('c without samples',           ww,   c[0],                 {},                         ValueError, r'\bc\b'),
            ('c of fewer samples',          ww,   c[:2],                {},                         ValueError, r'\bc\b'),
            ('c without the stack of x',    ww,   c[:, 0],              {},                         ValueError, r'\bc\b'),
            ('c of another stack',          ww,   c[:, :1],             {},                         ValueError, r'\bc\b'),
            ('c without jets',              jets, c,                    dict(order=(1,)),           ValueError, r'\bc\b'),
            ('c of another order',          jets, np.ones((3, 3, 2)),   dict(order=(1,)),           ValueError, r'\bc\b'),
            ('c without the open leg',      ww,   c,                    dict(incoming_left='open'), ValueError, r'\bc\b'),
            ('c with a leg that is closed', ww,   np.ones((3, 2, x.r)), {},                         ValueError, r'\bc\b'),
            ('order not a tuple',           jets, np.ones((2, 3, 2)),   dict(order=1),              TypeError,  '^apply_corewise_transpose: order'),
            ('jets with no slots',          ut3.PackedVectors(np.ones((x.d, 0, 3, x.N)), x.shape), np.ones((2, 3, 2)), dict(order=(1,)), ValueError, '^apply_corewise_transpose: ww'),
            ('vectors of other mode sizes', ut3.PackedVectors(ww.array, other_sizes), c, {},        ValueError, 'ww'),
            ('vectors of another width',    ref.random_vectors(self.rng, x.shape, x.N + 1, (3,)), c, {}, ValueError, 'ww'),
            ('vectors not packed',          list(ww.unpack()), c,       {},                         TypeError,  'ww'),
        ]:
            with self.subTest(name), self.assertRaisesRegex(error, named):
                ut3.apply_corewise_transpose(x, its_ww, its_c, masks, **options)
        for name, (its_masks, options, named) in misfits(self.rng, x, masks).items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, named):
                ut3.apply_corewise_transpose(x, ww, c, its_masks, **options)


class TestProbeCorewiseTranspose(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """J^T c, summed over the samples and the modes, for each element of K + C."""
        for name, (options, W, K) in INPUTS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, **options)
                ww, c = (ref.random_vectors(self.rng, x.shape, x.N, lead) for lead in (W, W + K + x.stack_shape))
                assert_transpose(self.rng, 'probe', ut3.probe_corewise_transpose(x, ww, c, masks), x, ww, c, masks, K)

    def test_jets(self):
        """c has a vector for each Taylor coefficient up to the order in each variable, F + W + K + C + (N_i,)."""
        for name, (order, F_in, C, W, K) in JETS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, stack=C)
                ww, c = (ref.random_vectors(self.rng, x.shape, x.N, lead) for lead in (F_in + W, sizes(order) + W + K + C))
                assert_transpose(self.rng, 'probe', ut3.probe_corewise_transpose(x, ww, c, masks, order=order), x, ww, c, masks, K, order=order)

    def test_each_sample(self):
        """sum_over_samples=False: the covector of each sample, W + K + C."""
        for W, order in [((4, 2), ()), ((4,), (1, 2)), ((), ())]:
            with self.subTest(W=W, order=order):
                x, masks = ref.random_t3(self.rng, stack=(2,))
                ww, c = (ref.random_vectors(self.rng, x.shape, x.N, sizes(order) + lead) for lead in (W, W + (3, 2)))
                g = ut3.probe_corewise_transpose(x, ww, c, masks, order=order, sum_over_samples=False)
                assert_transpose(self.rng, 'probe', g, x, ww, c, masks, (3,), order=order, sum_over_samples=False)

    def test_boundary_vectors(self):
        """Each leg is closed with one vector, or with one for each sample and element of C; with jets it is the same at every s."""
        for case, (shape, C, W, K, order) in CLOSED.items():
            x, masks = ref.random_t3(self.rng, shape, C)
            ww, c = (ref.random_vectors(self.rng, shape, x.N, sizes(order) + lead) for lead in (W, W + K + C))
            a, a_WC, b_WC = (self.rng.standard_normal(stack + (x.r,)) for stack in ((), W + C, W + C))
            for name, left, right in [('left vector', a, 'ones'), ('right vector', 'ones', a), ('a vector for each', a_WC, b_WC)]:
                with self.subTest(case, closed_with=name):
                    g = ut3.probe_corewise_transpose(x, ww, c, masks, order=order, incoming_left=left, incoming_right=right)
                    assert_transpose(self.rng, 'probe', g, x, ww, c, masks, K, order=order, left=left, right=right)

    def test_open_left_leg(self):
        """An open left leg is an axis of c before the mode, and is summed over its real slots; also for each sample."""
        x, masks = ref.random_t3(self.rng, stack=(2, 3), legs=(np.array([[2, 3, 1], [4, 2, 3]]), 3))
        b_WC = self.rng.standard_normal((4, 2, 3, x.r))
        legs = dict(incoming_left='open', incoming_right=b_WC)
        for order, summed in product([(), (1,)], (True, False)):
            with self.subTest(order=order, sum_over_samples=summed):
                ww, c = (ref.random_vectors(self.rng, x.shape, x.N, sizes(order) + lead) for lead in ((4,), (4, 2, 2, 3, x.r)))
                c = ut3.PackedVectors(np.where(masks.tt_edge_mask[0], 1.0, 1e3)[..., None] * c.array, x.shape)      # junk where not real
                g = ut3.probe_corewise_transpose(x, ww, c, masks, order=order, sum_over_samples=summed, **legs)
                assert_transpose(self.rng, 'probe', g, x, ww, c, masks, (2,), order=order, left='open', right=b_WC, sum_over_samples=summed)

    def test_refuses_an_open_right_leg(self):
        """A limitation: a PackedVectors has its mode axis last, and an open right leg would come after it."""
        x, masks = ref.random_t3(self.rng)
        ww = ref.random_vectors(self.rng, x.shape, x.N, (3,))
        with self.assertRaisesRegex(TypeError, 'incoming_right'):
            ut3.probe_corewise_transpose(x, ww, ww, masks, incoming_right='open')

    def test_messages(self):
        """A chain cut in three: the middle piece, given what the outer two send, has the covector of the whole there; also for each sample."""
        for order, summed in [((), True), ((2,), False), ((1, 1), True)]:
            with self.subTest(order=order, sum_over_samples=summed):
                whole, middle, messages = cut_in_three(self.rng, 'probe', order)
                g = ut3.probe_corewise_transpose(*middle, order=order, sum_over_samples=summed, **messages)
                assert_middle_of_the_whole(self.rng, 'probe', g, whole, order, summed)

    def test_message_beside_an_open_leg(self):
        """A chain of three modes with its left leg open, and the piece of the first two. The value at the last mode has an axis for the leg, and so has
        the tilde part that the piece is sent, after the samples. The piece has the covector of the whole there."""
        x, masks = ref.random_t3(self.rng, shape=(4, 3, 5))
        leg, bond = masks.tt_edge_mask[0], masks.tt_edge_mask[2]
        for order in [(), (2,)]:
            with self.subTest(order=order):
                F = sizes(order)
                ww, c = (ref.random_vectors(self.rng, x.shape, x.N, F + lead) for lead in ((4,), (4, x.r)))
                arguments, options = dense_arguments('probe', x, ww, masks, (), order, left='open')
                seed = [np.flip(c_i[..., leg, :N_i], range(len(F))) for c_i, N_i in zip(c.array, x.shape)]
                plain, tilde = 1e3 * self.rng.standard_normal(F + (4, x.r)), 1e3 * self.rng.standard_normal(F + (4, x.r, x.r))
                plain[..., bond] = sampling_definitions.nu(*arguments, 1, **options)
                tilde[(...,) + np.ix_(leg, bond)] = sampling_definitions.nu_tilde(*arguments, 1, w_tilde=seed, **options)

                ww_piece, c_piece = (ut3.PackedVectors(a.array[:2], x.shape[:2]) for a in (ww, c))
                piece = ut3.UT3Supercores(x.tucker_supercore[:2], x.tt_supercore[:2], x.shape[:2])
                g = ut3.probe_corewise_transpose(piece, ww_piece, c_piece, ut3.UT3Masks(masks.tucker_edge_mask[:2], masks.tt_edge_mask[:3]), order=order,
                                                 incoming_left='open', incoming_right=BoundaryMessage(plain, tilde=tilde))
                v = ref.random_corewise_vector(self.rng, x, masks, junk=0.0)
                for A in v.coordinates:
                    A[2] = 0.0
                v_piece = ut3.UT3CorewiseTangentSupercores(tuple(A[:2] for A in v.coordinates), x.shape[:2])
                assert_pairs(g, v_piece, pair_with_derivative('probe', x, v, ww, c, masks, order=order, left='open'))

    def test_message_without_some_parts(self):
        """A part that a message does not have is zero: without a tilde part it is a closing vector, and without any the leg is closed with zero."""
        x, masks = ref.random_t3(self.rng, stack=(2,))
        ww, c = (ref.random_vectors(self.rng, x.shape, x.N, lead) for lead in ((4,), (4, 3, 2)))
        a_WC = self.rng.standard_normal((4, 2, x.r))
        for side in ('left', 'right'):
            for name, message, vector in [('no tilde', BoundaryMessage(a_WC), a_WC), ('empty', BoundaryMessage(), np.zeros(x.r))]:
                with self.subTest(name, side=side):
                    g = ut3.probe_corewise_transpose(x, ww, c, masks, **{'incoming_' + side: message})
                    assert_transpose(self.rng, 'probe', g, x, ww, c, masks, (3,), **{side: vector})

    def test_without_masks_every_slot_is_real(self):
        """masks=None: the covector at the whole supercores, within the mode sizes."""
        x, _ = ref.random_t3(self.rng, stack=(2,), N=8, junk=1.0)
        ww, c = (ref.random_vectors(self.rng, x.shape, x.N, lead) for lead in ((4,), (4, 2)))
        assert_transpose(self.rng, 'probe', ut3.probe_corewise_transpose(x, ww, c, None), x, ww, c, every_slot(x))

    def test_refuses_what_does_not_fit(self):
        """c has the form of a value; the vectors, the masks and the closing vectors are those of x and the samples."""
        x, masks = ref.random_t3(self.rng, stack=(2,))
        ww, jets, c, c_jets = (ref.random_vectors(self.rng, x.shape, x.N, lead) for lead in ((3,), (2, 3), (3, 2), (2, 3, 2)))
        other_sizes = x.shape[:-1] + (x.shape[-1] - 1,)
        no_samples, fewer, no_stack, other_stack = (ut3.PackedVectors(array, x.shape) for array in
                                                    (c.array[:, 0], c.array[:, :2], c.array[:, :, 0], c.array[:, :, :1]))
        for name, its_ww, its_c, options, error, named in [
            ('c without samples',           ww,   no_samples,                 {},                         ValueError, r'\bc\b'),
            ('c of fewer samples',          ww,   fewer,                      {},                         ValueError, r'\bc\b'),
            ('c without the stack of x',    ww,   no_stack,                   {},                         ValueError, r'\bc\b'),
            ('c of another stack',          ww,   other_stack,                {},                         ValueError, r'\bc\b'),
            ('c without jets',              jets, c,                          dict(order=(1,)),           ValueError, r'\bc\b'),
            ('c without the open leg',      ww,   c,                          dict(incoming_left='open'), ValueError, r'\bc\b'),
            ('c of other mode sizes',       ww,   ut3.PackedVectors(c.array, other_sizes), {},            ValueError, r'\bc\b'),
            ('c of another width',          ww,   ref.random_vectors(self.rng, x.shape, x.N + 1, (3, 2)), {}, ValueError, r'\bc\b'),
            ('c not packed',                ww,   list(c.unpack()),           {},                         TypeError,  r'\bc\b'),
            ('order not a tuple',           jets, c_jets,                     dict(order=1),              TypeError,  '^probe_corewise_transpose: order'),
            ('jets with no slots',          ut3.PackedVectors(np.ones((x.d, 0, 3, x.N)), x.shape), c_jets, dict(order=(1,)), ValueError, '^probe_corewise_transpose: ww'),
            ('vectors of other mode sizes', ut3.PackedVectors(ww.array, other_sizes), c, {},              ValueError, 'ww'),
            ('vectors of another width',    ref.random_vectors(self.rng, x.shape, x.N + 1, (3,)), c, {},  ValueError, 'ww'),
            ('vectors not packed',          list(ww.unpack()), c,             {},                         TypeError,  'ww'),
        ]:
            with self.subTest(name), self.assertRaisesRegex(error, named):
                ut3.probe_corewise_transpose(x, its_ww, its_c, masks, **options)
        tilde = BoundaryMessage(np.ones((3, 2, x.r)), tilde=np.ones((3, 1, x.r)))                   # the tilde part for another stack
        for name, (its_masks, options, named) in {**misfits(self.rng, x, masks),
                                                  'left tilde part':  (masks, dict(incoming_left=tilde), 'incoming_left'),
                                                  'right tilde part': (masks, dict(incoming_right=tilde), 'incoming_right')}.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, named):
                ut3.probe_corewise_transpose(x, ww, c, its_masks, **options)


if __name__ == '__main__':
    unittest.main()
