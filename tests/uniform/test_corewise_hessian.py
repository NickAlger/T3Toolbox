# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The Hessian of a sampling function in the cores of a uniform T3, applied to a vector of the core space.

Let ``z(B, G)`` be what is sampled of the tensor with the cores ``(B, G)``: its entries at multi-indices, its values at one vector for each mode
(``apply``), or its contractions with a vector in every mode but one (``probe``). For fixed numbers ``c`` of the form of ``z``, the sum of products
``phi(B, G) = <c, z(B, G)>`` is a function of the cores. Each function here gives, at ``x = (B, G)`` and for a vector ``v = (dB, dG)``,

    H v = the derivative, at e = 0, of the gradient of phi at (B + e dB, G + e dG).

This holds for each vector of a stack ``K`` and each element of the stack ``C`` of ``x``. The sum runs over the samples too; with
``sum_over_samples=False`` it does not, and there is an ``H v`` for each. The expected values are those of the library's dense definitions, given the
real blocks. That is slow, so a stack is compared at one place (``places``), and the tests of legs and of jets have T3s of two modes.
"""
import unittest
from itertools import product

import numpy as np

import t3toolbox.backend.reference.sampling_definitions as sampling_definitions
import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage

INPUTS = {                                  # the T3 with its stack C, the stack K of vectors, and the stack W of samples
    'no stack, one sample':          (dict(), (), ()),
    'four modes':                    (dict(shape=(4, 3, 5, 2)), (), (3,)),
    'no samples':                    (dict(stack=(2,)), (3,), (0,)),
    'two axes of vectors':           (dict(), (3, 4), (5,)),
    'two axes of T3s':               (dict(stack=(3, 4)), (), ()),
    'all three stacks':              (dict(stack=(4,)), (3,), (5, 2)),
    'two axes of each':              (dict(stack=(5, 3)), (3, 4), (4, 2)),
    'one mode':                      (dict(shape=(4,), stack=(4,), N=6), (3,), (5,)),
    'Tucker ranks above the modes':  (dict(shape=(3, 2, 4), n=6, tucker_ranks=5), (), (3,)),
    'a bond and a leg of rank 0':    (dict(stack=(2,), tt_ranks=np.array([[0, 2], [3, 3], [0, 2], [3, 1]])), (), (3,)),        # in element 0
    'a Tucker edge of rank 0':       (dict(stack=(2,), tucker_ranks=np.array([[2, 2], [0, 3], [3, 2]])), (), (3,)),            # in element 0
}

JETS = {                                    # order, the stored jet sizes of the vectors, and the stacks C, K and W
    'a point and a direction':          ((1,), (2,), (4,), (), (4,)),
    'fewer coefficients than returned': ((3,), (2,), (4,), (), (4,)),
    'more coefficients than returned':  ((1,), (3,), (4,), (), (4,)),
    'two variables, two sample axes':   ((1, 2), (2, 3), (4,), (), (4, 2)),
    'order zero, which keeps its axis': ((0,), (2,), (4,), (), ()),
    'one T3, one vector':               ((2,), (2,), (), (), (4,)),
    'vectors at one T3':                ((1, 2), (2, 3), (), (3,), (4,)),
}

CLOSED = {                                  # where a leg is closed with vectors: the shape, the stacks C, K and W
    'all three stacks':     ((4, 6), (4,), (3,), (5,)),
    'a stack, one sample':  ((4, 6), (4,), (), ()),
    'one mode, no stack':   ((4,), (), (), (4,)),
}


def places(stack):
    """The places of a stack that are compared with the dense definition, which is slow: the last but one in each axis, or both of a stack of two. The
    elements differ, so one that has the result of another place is wrong there. With three or more in an axis it is neither the first nor the last. And
    for two axes of different sizes ``n, m`` read in the wrong order, place ``(n-2, m-2)`` gets the result of another: ``(n-2) m + (m-2)`` is
    ``(m-2) n + (n-2)`` only for ``n = m``."""
    return list(np.ndindex(*stack)) if np.prod(stack) <= 2 else [tuple(size - 2 for size in stack)]


def random_index(rng, x, W):
    """Multi-indices of entries, ``(d,) + W``, some of whose coordinates count from the end of the mode."""
    return np.stack([rng.integers(-N_i, N_i, W) for N_i in x.shape])


def at(boundary, c, real):
    """What closes a leg of stack element ``c``, at its real slots: a word, one vector ``(r,)`` for all, or one for each, ``W + C + (r,)``."""
    if isinstance(boundary, str):
        return boundary
    return boundary[real] if boundary.ndim == 1 else boundary[(...,) + c + (slice(None),)][..., real]


def element(v, masks, s):
    """The real blocks of the vector or covector at place ``s`` of the stack ``K + C``."""
    e = () if masks is None else s[len(s) - len(masks.stack_shape):]
    its_masks = None if masks is None else ut3.UT3Masks(*(m[(slice(None),) + e] for m in masks.data))
    return ref.real_blocks(ut3.UT3Supercores(*(A[(slice(None),) + s] for A in v.coordinates), v.shape), its_masks)


def arguments(kind, x, sample, c, v, masks, s=(), order=(), left='ones', right='ones'):
    """The arguments of the dense definitions for place ``s`` of the stack ``K + C``.

    The definitions take a frame ``(D, U, L, R)`` and the centers of its base point; a T3 with cores ``(B, G)`` is the frame ``(B, G, G, G)`` with
    the centers ``(B, G)``. They take ``c`` as ``w_tilde``, with every jet axis turned round."""
    e = s[len(s) - len(x.stack_shape):]
    B, G = ref.real_blocks(x, masks, e)
    _, mr = ref.element_masks(x, masks, e)
    if kind == 'entries':
        vectors, samples = tuple(sample), sample.ndim - 1
    else:
        vectors, samples = [w[..., :N_i] for w, N_i in zip(sample.array, x.shape)], sample.array.ndim - 2 - len(order)

    def flipped(c_i):
        c_i = c_i[(slice(None, None, -1),) * len(order) + (slice(None),) * samples + e]
        if isinstance(left, str) and left == 'open':
            c_i = np.compress(mr[0], c_i, axis=len(order) + samples)
        return np.compress(mr[-1], c_i, axis=-1) if isinstance(right, str) and right == 'open' else c_i

    w_tilde = [flipped(c_i[..., :N_i]) for c_i, N_i in zip(c.array, x.shape)] if kind == 'probe' else flipped(c)
    return (kind, (B, G, G, G), vectors), dict(order=order, centers=(B, G), core_directions=element(v, masks, s), w_tilde=w_tilde,
                                               incoming_left=at(left, e, mr[0]), incoming_right=at(right, e, mr[-1]))


def assert_is_hessian(Hv, kind, x, sample, c, v, masks, order=(), left='ones', right='ones'):
    """``Hv`` has the stack ``K + C`` of ``v`` and is, at the real slots of the ``places`` of it, the Hessian of ``<c, z>`` applied to ``v``, by the dense
    definition ``Kp``."""
    assert (Hv.shape, Hv.stack_shape) == (v.shape, v.stack_shape), 'the shape %s and the stack %s' % (Hv.shape, Hv.stack_shape)
    for s in places(v.stack_shape):
        args, options = arguments(kind, x, sample, c, v, masks, s, order, left, right)
        assert_blocks_close(element(Hv, masks, s), sampling_definitions.Kp(*args, **options))


def assert_blocks_close(actual, expected):
    """The Tucker blocks and the TT blocks of two covectors agree. A block may be zero, or empty, where an edge has rank 0."""
    for A_i, E_i in zip(sum(map(list, actual), []), sum(map(list, expected), [])):
        assert_close(A_i, E_i, scale=max(1.0, np.abs(E_i).max(initial=0.0)))


def for_sample(Hv, w):
    """The covectors of sample ``w``, from the stack ``W + K + C`` that ``sum_over_samples=False`` gives."""
    return ut3.UT3CorewiseCotangentSupercores(tuple(A[(slice(None),) + w] for A in Hv.coordinates), Hv.shape)


def zero_but_at(array, w, axis):
    """``array`` with zeros at every sample but ``w``, where ``axis`` is the first sample axis. With this for ``c``, the sum over the samples is the term
    of sample ``w``."""
    place, out = (slice(None),) * axis + w, np.zeros_like(array)
    out[place] = array[place]
    return out


def cut_in_three(rng, kind, order=(), K=()):
    """A stack of T3s of four modes with samples, ``c`` and vectors ``v``; the same for its two middle modes alone; and what the two outer modes send to
    those. Returns the arguments of the whole, those of the middle, and the two messages.

    The middle cores meet the outer modes only at the two cut bonds, so ``<c, z>``, as a function of the middle cores, and its derivative along ``v``
    depend on an outer mode only through four vectors over its bond, polynomials in the jet variables. These are the parts of a message: the outer mode
    contracted with its sample (``plain``), the derivative of that along ``v`` (``dot``), and for a probe the same two with the outer mode's ``c`` in
    place of its sample (``tilde``, ``tilde_dot``). They are the sampling variables ``mu`` and ``nu_L`` of the dense definitions, computed at the
    ``places`` that are compared. Every other number holds junk: other places, slots that are not real, and the parts that ``apply`` and ``entries`` do
    not read."""
    x, masks = ref.random_t3(rng, shape=(4, 3, 5, 2), stack=(3,))
    v = ref.random_corewise_vector(rng, x, masks, K)
    F, W = tuple(n + 1 for n in order), (5,)
    sample = random_index(rng, x, W) if kind == 'entries' else ref.random_vectors(rng, x.shape, x.N, F + W)
    c = ref.random_vectors(rng, x.shape, x.N, F + W + (3,)) if kind == 'probe' else rng.standard_normal(F + W + (3,))

    messages = []
    for variable, site, bond in [('mu', 1, 1), ('nu_L', 2, 3)]:                      # what arrives at mode 1 from the left, at mode 2 from the right
        parts = {part: 1e3 * rng.standard_normal(F + W + stack + (3, x.r)) for part, stack in dict(plain=(), dot=K, tilde=(), tilde_dot=K).items()}
        for s in places(K + (3,)):
            args, options = arguments(kind, x, sample, c, v, masks, s, order)
            for part, array in parts.items():
                if kind == 'probe' or part in ('plain', 'dot'):
                    name = variable if part == 'plain' else variable + '_' + part
                    at_s = s if part in ('dot', 'tilde_dot') else s[-1:]
                    array[(...,) + at_s + (masks.tt_edge_mask[(bond,) + s[-1:]],)] = getattr(sampling_definitions, name)(*args, site, **options)
        messages.append(BoundaryMessage(**parts))

    def middle(a):
        return ut3.PackedVectors(a.array[1:3], x.shape[1:3])

    x_middle = ut3.UT3Supercores(x.tucker_supercore[1:3], x.tt_supercore[1:3], x.shape[1:3])
    v_middle = ut3.UT3CorewiseTangentSupercores(tuple(A[1:3] for A in v.coordinates), x.shape[1:3])
    masks_middle = ut3.UT3Masks(masks.tucker_edge_mask[1:3], masks.tt_edge_mask[1:4])
    return ((x, sample, c, v, masks),
            (x_middle, sample[1:3] if kind == 'entries' else middle(sample), middle(c) if kind == 'probe' else c, v_middle, masks_middle), messages)


def assert_is_middle_of_hessian(Hv, kind, x, sample, c, v, masks, order=()):
    """``Hv``, of the two middle modes, is the middle part of the Hessian of the whole T3 of four modes applied to ``v``."""
    middle = ut3.UT3Masks(masks.tucker_edge_mask[1:3], masks.tt_edge_mask[1:4])
    for s in places(v.stack_shape):
        args, options = arguments(kind, x, sample, c, v, masks, s, order)
        V, H = sampling_definitions.Kp(*args, **options)
        for actual, expected in zip(element(Hv, middle, s), (V[1:3], H[1:3])):
            for A_i, E_i in zip(actual, expected):
                assert_close(A_i, E_i)


def misfits(kind):
    """A T3 with a stack ``(2,)``, three samples, ``c``, one vector at each T3 and masks, which fit; and changes of them, each wrong in one respect, with
    the error and the name each is refused with."""
    rng = np.random.default_rng(0)
    x, masks = ref.random_t3(rng, stack=(2,))
    v = ref.random_corewise_vector(rng, x, masks)
    ww = ref.random_vectors(rng, x.shape, x.N, (3,))
    c = ref.random_vectors(rng, x.shape, x.N, (3, 2)) if kind == 'probe' else np.ones((3, 2))
    dB, dG = v.coordinates
    other_sizes = x.shape[:-1] + (x.shape[-1] - 1,)
    vector, r = ut3.UT3CorewiseTangentSupercores, x.r
    no_stack, other_n, other_r = (ref.random_t3(rng, x.shape, stack, n, r_)[1] for stack, n, r_ in [((), x.n, r), ((2,), x.n + 1, r), ((2,), x.n, r + 1)])

    changes = [
        ('a covector for v',        dict(v=ut3.UT3CorewiseCotangentSupercores((dB, dG), x.shape)),      TypeError, 'v'),
        ('v of other mode sizes',   dict(v=vector((dB, dG), other_sizes)),                              ValueError, 'v'),
        ('v of another width',      dict(v=vector((dB[:, :, :3], dG[:, :, :, :3]), x.shape)),           ValueError, 'v'),
        ('v without the stack',     dict(v=vector((dB[:, 0], dG[:, 0]), x.shape)),                      ValueError, 'v'),
        ('masks without a stack',   dict(masks=no_stack),                                               ValueError, 'masks'),
        ('masks of another n',      dict(masks=other_n),                                                ValueError, 'masks'),
        ('masks of another r',      dict(masks=other_r),                                                ValueError, 'masks'),
        ('left vector too short',   dict(incoming_left=np.ones(r - 1)),                                 ValueError, 'incoming_left'),
        ('right vector too short',  dict(incoming_right=np.ones(r - 1)),                                ValueError, 'incoming_right'),
        ('left vectors without W',  dict(incoming_left=np.ones((2, r))),                                ValueError, 'incoming_left'),
        ('right vectors without C', dict(incoming_right=np.ones((3, r))),                               ValueError, 'incoming_right'),
    ]
    good = np.ones((3, 2, r))
    for side in ('incoming_left', 'incoming_right'):
        for part in ('plain', 'dot', 'tilde', 'tilde_dot') if kind == 'probe' else ('plain', 'dot'):
            parts = {**dict(plain=good, dot=good, tilde=good, tilde_dot=good), part: good[:1]}
            changes.append(('%s of one sample, %s' % (part, side), {side: BoundaryMessage(**parts)}, ValueError, side))
    if kind == 'probe':
        changes += [
            ('c for other samples',     dict(c=ut3.PackedVectors(c.array[:, :2], x.shape)),             ValueError, 'c'),
            ('c for a stack K',         dict(c=ut3.PackedVectors(np.ones((3, 3, 4, 2, x.N)), x.shape)), ValueError, 'c'),
            ('c of other mode sizes',   dict(c=ut3.PackedVectors(c.array, other_sizes)),                ValueError, 'c'),
            ('c not packed',            dict(c=list(c.unpack())),                                       TypeError, 'c'),
            ('an open right leg, which is a limitation', dict(incoming_right='open'),                   TypeError, 'incoming_right'),
        ]
    else:
        changes += [
            ('c for other samples',     dict(c=c[:2]),                                                  ValueError, 'c'),
            ('c for a stack K',         dict(c=np.ones((3, 4, 2))),                                     ValueError, 'c'),
            ('c without an open leg',   dict(incoming_left='open'),                                     ValueError, 'c'),
        ]
    if kind != 'entries':
        c_jets = ref.random_vectors(rng, x.shape, x.N, (2, 3, 2)) if kind == 'probe' else np.ones((2, 3, 2))
        changes += [
            ('ww of other mode sizes',  dict(ww=ut3.PackedVectors(ww.array, other_sizes)),              ValueError, 'ww'),
            ('ww not packed',           dict(ww=list(ww.unpack())),                                     TypeError, 'ww'),
            ('order not a tuple',       dict(order=1),                                                  TypeError, '^%s_corewise_hessian: order' % kind),
            ('jets with no slots',      dict(ww=ut3.PackedVectors(np.ones((x.d, 0, 3, x.N)), x.shape), order=(1,), c=c_jets), ValueError, '^%s_corewise_hessian: ww' % kind),
        ]
    else:
        changes += [
            ('a coordinate N_i',        dict(index=np.array([[0, 0, 0], [0, 0, 0], [0, x.shape[2], 0]])),      IndexError, '^entries_corewise_hessian: index'),
            ('a coordinate -N_i - 1',   dict(index=np.array([[0, 0, 0], [0, -x.shape[1] - 1, 0], [0, 0, 0]])), IndexError, '^entries_corewise_hessian: index'),
            ('an index without a mode', dict(index=np.zeros((2, 3), dtype=int)),                        ValueError, 'index'),
        ]
    sample = dict(index=np.zeros((3, 3), dtype=int)) if kind == 'entries' else dict(ww=ww)
    return dict(x=x, c=c, v=v, masks=masks, **sample), changes


class TestEntriesCorewiseHessian(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def draw(self, x, masks, K, W, legs=()):
        """Samples, ``c`` and vectors ``v``. ``legs``: the axes of the open legs."""
        return random_index(self.rng, x, W), self.rng.standard_normal(W + x.stack_shape + legs), ref.random_corewise_vector(self.rng, x, masks, K)

    def test_definition(self):
        """H v for phi = sum_w c_w T[i_w], a covector for each vector and each T3. With eight samples some rows of the tensor are sampled twice."""
        for name, (options, K, W) in INPUTS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, **options)
                index, c, v = self.draw(x, masks, K, W)
                Hv = ut3.entries_corewise_hessian(x, index, c, v, masks)
                self.assertIsInstance(Hv, ut3.UT3CorewiseCotangentSupercores)
                assert_is_hessian(Hv, 'entries', x, index, c, v, masks)

    def test_boundary_vectors(self):
        """Each leg is closed with one vector, or with one for each sample and stack element, which stays as the cores move."""
        for case, (shape, C, K, W) in CLOSED.items():
            x, masks = ref.random_t3(self.rng, shape, C)
            index, c, v = self.draw(x, masks, K, W)
            (a, b), (a_WC, b_WC) = (self.rng.standard_normal((2,) + stack + (x.r,)) for stack in ((), W + C))
            for name, left, right in [('one vector', a, b), ('a vector for each', a_WC, b_WC)]:
                with self.subTest(case, closed_with=name):
                    Hv = ut3.entries_corewise_hessian(x, index, c, v, masks, incoming_left=left, incoming_right=right)
                    assert_is_hessian(Hv, 'entries', x, index, c, v, masks, (), left, right)

    def test_open_legs(self):
        """An open leg is an axis of the entries and of c, at the end, the left one first; <c, z> sums over its real slots."""
        x, masks = ref.random_t3(self.rng, (4, 6), (4,))
        b_WC = self.rng.standard_normal((5, 4, x.r))
        for left, right in [('open', b_WC), (b_WC, 'open'), ('open', 'open')]:
            open_legs = [side for side, leg in [('left', left), ('right', right)] if isinstance(leg, str)]
            with self.subTest(open=' and '.join(open_legs)):
                index, c, v = self.draw(x, masks, (3,), (5,), (x.r,) * len(open_legs))
                Hv = ut3.entries_corewise_hessian(x, index, c, v, masks, incoming_left=left, incoming_right=right)
                assert_is_hessian(Hv, 'entries', x, index, c, v, masks, (), left, right)

    def test_one_for_each_sample(self):
        """sum_over_samples=False: the term of each sample, with the sample stack in front, W + K + C."""
        x, masks = ref.random_t3(self.rng, stack=(4,))
        a_WC, b_WC = self.rng.standard_normal((2, 5, 4, x.r))
        for name, W, K, left, right, legs in [
            ('a vector for each', (5,), (3,), a_WC, b_WC, ()),
            ('both open', (3, 5), (), 'open', 'open', (x.r, x.r)),
            ('one sample', (), (3,), 'ones', 'ones', ()),
        ]:
            with self.subTest(legs=name):
                index, c, v = self.draw(x, masks, K, W, legs)
                Hv = ut3.entries_corewise_hessian(x, index, c, v, masks, sum_over_samples=False, incoming_left=left, incoming_right=right)
                self.assertEqual(Hv.stack_shape, W + K + (4,))
                for w in places(W):
                    assert_is_hessian(for_sample(Hv, w), 'entries', x, index, zero_but_at(c, w, 0), v, masks, (), left, right)

    def test_messages(self):
        """A chain cut in three: the middle piece, given what the outer two send, has the middle part of the Hessian of the whole. With
        sum_over_samples=False the covectors of the samples add up to it."""
        whole, middle, (left, right) = cut_in_three(self.rng, 'entries', (), (4,))
        Hv, each = (ut3.entries_corewise_hessian(*middle, sum_over_samples=summed, incoming_left=left, incoming_right=right)
                    for summed in (True, False))
        total = ut3.UT3CorewiseCotangentSupercores(tuple(A.sum(axis=1) for A in each.coordinates), each.shape)
        for name, of_middle in [('summed', Hv), ('one for each sample', total)]:
            with self.subTest(name):
                assert_is_middle_of_hessian(of_middle, 'entries', *whole)

    def test_part_left_out_of_a_message_is_zero(self):
        """A message without one of its parts has the result of the message with zeros there."""
        x, masks = ref.random_t3(self.rng, (4, 6))
        index, c, v = self.draw(x, masks, (), (5,))
        for side in ('incoming_left', 'incoming_right'):
            parts = {part: self.rng.standard_normal((5, x.r)) for part in ('plain', 'dot')}
            for part in parts:
                with self.subTest(side, part=part):
                    without, zeros = {**parts, part: None}, {**parts, part: np.zeros_like(parts[part])}
                    actual, expected = (ut3.entries_corewise_hessian(x, index, c, v, masks, **{side: BoundaryMessage(**given)})
                                        for given in (without, zeros))
                    assert_blocks_close(element(actual, masks, ()), element(expected, masks, ()))

    def test_without_masks_every_slot_is_real(self):
        """masks=None: the Hessian in the whole supercores."""
        x, masks = ref.random_t3(self.rng, (4, 6), junk=1.0)
        index, c, _ = self.draw(x, masks, (), (4,))
        v = ref.random_corewise_vector(self.rng, x, masks, junk=1.0)     # every slot counts here, and Kp loses digits where v is far larger than x
        assert_is_hessian(ut3.entries_corewise_hessian(x, index, c, v, None), 'entries', x, index, c, v, None)

    def test_refuses_what_does_not_fit(self):
        """Samples, c, v, masks and boundary vectors of another kind or shape than the T3 and the samples ask for."""
        good, changes = misfits('entries')
        ut3.entries_corewise_hessian(**good)
        for name, change, error, named in changes:
            with self.subTest(name), self.assertRaisesRegex(error, r'\b%s\b' % named):
                ut3.entries_corewise_hessian(**{**good, **change})


class TestApplyCorewiseHessian(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def draw(self, x, masks, K, W, F_in=(), F=(), legs=()):
        """Samples, ``c`` and vectors ``v``. ``F_in``: the jet sizes stored; ``F``: those returned; ``legs``: the axes of the open legs."""
        return (ref.random_vectors(self.rng, x.shape, x.N, F_in + W), self.rng.standard_normal(F + W + x.stack_shape + legs),
                ref.random_corewise_vector(self.rng, x, masks, K))

    def test_definition(self):
        """H v for phi = sum_w c_w T(w_0, ..., w_{d-1}), a covector for each vector and each T3."""
        for name, (options, K, W) in INPUTS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, **options)
                ww, c, v = self.draw(x, masks, K, W)
                Hv = ut3.apply_corewise_hessian(x, ww, c, v, masks)
                self.assertIsInstance(Hv, ut3.UT3CorewiseCotangentSupercores)
                assert_is_hessian(Hv, 'apply', x, ww, c, v, masks)

    def test_jets(self):
        """With z the Taylor coefficients of T(w_0(s), ..., w_{d-1}(s)): <c, z> sums over them too, c in the order of z."""
        for name, (order, F_in, C, K, W) in JETS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, (4, 6), C)
                ww, c, v = self.draw(x, masks, K, W, F_in, tuple(n + 1 for n in order))
                assert_is_hessian(ut3.apply_corewise_hessian(x, ww, c, v, masks, order=order), 'apply', x, ww, c, v, masks, order)

    def test_boundary_vectors(self):
        """Each leg is closed with one vector, or with one for each sample and stack element, which stays as the cores move and is the same at every s."""
        for order, (case, (shape, C, K, W)) in product([(), (1,)], CLOSED.items()):
            F = tuple(n + 1 for n in order)
            x, masks = ref.random_t3(self.rng, shape, C)
            ww, c, v = self.draw(x, masks, K, W, F, F)
            (a, b), (a_WC, b_WC) = (self.rng.standard_normal((2,) + stack + (x.r,)) for stack in ((), W + C))
            for name, left, right in [('one vector', a, b), ('a vector for each', a_WC, b_WC)]:
                with self.subTest(case, order=order, closed_with=name):
                    Hv = ut3.apply_corewise_hessian(x, ww, c, v, masks, order=order, incoming_left=left, incoming_right=right)
                    assert_is_hessian(Hv, 'apply', x, ww, c, v, masks, order, left, right)

    def test_open_legs(self):
        """An open leg is an axis of the values and of c, at the end, the left one first; <c, z> sums over its real slots."""
        x, masks = ref.random_t3(self.rng, (4, 6), (4,))
        b_WC = self.rng.standard_normal((5, 4, x.r))
        for order, (left, right) in product([(), (1,)], [('open', b_WC), (b_WC, 'open'), ('open', 'open')]):
            F = tuple(n + 1 for n in order)
            open_legs = [side for side, leg in [('left', left), ('right', right)] if isinstance(leg, str)]
            with self.subTest(order=order, open=' and '.join(open_legs)):
                ww, c, v = self.draw(x, masks, (3,), (5,), F, F, (x.r,) * len(open_legs))
                Hv = ut3.apply_corewise_hessian(x, ww, c, v, masks, order=order, incoming_left=left, incoming_right=right)
                assert_is_hessian(Hv, 'apply', x, ww, c, v, masks, order, left, right)

    def test_one_for_each_sample(self):
        """sum_over_samples=False: the term of each sample, with the sample stack in front, W + K + C."""
        x, masks = ref.random_t3(self.rng, stack=(4,))
        a_WC, b_WC = self.rng.standard_normal((2, 5, 4, x.r))
        for order, (name, W, K, left, right, legs) in product([(), (1,)], [
            ('a vector for each', (5,), (3,), a_WC, b_WC, ()),
            ('both open', (3, 5), (), 'open', 'open', (x.r, x.r)),
            ('one sample', (), (3,), 'ones', 'ones', ()),
        ]):
            with self.subTest(legs=name, order=order):
                F = tuple(n + 1 for n in order)
                ww, c, v = self.draw(x, masks, K, W, F, F, legs)
                Hv = ut3.apply_corewise_hessian(x, ww, c, v, masks, order=order, sum_over_samples=False, incoming_left=left, incoming_right=right)
                self.assertEqual(Hv.stack_shape, W + K + (4,))
                for w in places(W):
                    assert_is_hessian(for_sample(Hv, w), 'apply', x, ww, zero_but_at(c, w, len(order)), v, masks, order, left, right)

    def test_messages(self):
        """A chain cut in three: the middle piece, given what the outer two send, has the middle part of the Hessian of the whole. With
        sum_over_samples=False the covectors of the samples add up to it."""
        for order in [(), (1,)]:
            whole, middle, (left, right) = cut_in_three(self.rng, 'apply', order, (4,))
            Hv, each = (ut3.apply_corewise_hessian(*middle, order=order, sum_over_samples=summed, incoming_left=left, incoming_right=right)
                        for summed in (True, False))
            total = ut3.UT3CorewiseCotangentSupercores(tuple(A.sum(axis=1) for A in each.coordinates), each.shape)
            for name, of_middle in [('summed', Hv), ('one for each sample', total)]:
                with self.subTest(name, order=order):
                    assert_is_middle_of_hessian(of_middle, 'apply', *whole, order)

    def test_part_left_out_of_a_message_is_zero(self):
        """A message without one of its parts has the result of the message with zeros there."""
        x, masks = ref.random_t3(self.rng, (4, 6))
        ww, c, v = self.draw(x, masks, (), (5,), (2,), (2,))
        for side in ('incoming_left', 'incoming_right'):
            parts = {part: self.rng.standard_normal((2, 5, x.r)) for part in ('plain', 'dot')}
            for part in parts:
                with self.subTest(side, part=part):
                    without, zeros = {**parts, part: None}, {**parts, part: np.zeros_like(parts[part])}
                    actual, expected = (ut3.apply_corewise_hessian(x, ww, c, v, masks, order=(1,), **{side: BoundaryMessage(**given)})
                                        for given in (without, zeros))
                    assert_blocks_close(element(actual, masks, ()), element(expected, masks, ()))

    def test_without_masks_every_slot_is_real(self):
        """masks=None: the Hessian in the whole supercores."""
        x, masks = ref.random_t3(self.rng, (4, 6), junk=1.0)
        ww, c, _ = self.draw(x, masks, (), (4,))
        v = ref.random_corewise_vector(self.rng, x, masks, junk=1.0)     # every slot counts here, and Kp loses digits where v is far larger than x
        assert_is_hessian(ut3.apply_corewise_hessian(x, ww, c, v, None), 'apply', x, ww, c, v, None)

    def test_refuses_what_does_not_fit(self):
        """Samples, c, v, masks and boundary vectors of another kind or shape than the T3 and the samples ask for."""
        good, changes = misfits('apply')
        ut3.apply_corewise_hessian(**good)
        for name, change, error, named in changes:
            with self.subTest(name), self.assertRaisesRegex(error, r'\b%s\b' % named):
                ut3.apply_corewise_hessian(**{**good, **change})


class TestProbeCorewiseHessian(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def draw(self, x, masks, K, W, F_in=(), F=(), legs=()):
        """Samples, ``c`` and vectors ``v``. ``F_in``: the jet sizes stored; ``F``: those returned; ``legs``: the axis of the left leg where it is open."""
        return (ref.random_vectors(self.rng, x.shape, x.N, F_in + W), ref.random_vectors(self.rng, x.shape, x.N, F + W + x.stack_shape + legs),
                ref.random_corewise_vector(self.rng, x, masks, K))

    def test_definition(self):
        """H v for phi = sum_w sum_i c_wi . T(w_0, ..., w_{i-1}, . , w_{i+1}, ..., w_{d-1}), a covector for each vector and each T3."""
        for name, (options, K, W) in INPUTS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, **options)
                ww, c, v = self.draw(x, masks, K, W)
                Hv = ut3.probe_corewise_hessian(x, ww, c, v, masks)
                self.assertIsInstance(Hv, ut3.UT3CorewiseCotangentSupercores)
                assert_is_hessian(Hv, 'probe', x, ww, c, v, masks)

    def test_jets(self):
        """With z the Taylor coefficients of each probe: <c, z> sums over them too, c in the order of z."""
        for name, (order, F_in, C, K, W) in JETS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, (4, 6), C)
                ww, c, v = self.draw(x, masks, K, W, F_in, tuple(n + 1 for n in order))
                assert_is_hessian(ut3.probe_corewise_hessian(x, ww, c, v, masks, order=order), 'probe', x, ww, c, v, masks, order)

    def test_boundary_vectors(self):
        """Each leg is closed with one vector, or with one for each sample and stack element, which stays as the cores move and is the same at every s."""
        for order, (case, (shape, C, K, W)) in product([(), (1,)], CLOSED.items()):
            F = tuple(n + 1 for n in order)
            x, masks = ref.random_t3(self.rng, shape, C)
            ww, c, v = self.draw(x, masks, K, W, F, F)
            (a, b), (a_WC, b_WC) = (self.rng.standard_normal((2,) + stack + (x.r,)) for stack in ((), W + C))
            for name, left, right in [('one vector', a, b), ('a vector for each', a_WC, b_WC)]:
                with self.subTest(case, order=order, closed_with=name):
                    Hv = ut3.probe_corewise_hessian(x, ww, c, v, masks, order=order, incoming_left=left, incoming_right=right)
                    assert_is_hessian(Hv, 'probe', x, ww, c, v, masks, order, left, right)

    def test_open_left_leg(self):
        """An open left leg is an axis of the probes and of c, before the mode; <c, z> sums over its real slots."""
        x, masks = ref.random_t3(self.rng, (4, 6), (4,))
        b_WC = self.rng.standard_normal((5, 4, x.r))
        for order, F in [((), ()), ((1,), (2,))]:
            with self.subTest(order=order):
                ww, c, v = self.draw(x, masks, (3,), (5,), F, F, (x.r,))
                Hv = ut3.probe_corewise_hessian(x, ww, c, v, masks, order=order, incoming_left='open', incoming_right=b_WC)
                assert_is_hessian(Hv, 'probe', x, ww, c, v, masks, order, 'open', b_WC)

    def test_one_for_each_sample(self):
        """sum_over_samples=False: the term of each sample, with the sample stack in front, W + K + C."""
        x, masks = ref.random_t3(self.rng, stack=(4,))
        a_WC, b_WC = self.rng.standard_normal((2, 5, 4, x.r))
        for order, (name, W, K, left, right, legs) in product([(), (1,)], [
            ('a vector for each', (5,), (3,), a_WC, b_WC, ()),
            ('left open', (3, 5), (), 'open', 'ones', (x.r,)),
            ('one sample', (), (3,), 'ones', 'ones', ()),
        ]):
            with self.subTest(legs=name, order=order):
                F = tuple(n + 1 for n in order)
                ww, c, v = self.draw(x, masks, K, W, F, F, legs)
                Hv = ut3.probe_corewise_hessian(x, ww, c, v, masks, order=order, sum_over_samples=False, incoming_left=left, incoming_right=right)
                self.assertEqual(Hv.stack_shape, W + K + (4,))
                for w in places(W):
                    c_w = ut3.PackedVectors(zero_but_at(c.array, w, 1 + len(order)), x.shape)
                    assert_is_hessian(for_sample(Hv, w), 'probe', x, ww, c_w, v, masks, order, left, right)

    def test_messages(self):
        """A chain cut in three: the middle piece, given what the outer two send, has the middle part of the Hessian of the whole. With
        sum_over_samples=False the covectors of the samples add up to it."""
        for order in [(), (1,)]:
            whole, middle, (left, right) = cut_in_three(self.rng, 'probe', order, (4,))
            Hv, each = (ut3.probe_corewise_hessian(*middle, order=order, sum_over_samples=summed, incoming_left=left, incoming_right=right)
                        for summed in (True, False))
            total = ut3.UT3CorewiseCotangentSupercores(tuple(A.sum(axis=1) for A in each.coordinates), each.shape)
            for name, of_middle in [('summed', Hv), ('one for each sample', total)]:
                with self.subTest(name, order=order):
                    assert_is_middle_of_hessian(of_middle, 'probe', *whole, order)

    def test_part_left_out_of_a_message_is_zero(self):
        """A message without one of its parts has the result of the message with zeros there."""
        x, masks = ref.random_t3(self.rng, (4, 6))
        ww, c, v = self.draw(x, masks, (), (5,), (2,), (2,))
        for side in ('incoming_left', 'incoming_right'):
            parts = {part: self.rng.standard_normal((2, 5, x.r)) for part in ('plain', 'dot', 'tilde', 'tilde_dot')}
            for part in parts:
                with self.subTest(side, part=part):
                    without, zeros = {**parts, part: None}, {**parts, part: np.zeros_like(parts[part])}
                    actual, expected = (ut3.probe_corewise_hessian(x, ww, c, v, masks, order=(1,), **{side: BoundaryMessage(**given)})
                                        for given in (without, zeros))
                    assert_blocks_close(element(actual, masks, ()), element(expected, masks, ()))

    def test_without_masks_every_slot_is_real(self):
        """masks=None: the Hessian in the whole supercores, within the mode sizes."""
        x, masks = ref.random_t3(self.rng, (4, 6), junk=1.0)
        ww, c, _ = self.draw(x, masks, (), (4,))
        v = ref.random_corewise_vector(self.rng, x, masks, junk=1.0)     # every slot counts here, and Kp loses digits where v is far larger than x
        assert_is_hessian(ut3.probe_corewise_hessian(x, ww, c, v, None), 'probe', x, ww, c, v, None)

    def test_refuses_what_does_not_fit(self):
        """Samples, c, v, masks and boundary vectors of another kind or shape than the T3 and the samples ask for."""
        good, changes = misfits('probe')
        ut3.probe_corewise_hessian(**good)
        for name, change, error, named in changes:
            with self.subTest(name), self.assertRaisesRegex(error, r'\b%s\b' % named):
                ut3.probe_corewise_hessian(**{**good, **change})


if __name__ == '__main__':
    unittest.main()
