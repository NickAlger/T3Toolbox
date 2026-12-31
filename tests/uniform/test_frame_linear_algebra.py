# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Linear algebra on the coordinates of vectors and covectors at one uniform frame.

A vector, or a covector, is a frame and coordinates ``(V, H)`` in its slots. The functions here leave the frame as it is and act on the coordinates, for
each element of a stack ``K + C``: a stack ``K`` of vectors at each frame of a stack ``C``.

- ``zeros``, ``v * s``, ``v / s``, ``-v``, ``tangent_add`` and ``cotangent_add`` act entry by entry; ``tangent_unit`` is a vector of the standard basis;
- ``tangent_coordinate_dot``, ``cotangent_coordinate_dot`` and ``tangent_coordinate_norm`` are the dot product and the norm of the real entries;
- ``p.as_tangent()`` is the point ``p`` as a vector at its own frame: its tensor is that of ``L[0], ..., L[d-2], Hc[d-1]`` over the ``D``, and it is gauged.

The tensor of a vector is linear in the coordinates, so what the first group does to them it does to the tensors.
"""
import importlib.util
import unittest

import numpy as np

import t3toolbox.safety as safety
import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close

HAS_JAX = importlib.util.find_spec('jax') is not None
POINT = ut3.UT3BasePointSupercores
VECTOR, COVECTOR = CLASSES = (ut3.UT3TangentSupercores, ut3.UT3CotangentSupercores)

INPUTS = {                                        # the frame, and the stack K of vectors there
    'no stack':                               (dict(), ()),
    'two axes of vectors at one frame':       (dict(), (4, 2)),
    'a vector at each frame of two axes':     (dict(stack=(2, 3)), ()),
    'vectors at each frame':                  (dict(stack=(2, 3)), (4,)),
    'as many vectors as frames, one mode':    (dict(shape=(4,), N=6, stack=(2,)), (2,)),
    'legs of rank 0, and of the width':       (dict(stack=(2,), legs=(np.array([0, 5]), np.array([0, 6]))), ()),
    'down ranks above the modes':             (dict(shape=(2, 3, 6), stack=(2, 3), nD=7), (4,)),
}


def all_real(frame):
    """What ``None`` for the masks of ``frame`` means, as masks."""
    d, C = frame.d, frame.stack_shape
    return ut3.UT3FrameMasks(*(np.ones((edges,) + C + (width,), dtype=bool)
                               for edges, width in ((d, frame.nD), (d, frame.nU), (d + 1, frame.rL), (d + 1, frame.rR))))


def real_part(v, masks):
    """``V`` and ``H`` with zeros wherever a slot is not real."""
    real = ref.coordinate_real_slots(v.shape, v.frame.N, masks, v.tangent_stack_shape)
    return [np.where(r, A, 0.0) for r, A in zip(real, v.coordinates)]


def dots(a, b):
    """The dot product of two pairs ``(V, H)`` for each element of the stack, which stands after the mode axis."""
    return np.einsum('i...jo,i...jo->...', a[0], b[0]) + np.einsum('i...ajb,i...ajb->...', a[1], b[1])


def entries(frame, masks):
    """Every entry of the padded ``V`` and ``H``, as ``tangent_unit`` counts them, and whether it is real, for each element of the stack."""
    for use_tt, real in zip((False, True), ref.coordinate_real_slots(frame.shape, frame.N, masks)):
        for i, *within in np.ndindex(real.shape[:1] + real.shape[1 + len(frame.stack_shape):]):
            yield (use_tt, i, within), real[(i, ..., *within)]


def assert_at(v, frame, masks):
    """``v`` is at ``frame``: the real slots of the four cores are equal."""
    assert v.shape == frame.shape, (v.shape, frame.shape)
    for A, B, real in zip(v.frame.supercores, frame.supercores, ref.frame_real_slots(frame.shape, frame.N, masks)):
        assert_close(np.where(real, A, 0.0), np.where(real, B, 0.0))


class TestZeros(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def assert_zero(self, zero, cls, K, frame, masks):
        self.assertIs(type(zero), cls)
        self.assertEqual(zero.tangent_stack_shape, K)
        assert_at(zero, frame, masks)
        for A in real_part(zero, masks):
            assert_close(A, np.zeros(A.shape), scale=1.0)

    def test_zeros(self):
        """Zero at the frame, or a stack K of zeros at each frame."""
        for name, (options, K) in INPUTS.items():
            frame, masks = ref.random_frame(self.rng, **options)
            for cls in CLASSES:
                with self.subTest(name, cls=cls.__name__):
                    self.assert_zero(cls.zeros(frame, K), cls, K, frame, masks)
                    self.assert_zero(cls.zeros(frame), cls, (), frame, masks)

    def test_zeros_like(self):
        """Zero at the frame of a vector or a covector, with its stack K; the class is the one asked for."""
        for name, (options, K) in INPUTS.items():
            frame, masks = ref.random_frame(self.rng, **options)
            for cls in CLASSES:
                for other in CLASSES:
                    with self.subTest(name, cls=cls.__name__, like=other.__name__):
                        self.assert_zero(cls.zeros_like(ref.random_tangent(self.rng, frame, masks, K, cls=other)), cls, K, frame, masks)

    def test_refuses_what_is_no_frame(self):
        """``zeros`` takes a frame, and not a vector or a point there."""
        frame, masks = ref.random_frame(self.rng)
        for cls in CLASSES:
            for other in (VECTOR, POINT):
                with self.subTest(cls=cls.__name__, given=other.__name__), self.assertRaisesRegex(TypeError, 'zeros'):
                    cls.zeros(ref.random_tangent(self.rng, frame, masks, cls=other))

    def test_zeros_like_refuses_what_is_no_vector(self):
        """``zeros_like`` takes a vector or a covector, and not a point or a frame."""
        frame, masks = ref.random_frame(self.rng)
        for cls in CLASSES:
            for name, other in [('a point', ref.random_tangent(self.rng, frame, masks, cls=POINT)), ('a frame', frame)]:
                with self.subTest(name, cls=cls.__name__), self.assertRaisesRegex(TypeError, cls.__name__ + '.zeros_like'):
                    cls.zeros_like(other)

    @unittest.skipUnless(HAS_JAX, 'needs jax')
    def test_at_a_frame_on_jax(self):
        """They are on jax."""
        frame = ref.random_frame(self.rng)[0].to_jax()
        for cls in CLASSES:
            with self.subTest(cls=cls.__name__):
                for zero in (cls.zeros(frame), cls.zeros_like(cls.zeros(frame))):
                    self.assertNotIn(np.ndarray, [type(A) for A in zero.coordinates])


class TestMultiples(unittest.TestCase):
    """``v * s``, ``s * v``, ``v / s`` and ``-v``."""

    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """Entry by entry, at the same frame; the result is of the class of ``v``."""
        s = -2.5
        for name, (options, K) in INPUTS.items():
            frame, masks = ref.random_frame(self.rng, **options)
            for cls in CLASSES:
                v = ref.random_tangent(self.rng, frame, masks, K, cls=cls)
                for op, w, factor in [('v * s', v * s, s), ('s * v', s * v, s), ('v / s', v / s, 1 / s), ('-v', -v, -1.0)]:
                    with self.subTest(name, op=op, cls=cls.__name__):
                        self.assertIs(type(w), cls)
                        assert_at(w, frame, masks)
                        for A, B in zip(real_part(w, masks), real_part(v, masks)):
                            assert_close(A, factor * B)

    def test_one_number_for_each_vector(self):
        """``s[c] T_c`` and ``T_c / s[c]`` for the tensor ``T_c`` of each element ``c`` of the stack K + C, and the same of the entries of a covector."""
        for name, (options, K) in INPUTS.items():
            frame, masks = ref.random_frame(self.rng, **options)
            for cls in CLASSES:
                v = ref.random_tangent(self.rng, frame, masks, K, cls=cls)
                s = np.array(self.rng.choice([-1.0, 1.0], v.stack_shape) * self.rng.uniform(0.5, 2.0, v.stack_shape))
                for op, w, factor in [('v * s', v * s, s), ('s * v', s * v, s), ('v / s', v / s, 1 / s)]:
                    with self.subTest(name, op=op, cls=cls.__name__):
                        self.assertIs(type(w), cls)
                        assert_at(w, frame, masks)
                        for A, B in zip(real_part(w, masks), real_part(v, masks)):
                            assert_close(A, factor[(..., *(None,) * (B.ndim - 1 - s.ndim))] * B)
                        if cls is VECTOR:
                            T = ref.dense_tangent(v, masks)
                            assert_close(ref.dense_tangent(w, masks), factor[(..., *(None,) * (T.ndim - s.ndim))] * T)

    def test_kinds_of_numbers(self):
        """A number is an integer, a number of numpy or an array without axes, also on the left, where numpy would otherwise take over."""
        frame, masks = ref.random_frame(self.rng, stack=(2,))
        v = ref.random_tangent(self.rng, frame, masks, (3,))
        for name, s in [('int', 2), ('numpy', np.float64(2.0)), ('an array', np.array(2.0))]:
            for op, w, factor in [('v * s', v * s, 2.0), ('s * v', s * v, 2.0), ('v / s', v / s, 0.5)]:
                with self.subTest(name, op=op):
                    for A, B in zip(real_part(w, masks), real_part(v, masks)):
                        assert_close(A, factor * B)

    def test_times_zero(self):
        """0 v is a zero for each element of the stack K + C."""
        frame, masks = ref.random_frame(self.rng, stack=(2,))
        v = ref.random_tangent(self.rng, frame, masks, (3,))
        for A, B in zip(real_part(0.0 * v, masks), real_part(v, masks)):
            assert_close(A, np.zeros(B.shape), scale=1.0)

    def test_a_tiny_divisor(self):
        """The quotient of two tiny numbers is an ordinary one: (1e-305 v) / 1e-310 is 1e5 v."""
        frame, masks = ref.random_frame(self.rng)
        v = ref.random_tangent(self.rng, frame, masks)
        with np.errstate(over='ignore', invalid='ignore'):
            w = (v * 1e-305) / 1e-310
            for A, B in zip(real_part(w, masks), real_part(v, masks)):
                assert_close(A, 1e5 * B)

    def test_refuses_what_is_not_a_number(self):
        """One number, or one for each vector of the stack: not one for each frame or for each of K alone, which numpy would broadcast, and not a vector."""
        frame, masks = ref.random_frame(self.rng, stack=(6,), N=6, rR=6)
        for cls in CLASSES:
            v = ref.random_tangent(self.rng, frame, masks, (2,), cls=cls)
            for name, s in [('one for each frame', np.ones(6)), ('one for each of K', np.ones((2, 1))), ('an array of one', np.ones(1)), ('a list', [2.0]), ('None', None), ('a vector', v)]:
                for op, call in [('v * s', lambda: v * s), ('s * v', lambda: s * v), ('v / s', lambda: v / s)]:
                    with self.subTest(name, op=op, cls=cls.__name__), self.assertRaisesRegex((TypeError, ValueError), cls.__name__):
                        call()

    def test_a_number_over_a_vector_is_refused(self):
        """``s / v`` has no meaning."""
        frame, masks = ref.random_frame(self.rng)
        for cls in CLASSES:
            v = ref.random_tangent(self.rng, frame, masks, cls=cls)
            for name, s in [('float', 2.0), ('an array', np.array(2.0))]:
                with self.subTest(name, cls=cls.__name__), self.assertRaises(TypeError):
                    s / v

    def test_plus_and_minus_are_refused(self):
        """A sum needs the masks, to compare the frames: the error of ``u + v`` names the function that takes them."""
        frame, masks = ref.random_frame(self.rng)
        for cls, named in [(VECTOR, r'ut3\.tangent_add'), (COVECTOR, r'ut3\.cotangent_add')]:
            v = ref.random_tangent(self.rng, frame, masks, cls=cls)
            for name, other in [('its own class', v), ('a number', 1.0), ('an array', np.ones(7))]:
                for op, call in [('v + w', lambda: v + other), ('w + v', lambda: other + v), ('v - w', lambda: v - other), ('w - v', lambda: other - v)]:
                    with self.subTest(name, op=op, cls=cls.__name__), self.assertRaisesRegex(TypeError, named):
                        call()


class TestAsTangent(unittest.TestCase):
    """The centers of the points here are any numbers, so that a center in another slot gives another tensor."""

    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_tensor(self):
        """The tensor with open legs is that of the chain ``L[0], ..., L[d-2], Hc[d-1]`` over the ``D``: the point in left-canonical form."""
        for name, (options, _) in INPUTS.items():
            with self.subTest(name):
                frame, masks = ref.random_frame(self.rng, **options)
                p = ref.random_tangent(self.rng, frame, masks, cls=POINT)
                v = p.as_tangent()
                self.assertEqual((type(v), v.tangent_stack_shape), (VECTOR, ()))
                assert_at(v, frame, masks)
                for c in np.ndindex(*frame.stack_shape):
                    D, _, L, _ = ref.frame_blocks(frame, masks, c)
                    _, Hc = ref.coordinate_blocks(VECTOR(frame, p.centers), masks, c)
                    assert_close(ref.dense_tangent_element(v, masks, c, 'open', 'open'), ref.chain(D, L[:-1] + [Hc[-1]]))

    def test_gauged(self):
        """At an orthonormal frame: ``V_i D_i^T = 0`` for every mode, and ``L_i^T H_i = 0`` for every mode but the last."""
        frame, masks = ref.random_frame(self.rng, stack=(2,), orthonormal=True)
        v = ref.random_tangent(self.rng, frame, masks, cls=POINT).as_tangent()
        for c in range(2):
            D, _, L, _ = ref.frame_blocks(frame, masks, (c,))
            V, H = ref.coordinate_blocks(v, masks, (c,))
            for i in range(3):
                assert_close(V[i] @ D[i].T, np.zeros((len(V[i]), len(D[i]))), scale=1.0)
            for i in range(2):
                LH = np.einsum('anb,anc->bc', L[i], H[i])
                assert_close(LH, np.zeros(LH.shape), scale=1.0)


class TestTangentUnit(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def inputs(self):
        """Frames with the masks to give and those that they mean. Slot 1 of every edge is real in the whole stack, the others at random."""
        for options in (dict(shape=(2, 3)), dict(shape=(2, 3), stack=(2, 3)), dict(shape=(2,), stack=(2,)),
                        dict(shape=(1, 3), stack=(2, 3))):                              # down ranks up to 2 at a mode of size 1
            frame, masks = ref.random_frame(self.rng, nD=2, nU=3, rL=3, rR=4, N=4, **options)
            masks = ut3.UT3FrameMasks(*(m | (np.arange(m.shape[-1]) == 1) for m in masks.data))
            yield frame, masks, masks
            yield frame, None, all_real(frame)

    def test_definition(self):
        """1 at the entry and 0 elsewhere, in every element of the stack; for every entry that is real in all of them."""
        for frame, given, masks in self.inputs():
            for index, real in entries(frame, masks):
                if real.all():
                    with self.subTest(frame=repr(frame), every_slot_real=given is None, index=str(index)):
                        use_tt, i, within = index
                        e = ut3.tangent_unit(frame, index, given)
                        expected = [np.zeros((frame.d,) + frame.stack_shape + shape[1:]) for shape in frame.coordinate_shapes]
                        expected[use_tt][(i, ..., *within)] = 1.0
                        self.assertIs(type(e), VECTOR)
                        assert_at(e, frame, masks)
                        for A, B in zip(real_part(e, masks), expected):
                            assert_close(A, B, scale=1.0)

    def test_refuses_padding(self):
        """An entry that is padding in one element of the stack, whichever it is, or past the mode size."""
        for frame, given, masks in self.inputs():
            for index, real in entries(frame, masks):
                if not real.all():
                    with self.subTest(frame=repr(frame), every_slot_real=given is None, index=str(index)), self.assertRaisesRegex(ValueError, 'tangent_unit'):
                        ut3.tangent_unit(frame, index, given)

    def test_refuses_an_index_of_another_length(self):
        """An entry of ``V[i]`` has two indices and one of ``H[i]`` three."""
        frame, _ = ref.random_frame(self.rng)
        for index in [(True, 0, (0, 0)), (False, 0, (0, 0, 0))]:
            with self.subTest(index=str(index)), self.assertRaisesRegex(ValueError, 'tangent_unit'):
                ut3.tangent_unit(frame, index, None)

    def test_refuses_an_index_out_of_range(self):
        """The site and each index within its slot are from 0 to the size of its axis: neither the size itself nor a negative number."""
        frame, _ = ref.random_frame(self.rng, stack=(2,))
        for use_tt, (_, *slot) in enumerate(frame.coordinate_shapes):
            for axis, size in enumerate([frame.d] + slot):
                for k in (size, -1):
                    index = [0] * (1 + len(slot))
                    index[axis] = k
                    with self.subTest(use_tt=bool(use_tt), index=str(index)), self.assertRaisesRegex(ValueError, 'tangent_unit'):
                        ut3.tangent_unit(frame, (bool(use_tt), index[0], tuple(index[1:])), None)


class TestSums(unittest.TestCase):
    """``tangent_add`` and ``cotangent_add``."""

    def test_definition(self):
        """Entry by entry, element by element of the stack, at the same frame; ``None`` for the masks: every slot is real."""
        rng = np.random.default_rng(4)
        for name, (options, K) in INPUTS.items():
            frame, masks = ref.random_frame(rng, **options)
            for add, cls in [(ut3.tangent_add, VECTOR), (ut3.cotangent_add, COVECTOR)]:
                u, v = (ref.random_tangent(rng, frame, masks, K, cls=cls) for _ in range(2))
                for given, real_masks in [(masks, masks), (None, all_real(frame))]:
                    with self.subTest(name, function=add.__name__, every_slot_real=given is None):
                        w = add(u, v, given)
                        self.assertIs(type(w), cls)
                        assert_at(w, frame, real_masks)
                        for A, U, V in zip(*(real_part(x, real_masks) for x in (w, u, v))):
                            assert_close(A, U + V)


class TestCoordinateDots(unittest.TestCase):
    """``tangent_coordinate_dot`` and ``cotangent_coordinate_dot``."""

    def test_definition(self):
        """The dot product of the real entries, for each element of the stack; with ``None`` for the masks, of all entries within the mode sizes."""
        rng = np.random.default_rng(5)
        orthonormal = {'not gauged, at an orthonormal frame': (dict(stack=(2,), orthonormal=True), ())}       # not the metric, and not the pairing
        for name, (options, K) in {**INPUTS, **orthonormal}.items():
            frame, masks = ref.random_frame(rng, **options)
            for dot, cls in [(ut3.tangent_coordinate_dot, VECTOR), (ut3.cotangent_coordinate_dot, COVECTOR)]:
                a, v = (ref.random_tangent(rng, frame, masks, K, cls=c) for c in (cls, VECTOR))
                for given, real_masks in [(masks, masks), (None, all_real(frame))]:
                    with self.subTest(name, function=dot.__name__, every_slot_real=given is None):
                        assert_close(dot(a, v, given), dots(real_part(a, real_masks), real_part(v, real_masks)))


class TestTangentCoordinateNorm(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(6)

    def test_definition(self):
        """The norm of the real entries, for each element of the stack; with ``None`` for the masks, of all entries within the mode sizes."""
        for name, (options, K) in INPUTS.items():
            frame, masks = ref.random_frame(self.rng, **options)
            v = ref.random_tangent(self.rng, frame, masks, K)
            for given, real_masks in [(masks, masks), (None, all_real(frame))]:
                with self.subTest(name, every_slot_real=given is None):
                    entries = real_part(v, real_masks)
                    assert_close(ut3.tangent_coordinate_norm(v, given), np.sqrt(dots(entries, entries)))

    def test_zero(self):
        """|0| = 0, whatever the padding holds."""
        frame, masks = ref.random_frame(self.rng)
        v = ref.random_tangent(self.rng, frame, masks)
        zero = VECTOR(frame, tuple(np.where(real, 0.0, A) for A, real in zip(v.coordinates, ref.coordinate_real_slots(frame.shape, frame.N, masks))))
        assert_close(ut3.tangent_coordinate_norm(zero, masks), 0.0, scale=1.0)

    def test_very_large_and_very_small(self):
        """|s v| = |s| |v| also where the square of the norm overflows or underflows, for each element of a stack by itself."""
        frame, masks = ref.random_frame(self.rng, stack=(2,))
        v = ref.random_tangent(self.rng, frame, masks)
        s = np.array([1e200, 1e-200])
        V, H = v.coordinates
        w = VECTOR(frame, (V * s[:, None, None], H * s[:, None, None, None]))
        entries = real_part(v, masks)
        assert_close(ut3.tangent_coordinate_norm(w, masks) / s, np.sqrt(dots(entries, entries)))


class TestWhatTheFunctionsRefuse(unittest.TestCase):
    """One table for the functions that take masks. What shapes and types tell is refused in unsafe mode too."""

    def setUp(self):
        self.rng = np.random.default_rng(7)
        self.frame, self.masks = ref.random_frame(self.rng, stack=(2, 3), N=7)
        self.v, self.g = (ref.random_tangent(self.rng, self.frame, self.masks, (4,), cls=cls) for cls in CLASSES)
        self.of_two = [(ut3.tangent_add, self.v, self.v), (ut3.cotangent_add, self.g, self.g), (ut3.tangent_coordinate_dot, self.v, self.v),
                       (ut3.cotangent_coordinate_dot, self.g, self.v)]

    def assert_refused(self, error, function, *arguments):
        with self.assertRaisesRegex(error, function.__name__):
            function(*arguments)
        with safety.unsafe(), self.assertRaisesRegex(error, function.__name__):
            function(*arguments)

    def test_masks_that_do_not_fit(self):
        """Masks that differ from those of the frame in one width, in d or in the stack, bare arrays, and none: that every slot is real is said with
        ``None``."""
        arrays = self.masks.data
        cases = [('the width of ' + name, (ut3.UT3FrameMasks(*arrays[:k], arrays[k][..., 1:], *arrays[k + 1:]),), ValueError)
                 for k, name in enumerate(('down', 'up', 'left', 'right'))]
        cases += [('d',                          (ut3.UT3FrameMasks(*(m[1:] for m in arrays)),), ValueError),
                  ('a stack axis of size one',   (ut3.UT3FrameMasks(*(m[:, 1:] for m in arrays)),), ValueError),
                  ('the last stack axis alone',  (ut3.UT3FrameMasks(*(m[:, 0] for m in arrays)),), ValueError),
                  ('bare masks',                 (arrays,), TypeError),
                  ('the masks of a T3',          (ut3.UT3Masks(arrays[0], arrays[2]),), TypeError),
                  ('masks left out',             (), TypeError)]
        for function, *operands in self.of_two + [(ut3.tangent_coordinate_norm, self.v), (ut3.tangent_unit, self.frame, (True, 0, (0, 0, 0)))]:
            for name, given, error in cases:
                with self.subTest(name, function=function.__name__):
                    self.assert_refused(error, function, *operands, *given)

    def test_the_wrong_kind(self):
        """Two vectors, two covectors, or a covector and then a vector. A point is neither."""
        v, g, p = self.v, self.g, ref.random_tangent(self.rng, self.frame, self.masks, cls=POINT)
        for function, wrong in [(ut3.tangent_add, [(v, g), (g, v), (g, g), (p, v), (v, p)]), (ut3.cotangent_add, [(v, g), (g, v), (v, v), (p, g), (g, p)]),
                                (ut3.tangent_coordinate_dot, [(v, g), (g, v), (g, g), (p, v), (v, p)]),
                                (ut3.cotangent_coordinate_dot, [(v, g), (v, v), (g, g), (p, v), (g, p)]), (ut3.tangent_coordinate_norm, [(g,), (p,)])]:
            for operands in wrong:
                with self.subTest(function=function.__name__, kinds=str([type(x).__name__ for x in operands])):
                    self.assert_refused(TypeError, function, *operands, self.masks)
        for frame in (v, p, self.frame.supercores):
            with self.subTest(function='tangent_unit', kind=type(frame).__name__):
                self.assert_refused(TypeError, ut3.tangent_unit, frame, (True, 0, (0, 0, 0)), self.masks)

    def test_two_that_do_not_fit(self):
        """The two have one shape, one stack K, one stack C and one of each width, also where numpy would broadcast. ``None`` for the masks, so that it is
        not they that do not fit. Each width is cut in every array that has it: nD in D, L, R, H; nU in U, V; rL in U, L, H; rR in U, R, H."""
        D, U, L, R = self.frame.supercores
        V, H = self.v.coordinates
        shape = self.frame.shape
        for name, cores, pair, mode_sizes in [
            ('shape',           (D, U, L, R),                                                         (V, H),                           (4, 5, 7)),
            ('N',               (D[..., :6], U, L, R),                                                (V[..., :6], H),                  shape),
            ('nD',              (D[..., 1:, :], U, L[..., 1:, :], R[..., 1:, :]),                     (V, H[..., 1:, :]),               shape),
            ('nU',              (D, U[..., 1:, :], L, R),                                             (V[..., 1:, :], H),               shape),
            ('rL',              (D, U[..., 1:, :, :], L[..., 1:, :, 1:], R),                          (V, H[..., 1:, :, :]),            shape),
            ('rR',              (D, U[..., 1:], L, R[..., 1:, :, 1:]),                                (V, H[..., 1:]),                  shape),
            ('one mode fewer',  (D[1:], U[1:], L[1:], R[1:]),                                         (V[1:], H[1:]),                   shape[1:]),
            ('no K',            (D, U, L, R),                                                         (V[:, 0], H[:, 0]),               shape),
            ('K of size one',   (D, U, L, R),                                                         (V[:, :1], H[:, :1]),             shape),
            ('C of size one',   (D[:, :1], U[:, :1], L[:, :1], R[:, :1]),                             (V[:, :, :1], H[:, :, :1]),       shape),
            ('K + C as one C',  tuple(np.stack([A] * 4, axis=1) for A in (D, U, L, R)),               (V, H),                           shape),
        ]:
            frame = ut3.UT3FrameSupercores(*cores, mode_sizes)
            for function, a, b in self.of_two:
                with self.subTest(name, function=function.__name__):
                    self.assert_refused(ValueError, function, a, type(b)(frame, pair), None)
                    self.assert_refused(ValueError, function, type(a)(frame, pair), b, None)

    def test_two_frames(self):
        """Vectors at two frames do not combine. The frames differ in one real entry of one core, at the last place of the stack. In unsafe mode the
        coordinates are combined as they are."""
        real = ref.frame_real_slots(self.frame.shape, self.frame.N, self.masks)
        for k, name in enumerate('DULR'):
            cores = [A.copy() for A in self.frame.supercores]
            at_last_place = np.argwhere(real[k][1, -1, -1])[-1]                             # a real entry of the middle core
            cores[k][(1, -1, -1, *at_last_place)] += 1.0
            other = ut3.UT3FrameSupercores(*cores, self.frame.shape)
            for function, a, b in self.of_two:
                moved = type(b)(other, b.coordinates)
                with self.subTest(name, function=function.__name__):
                    with self.assertRaisesRegex(ValueError, function.__name__):
                        function(a, moved, self.masks)
                    with safety.unsafe():
                        result, expected = function(a, moved, self.masks), function(a, b, self.masks)
                    if isinstance(result, CLASSES):
                        for A, B in zip(real_part(result, self.masks), real_part(expected, self.masks)):
                            assert_close(A, B)
                    else:
                        assert_close(result, expected)

    def test_one_frame_in_other_arrays(self):
        """Frames that agree at the real slots are one frame, whatever their padding holds. With ``None`` for the masks the same two differ."""
        real = ref.frame_real_slots(self.frame.shape, self.frame.N, self.masks)
        other = ut3.UT3FrameSupercores(*(np.where(r, A, -3.0 * A) for r, A in zip(real, self.frame.supercores)), self.frame.shape)
        for function, a, b in self.of_two:
            moved = type(b)(other, b.coordinates)
            with self.subTest(function=function.__name__):
                function(a, moved, self.masks)                                              # not refused
                with self.assertRaisesRegex(ValueError, function.__name__):
                    function(a, moved, None)

    def test_one_frame_up_to_rounding(self):
        """Frames that differ at the level of rounding are one frame: every entry times 1 + 1e-14."""
        other = ut3.UT3FrameSupercores(*(A * (1 + 1e-14) for A in self.frame.supercores), self.frame.shape)
        for function, a, b in self.of_two:
            with self.subTest(function=function.__name__):
                function(a, type(b)(other, b.coordinates), self.masks)                      # not refused

    def test_one_frame_up_to_rounding_of_a_zero(self):
        """The same for an entry that should be zero: here an entry that is 0 in one and 1e-16 in the other, in cores of size 1."""
        real = ref.frame_real_slots(self.frame.shape, self.frame.N, self.masks)[0]
        zero_entry = tuple(np.argwhere(real)[0])
        (D_0, D_1), rest = (self.frame.down_tucker_supercore.copy() for _ in range(2)), self.frame.supercores[1:]
        D_0[zero_entry], D_1[zero_entry] = 0.0, 1e-16
        u, v = (VECTOR(ut3.UT3FrameSupercores(D, *rest, self.frame.shape), self.v.coordinates) for D in (D_0, D_1))
        ut3.tangent_add(u, v, self.masks)

    def test_one_frame_after_a_round_trip(self):
        """The frames of x and of (x * 3) / 3 are one frame. The ranks of x are not minimal."""
        for seed in range(8):
            x, x_masks = ref.random_t3(np.random.default_rng(seed), r=6, legs=(1, 1), tucker_ranks=(3, 4, 3), tt_ranks=(1, 5, 5, 1))
            (p, masks), (q, _) = (ut3.MANIFOLD.base_point(y, x_masks) for y in (x, (x * 3.0) / 3.0))
            with self.subTest(seed=seed):
                ut3.tangent_add(p.as_tangent(), q.as_tangent(), masks)                      # not refused

    def test_one_core_of_another_size(self):
        """Each core is measured by itself: a relative change of 1e-6 in one core, of one mode in one element of the stack, makes another frame, also
        beside cores a million times larger."""
        for k, name in enumerate('DULR'):
            large = [A * (1.0 if j == k else 1e6) for j, A in enumerate(self.frame.supercores)]
            large[k][0] *= 1e6                                                              # the other modes of the family,
            large[k][:, 0] *= 1e6                                                           # and the other elements of the stack
            changed = [A.copy() for A in large]
            changed[k][1, 1, 2] *= 1 + 1e-6
            u, v = (VECTOR(ut3.UT3FrameSupercores(*cores, self.frame.shape), self.v.coordinates) for cores in (large, changed))
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'tangent_add'):
                ut3.tangent_add(u, v, self.masks)


if __name__ == '__main__':
    unittest.main()
