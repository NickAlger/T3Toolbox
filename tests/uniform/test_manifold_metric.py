# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The metric of the uniform manifold and the pairing of covectors with vectors, at an orthonormal frame.

The metric is the inner product of the tensors, with their boundary legs as axes: ``inner(u, v) = <U, V>`` and ``norm(v) = |V|``, where ``U`` and ``V`` are
the tensors of ``u`` and ``v``. The coordinates need not be gauged, and those of the vectors here are not.

A covector ``g`` is a linear function of tangent vectors. Its value at ``v`` is the dot of the coordinates of ``g`` with the gauged coordinates of ``v``.
Let ``P g`` be the vector whose coordinates are those of ``g``, projected orthogonally onto the gauged ones. For gauged coordinates the dot is the inner
product of the tensors (``tests/uniform/test_gauge.py`` says why). So ``g(v) = <P g, v>``: the tensor of ``P g`` says all that ``g`` is. In terms of it

- ``tangent_pair(g, v)`` is ``<P g, V>``, and ``riesz(g)`` is ``P g``;
- ``cotangent_allclose(g, h)`` compares the tensors of ``P g`` and ``P h``, as ``tangent_allclose(u, v)`` compares ``U`` and ``V``.

Each function gives one answer for each element of the stack ``K + C``: a stack ``K`` of vectors at each frame of a stack ``C``.
"""
import unittest

import numpy as np

import t3toolbox.safety as safety
import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close

VECTOR, COVECTOR, POINT = ut3.UT3TangentSupercores, ut3.UT3CotangentSupercores, ut3.UT3BasePointSupercores


def inputs(rng):
    """``name, frame, masks, K``: orthonormal frames, and the stack of vectors at each."""
    rank_0 = ut3.UT3FrameMasks(*(ref.random_masks(rng, len(ranks[0]), (2,), width, np.transpose(ranks)) for width, ranks in [
        (3, [(2, 2, 2), (2, 0, 2)]), (3, [(2, 0, 2), (0, 2, 0)]),                                     # D, U: in element 0 the middle up edge has rank 0,
        (4, [(2, 3, 2, 3), (2, 3, 0, 0)]), (5, [(2, 2, 3, 2), (0, 0, 3, 2)])]))                       # L, R: in element 1 the middle down edge
    for name, options, K in [('no stack',                            dict(legs=(2, 3)), ()),
                             ('two axes of vectors at one frame',    dict(legs=(2, 3)), (4, 2)),
                             ('a vector at each frame of two axes',  dict(legs=(3, 2), stack=(2, 3)), ()),
                             ('vectors at each frame',               dict(legs=(2, 3), stack=(2, 3)), (4,)),
                             ('as many vectors as frames, one mode', dict(legs=(2, 3), stack=(2,), shape=(4,), N=6), (2,)),
                             ('edges of rank 0',                     dict(masks=rank_0), ())]:
        yield (name, *ref.random_frame(rng, orthonormal=True, **options), K)


def every_slot_real(rng):
    """An orthonormal frame, and its masks, on which every slot is real. What is stored past the mode sizes is still no part of it."""
    masks = ut3.UT3FrameMasks(*(np.ones((edges, 2, width), dtype=bool) for edges, width in ((3, 3), (3, 2), (4, 3), (4, 3))))
    return ref.random_frame(rng, N=8, masks=masks, orthonormal=True)


def real_frame(frame, masks):
    """``D, U, L, R`` with zeros wherever a slot is not real."""
    return [np.where(real, A, 0.0) for real, A in zip(ref.frame_real_slots(frame.shape, frame.N, masks), frame.supercores)]


def real_part(v, masks):
    """``V`` and ``H`` with zeros wherever a slot is not real."""
    real = ref.coordinate_real_slots(v.shape, v.frame.N, masks, v.tangent_stack_shape)
    return [np.where(r, A, 0.0) for r, A in zip(real, v.coordinates)]


def with_real_part(v, masks, V, H, cls):
    """The vector or covector with ``V`` and ``H`` at the real slots, and the padding of ``v``."""
    real = ref.coordinate_real_slots(v.shape, v.frame.N, masks, v.tangent_stack_shape)
    return cls(v.frame, tuple(np.where(r, new, old) for r, new, old in zip(real, (V, H), v.coordinates)))


def P(g, masks, cls=VECTOR):
    """The coordinates projected orthogonally onto the gauged ones: ``V_i - V_i D_i^T D_i``, and ``H_i - L_i L_i^T H_i`` for all ``i`` but the last."""
    D, _, L, _ = real_frame(g.frame, masks)
    V, H = real_part(g, masks)
    V = V - np.einsum('i...jo,i...ko,i...kp->i...jp', V, D, D)
    H[:-1] -= np.einsum('i...ajb,i...ckb,i...ckr->i...ajr', L[:-1], L[:-1], H[:-1])
    return with_real_part(g, masks, V, H, cls)


def along_the_gauge(v, masks):
    """Other coordinates of the same vector. ``V_i + A_i D_i`` is made up for by ``H_i - U_i A_i``, and ``H_i + L_i X_i`` by ``H_{i+1} - X_i R_{i+1}``, for
    any matrices ``A_i`` and ``X_i``: here ``V_i D_i^T`` and ``L_i^T H_i``."""
    D, U, L, R = real_frame(v.frame, masks)
    V, H = real_part(v, masks)
    A, X = np.einsum('i...jo,i...ko->i...jk', V, D), np.einsum('i...ajb,i...ajr->i...br', L, H)
    H = H - np.einsum('i...ajr,i...jk->i...akr', U, A)
    H[:-1] += np.einsum('i...ajb,i...br->i...ajr', L[:-1], X[:-1])
    H[1:] -= np.einsum('i...br,i...rjc->i...bjc', X[:-1], R[1:])
    return with_real_part(v, masks, V + np.einsum('i...jk,i...ko->i...jo', A, D), H, VECTOR)


def tensors(v, masks):
    """The tensor of each vector of the stack, with its boundary legs as axes, as a list."""
    return [ref.dense_tangent_element(v, masks, s, 'open', 'open') for s in np.ndindex(*v.stack_shape)]


def inners(u, v, masks):
    """``<U, V>`` for each element of the stack."""
    return np.reshape([np.sum(U * V) for U, V in zip(tensors(u, masks), tensors(v, masks))], u.stack_shape)


def scaled(v, s):
    """Vector ``k`` of a stack ``K`` with one axis times ``s[k]``."""
    return type(v)(v.frame, tuple(A * np.reshape(s, (1, -1) + (1,) * (A.ndim - 2)) for A in v.coordinates))


class TestInner(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """<U, V> for each element of the stack, whatever the gauges; also of a vector with itself."""
        for name, frame, masks, K in inputs(self.rng):
            with self.subTest(name):
                u, v = (ref.random_tangent(self.rng, frame, masks, K) for _ in range(2))
                assert_close(ut3.MANIFOLD.inner(u, v, masks), inners(u, v, masks))
                assert_close(ut3.MANIFOLD.inner(u, u, masks), inners(u, u, masks))

    def test_without_masks_every_slot_is_real(self):
        """None is the masks that are true everywhere."""
        frame, masks = every_slot_real(self.rng)
        u, v = (ref.random_tangent(self.rng, frame, masks, (3,)) for _ in range(2))
        assert_close(ut3.MANIFOLD.inner(u, v, None), inners(u, v, masks))


class TestNorm(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """|V| for each element of the stack, whatever the gauge."""
        for name, frame, masks, K in inputs(self.rng):
            with self.subTest(name):
                v = ref.random_tangent(self.rng, frame, masks, K)
                assert_close(ut3.MANIFOLD.norm(v, masks), np.sqrt(inners(v, v, masks)))

    def test_without_masks_every_slot_is_real(self):
        """None is the masks that are true everywhere."""
        frame, masks = every_slot_real(self.rng)
        v = ref.random_tangent(self.rng, frame, masks, (3,))
        assert_close(ut3.MANIFOLD.norm(v, None), np.sqrt(inners(v, v, masks)))

    def test_zero_very_large_and_very_small(self):
        """|s v| = |s| |v|, also for s = 0, and where the square of the norm overflows or underflows."""
        frame, masks = ref.random_frame(self.rng, orthonormal=True)
        v = ref.random_tangent(self.rng, frame, masks, (3,))
        zero, large, small = ut3.MANIFOLD.norm(scaled(v, [0.0, 1e200, 1e-200]), masks)
        assert_close([zero, large / 1e200, small / 1e-200], [0.0, 1.0, 1.0] * np.sqrt(inners(v, v, masks)))


class TestRiesz(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def assert_represents(self, r, g, masks):
        """``r`` is a gauged vector at the frame of ``g``, and ``<R, W> = g(w)`` for a random gauged ``w``, where ``g(w)`` is the dot of the coordinates. One
        ``w`` is enough: another ``r`` agrees with ``g`` on a random ``w`` with probability zero."""
        self.assertIs(type(r), VECTOR)
        for A, B in zip(real_frame(r.frame, masks), real_frame(g.frame, masks)):
            assert_close(A, B)
        for A, B in zip(real_part(P(r, masks), masks), real_part(r, masks)):                       # P leaves gauged coordinates as they are
            assert_close(A, B)
        w = P(ref.random_tangent(self.rng, g.frame, masks, g.tangent_stack_shape), masks)
        (gV, gH), (wV, wH) = real_part(g, masks), real_part(w, masks)
        assert_close(inners(r, w, masks), np.einsum('i...jo,i...jo->...', gV, wV) + np.einsum('i...ajb,i...ajb->...', gH, wH))

    def test_definition(self):
        """The gauged vector with inner(riesz(g), w) = g(w) for every w."""
        for name, frame, masks, K in inputs(self.rng):
            with self.subTest(name):
                g = ref.random_tangent(self.rng, frame, masks, K, cls=COVECTOR)
                self.assert_represents(ut3.MANIFOLD.riesz(g, masks), g, masks)

    def test_without_masks_every_slot_is_real(self):
        """None is the masks that are true everywhere."""
        frame, masks = every_slot_real(self.rng)
        g = ref.random_tangent(self.rng, frame, masks, (3,), cls=COVECTOR)
        self.assert_represents(ut3.MANIFOLD.riesz(g, None), g, masks)


class TestRepr(unittest.TestCase):
    def test_is_the_name_of_the_instance(self):
        """Evaluated, it gives the geometry."""
        self.assertIs(eval(repr(ut3.MANIFOLD)), ut3.MANIFOLD)


class TestTangentPair(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def test_definition(self):
        """g(v) = <P g, V> for each element of the stack; neither the coordinates of g nor those of v are gauged."""
        for name, frame, masks, K in inputs(self.rng):
            with self.subTest(name):
                g, v = (ref.random_tangent(self.rng, frame, masks, K, cls=cls) for cls in (COVECTOR, VECTOR))
                assert_close(ut3.tangent_pair(g, v, masks), inners(P(g, masks), v, masks))

    def test_without_masks_every_slot_is_real(self):
        """None is the masks that are true everywhere."""
        frame, masks = every_slot_real(self.rng)
        g, v = (ref.random_tangent(self.rng, frame, masks, (3,), cls=cls) for cls in (COVECTOR, VECTOR))
        assert_close(ut3.tangent_pair(g, v, None), inners(P(g, masks), v, masks))


class TestNormalized(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)

    def assert_normalized(self, w, v, masks):
        """``w = v / |V|`` in the coordinates, at the same frame."""
        self.assertIs(type(w), VECTOR)
        for A, B in zip(real_frame(w.frame, masks), real_frame(v.frame, masks)):
            assert_close(A, B)
        norms = np.sqrt(inners(v, v, masks))
        for A, B in zip(real_part(w, masks), real_part(v, masks)):
            assert_close(A, B / norms.reshape(norms.shape + (1,) * (B.ndim - 1 - norms.ndim)))

    def test_definition(self):
        """v / |V| for each element of the stack. The coordinates are divided, and not gauged."""
        for name, frame, masks, K in inputs(self.rng):
            with self.subTest(name):
                v = ref.random_tangent(self.rng, frame, masks, K)
                self.assert_normalized(ut3.normalized(v, masks), v, masks)

    def test_without_masks_every_slot_is_real(self):
        """None is the masks that are true everywhere."""
        frame, masks = every_slot_real(self.rng)
        v = ref.random_tangent(self.rng, frame, masks, (3,))
        self.assert_normalized(ut3.normalized(v, None), v, masks)

    def test_very_large_and_very_small(self):
        """s v gives what v gives, also where the square of the norm overflows or underflows."""
        frame, masks = ref.random_frame(self.rng, orthonormal=True)
        v = ref.random_tangent(self.rng, frame, masks, (2,))
        self.assert_normalized(ut3.normalized(scaled(v, [1e200, 1e-200]), masks), v, masks)

    @unittest.expectedFailure   # computed as v * (1 / |V|), and 1 / |V| overflows where the quotient is an ordinary number
    def test_a_tiny_vector(self):
        """The same for a vector of size 1e-310, whose numbers still have a dozen digits."""
        frame, masks = ref.random_frame(self.rng, orthonormal=True)
        v = ref.random_tangent(self.rng, frame, masks, junk=1.0)
        with np.errstate(over='ignore', invalid='ignore'):
            self.assert_normalized(ut3.normalized(1e-310 * v, masks), v, masks)

    def test_zero(self):
        """A zero vector gives nan, and leaves the others of the stack alone."""
        frame, masks = ref.random_frame(self.rng, orthonormal=True)
        v = ref.random_tangent(self.rng, frame, masks, (2,))
        with np.errstate(divide='ignore', invalid='ignore'):
            w = ut3.normalized(scaled(v, [0.0, 1.0]), masks)
        for A, real in zip(w.coordinates, ref.coordinate_real_slots(v.shape, frame.N, masks)):
            self.assertTrue(np.isnan(A[:, 0][real]).all())
        of_1 = lambda x: VECTOR(frame, tuple(A[:, 1] for A in x.coordinates))
        self.assert_normalized(of_1(w), of_1(v), masks)


class TestAllclose(unittest.TestCase):
    """``tangent_allclose`` and ``cotangent_allclose``: ``|X - Y| <= atol + rtol max(|X|, |Y|)`` for each element of the stack, where ``X`` and ``Y`` are the
    tensors of ``u`` and ``v``, or of ``P g`` and ``P h``."""

    FUNCTIONS = [(ut3.tangent_allclose, VECTOR), (ut3.cotangent_allclose, COVECTOR)]

    def setUp(self):
        self.rng = np.random.default_rng(5)

    def distance_and_size(self, a, b, masks):
        """``|X - Y|`` and ``max(|X|, |Y|)``."""
        X, Y = (tensors(P(x, masks) if type(x) is COVECTOR else x, masks) for x in (a, b))
        return (np.reshape([np.linalg.norm(x - y) for x, y in zip(X, Y)], a.stack_shape),
                np.reshape([max(np.linalg.norm(x), np.linalg.norm(y)) for x, y in zip(X, Y)], a.stack_shape))

    def assert_turns_at(self, allclose, a, b, given, masks):
        """The answer of each element turns from False to True where rtol, or atol, or half of each, reaches its distance. All answers are compared, with
        the tolerance a millionth below and above the distance of every fifth element."""
        distance, size = self.distance_and_size(a, b, masks)
        for d, m in zip(distance.ravel()[::5], size.ravel()[::5]):
            for near in (1 - 1e-6, 1 + 1e-6):
                for rtol, atol in [(near * d / m, 0.0), (0.0, near * d), (near * d / m / 2, near * d / 2)]:
                    np.testing.assert_array_equal(allclose(a, b, given, rtol, atol), distance <= atol + rtol * size)

    def test_definition(self):
        """With the second of the two the larger one, and with the first."""
        for name, frame, masks, K in inputs(self.rng):
            for allclose, cls in self.FUNCTIONS:
                with self.subTest(name, function=allclose.__name__):
                    a, b = (ref.random_tangent(self.rng, frame, masks, K, cls=cls) for _ in range(2))
                    self.assert_turns_at(allclose, a, 3.0 * b, masks, masks)
                    self.assert_turns_at(allclose, 3.0 * a, b, masks, masks)

    def test_without_masks_every_slot_is_real(self):
        """None is the masks that are true everywhere."""
        frame, masks = every_slot_real(self.rng)
        for allclose, cls in self.FUNCTIONS:
            with self.subTest(function=allclose.__name__):
                a, b = (ref.random_tangent(self.rng, frame, masks, (3,), cls=cls) for _ in range(2))
                self.assert_turns_at(allclose, a, b, None, masks)

    def test_other_coordinates(self):
        """One vector, or covector, in two different coordinates is close to itself."""
        frame, masks = ref.random_frame(self.rng, stack=(2,), orthonormal=True)
        for allclose, cls in self.FUNCTIONS:
            a = ref.random_tangent(self.rng, frame, masks, (3,), cls=cls)
            b = along_the_gauge(a, masks) if cls is VECTOR else P(a, masks, COVECTOR)
            distance, size = self.distance_and_size(a, b, masks)
            with self.subTest(function=allclose.__name__):
                self.assertTrue((distance < 1e-12 * size).all())
                self.assertGreater(np.abs(real_part(a, masks)[0] - real_part(b, masks)[0]).max(), 0.1)
                np.testing.assert_array_equal(allclose(a, b, masks), np.ones((3, 2), dtype=bool))

    def test_default_rtol(self):
        """1e-9, or what ``safety.safe`` sets, and 1e-9 in unsafe mode: tried with a factor 1 + 1e-10 and 1 + 1e-8. An rtol of zero is not the default."""
        frame, masks = ref.random_frame(self.rng, orthonormal=True)
        for allclose, cls in self.FUNCTIONS:
            a = ref.random_tangent(self.rng, frame, masks, (2,), cls=cls)
            b = scaled(a, [1 + 1e-10, 1 + 1e-8])
            with self.subTest(function=allclose.__name__):
                np.testing.assert_array_equal(allclose(a, b, masks), [True, False])
                np.testing.assert_array_equal(allclose(a, b, masks, rtol=0.0), [False, False])
                with safety.unsafe():
                    np.testing.assert_array_equal(allclose(a, b, masks), [True, False])
                with safety.safe(rtol_double=1e-7):
                    np.testing.assert_array_equal(allclose(a, b, masks), [True, True])

    def test_zero_very_large_and_very_small(self):
        """0 is close to 0, whatever the padding holds. A vector and its double are not close, nor are 0 and a vector, also where the squares of their
        norms overflow or underflow."""
        frame, masks = ref.random_frame(self.rng, orthonormal=True)
        for allclose, cls in self.FUNCTIONS:
            a = ref.random_tangent(self.rng, frame, masks, (4,), cls=cls)
            times = lambda s: with_real_part(a, masks, *scaled(a, s).coordinates, cls)
            with self.subTest(function=allclose.__name__):
                np.testing.assert_array_equal(allclose(times([0.0, 0.0, 1e-200, 1e200]), times([0.0, 1e-200, 2e-200, 2e200]), masks),
                                              [True, False, False, False])


class TestWhatTheFunctionsRefuse(unittest.TestCase):
    """One table for all functions."""

    def setUp(self):
        self.rng = np.random.default_rng(6)
        self.frame, self.masks = ref.random_frame(self.rng, stack=(2, 3), N=7, orthonormal=True)
        v, g = (ref.random_tangent(self.rng, self.frame, self.masks, (4,), cls=cls) for cls in (VECTOR, COVECTOR))
        w, h = (scaled(x, [1.0, 1.0, 2.0, 2.0]) for x in (v, g))                              # close to v and g in half of the stack K
        self.of_two = [(ut3.MANIFOLD.inner, v, w), (ut3.tangent_pair, g, v), (ut3.tangent_allclose, v, w), (ut3.cotangent_allclose, g, h)]
        self.of_one = [(ut3.MANIFOLD.norm, v), (ut3.MANIFOLD.riesz, g), (ut3.normalized, v)]

    def assert_refused(self, error, function, *arguments):
        """In safe mode and in unsafe mode, by an error that names the function."""
        with self.assertRaisesRegex(error, r'\b%s\b' % function.__name__):
            function(*arguments)
        with safety.unsafe(), self.assertRaisesRegex(error, r'\b%s\b' % function.__name__):
            function(*arguments)

    def test_the_operands_are_left_alone(self):
        """No function writes into what it is given: the arrays are read-only, so one that does raises."""
        for function, *operands in self.of_two + self.of_one:
            for x in operands:
                for A in x.frame.supercores + x.coordinates:
                    A.flags.writeable = False
            with self.subTest(function=function.__name__):
                function(*operands, self.masks)

    def test_a_frame_that_is_not_orthonormal(self):
        """One core, of any family and mode, is off by 1e-6 in one element of the stack, each mode in another. Unsafe mode computes, to about that accuracy."""
        for k, i in np.ndindex(4, 3):
            cores = [A.copy() for A in self.frame.supercores]
            cores[k][(i, *[(0, 0), (1, 2), (0, 2)][i])] *= 1 + 1e-6
            bad = ut3.UT3FrameSupercores(*cores, self.frame.shape)
            for function, *operands in self.of_two + self.of_one:
                moved = [type(x)(bad, x.coordinates) for x in operands]
                with self.subTest(function=function.__name__, family='DULR'[k], mode=i):
                    with self.assertRaisesRegex(ValueError, r'\b%s\b' % function.__name__):
                        function(*moved, self.masks)
                    with safety.unsafe():
                        result, expected = function(*moved, self.masks), function(*operands, self.masks)
                    pairs = [(result, expected)] if isinstance(result, np.ndarray) else zip(real_part(result, self.masks), real_part(expected, self.masks))
                    for A, B in pairs:
                        assert_close(A.astype(float), B.astype(float), rtol=1e-4)          # 1e-6, with room for the cores and for cancellation

    def test_orthonormal_at_the_slots_that_are_real(self):
        """A frame that is orthonormal with its masks is refused with None, where its junk is real."""
        for function, *operands in self.of_two + self.of_one:
            with self.subTest(function=function.__name__), self.assertRaisesRegex(ValueError, r'\b%s\b' % function.__name__):
                function(*operands, None)

    def test_two_frames(self):
        """Two orthonormal frames that differ in the sign of one core, in one element of the stack, are two frames. Unsafe mode does not look."""
        for (k, name), c in zip(enumerate('DULR'), [(0, 0), (0, 1), (1, 0), (1, 2)]):
            cores = [A.copy() for A in self.frame.supercores]
            cores[k][(1, *c)] *= -1.0
            other = ut3.UT3FrameSupercores(*cores, self.frame.shape)
            for function, a, b in self.of_two:
                with self.subTest(name, function=function.__name__):
                    with self.assertRaisesRegex(ValueError, r'\b%s\b' % function.__name__):
                        function(a, type(b)(other, b.coordinates), self.masks)
                    with safety.unsafe():
                        function(a, type(b)(other, b.coordinates), self.masks)

    def test_one_frame_in_other_arrays(self):
        """Frames that agree at the real slots are one frame, whatever their padding holds."""
        real = ref.frame_real_slots(self.frame.shape, self.frame.N, self.masks)
        other = ut3.UT3FrameSupercores(*(np.where(r, A, -3.0 * A) for r, A in zip(real, self.frame.supercores)), self.frame.shape)
        for function, a, b in self.of_two:
            with self.subTest(function=function.__name__):
                result, expected = function(a, type(b)(other, b.coordinates), self.masks), function(a, b, self.masks)
                assert_close(result.astype(float), expected.astype(float))

    def test_masks_that_do_not_fit(self):
        """Masks that differ from those of the frame in one width, in d or in the stack, bare arrays, and none: that every slot is real is said with
        ``None``."""
        arrays = self.masks.data
        cases = [('the width of ' + name, (ut3.UT3FrameMasks(*arrays[:k], arrays[k][..., 1:], *arrays[k + 1:]),), ValueError)
                 for k, name in enumerate(('down', 'up', 'left', 'right'))]
        cases += [('d',                        (ut3.UT3FrameMasks(*(m[1:] for m in arrays)),), ValueError),
                  ('a stack axis of size one', (ut3.UT3FrameMasks(*(m[:, 1:] for m in arrays)),), ValueError),
                  ('bare masks',               (arrays,), TypeError),
                  ('masks left out',           (), TypeError)]
        for function, *operands in self.of_two + self.of_one:
            for name, given, error in cases:
                with self.subTest(name, function=function.__name__):
                    self.assert_refused(error, function, *operands, *given)

    def test_the_wrong_kind(self):
        """A vector where a covector belongs, a covector where a vector belongs, or a point, in each place."""
        for function, *operands in self.of_two + self.of_one:
            for k, x in enumerate(operands):
                for wrong in {VECTOR, COVECTOR, POINT} - {type(x)}:
                    given = [*operands]
                    given[k] = wrong(x.frame, tuple(A[:, 0] for A in x.coordinates) if wrong is POINT else x.coordinates)
                    with self.subTest(function=function.__name__, place=k, kind=wrong.__name__):
                        self.assert_refused(TypeError, function, *given, self.masks)

    def test_two_that_do_not_fit(self):
        """The two have one stack K, also where numpy would broadcast, one shape, also where the arrays have one, and one of each width."""
        D, U, L, R = self.frame.supercores
        other_shape, other_width = ut3.UT3FrameSupercores(D, U, L, R, (4, 5, 7)), ut3.UT3FrameSupercores(D, U[..., 1:, :], L, R, self.frame.shape)
        for function, a, b in self.of_two:
            for name, frame, cut in [('no K', self.frame, lambda V, H: (V[:, 0], H[:, 0])),
                                     ('K of size one', self.frame, lambda V, H: (V[:, :1], H[:, :1])),
                                     ('shape', other_shape, lambda V, H: (V, H)),
                                     ('nU', other_width, lambda V, H: (V[..., 1:, :], H))]:
                for k in range(2):
                    given = [a, b]
                    given[k] = type(given[k])(frame, cut(*given[k].coordinates))
                    with self.subTest(name, function=function.__name__, place=k):
                        self.assert_refused(ValueError, function, *given, self.masks)


if __name__ == '__main__':
    unittest.main()
