# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Vectors and covectors of the core space of a uniform T3.

A point of the core space is the two supercores ``(B, G)`` of a T3, each real entry a coordinate. So a vector ``(dB, dG)``, or a covector, is one row of
numbers, its real entries (``entries`` below), and the functions here are those of plain vectors, for each element of a stack:

- ``coordinate_dot(u, v)`` and ``pair(g, v)`` are the dot product, of two vectors and of a covector with a vector; ``coordinate_norm(v)`` is the norm;
- ``corewise_allclose(u, v)`` is ``|u - v| <= atol + rtol max(|u|, |v|)``;
- ``+``, ``-``, ``*``, ``/`` act entry by entry, within one of the two classes.

A stack is ``K + C``: a stack ``K`` of vectors at each point of a stack ``C``. The masks are the points', over ``C`` alone.
"""
import dataclasses
import importlib.util
import itertools
import unittest

import numpy as np

import t3toolbox.safety as safety
import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close

HAS_JAX = importlib.util.find_spec('jax') is not None
VECTOR, COVECTOR = CLASSES = (ut3.UT3CorewiseTangentSupercores, ut3.UT3CorewiseCotangentSupercores)

INPUTS = {                                        # the point, and the stack K of vectors there
    'no stack':                                   (dict(), ()),
    'two axes of vectors at one point':           (dict(), (2, 3)),
    'a vector at each point of two axes':         (dict(stack=(2, 3)), ()),
    'vectors at each point':                      (dict(stack=(2, 3)), (4,)),
    'one mode':                                   (dict(shape=(4,), N=6, stack=(2,)), (3,)),
    'an edge of rank 0, and one of rank n':       (dict(stack=(2,), tucker_ranks=np.array([[0, 4], [2, 3], [4, 1]])), ()),
    'a bond of rank 0, and legs of rank r':       (dict(stack=(2,), tt_ranks=np.array([[5, 1], [0, 3], [3, 2], [2, 5]])), ()),
    'Tucker ranks above the modes':               (dict(shape=(2, 5, 6), tucker_ranks=(3, 2, 3)), (3,)),
}


def random_vector(rng, cls, x, masks, K=()):
    """A vector or covector at ``x``, or a stack ``K`` of them: standard normal numbers at the real slots, and junk a thousand times as large elsewhere."""
    arrays = []
    for real in ref.real_slots(x.shape, x.N, masks):
        real = np.broadcast_to(real.reshape(real.shape[:1] + (1,) * len(K) + real.shape[1:]), real.shape[:1] + K + real.shape[1:])
        arrays.append(np.where(real, 1.0, 1e3) * rng.standard_normal(real.shape))
    return cls(tuple(arrays), x.shape)


def masks_at(masks, c):
    """The masks of point ``c`` of the stack ``C``."""
    return None if masks is None else ut3.UT3Masks(*(m[(slice(None),) + c] for m in masks.data))


def entries(v, masks, s=()):
    """The real entries of the element at place ``s`` of the stack ``K + C``, in one row."""
    c = () if masks is None else s[len(s) - len(masks.stack_shape):]
    element = ut3.UT3Supercores(*(A[(slice(None),) + s] for A in v.coordinates), v.shape)
    return np.concatenate([core.ravel() for cores in ref.real_blocks(element, masks_at(masks, c)) for core in cores])


def for_each(f, *vectors, masks):
    """``f`` of the entries of the vectors, for each element of their stack."""
    out = np.zeros(vectors[0].stack_shape)
    for s in np.ndindex(*out.shape):
        out[s] = f(*(entries(v, masks, s) for v in vectors))
    return out


class TestTheObjects(unittest.TestCase):
    """What the two classes hold, and what they refuse."""

    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_parts_and_sizes(self):
        """The two arrays as given, within the mode sizes; the mode sizes, d and the whole stack. All sizes differ from one another."""
        for cls in CLASSES:
            for stack in [(), (6,), (2, 6)]:
                with self.subTest(cls=cls.__name__, stack=stack):
                    dB, dG = self.rng.standard_normal((3,) + stack + (5, 9)), self.rng.standard_normal((3,) + stack + (4, 5, 4))
                    v = cls((dB, dG), (7, 8, 9))
                    for held_dB, held_dG in [v.coordinates, (v.tucker_coordinates, v.tt_coordinates)]:
                        assert_close(held_dG, dG)
                        for i, N_i in enumerate(v.shape):
                            assert_close(held_dB[i, ..., :N_i], dB[i, ..., :N_i])
                    self.assertEqual((v.d, v.stack_shape, v.shape), (3, stack, (7, 8, 9)))

    def test_parts_given_as_lists(self):
        """Lists, and mode sizes that are integers of numpy, are taken, and held as tuples."""
        dB, dG = np.zeros((3, 5, 9)), np.zeros((3, 4, 5, 4))
        for cls in CLASSES:
            for name, shape in [('a list', [7, 8, 9]), ('an array', np.array([7, 8, 9]))]:
                with self.subTest(name, cls=cls.__name__):
                    v = cls([dB, dG], shape)
                    self.assertEqual((v.shape, type(v.coordinates)), ((7, 8, 9), tuple))

    def test_repr(self):
        """It names the class and the sizes."""
        for cls in CLASSES:
            v = cls((np.zeros((3, 2, 6, 5, 9)), np.zeros((3, 2, 6, 4, 5, 4))), (7, 8, 9))
            for part in (cls.__name__, 'shape=(7, 8, 9)', 'N=9', 'n=5', 'r=4', 'stack_shape=(2, 6)'):
                with self.subTest(part, cls=cls.__name__):
                    self.assertIn(part, repr(v))

    def test_refuses_parts_that_do_not_fit(self):
        """Each size that two of the parts share, wrong in one of them; also in unsafe mode, and when ``validate`` is called on parts changed since."""
        dB, dG, shape = np.zeros((3, 2, 6, 5, 9)), np.zeros((3, 2, 6, 4, 5, 4)), (7, 8, 9)
        for cls in CLASSES:
            cls((dB, dG), shape).validate()                                     # these fit
            for name, coordinates, sizes, error in [
                ('d of dB',                        (dB[1:], dG), shape, ValueError),
                ('d of dG',                        (dB, dG[1:]), shape, ValueError),
                ('a mode size too few',            (dB, dG), (7, 8), ValueError),
                ('the Tucker width',               (dB[..., 1:, :], dG), shape, ValueError),
                ('the left TT width',              (dB, dG[..., 1:, :, :]), shape, ValueError),
                ('the right TT width',             (dB, dG[..., 1:]), shape, ValueError),
                ('a stack axis of size one',       (dB[:, 1:], dG), shape, ValueError),
                ('a stack axis too few',           (dB, dG[:, 0]), shape, ValueError),
                ('a mode larger than N',           (dB, dG), (7, 10, 9), ValueError),
                ('a mode size that is no integer', (dB, dG), (7, 8.5, 9), TypeError),
                ('one array',                      dB, shape, TypeError),
                ('no dG',                          (dB, None), shape, TypeError),
                ('one supercore',                  (dB,), shape, TypeError),
                ('ragged cores',                   (tuple(dB), tuple(dG)), shape, TypeError),
            ]:
                with self.subTest(name, cls=cls.__name__):
                    with self.assertRaisesRegex(error, cls.__name__):
                        cls(coordinates, sizes)
                    with safety.unsafe(), self.assertRaisesRegex(error, cls.__name__):
                        cls(coordinates, sizes)
                    changed = cls((dB, dG), shape)
                    object.__setattr__(changed, 'coordinates', coordinates)
                    object.__setattr__(changed, 'shape', sizes)
                    with self.assertRaisesRegex(error, cls.__name__):
                        changed.validate()

    def test_smallest_sizes(self):
        """At least one mode, as for the point: a limitation. A width may be 0."""
        for cls in CLASSES:
            with self.subTest(cls=cls.__name__):
                with self.assertRaisesRegex(ValueError, cls.__name__):
                    cls((np.zeros((0, 2, 5)), np.zeros((0, 3, 2, 3))), ())
                cls((np.zeros((2, 0, 5)), np.zeros((2, 0, 0, 0))), (4, 5))

    def test_parts_are_not_replaced(self):
        """The object is frozen, so parts that fitted when it was made still do."""
        x, masks = ref.random_t3(self.rng)
        for cls in CLASSES:
            v = random_vector(self.rng, cls, x, masks)
            for name in ('coordinates', 'shape'):
                with self.subTest(name, cls=cls.__name__), self.assertRaises(dataclasses.FrozenInstanceError):
                    setattr(v, name, getattr(v, name))

    def test_equality_is_refused(self):
        """``u == v`` is an error that names the function which measures how far apart they are. An object is equal to itself, and has no hash."""
        x, masks = ref.random_t3(self.rng)
        for cls in CLASSES:
            with self.subTest(cls=cls.__name__):
                v = random_vector(self.rng, cls, x, masks)
                self.assertTrue(v == v)
                with self.assertRaisesRegex(TypeError, 'ut3.coordinate_norm'):
                    v == v.copy()
                with self.assertRaisesRegex(TypeError, 'ut3.coordinate_norm'):
                    v != v.copy()
                with self.assertRaises(TypeError):
                    hash(v)

    def test_copy(self):
        """The same entries, in arrays of its own: writing to the arrays of the one leaves the other as it was."""
        for cls, C in itertools.product(CLASSES, ((), (2,))):
            with self.subTest(cls=cls.__name__, C=C):
                x, masks = ref.random_t3(self.rng, stack=C)
                v = random_vector(self.rng, cls, x, masks)
                expected = {c: entries(v, masks, c) for c in np.ndindex(*C)}
                w = v.copy()
                for A in v.coordinates:
                    A[:] = 0.0
                self.assertIs(type(w), cls)
                for c in np.ndindex(*C):
                    assert_close(entries(w, masks, c), expected[c])

    def test_zeros(self):
        """The zero vector or covector at x, or a stack K of them in front of the stack of x; it has the widths of x, so it can be added to one there."""
        for cls, C in itertools.product(CLASSES, ((), (2, 3))):
            x, masks = ref.random_t3(self.rng, stack=C)
            for K, zero in [((), cls.zeros(x)), ((4,), cls.zeros(x, (4,))), ((4, 5), cls.zeros(x, stack=(4, 5)))]:
                with self.subTest(cls=cls.__name__, K=K, C=C):
                    self.assertIs(type(zero), cls)
                    self.assertEqual([A.shape for A in zero.coordinates], [A.shape[:1] + K + A.shape[1:] for A in x.supercores])
                    self.assertEqual(zero.shape, x.shape)
                    for s in np.ndindex(*K, *C):
                        assert_close(entries(zero, masks, s), 0.0 * entries(zero, masks, s), scale=1.0)
            with self.subTest('at what is no point', cls=cls.__name__), self.assertRaisesRegex(TypeError, 'zeros'):
                cls.zeros(cls.zeros(x))

    @unittest.skipUnless(HAS_JAX, 'needs jax')
    def test_to_jax_and_to_numpy(self):
        """The same numbers on the other library."""
        for cls, C in itertools.product(CLASSES, ((), (2,))):
            with self.subTest(cls=cls.__name__, C=C):
                x, masks = ref.random_t3(self.rng, stack=C)
                v = random_vector(self.rng, cls, x, masks)
                y = v.to_jax()
                z = y.to_numpy()
                for w in (y, z):
                    self.assertIs(type(w), cls)
                    self.assertEqual(w.shape, v.shape)
                    for c in np.ndindex(*C):
                        assert_close(entries(w, masks, c), entries(v, masks, c))
                self.assertEqual([type(A) for A in z.coordinates], [np.ndarray] * 2)
                self.assertNotIn(np.ndarray, [type(A) for A in y.coordinates])

    @unittest.skipUnless(HAS_JAX, 'needs jax')
    def test_zeros_at_a_point_on_jax(self):
        """They are on jax."""
        x, _ = ref.random_t3(self.rng)
        for cls in CLASSES:
            with self.subTest(cls=cls.__name__):
                self.assertNotIn(np.ndarray, [type(A) for A in cls.zeros(x.to_jax()).coordinates])

    @unittest.skipUnless(HAS_JAX, 'needs jax')
    def test_contains_jax(self):
        """True if one of the two arrays is on jax, whichever it is."""
        x, masks = ref.random_t3(self.rng)
        for cls in CLASSES:
            v = random_vector(self.rng, cls, x, masks)
            on_jax = v.to_jax()
            for name, coordinates, expected in [('neither', v.coordinates, False), ('both', on_jax.coordinates, True),
                                                ('dB', (on_jax.coordinates[0], v.coordinates[1]), True),
                                                ('dG', (v.coordinates[0], on_jax.coordinates[1]), True)]:
                with self.subTest(name, cls=cls.__name__):
                    self.assertIs(cls(coordinates, x.shape).contains_jax, expected)


class TestUnstackAndStack(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_unstack(self):
        """Nested tuples of the shape of K + C; the leaf at place s is element s, with no stack. With no stack it is one object, in no tuple."""
        for name, (options, K) in INPUTS.items():
            x, masks = ref.random_t3(self.rng, **options)
            for cls in CLASSES:
                with self.subTest(name, cls=cls.__name__):
                    v = random_vector(self.rng, cls, x, masks, K)
                    tree = v.unstack()
                    for s in np.ndindex(*v.stack_shape):
                        leaf = tree
                        for size, k in zip(v.stack_shape, s):
                            self.assertEqual((type(leaf), len(leaf)), (tuple, size))
                            leaf = leaf[k]
                        self.assertEqual((type(leaf), leaf.stack_shape, leaf.shape), (cls, (), x.shape))
                        assert_close(entries(leaf, masks_at(masks, s[len(K):])), entries(v, masks, s))

    def test_stack(self):
        """Vectors at a stack C of points, in nested tuples of the shape K: a stack K + C, and element k + c is element c of the one at place k."""
        x, masks = ref.random_t3(self.rng, stack=(4,))
        for cls in CLASSES:
            v = [[random_vector(self.rng, cls, x, masks) for _ in range(3)] for _ in range(2)]
            for name, tree, K in [('one axis', tuple(v[0]), (3,)), ('two axes', tuple(tuple(row) for row in v), (2, 3))]:
                with self.subTest(name, cls=cls.__name__):
                    stacked = cls.stack(tree)
                    self.assertEqual((type(stacked), stacked.stack_shape, stacked.shape), (cls, K + (4,), x.shape))
                    for k in np.ndindex(*K):
                        for c in range(4):
                            one = v[0][k[0]] if len(k) == 1 else v[k[0]][k[1]]
                            assert_close(entries(stacked, masks, k + (c,)), entries(one, masks, (c,)))

    def test_stack_undoes_unstack(self):
        """The same elements at the same places: of any stack, vectors at one point and at points of different ranks."""
        for name, (options, K) in INPUTS.items():
            x, masks = ref.random_t3(self.rng, **options)
            for cls in CLASSES:
                with self.subTest(name, cls=cls.__name__):
                    v = random_vector(self.rng, cls, x, masks, K)
                    again = cls.stack(v.unstack())
                    self.assertEqual((type(again), again.stack_shape, again.shape), (cls, v.stack_shape, x.shape))
                    for s in np.ndindex(*v.stack_shape):
                        assert_close(entries(again, masks, s), entries(v, masks, s))

    def test_stack_refuses_what_does_not_fit(self):
        """Elements of two classes or of two layouts, branches of two lengths, and no elements."""
        x, masks = ref.random_t3(self.rng, stack=(2,), N=7)
        dB, dG = random_vector(self.rng, VECTOR, x, masks).coordinates
        for cls, other_class in (CLASSES, CLASSES[::-1]):
            v = cls((dB, dG), x.shape)
            for name, tree, error in [
                ('the other class',      (v, other_class((dB, dG), x.shape)), TypeError),
                ('a point',              (v, x), TypeError),
                ('another shape',        (v, cls((dB, dG), (4, 5, 7))), ValueError),
                ('another N',            (v, cls((dB[..., :6], dG), x.shape)), ValueError),
                ('another n',            (v, cls((dB[..., 1:, :], dG[..., 1:, :]), x.shape)), ValueError),
                ('another r',            (v, cls((dB, dG[..., 1:, :, 1:]), x.shape)), ValueError),
                ('another stack',        (v, cls((dB[:, :1], dG[:, :1]), x.shape)), ValueError),
                ('branches of 2 and 1',  ((v, v), (v,)), ValueError),
                ('none',                 (), ValueError),
            ]:
                with self.subTest(name, cls=cls.__name__), self.assertRaises(error):
                    cls.stack(tree)


class TestArithmetic(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """Entry by entry, for each element of the stack; the result is of the class of the operands."""
        s = -2.5
        for name, (options, K) in INPUTS.items():
            x, masks = ref.random_t3(self.rng, **options)
            for cls in CLASSES:
                u, v = (random_vector(self.rng, cls, x, masks, K) for _ in range(2))
                for op, result, expected in [
                    ('u + v',      u + v,           lambda a, b: a + b),
                    ('u - v',      u - v,           lambda a, b: a - b),
                    ('-u',         -u,              lambda a, b: -a),
                    ('u * s',      u * s,           lambda a, b: a * s),
                    ('s * u',      s * u,           lambda a, b: a * s),
                    ('u / s',      u / s,           lambda a, b: a / s),
                ]:
                    with self.subTest(name, op=op, cls=cls.__name__):
                        self.assertEqual((type(result), result.shape, result.stack_shape), (cls, u.shape, u.stack_shape))
                        for c in np.ndindex(*u.stack_shape):
                            assert_close(entries(result, masks, c), expected(entries(u, masks, c), entries(v, masks, c)))

    def test_one_number_for_each_vector(self):
        """The entries of each element ``c`` of the stack K + C times ``s[c]``, and divided by it."""
        for name, (options, K) in INPUTS.items():
            x, masks = ref.random_t3(self.rng, **options)
            for cls in CLASSES:
                v = random_vector(self.rng, cls, x, masks, K)
                s = np.array(self.rng.choice([-1.0, 1.0], v.stack_shape) * self.rng.uniform(0.5, 2.0, v.stack_shape))
                for op, w, factor in [('v * s', v * s, s), ('s * v', s * v, s), ('v / s', v / s, 1 / s)]:
                    with self.subTest(name, op=op, cls=cls.__name__):
                        self.assertEqual((type(w), w.shape, w.stack_shape), (cls, v.shape, v.stack_shape))
                        for c in np.ndindex(*v.stack_shape):
                            assert_close(entries(w, masks, c), factor[c] * entries(v, masks, c))

    def test_kinds_of_numbers(self):
        """A number is an integer, a number of numpy or an array without axes, also on the left, where numpy would otherwise take over."""
        x, masks = ref.random_t3(self.rng)
        v = random_vector(self.rng, VECTOR, x, masks)
        for name, s in [('int', 2), ('numpy', np.float64(2.0)), ('an array', np.array(2.0))]:
            with self.subTest(name):
                assert_close(entries(v * s, masks), 2.0 * entries(v, masks))
                assert_close(entries(s * v, masks), 2.0 * entries(v, masks))
                assert_close(entries(v / s, masks), 0.5 * entries(v, masks))

    def test_a_tiny_divisor(self):
        """The quotient of two tiny numbers is an ordinary one: (1e-305 v) / 1e-310 is 1e5 v."""
        x, masks = ref.random_t3(self.rng)
        v = random_vector(self.rng, VECTOR, x, masks)
        with np.errstate(over='ignore', invalid='ignore'):
            w = (v * 1e-305) / 1e-310
        assert_close(entries(w, masks), 1e5 * entries(v, masks))

    def test_refuses_other_classes(self):
        """A vector and a covector are not added, nor is either of them with a number or an array."""
        x, masks = ref.random_t3(self.rng, stack=(2,))
        for cls, other_class in (CLASSES, CLASSES[::-1]):
            v = random_vector(self.rng, cls, x, masks)
            for name, other in [('the other class', other_class(v.coordinates, v.shape)), ('a number', 1.0), ('an array', np.ones(2))]:
                for op, call in [('v + w', lambda: v + other), ('w + v', lambda: other + v), ('v - w', lambda: v - other), ('w - v', lambda: other - v)]:
                    with self.subTest(name, op=op, cls=cls.__name__), self.assertRaises(TypeError):
                        call()

    def test_refuses_a_point(self):
        """The point ``x + v`` is ``ut3.COREWISE.retract``, which the error names."""
        x, masks = ref.random_t3(self.rng)
        for cls in CLASSES:
            v = random_vector(self.rng, cls, x, masks)
            for op, call, named in [('v + x', lambda: v + x, 'COREWISE.retract'), ('v - x', lambda: v - x, 'COREWISE.retract'),
                                    ('x + v', lambda: x + v, 'COREWISE.retract'), ('x - v', lambda: x - v, 'COREWISE.retract')]:
                with self.subTest(op=op, cls=cls.__name__), self.assertRaisesRegex(TypeError, named):
                    call()

    def test_refuses_another_layout(self):
        """Two of a sum have one shape, one stack and one N, n and r. In particular one vector is not added to each of a stack."""
        x, masks = ref.random_t3(self.rng, stack=(2,), N=7)
        for cls in CLASSES:
            v = random_vector(self.rng, cls, x, masks)
            dB, dG = v.coordinates
            for name, coordinates, shape in [
                ('shape', (dB, dG), (4, 5, 7)), ('N', (dB[..., :6], dG), x.shape), ('n', (dB[..., 1:, :], dG[..., 1:, :]), x.shape),
                ('r', (dB, dG[..., 1:, :, 1:]), x.shape), ('a stack of one', (dB[:, :1], dG[:, :1]), x.shape), ('no stack', (dB[:, 0], dG[:, 0]), x.shape),
            ]:
                w = cls(coordinates, shape)
                with self.subTest(name, cls=cls.__name__):
                    with self.assertRaises(ValueError):
                        v + w
                    with self.assertRaises(ValueError):
                        w - v

    def test_refuses_multiples_by_what_is_not_a_number(self):
        """One number, or one for each vector of the stack: not one for each point or for each of K alone, which numpy would broadcast, not a vector and
        not a point."""
        x, masks = ref.random_t3(self.rng, stack=(6,), N=6, r=6)
        for cls in CLASSES:
            v = random_vector(self.rng, cls, x, masks, (2,))
            for name, s in [('one for each point', np.ones(6)), ('one for each of K', np.ones((2, 1))), ('an array of one', np.ones(1)), ('a list', [2.0]), ('None', None),
                            ('a vector', v), ('a point', x)]:
                for op, call in [('v * s', lambda: v * s), ('s * v', lambda: s * v), ('v / s', lambda: v / s)]:
                    with self.subTest(name, op=op, cls=cls.__name__), self.assertRaises((TypeError, ValueError)):
                        call()


class TestCorewiseApplyMasks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def test_definition(self):
        """The real entries as they are, and zero elsewhere: at the slots that are not real, and past the mode sizes. ``v`` stays as it was."""
        for name, (options, K) in INPUTS.items():
            x, masks = ref.random_t3(self.rng, **options)
            every_slot = ut3.UT3Masks(*(np.ones_like(m) for m in masks.data))
            for given, real_masks in [(masks, masks), (None, every_slot)]:
                with self.subTest(name, every_slot_real=given is None):
                    v = random_vector(self.rng, VECTOR, x, masks, K)
                    before = [A.copy() for A in v.coordinates]
                    w = ut3.corewise_apply_masks(v, given)
                    self.assertEqual((type(w), w.shape, w.stack_shape), (VECTOR, v.shape, v.stack_shape))
                    for s in np.ndindex(*v.stack_shape):
                        at_s = (slice(None),) + s
                        for A, A_before, real in zip(w.coordinates, before, ref.real_slots(x.shape, x.N, masks_at(real_masks, s[len(K):]))):
                            assert_close(A[at_s], np.where(real, A_before[at_s], 0.0))
                    for A, A_before in zip(v.coordinates, before):
                        assert_close(A, A_before)


class TestCoordinateDot(unittest.TestCase):
    def test_definition(self):
        """The dot product of the real entries, for each element of the stack; with ``None`` for the masks, of all entries within the mode sizes."""
        rng = np.random.default_rng(4)
        for name, (options, K) in INPUTS.items():
            x, masks = ref.random_t3(rng, **options)
            u, v = (random_vector(rng, VECTOR, x, masks, K) for _ in range(2))
            for given in (masks, None):
                with self.subTest(name, every_slot_real=given is None):
                    assert_close(ut3.coordinate_dot(u, v, given), for_each(np.dot, u, v, masks=given))


class TestCoordinateNorm(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5)

    def test_definition(self):
        """The norm of the row of real entries, for each element of the stack; with ``None`` for the masks, of all entries within the mode sizes."""
        for name, (options, K) in INPUTS.items():
            x, masks = ref.random_t3(self.rng, **options)
            v = random_vector(self.rng, VECTOR, x, masks, K)
            for given in (masks, None):
                with self.subTest(name, every_slot_real=given is None):
                    assert_close(ut3.coordinate_norm(v, given), for_each(np.linalg.norm, v, masks=given))

    def test_zero(self):
        """|0| = 0, whatever the padding holds."""
        x, masks = ref.random_t3(self.rng)
        v = random_vector(self.rng, VECTOR, x, masks)
        zero = VECTOR(tuple(np.where(real, 0.0, A) for A, real in zip(v.coordinates, ref.real_slots(x.shape, x.N, masks))), x.shape)
        assert_close(ut3.coordinate_norm(zero, masks), 0.0, scale=1.0)

    def test_very_large_and_very_small(self):
        """|s v| = |s| |v| also where the square of the norm overflows or underflows."""
        x, masks = ref.random_t3(self.rng)
        v = random_vector(self.rng, VECTOR, x, masks)
        with np.errstate(over='ignore'):
            norms = [ut3.coordinate_norm(s * v, masks) / s for s in (1e200, 1e-200)]
        assert_close(norms, [np.linalg.norm(entries(v, masks))] * 2)


class TestPair(unittest.TestCase):
    def test_definition(self):
        """The dot product of the real entries of the covector and of the vector, for each element of the stack; ``None``: of all entries within the
        mode sizes."""
        rng = np.random.default_rng(6)
        for name, (options, K) in INPUTS.items():
            x, masks = ref.random_t3(rng, **options)
            g, v = (random_vector(rng, cls, x, masks, K) for cls in (COVECTOR, VECTOR))
            for given in (masks, None):
                with self.subTest(name, every_slot_real=given is None):
                    assert_close(ut3.pair(g, v, given), for_each(np.dot, g, v, masks=given))


class TestCorewiseAllclose(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def distance_and_size(self, u, v, masks):
        """``|u - v|`` and ``max(|u|, |v|)`` for each element of the stack."""
        return (for_each(lambda a, b: np.linalg.norm(a - b), u, v, masks=masks),
                for_each(lambda a, b: max(np.linalg.norm(a), np.linalg.norm(b)), u, v, masks=masks))

    def test_definition(self):
        """|u - v| <= rtol max(|u|, |v|) for each element of the stack, whichever of the two is larger: tried a millionth below and above the ratio
        |u - v| / max(|u|, |v|) of each element, where its answer turns from False to True."""
        for name, (options, K) in INPUTS.items():
            x, masks = ref.random_t3(self.rng, **options)
            for cls in CLASSES:
                u, v = (random_vector(self.rng, cls, x, masks, K) for _ in range(2))
                for a, b in [(u, 3.0 * v), (3.0 * v, u)]:
                    for given in (masks, None):
                        distance, size = self.distance_and_size(a, b, given)
                        with self.subTest(name, cls=cls.__name__, every_slot_real=given is None):
                            for turn in np.ravel(distance / size):
                                for rtol in (turn * (1 - 1e-6), turn * (1 + 1e-6)):
                                    np.testing.assert_array_equal(ut3.corewise_allclose(a, b, given, rtol), distance <= rtol * size)

    def test_atol(self):
        """|u - v| <= atol + rtol max(|u|, |v|): atol alone, and with an rtol that gives half of the bound."""
        x, masks = ref.random_t3(self.rng, stack=(2, 3))
        u, v = (random_vector(self.rng, VECTOR, x, masks) for _ in range(2))
        distance, size = self.distance_and_size(u, v, masks)
        for c in np.ndindex(2, 3):
            for near in (1 - 1e-6, 1 + 1e-6):
                atol, rtol = near * distance[c], near * distance[c] / size[c]
                np.testing.assert_array_equal(ut3.corewise_allclose(u, v, masks, 0.0, atol), distance <= atol)
                np.testing.assert_array_equal(ut3.corewise_allclose(u, v, masks, rtol / 2, atol / 2), distance <= atol / 2 + rtol / 2 * size)

    def test_default_rtol(self):
        """By default |u - v| <= 1e-9 max(|u|, |v|): a factor 1 + 1e-10 is close, 1 + 1e-8 is not. An rtol of zero is not the default."""
        x, masks = ref.random_t3(self.rng)
        u = random_vector(self.rng, VECTOR, x, masks)
        self.assertTrue(ut3.corewise_allclose(u, (1 + 1e-10) * u, masks))
        self.assertFalse(ut3.corewise_allclose(u, (1 + 1e-8) * u, masks))
        self.assertFalse(ut3.corewise_allclose(u, (1 + 1e-10) * u, masks, rtol=0.0))

    def test_default_rtol_follows_the_safety_mode(self):
        """It is the tolerance that ``safety.safe`` sets, and 1e-9 in unsafe mode: a factor 1 + 1e-8 is close at 1e-7 only."""
        x, masks = ref.random_t3(self.rng)
        u = random_vector(self.rng, VECTOR, x, masks)
        with safety.safe(rtol_double=1e-7):
            self.assertTrue(ut3.corewise_allclose(u, (1 + 1e-8) * u, masks))
        with safety.unsafe():
            self.assertTrue(ut3.corewise_allclose(u, (1 + 1e-10) * u, masks))
            self.assertFalse(ut3.corewise_allclose(u, (1 + 1e-8) * u, masks))

    def test_zero_and_another(self):
        """0 is close to 0, and not to another vector however small: |v| <= rtol |v| is false."""
        x, masks = ref.random_t3(self.rng)
        v = random_vector(self.rng, VECTOR, x, masks)
        self.assertTrue(ut3.corewise_allclose(0.0 * v, 0.0 * v, masks))
        self.assertFalse(ut3.corewise_allclose(0.0 * v, 1e-30 * v, masks))

    def test_very_large_and_very_small(self):
        """v and 2 v are not close, also where the square of the norm overflows or underflows."""
        x, masks = ref.random_t3(self.rng)
        v = random_vector(self.rng, VECTOR, x, masks)
        with np.errstate(over='ignore'):
            close = [bool(ut3.corewise_allclose(s * v, 2 * s * v, masks)) for s in (1e200, 1e-200)]
        self.assertEqual(close, [False, False])


class TestWhatTheFunctionsRefuse(unittest.TestCase):
    """One table for the five functions that take masks."""

    def setUp(self):
        self.rng = np.random.default_rng(8)
        self.x, self.masks = ref.random_t3(self.rng, stack=(2, 3), N=7)
        self.g, self.v = (random_vector(self.rng, cls, self.x, self.masks, (4,)) for cls in (COVECTOR, VECTOR))

    def test_masks_that_do_not_fit(self):
        """Masks that differ from those of the point in one size or in their stack, bare arrays, and none: that every slot is real is said with ``None``.
        Also in unsafe mode."""
        g, v, (mn, mr) = self.g, self.v, self.masks.data
        for function, operands in [(ut3.corewise_apply_masks, (v,)), (ut3.coordinate_dot, (v, v)), (ut3.coordinate_norm, (v,)), (ut3.pair, (g, v)),
                                   (ut3.corewise_allclose, (v, v)), (ut3.corewise_allclose, (g, g))]:
            for name, given, error in [
                ('the Tucker width',         (ut3.UT3Masks(mn[..., 1:], mr),), ValueError),
                ('the TT width',             (ut3.UT3Masks(mn, mr[..., 1:]),), ValueError),
                ('d',                        (ut3.UT3Masks(mn[1:], mr[1:]),), ValueError),
                ('a stack axis of size one', (ut3.UT3Masks(mn[:, 1:], mr[:, 1:]),), ValueError),
                ('the first stack axis',     (ut3.UT3Masks(mn[:, :, 0], mr[:, :, 0]),), ValueError),        # (2,) begins C and does not end K + C
                ('bare masks',               ((mn, mr),), TypeError),
                ('masks left out',           (), TypeError),
            ]:
                with self.subTest(name, function=function.__name__):
                    with self.assertRaisesRegex(error, function.__name__):
                        function(*operands, *given)
                    with safety.unsafe(), self.assertRaisesRegex(error, function.__name__):
                        function(*operands, *given)

    def test_the_wrong_kind(self):
        """The metric is of two vectors, a covector is applied to a vector, and two of one kind are compared. A point is neither."""
        g, v, x, masks = self.g, self.v, self.x, self.masks
        for function, operands in [(ut3.corewise_apply_masks, [(g,), (x,)]), (ut3.coordinate_norm, [(g,), (x,)]),
                                   (ut3.coordinate_dot, [(g, v), (v, g), (g, g), (x, x)]), (ut3.pair, [(v, g), (v, v), (g, g), (x, x)]),
                                   (ut3.corewise_allclose, [(g, v), (v, g), (x, x)])]:
            for given in operands:
                with self.subTest(function=function.__name__, kinds=str([type(w).__name__ for w in given])):
                    with self.assertRaisesRegex(TypeError, function.__name__):
                        function(*given, masks)

    def test_two_that_do_not_fit(self):
        """The two operands have one shape, one stack and one N, n and r."""
        g, v, masks = self.g, self.v, self.masks
        for function, a, cls in [(ut3.coordinate_dot, v, VECTOR), (ut3.pair, g, VECTOR), (ut3.corewise_allclose, v, VECTOR), (ut3.corewise_allclose, g, COVECTOR)]:
            dB, dG = a.coordinates
            for name, coordinates, shape in [('shape', (dB, dG), (4, 5, 7)), ('N', (dB[..., :6], dG), a.shape),
                                             ('n', (dB[..., 1:, :], dG[..., 1:, :]), a.shape), ('r', (dB, dG[..., 1:, :, 1:]), a.shape),
                                             ('one vector and four', (dB[:, 0], dG[:, 0]), a.shape), ('K of size one', (dB[:, :1], dG[:, :1]), a.shape)]:
                with self.subTest(name, function=function.__name__), self.assertRaises(ValueError):
                    function(a, cls(coordinates, shape), masks)


if __name__ == '__main__':
    unittest.main()
