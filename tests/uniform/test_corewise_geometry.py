# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The flat geometry of the core space, ``ut3.COREWISE``, and the same with shared Tucker factors, ``ut3.shared(ut3.COREWISE, sharing)``.

A point is the two supercores ``(B, G)`` of a T3 and a vector ``(dB, dG)`` a change of them. Their real entries are the coordinates of a Euclidean space:

- ``inner(u, v)`` is the dot of the real entries, and ``norm(v)`` its root;
- ``riesz(g)`` is the vector with ``inner(riesz(g), v) = g(v)`` for every ``v``, so it has the entries of ``g``;
- ``retract(x, v)`` is ``x + v``, and ``base_point(x)`` is ``x``.

Shared, the space is the subspace whose Tucker cores are equal within each group of modes. The point of it nearest to a given one has at every mode of a
group the mean of the group's Tucker cores. That is ``base_point(x)``. It is ``riesz(g)`` too: ``v`` is in the subspace, so ``g(v)`` is the dot of ``v``
with the orthogonal projection of ``g`` onto it.

``inner``, ``norm`` and ``riesz`` answer for each element of a stack ``K + C``, a stack ``K`` of vectors at each point of a stack ``C``.
"""
import unittest

import numpy as np

import t3toolbox.safety as safety
import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close

VECTOR, COVECTOR = ut3.UT3CorewiseTangentSupercores, ut3.UT3CorewiseCotangentSupercores


def inputs(rng):
    """``name, x, masks, K``: points, and the stack of vectors at each."""
    for name, options, K in [('no stack',                              dict(), ()),
                             ('two axes of vectors at one point',      dict(), (4, 2)),
                             ('a vector at each point of two axes',    dict(stack=(2, 3)), ()),
                             ('vectors at each point',                 dict(stack=(2, 3)), (4,)),
                             ('as many vectors as points, one mode',   dict(stack=(2,), shape=(4,), N=6), (2,)),
                             ('a Tucker edge and a bond of rank 0',    dict(stack=(2,), tucker_ranks=np.array([[0, 4], [2, 3], [4, 1]]),
                                                                            tt_ranks=np.array([[2, 1], [2, 3], [3, 0], [3, 5]])), ()),
                             ('Tucker ranks above the modes',          dict(shape=(2, 5, 6), tucker_ranks=(3, 2, 3)), (3,))]:
        yield (name, *ref.random_t3(rng, **options), K)


def shared_inputs(rng):
    """``sharing, x, masks, K``: the masks are equal within each group of modes, and the Tucker cores of ``x`` are not."""
    for sharing, shape, stack, K in [('aba', (4, 5, 4), (), ()), ('aba', (4, 5, 4), (2, 3), ()), ('aabab', (4, 4, 5, 4, 5), (2,), (3, 2)),
                                     ('abc', (4, 5, 6), (2,), ()),                          # shares nothing
                                     ('aba', (1, 2, 1), (2, 3), (3,))]:                     # Tucker ranks above the modes
        x, masks = ref.random_t3(rng, shape, stack, junk=1.0)
        yield sharing, x, ref.tied(x, masks, sharing)[1], K


def every_slot_real(rng, shape=(4, 5, 4)):
    """A point and its masks, on which every slot is real. What is stored past the mode sizes is still no part of it."""
    return ref.random_t3(rng, shape, (2,), N=7, tucker_ranks=4, tt_ranks=5)


def over(A, K):
    """``A``, of shape ``(d,) + rest``, with axes of size one for a stack ``K`` after the mode axis."""
    return np.expand_dims(A, tuple(range(1, 1 + len(K))))


def real_part(z, masks, K=()):
    """The two arrays of a point, or of a vector or a covector with a stack ``K``, with zeros wherever a slot is not real."""
    arrays = z.supercores if isinstance(z, ut3.UT3Supercores) else z.coordinates
    return [np.where(over(real, K), A, 0.0) for real, A in zip(ref.real_slots(z.shape, arrays[0].shape[-1], masks), arrays)]


def means(B, sharing):
    """At each mode, the mean of the Tucker cores of its group."""
    return np.stack([np.mean([B_j for B_j, other in zip(B, sharing) if other == label], axis=0) for label in sharing])


def dots(u, v, masks, K):
    """The dot of the real entries of ``u`` and ``v``, for each element of the stack."""
    (dB, dG), (eB, eG) = real_part(u, masks, K), real_part(v, masks, K)
    return np.sum(dB * eB, axis=(0, -2, -1)) + np.sum(dG * eG, axis=(0, -3, -2, -1))


def tied_vector(rng, x, masks, sharing, K=()):
    """A vector whose Tucker cores are equal within each group at the real slots, and not elsewhere."""
    v = ref.random_corewise_vector(rng, x, masks, K)
    dB, dG = v.coordinates
    first = [sharing.index(label) for label in sharing]
    return VECTOR((np.where(over(ref.real_slots(x.shape, x.N, masks)[0], K), dB[first], dB), dG), x.shape)


class TestRepr(unittest.TestCase):
    def test_is_the_expression_that_makes_it(self):
        """Evaluated, it gives the geometry, with its labels."""
        self.assertIs(eval(repr(ut3.COREWISE)), ut3.COREWISE)
        for sharing in [(0, 0, 1), ('in', 'out', 'in'), ('a', 'b', 'c')]:
            again = eval(repr(ut3.shared(ut3.COREWISE, sharing)))
            self.assertEqual((type(again), again.sharing), (type(ut3.COREWISE), sharing))


class TestBasePoint(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def assert_point(self, p, p_masks, B, G, masks):
        """The point has the real entries ``B, G``, and these masks."""
        self.assertIs(type(p), ut3.UT3Supercores)
        for given, expected in zip(p_masks.data, masks.data):
            np.testing.assert_array_equal(given, expected)
        for A, expected in zip(real_part(p, masks), (B, G)):
            assert_close(A, expected)

    def test_definition(self):
        """x and its masks."""
        for name, x, masks, _ in inputs(self.rng):
            with self.subTest(name):
                self.assert_point(*ut3.COREWISE.base_point(x, masks), *real_part(x, masks), masks)

    def test_shared(self):
        """The mean Tucker core of each group; the TT cores and the masks of x."""
        for sharing, x, masks, _ in shared_inputs(self.rng):
            with self.subTest(sharing, stack=x.stack_shape):
                B, G = real_part(x, masks)
                self.assert_point(*ut3.shared(ut3.COREWISE, sharing).base_point(x, masks), means(B, sharing), G, masks)

    def test_without_masks_every_slot_is_real(self):
        """None is the masks that are true everywhere, and those are returned."""
        x, masks = every_slot_real(self.rng)
        B, G = real_part(x, masks)
        self.assert_point(*ut3.COREWISE.base_point(x, None), B, G, masks)
        self.assert_point(*ut3.shared(ut3.COREWISE, 'aba').base_point(x, None), means(B, 'aba'), G, masks)


class TestRiesz(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def assert_vector(self, v, dB, dG, masks, K):
        """The vector has the real entries ``dB, dG``."""
        self.assertIs(type(v), VECTOR)
        for A, expected in zip(real_part(v, masks, K), (dB, dG)):
            assert_close(A, expected)

    def test_definition(self):
        """The vector with the entries of g."""
        for name, x, masks, K in inputs(self.rng):
            with self.subTest(name):
                g = ref.random_corewise_vector(self.rng, x, masks, K, COVECTOR)
                self.assert_vector(ut3.COREWISE.riesz(g, masks), *real_part(g, masks, K), masks, K)

    def test_shared(self):
        """The mean Tucker core of each group, and the TT cores of g."""
        for sharing, x, masks, K in shared_inputs(self.rng):
            with self.subTest(sharing, stack=x.stack_shape):
                g = ref.random_corewise_vector(self.rng, x, masks, K, COVECTOR)
                dB, dG = real_part(g, masks, K)
                self.assert_vector(ut3.shared(ut3.COREWISE, sharing).riesz(g, masks), means(dB, sharing), dG, masks, K)

    def test_shared_represents_the_covector(self):
        """<riesz(g), v> = g(v) for a tied v: the reason for the mean, and not the sum over a group."""
        for sharing, x, masks, K in shared_inputs(self.rng):
            with self.subTest(sharing, stack=x.stack_shape):
                g, v = ref.random_corewise_vector(self.rng, x, masks, K, COVECTOR), tied_vector(self.rng, x, masks, sharing, K)
                assert_close(dots(ut3.shared(ut3.COREWISE, sharing).riesz(g, masks), v, masks, K), dots(g, v, masks, K))

    def test_without_masks_every_slot_is_real(self):
        """None is the masks that are true everywhere."""
        x, masks = every_slot_real(self.rng)
        g = ref.random_corewise_vector(self.rng, x, masks, (3,), COVECTOR)
        dB, dG = real_part(g, masks, (3,))
        self.assert_vector(ut3.COREWISE.riesz(g, None), dB, dG, masks, (3,))
        self.assert_vector(ut3.shared(ut3.COREWISE, 'aba').riesz(g, None), means(dB, 'aba'), dG, masks, (3,))


class TestInner(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """The dot of the real entries, for each element of the stack."""
        for name, x, masks, K in inputs(self.rng):
            with self.subTest(name):
                u, v = (ref.random_corewise_vector(self.rng, x, masks, K) for _ in range(2))
                assert_close(ut3.COREWISE.inner(u, v, masks), dots(u, v, masks, K))

    def test_shared(self):
        """The same: the core of a group counts once for each of its modes. The vectors need not be tied."""
        for sharing, x, masks, K in shared_inputs(self.rng):
            with self.subTest(sharing, stack=x.stack_shape):
                u, v = (ref.random_corewise_vector(self.rng, x, masks, K) for _ in range(2))
                assert_close(ut3.shared(ut3.COREWISE, sharing).inner(u, v, masks), dots(u, v, masks, K))

    def test_without_masks_every_slot_is_real(self):
        """None is the masks that are true everywhere."""
        x, masks = every_slot_real(self.rng)
        u, v = (ref.random_corewise_vector(self.rng, x, masks, (3,)) for _ in range(2))
        for geometry in (ut3.COREWISE, ut3.shared(ut3.COREWISE, 'aba')):
            with self.subTest(repr(geometry)):
                assert_close(geometry.inner(u, v, None), dots(u, v, masks, (3,)))


class TestNorm(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def test_definition(self):
        """The root of the sum of the squares of the real entries, for each element of the stack."""
        for name, x, masks, K in inputs(self.rng):
            with self.subTest(name):
                v = ref.random_corewise_vector(self.rng, x, masks, K)
                assert_close(ut3.COREWISE.norm(v, masks), np.sqrt(dots(v, v, masks, K)))

    def test_shared(self):
        """The same, and the vector need not be tied."""
        for sharing, x, masks, K in shared_inputs(self.rng):
            with self.subTest(sharing, stack=x.stack_shape):
                v = ref.random_corewise_vector(self.rng, x, masks, K)
                assert_close(ut3.shared(ut3.COREWISE, sharing).norm(v, masks), np.sqrt(dots(v, v, masks, K)))

    def test_without_masks_every_slot_is_real(self):
        """None is the masks that are true everywhere."""
        x, masks = every_slot_real(self.rng)
        v = ref.random_corewise_vector(self.rng, x, masks, (3,))
        for geometry in (ut3.COREWISE, ut3.shared(ut3.COREWISE, 'aba')):
            with self.subTest(repr(geometry)):
                assert_close(geometry.norm(v, None), np.sqrt(dots(v, v, masks, (3,))))


class TestRetract(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)

    def assert_sum(self, y, y_masks, x, v, masks, K, rtol=None):
        """``y`` has the real entries ``x + v``, and at each place of the stack ``K`` the masks of ``x``."""
        self.assertEqual((type(y), y.shape), (ut3.UT3Supercores, x.shape))
        for given, m in zip(y_masks.data, masks.data):
            np.testing.assert_array_equal(given, np.broadcast_to(over(m, K), m.shape[:1] + K + m.shape[1:]))
        for A, X, V in zip(real_part(y, y_masks), real_part(x, masks), real_part(v, masks, K)):
            assert_close(A, over(X, K) + V, rtol)

    def test_definition(self):
        """x + v, with the masks of x; K vectors give K points."""
        for name, x, masks, K in inputs(self.rng):
            with self.subTest(name):
                v = ref.random_corewise_vector(self.rng, x, masks, K)
                self.assert_sum(*ut3.COREWISE.retract(x, v, masks), x, v, masks, K)

    def test_shared(self):
        """The same, of a tied point and a tied vector. They are tied at the real slots only. Also of the zero vector."""
        for sharing, x, masks, K in shared_inputs(self.rng):
            x, _ = ref.tied(x, masks, sharing)
            v = tied_vector(self.rng, x, masks, sharing, K)
            # zero at the real slots: a check that divides by the size of the cores divides by zero here
            zero = VECTOR(tuple(np.where(over(real, K), 0.0, A) for real, A in zip(ref.real_slots(x.shape, x.N, masks), v.coordinates)), x.shape)
            for name, step in [('a vector', v), ('zero', zero)]:
                with self.subTest(name, sharing=sharing, stack=x.stack_shape):
                    self.assert_sum(*ut3.shared(ut3.COREWISE, sharing).retract(x, step, masks), x, step, masks, K)

    def test_without_masks_every_slot_is_real(self):
        """None is the masks that are true everywhere, and those are returned."""
        x, masks = every_slot_real(self.rng)
        x, _ = ref.tied(x, masks, 'aba')
        v = tied_vector(self.rng, x, masks, 'aba', (3,))
        for geometry in (ut3.COREWISE, ut3.shared(ut3.COREWISE, 'aba')):
            with self.subTest(repr(geometry)):
                self.assert_sum(*geometry.retract(x, v, None), x, v, masks, (3,))

    def test_shared_refuses_what_is_not_tied(self):
        """One Tucker core of a group is off by 1e-6 in one element of the stack, of the point or of the vector. Unsafe mode computes: the result is tied,
        and about ``x + v``."""
        sharing, K = 'aabab', (2,)
        x, masks = ref.random_t3(self.rng, (4, 4, 5, 4, 5), (3,), junk=1.0)
        x, masks = ref.tied(x, masks, sharing)
        v = tied_vector(self.rng, x, masks, sharing, K)
        geometry = ut3.shared(ut3.COREWISE, sharing)
        geometry.retract(x, v, masks)                                                   # tied, these are taken
        for mode in range(5):
            B, dB = x.tucker_supercore.copy(), v.coordinates[0].copy()
            B[mode, mode % 3] *= 1 + 1e-6
            dB[mode, mode % 2, mode % 3] *= 1 + 1e-6
            for name, y, w in [('the point', ut3.UT3Supercores(B, x.tt_supercore, x.shape), v), ('the vector', x, VECTOR((dB, v.coordinates[1]), x.shape))]:
                with self.subTest(name, mode=mode):
                    with self.assertRaisesRegex(ValueError, r'\bretract\b'):
                        geometry.retract(y, w, masks)
                    with safety.unsafe():
                        z, z_masks = geometry.retract(y, w, masks)
                    self.assert_sum(z, z_masks, y, w, masks, K, rtol=1e-4)             # 1e-6, with room
                    Z, _ = real_part(z, z_masks)
                    assert_close(Z, means(Z, sharing))


class TestWhatTheMembersRefuse(unittest.TestCase):
    """One table for the five members, plain and shared."""

    def setUp(self):
        self.rng = np.random.default_rng(5)
        self.x, masks = ref.random_t3(self.rng, (4, 4, 5, 4, 5), (2, 3), N=7, junk=1.0)
        self.x, self.masks = ref.tied(self.x, masks, 'aabab')
        self.v = tied_vector(self.rng, self.x, self.masks, 'aabab', (4,))
        self.g = COVECTOR(self.v.coordinates, self.v.shape)

    def calls(self, geometry):
        """Each member with operands it takes."""
        return [(geometry.base_point, self.x), (geometry.riesz, self.g), (geometry.inner, self.v, self.v), (geometry.norm, self.v),
                (geometry.retract, self.x, self.v)]

    def assert_refused(self, error, names, member, *arguments):
        """In safe mode and in unsafe mode."""
        with self.assertRaisesRegex(error, names):
            member(*arguments)
        with safety.unsafe(), self.assertRaisesRegex(error, names):
            member(*arguments)

    def test_the_operands_are_left_alone(self):
        """No member writes into what it is given: the arrays are read-only, so one that does raises."""
        one = tied_vector(self.rng, self.x, self.masks, 'aabab')                        # no stack K: the sum has the shape of the point
        for A in self.x.supercores + self.v.coordinates + one.coordinates + self.masks.data:
            A.flags.writeable = False
        for geometry in (ut3.COREWISE, ut3.shared(ut3.COREWISE, 'aabab')):
            for member, *operands in self.calls(geometry) + [(geometry.retract, self.x, one)]:
                with self.subTest(repr(geometry), member=member.__name__):
                    member(*operands, self.masks)

    def test_masks_that_do_not_fit(self):
        """Masks that differ from those of the point in one width, in d or in the stack, bare arrays, and none: that every slot is real is said with
        ``None``."""
        mn, mr = self.masks.data
        for name, given, error in [('the Tucker width',         (ut3.UT3Masks(mn[..., 1:], mr),), ValueError),
                                   ('the TT width',             (ut3.UT3Masks(mn, mr[..., 1:]),), ValueError),
                                   ('d',                        (ut3.UT3Masks(mn[1:], mr[1:]),), ValueError),
                                   ('a stack axis of size one', (ut3.UT3Masks(mn[:, 1:], mr[:, 1:]),), ValueError),
                                   ('bare masks',               (self.masks.data,), TypeError),
                                   ('masks left out',           (), TypeError)]:
            for geometry in (ut3.COREWISE, ut3.shared(ut3.COREWISE, 'aabab')):
                for member, *operands in self.calls(geometry):
                    with self.subTest(name, geometry=repr(geometry), member=member.__name__):
                        self.assert_refused(error, r'\b%s\b' % member.__name__, member, *operands, *given)

    def test_a_sharing_that_does_not_fit(self):
        """Labels for another number of modes, a group of two mode sizes, and a group whose Tucker masks differ."""
        mn, mr = self.masks.data
        other = mn.copy()
        other[1, 1, 2] = np.roll(other[1, 1, 2], 1)
        self.assertFalse(np.array_equal(mn, other))
        for name, sharing, masks in [('number of modes', 'aaba', self.masks), ('mode sizes', 'aaaab', self.masks), ('masks', 'aabab', ut3.UT3Masks(other, mr))]:
            geometry = ut3.shared(ut3.COREWISE, sharing)
            for member, *operands in self.calls(geometry) + [(geometry.randn, self.x)]:
                with self.subTest(name, member=member.__name__):
                    self.assert_refused(ValueError, 'UT3CorewiseGeometry.%s: ' % member.__name__, member, *operands, masks)

    def test_the_wrong_kind(self):
        """A vector where a covector or a point belongs, and a covector or a point where a vector does."""
        x, v, g = self.x, self.v, self.g
        for member, *wrong in [(ut3.COREWISE.base_point, v), (ut3.COREWISE.riesz, v), (ut3.COREWISE.inner, g, v), (ut3.COREWISE.inner, v, g),
                               (ut3.COREWISE.inner, x, v), (ut3.COREWISE.norm, g), (ut3.COREWISE.norm, x), (ut3.COREWISE.retract, v, v),
                               (ut3.COREWISE.retract, x, g), (ut3.COREWISE.retract, x, x)]:
            with self.subTest(member=member.__name__, given=[type(a).__name__ for a in wrong]):
                self.assert_refused(TypeError, r'\b%s\b' % member.__name__, member, *wrong, self.masks)

    def test_two_operands_that_do_not_fit(self):
        """The second operand of ``inner`` and of ``retract`` differs from the first in one size. ``inner`` needs one stack ``K`` too."""
        (dB, dG), shape = self.v.coordinates, self.v.shape
        for name, w in [('a mode size',                    VECTOR((dB, dG), (4, 4, 6, 4, 5))),
                        ('the stored mode width',          VECTOR((dB[..., 1:], dG), shape)),
                        ('the Tucker width',               VECTOR((dB[..., 1:, :], dG[..., 1:, :]), shape)),
                        ('the TT width',                   VECTOR((dB, dG[..., 1:, :, 1:]), shape)),
                        ('a stack axis C of size one',     VECTOR((dB[:, :, :, 1:2], dG[:, :, :, 1:2]), shape)),
                        ('no stack where the point has',   VECTOR((dB[:, 0, 0, 0], dG[:, 0, 0, 0]), shape))]:
            for member, first in [(ut3.COREWISE.inner, self.v), (ut3.COREWISE.retract, self.x)]:
                with self.subTest(name, member=member.__name__):
                    self.assert_refused(ValueError, r'\b%s\b' % member.__name__, member, first, w, self.masks)
        with self.subTest('a stack axis K of size one'):
            self.assert_refused(ValueError, r'\binner\b', ut3.COREWISE.inner, self.v, VECTOR((dB[:, 1:2], dG[:, 1:2]), shape), self.masks)

    def test_a_sharing_that_does_not_fit(self):
        """Two mode sizes in a group, a label too few, and a group with other Tucker slots, as many, at one mode in one element of the stack."""
        mn, mr = self.masks.data
        cases = [('two mode sizes', 'aaaaa', ut3.UT3Masks(mn[[0] * 5], mr)), ('a label too few', 'aaba', self.masks)]
        for name, mode in [('the third mode of a group', 3), ('the second group', 4)]:
            other = mn.copy()
            other[mode, 1, 2] = np.roll(mn[mode, 1, 2], 1)
            cases.append((name, 'aabab', ut3.UT3Masks(other, mr)))
        for name, sharing, masks in cases:
            for member, *operands in self.calls(ut3.shared(ut3.COREWISE, sharing)):
                with self.subTest(name, member=member.__name__):
                    self.assert_refused(ValueError, '', member, *operands, masks)


if __name__ == '__main__':
    unittest.main()
