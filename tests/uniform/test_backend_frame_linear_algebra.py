# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The backend's linear algebra on the coordinates ``(V, H)`` at a uniform frame, as bare arrays.

- ``utv_scale`` is a vector times a number, or each vector of a stack times its own;
- ``ufv_point_coordinates`` is a point as a vector at its own frame: the last TT center ``Hc[d-1]`` in its slot, and zero in the others;
- ``ufv_coordinates_unit`` is a vector of the standard basis.

The first two take no masks, so every entry of their arrays is real.
"""
import unittest

import numpy as np

import _uniform_reference as ref
from _uniform_reference import assert_close
from t3toolbox.backend.algebra.ufv_operations import ufv_coordinates_unit, ufv_point_coordinates
from t3toolbox.backend.algebra.utv_operations import utv_scale


def random_pair(rng, d=3, stack=(), N=9):
    """``(V, H)`` of shapes ``(d,) + stack + (nU, N)`` and ``(d,) + stack + (rL, nD, rR)``, with nU = 5, rL = 6, nD = 4, rR = 7."""
    return rng.standard_normal((d,) + stack + (5, N)), rng.standard_normal((d,) + stack + (6, 4, 7))


class TestUtvScale(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """``s[c] V_i[c]`` and ``s[c] H_i[c]`` for each mode ``i`` and each element ``c`` of the stack."""
        for d, stack, N in [(3, (), 9), (3, (2,), 9), (3, (2, 3), 9), (3, (3, 3), 9), (1, (2,), 9),     # (3, 3): as long as the mode axis
                            (3, (2,), 2)]:                                                             # Tucker ranks above the modes
            with self.subTest(d=d, stack=stack, N=N):
                V, H = random_pair(self.rng, d, stack, N)
                s = np.array(self.rng.standard_normal(stack))
                scaled = utv_scale((V, H), s)
                assert_close(scaled[0], np.einsum('...,i...jo->i...jo', s, V))
                assert_close(scaled[1], np.einsum('...,i...ajb->i...ajb', s, H))

    def test_one_number(self):
        """``s V`` and ``s H``, for one vector and for a stack; the number a Python one, or an array without axes."""
        for stack in [(), (2, 3)]:
            V, H = random_pair(self.rng, 3, stack)
            for name, s in [('float', 2.5), ('int', -2), ('an array', np.array(2.5))]:
                with self.subTest(name, stack=stack):
                    for actual, A in zip(utv_scale((V, H), s), (V, H)):
                        assert_close(actual, float(s) * A)

    def test_refuses_numbers_that_are_not_one_for_each_element(self):
        """Several numbers have the shape of the stack; what numpy would broadcast to it is refused."""
        pair = random_pair(self.rng, 3, (2, 3))
        for shape in [(3,), (2, 1), (3, 2)]:
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, 'utv_scale'):
                utv_scale(pair, np.ones(shape))


class TestUfvPointCoordinates(unittest.TestCase):
    def test_definition(self):
        """``Hc[d-1]`` in the last TT slot, and zero in the others."""
        rng = np.random.default_rng(1)
        for d, stack, N in [(3, (), 9), (3, (2, 4), 9), (1, (2,), 9), (3, (2,), 2)]:                    # the last: Tucker ranks above the modes
            with self.subTest(d=d, stack=stack, N=N):
                Vc, Hc = random_pair(rng, d, stack, N)
                V, H = ufv_point_coordinates((Vc, Hc))
                assert_close(V, np.zeros(Vc.shape), scale=1.0)
                assert_close(H[:-1], np.zeros(Hc[:-1].shape), scale=1.0)
                assert_close(H[-1], Hc[-1])


class TestUfvCoordinatesUnit(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def entries(self):
        """Frames, their masks, and every entry of the padded ``V`` and ``H`` with whether it is real, for each element of the stack. Slot 1 of every edge is
        real in the whole stack, the others at random."""
        for options in (dict(shape=(2, 3)), dict(shape=(2, 3), stack=(2, 3)), dict(shape=(2,), stack=(2,)),
                        dict(shape=(1, 3), stack=(2, 3))):                              # down ranks up to 2 at a mode of size 1
            frame, masks = ref.random_frame(self.rng, nD=2, nU=3, rL=3, rR=4, N=4, **options)
            masks = type(masks)(*(m | (np.arange(m.shape[-1]) == 1) for m in masks.data))
            for use_tt, real in zip((False, True), ref.coordinate_real_slots(frame.shape, frame.N, masks)):
                for i, *within in np.ndindex(real.shape[:1] + real.shape[1 + len(frame.stack_shape):]):
                    yield frame, masks, (use_tt, i, within), real[(i, ..., *within)]

    def test_definition(self):
        """1 at the entry and 0 elsewhere, in every element of the stack; for every entry that is real in all of them."""
        for frame, masks, index, real in self.entries():
            if real.all():
                with self.subTest(frame=repr(frame), index=str(index)):
                    use_tt, i, within = index
                    slots = ref.coordinate_real_slots(frame.shape, frame.N, masks)
                    expected = [np.zeros(r.shape) for r in slots]
                    expected[use_tt][(i, ..., *within)] = 1.0
                    for A, B, r in zip(ufv_coordinates_unit(frame.supercores, frame.shape, masks.data, index), expected, slots):
                        assert_close(np.where(r, A, 0.0), B, scale=1.0)

    def test_refuses_padding(self):
        """An entry that is padding in one element of the stack, whichever it is, or past the mode size."""
        for frame, masks, index, real in self.entries():
            if not real.all():
                with self.subTest(frame=repr(frame), index=str(index)), self.assertRaisesRegex(ValueError, 'ufv_coordinates_unit'):
                    ufv_coordinates_unit(frame.supercores, frame.shape, masks.data, index)

    def test_what_a_refusal_names(self):
        """An index of another length, one in the padding, one past the width, a negative one, and a mask of another width are refused in the name of the function, or of the caller that ``who``
        names."""
        frame, masks = ref.random_frame(self.rng)
        mD, mU, mL, mR = masks.data
        padded = int(np.flatnonzero(~mD[0])[0])
        for name, given, index in [('two indices for H', masks.data, (True, 0, (0, 0))), ('three indices for V', masks.data, (False, 0, (0, 0, 0))),
                                   ('padding', masks.data, (True, 0, (0, padded, 0))), ('past the width', masks.data, (True, 0, (0, mD.shape[-1], 0))),
                                   ('a negative index', masks.data, (True, 0, (0, 0, -1))), ('a negative site', masks.data, (False, -1, (0, 0))),
                                   ('the down width', (mD[:, 1:], mU, mL, mR), (True, 0, (0, 0, 0)))]:
            for options, named in [(dict(), 'ufv_coordinates_unit'), (dict(who='the caller'), 'the caller')]:
                with self.subTest(name, named=named), self.assertRaisesRegex(ValueError, named):
                    ufv_coordinates_unit(frame.supercores, frame.shape, given, index, **options)


if __name__ == '__main__':
    unittest.main()
