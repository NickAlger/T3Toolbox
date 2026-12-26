# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The notation of uniform objects in type patterns: the array's own shape, ``shape='(d,)+C+(r, n, r)'``, which slots are real,
``real='(mr[i], mn[i], mr[i+1])'``, and masks with names, ``value='mr'``. The arrays are made by hand here."""
import unittest
from typing import Annotated, Optional, Tuple

import numpy as np

from t3toolbox.backend.base import common
from t3toolbox.backend.base.common import NDArray
from t3toolbox.backend.base.type_patterns import Spec, match_types, signature_patterns, tuple_pattern, type_pattern

T3 = tuple_pattern(tucker='shape=(d,)+C+(n, N), real=(mn[i], N[i])',
                   tt='shape=(d,)+C+(r, n, r), real=(mr[i], mn[i], mr[i+1])',
                   shape='value=(N[0],...,N[d-1])',
                   masks=tuple_pattern(tucker='HOST bool, shape=(d,)+C+(n,), value=mn',
                                       tt='HOST bool, shape=(d+1,)+C+(r,), value=mr'))


def mask(*rows):
    return np.array([[c == '1' for c in row] for row in rows])


def t3(mn=mask('110', '101'), mr=mask('1000', '1101', '0100'), N=(4, 5), wide=6, C=()):
    """A uniform T3 of two modes with these masks, which may have gaps."""
    d, stack = len(N), lambda m: np.broadcast_to(m[(slice(None),) + (None,) * len(C)], m.shape[:1] + C + m.shape[1:]).copy()
    n, r = mn.shape[-1], mr.shape[-1]
    return np.zeros((d,) + C + (n, wide)), np.zeros((d,) + C + (r, n, r)), N, (stack(mn), stack(mr))


class TestReading(unittest.TestCase):

    def test_the_text_is_read_back(self):
        for text in ('shape=(d,)+C+(r, n, r), real=(mr[i], mn[i], mr[i+1])', 'shape=(d,)+K+C+(n+n_other, N)',
                     'HOST bool, shape=(d+1,)+C+(r+r_other,), value=mr⊕mr_other',
                     'HOST bool, shape=(d,)+C+(rA*rB,), value=mrA⊗mrB', 'HOST bool, shape=(d,)+C+(r,), value=mr[i+1]',
                     'shape=(d,)+C+(n+k, N), real=(mn[i]⊕mk[i], N[i])', 'shape=(d,)+F_in[i]+W+(N,), real=(N[i],)'):
            with self.subTest(text=text):
                self.assertEqual(type_pattern(text).text, text)

    def test_a_spec_says_the_same(self):
        def f(x: Annotated[NDArray, Spec(shape='(d,)+C+(n, N)', real='(mn[i], N[i])')],
              m: Annotated[NDArray, Spec(tags='HOST bool', shape='(d,)+C+(n,)', value='mn')]): ...
        self.assertEqual({k: p.text for k, p in signature_patterns(f).items()},
                         {'x': 'shape=(d,)+C+(n, N), real=(mn[i], N[i])', 'm': 'HOST bool, shape=(d,)+C+(n,), value=mn'})

    def test_an_array_whose_first_axis_is_not_the_modes_is_as_before(self):
        s = match_types('f', x=(np.zeros((9, 2, 4)), 'shape=(M,)+C+(w,)'))
        self.assertEqual((s['M'], s['C'], s['w']), (9, (2,), 4))

    def test_what_cannot_be_read(self):
        shape, bits = '(d,)+C+(n, N)', dict(tags='HOST bool', shape='(d,)+C+(n,)')
        for fields in (dict(shape=shape, real='(mn[i],)'), dict(shape=shape, real='(mn, N)'), dict(shape=shape, real='mn[i]'),
                       dict(shape='(d,)+C+(n[i], N)'), dict(shape='C+(n, N)', real='(mn[i], N[i])'),
                       dict(shape=shape, real='(mn[i]⊕N[i], N[i])'), dict(shape=shape, real='(mn[i], N[i])', value='mn'),
                       dict(shape='(d,)+C+(n,)', value='mn'), dict(bits, value='n'), dict(bits, value='mn[d]'),
                       dict(bits, value='mn+mk'), dict(tags='HOST bool', shape='(d,)+C+(n, r)', value='mn'),
                       dict(len='d', elm_shape='C+(n[i],)', real='(mn[i],)')):
            with self.subTest(**fields), self.assertRaises(SyntaxError):
                Spec(**fields)

    def test_joined_masks_are_for_a_return(self):
        def f(m: Annotated[NDArray, Spec(tags='HOST bool', shape='(d,)+C+(n+k,)', value='mn⊕mk')]): ...
        with self.assertRaisesRegex(SyntaxError, 'is for a return'):
            signature_patterns(f)

    def test_a_mask_is_renamed_with_its_rank(self):
        self.assertEqual(type_pattern('shape=(d,)+C+(r, n, r), real=(mr[i], mn[i], mr[i+1])').renamed(n='nB', r='rB').text,
                         'shape=(d,)+C+(rB, nB, rB), real=(mrB[i], mnB[i], mrB[i+1])')


class TestMatching(unittest.TestCase):

    def refused(self, words, **arguments):
        with self.assertRaisesRegex(ValueError, words):
            match_types('f', **arguments)

    def test_one_object(self):
        for C in ((), (2,), (3, 1)):
            s = match_types('f', x=(t3(C=C), T3))
            self.assertEqual((s['d'], s['C'], s['N'], dict(s.pads['x'])), (2, C, (4, 5), {'n': 3, 'N': 6, 'r': 4}))

    def test_two_objects_under_one_letter_have_one_mask(self):
        x = t3()
        match_types('f', x=(x, T3), y=(t3(), T3))
        same_count = t3(mn=mask('011', '101'))
        self.refused(r'disagree on the mask mn\[0\]', x=(x, T3), y=(same_count, T3))
        self.refused(r'disagree on the mask mr\[1\]', x=(x, T3), y=(t3(mr=mask('1000', '1110', '0100')), T3))
        match_types('f', x=(x, T3), y=(same_count, T3.renamed(n='nB', r='rB')))         # letters of its own

    def test_a_remembered_call_does_not_answer_for_other_masks(self):
        x = t3()
        for _ in range(2):
            match_types('f', x=(x, T3), y=(t3(), T3))
            self.refused('disagree on the mask', x=(x, T3), y=(t3(mn=mask('011', '101')), T3))

    def test_in_a_union_too(self):
        def f(x: Annotated[NDArray, Spec(tags='HOST bool', shape='(d,)+(n,)', value='mn')],
              m: Optional[Tuple[Annotated[NDArray, Spec(name='a', tags='HOST bool', shape='(d,)+(n,)', value='mn')],
                                Annotated[NDArray, Spec(name='b', shape='(d,)+(n,)')]]]):
            return match_types(f, locals())
        x = mask('10', '11')
        for _ in range(2):
            f(x, None), f(x, (x, np.zeros((2, 2))))
            with self.assertRaisesRegex(ValueError, 'disagree on the mask'):
                f(x, (mask('01', '11'), np.zeros((2, 2))))

    def test_padded_widths_are_compared(self):
        self.refused('disagree on the padded width N', x=(t3(), T3), y=(t3(wide=7), T3))
        self.refused('padded width', x=(t3(), T3), z=(np.zeros((2, 4)), 'shape=(d,)+(n,)'))

    def test_a_mask_over_C_serves_an_array_over_K_and_C(self):
        x, (mn, mr) = t3(C=(2,)), t3(C=(2,))[3]
        v = 'shape=(d,)+K+C+(n, N), real=(mn[i], N[i])'
        over = 'HOST bool, shape=(d,)+K+C+(n,), value=mn'
        wide = np.broadcast_to(mn[:, None], (2, 7, 2, 3)).copy()
        s = match_types('f', x=(x, T3), v=(np.zeros((2, 7, 2, 3, 6)), v), m=(wide, over))
        self.assertEqual((s['K'], s['C']), ((7,), (2,)))
        wide[1, 4, 0] = [True, True, False]
        self.refused(r'mask mn\[1\]', x=(x, T3), v=(np.zeros((2, 7, 2, 3, 6)), v), m=(wide, over))

    def test_the_index_of_a_mask_counts(self):
        mr = t3()[3][1]
        left, right = 'HOST bool, shape=(d,)+(r,), value=mr', 'HOST bool, shape=(d,)+(r,), value=mr[i+1]'
        match_types('f', x=(t3(), T3), a=(mr[:-1], left), b=(mr[1:], right))
        self.refused(r'mask mr\[', x=(t3(), T3), b=(mr[:-1], right))

    def test_joined_and_multiplied(self):
        a, b = t3()[3][0], mask('01', '11')
        A, B = 'HOST bool, shape=(d,)+(nA,), value=mnA', 'HOST bool, shape=(d,)+(nB,), value=mnB'
        joined, times = np.concatenate([a, b], 1), np.stack([np.kron(x, y) for x, y in zip(a, b)])
        plus, kron = 'HOST bool, shape=(d,)+(nA+nB,), value=mnA⊕mnB', 'HOST bool, shape=(d,)+(nA*nB,), value=mnA⊗mnB'
        match_types('f', a=(a, A), b=(b, B), p=(joined, plus), k=(times, kron))
        self.refused('mnA⊕mnB at mode 0', a=(a, A), b=(b, B), p=(np.concatenate([b, a], 1), plus))
        self.refused('mnA⊗mnB at mode 0', a=(a, A), b=(b, B), k=(np.stack([np.kron(y, x) for x, y in zip(a, b)]), kron))
        self.refused('its pattern says nA\\*nB', a=(a, A), b=(b, B), k=(times[:, :-1], kron))

    def test_real_against_the_axis(self):
        mm = mask('110', '100')
        name = 'HOST bool, shape=(d,)+(m,), value=mm'
        match_types('f', m=(mm, name), y=(np.zeros((2, 3, 6)), 'shape=(d,)+(n, N), real=(mm[i], N[i])'))
        self.refused('its mask mm\\[i\\] has 3 slots', m=(mm, name),
                     y=(np.zeros((2, 4, 6)), 'shape=(d,)+(n, N), real=(mm[i], N[i])'))
        self.refused(r'N\[1\] = 5 slots are real', x=(t3(wide=4), T3))

    def test_an_open_leg_after_the_mode_axis(self):
        """real= speaks of the last plain parentheses; a leg is there where its end is open."""
        z, sizes = 'shape=(d,)+C+[(r[0],)]+(N,)+[(r[d],)], real=(N[i],)', ((4, 5), 'value=(N[0],...,N[d-1])')
        for right, array in (('open', np.zeros((2, 3, 6, 2))), ('ones', np.zeros((2, 3, 6)))):
            s = match_types('f', z=(array, z), N=sizes, left_boundary=('ones', "'open' | 'ones'"), right_boundary=(right, "'open' | 'ones'"))
            self.assertEqual((s['C'], s.pads['z']['N']), ((3,), 6))
        self.refused(r'N\[1\] = 5 slots are real', z=(np.zeros((2, 3, 4, 7)), z), N=sizes,
                     left_boundary=('ones', "'open' | 'ones'"), right_boundary=('open', "'open' | 'ones'"))
        z = 'shape=(d,)+C+[(r,) if left_open]+(N,)+[(r,) if right_open], real=(N[i],)'                     # a leg as wide as the padding
        for left, right, shape in (('ones', 'ones', (6,)), ('open', 'ones', (2, 6)), ('ones', 'open', (6, 2)), ('open', 'open', (2, 6, 2))):
            s = match_types('f', z=(np.zeros((2, 3) + shape), z), N=sizes, given=dict(left_open=left == 'open', right_open=right == 'open'))
            self.assertEqual((s['C'], s.pads['z']['N']), ((3,), 6))
            with self.assertRaisesRegex(ValueError, r'N\[1\] = 5 slots are real'):
                match_types('f', z=(np.zeros((2, 3) + tuple(4 if n == 6 else 7 for n in shape)), z), N=sizes,
                            given=dict(left_open=left == 'open', right_open=right == 'open'))

    def test_one_number_per_bond(self):
        self.assertEqual(match_types('f', x=(np.zeros(4, int), 'int, shape=(d+1,)'))['d'], 3)

    def test_the_length_of_the_mode_axis(self):
        tucker, tt, shape, (mn, mr) = t3()
        self.refused('.', x=((tucker, tt, shape, (mn, mr[:-1])), T3))
        self.refused('.', x=((tucker[:1], tt, shape, (mn, mr)), T3))

    def test_a_mask_nothing_shows_is_not_compared(self):
        match_types('f', x=(np.zeros((2, 3, 6)), 'shape=(d,)+(n, N), real=(mn[i], N[i])'))

    def test_beside_the_ragged_notation(self):
        """A ragged T3 and a uniform one in a call: n[i] is a size, n a padded width, and N[i] the same in both."""
        ragged = ([np.zeros((2, 4)), np.zeros((2, 5))], 'len=d, elm_shape=(n[i], N[i])')
        s = match_types('f', x=ragged, y=(t3(), T3))
        self.assertEqual((s['n'], s['N'], s.pads['y']['n']), ((2, 2), (4, 5), 3))
        self.refused(r'disagree on N\[1\]', x=ragged, y=(t3(N=(4, 6)), T3))

    def test_a_mask_has_as_many_real_slots_as_the_rank(self):
        ragged = 'len=d, elm_shape=(n[i], N[i])'
        match_types('f', x=([np.zeros((2, 4)), np.zeros((2, 5))], ragged), y=(t3(), T3))
        self.refused(r'disagree on n\[1\]: the mask has 2 real slots, and n\[1\] = 3',
                     x=([np.zeros((2, 4)), np.zeros((3, 5))], ragged), y=(t3(), T3))

    @unittest.skipUnless(common.jax_available, 'jax not available')
    def test_under_jit(self):
        import jax
        x = t3()
        def f(tucker, tt, masks):
            match_types('f', x=(x, T3), y=((tucker, tt, x[2], masks), T3))
            return tucker.sum()
        jax.jit(lambda a, b: f(a, b, x[3]))(x[0], x[1])
        with self.assertRaisesRegex(ValueError, 'disagree on the mask'):
            jax.jit(lambda a, b: f(a, b, (x[3][0][::-1], x[3][1])))(x[0], x[1])


if __name__ == '__main__':
    unittest.main()
