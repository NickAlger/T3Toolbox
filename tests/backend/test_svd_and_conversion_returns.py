# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""What the raw functions of the SVDs, the orthogonalizations, the conversions and the constructors state of their returns
(``Spec(properties=)``) is so: on ranks that are not minimal, wide legs, stacks, tied factors, and masks with gaps. The words are read from
the signatures, and asked with ``_properties.holds``, which shares nothing with the library's checkers."""
import functools
import inspect
import re
import unittest

import numpy as np

import _properties
import _signature_comments
from _masking_caller import uniform_t3
import t3toolbox.backend.algebra.fv_conversions as fv_conversions
import t3toolbox.backend.algebra.t3_orthogonalization as t3_orth
import t3toolbox.backend.algebra.t3_svd as t3_svd
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.backend.algebra.ut3_constructors as ut3_constructors
import t3toolbox.backend.algebra.ut3_conversions as ut3_conversions
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ut3_orthogonalization as ut3_orth
import t3toolbox.backend.algebra.ut3_svd as ut3_svd
from t3toolbox.backend.base.type_patterns import signature_statements

SHAPE, SHARING = (6, 6, 5), ('a', 'a', 'b')
RANKS = (((4, 4, 3), (1, 3, 4, 1)), ((4, 4, 7), (2, 3, 4, 3)), ((2, 2, 2), (1, 2, 2, 1)), ((2, 2, 3), (2, 4, 3, 2)))


def ragged(tied):
    """T3s, raw: random cores, the first two Tucker cores equal if ``tied``."""
    rng = np.random.default_rng(0)
    for (n, r) in RANKS:
        for C in ((), (2,)):
            B = [rng.standard_normal(C + (n[i], SHAPE[i])) for i in range(3)]
            G = [rng.standard_normal(C + (r[i], n[i], r[i + 1])) for i in range(3)]
            yield (B[0], B[0] if tied else B[1], B[2]), tuple(G)


@functools.lru_cache(maxsize=None)
def _comments():
    return _signature_comments.read_library()


def comments_of(function):
    """The types that the signature of a library function states, of its arguments and its return."""
    return [c for c in _comments() if (c.module, c.function) == (function.__module__, function.__name__)]


def with_gaps(x):
    """The uniform T3 of ``x`` with one slot of padding at the front of every edge and one at the back, filled with ones."""
    tucker, tt, shape, (tucker_mask, tt_mask) = uniform_t3(x)
    def shift(mask):                                                      # noqa: E306
        return np.pad(mask, [(0, 0)] * (mask.ndim - 1) + [(1, 1)])
    stack = [(0, 0)] * (tucker.ndim - 2)
    return (np.pad(tucker, stack + [(1, 1), (0, 1)], constant_values=1.0),
            np.pad(tt, stack + [(1, 1)] * 3, constant_values=1.0), shape, (shift(tucker_mask), shift(tt_mask)))


class TestWhatTheReturnsState(unittest.TestCase):

    def ask(self, function, *args, **kwargs):
        """Each property stated of the return, or of a part of it."""
        returned = function(*args, **kwargs)
        values = inspect.signature(function).bind(*args, **kwargs).arguments
        asked = 0
        patterns = {c.target: c.patterns[0] for c in comments_of(function) if c.patterns}
        element = lambda target: functools.reduce(lambda y, k: y[int(k)], re.findall(r'\d+', target), returned)      # '->[0][1]'
        call = [(p, element(t) if t[:2] == '->' else values[t]) for t, p in patterns.items() if t[:2] == '->' or t in values]
        on_its_slots = lambda x, target: _properties.with_its_masks(x, patterns.get(target), call, values.get('shape'))
        sized = lambda p, x: x if p.sizes is None else _properties.masks_at_shape(x, _properties.shape_named(p.sizes, call))
        for target, found in signature_statements(function).items():
            if not target.startswith('return'):
                continue
            target = '->' + target[len('return'):]
            y = on_its_slots(element(target), target)
            for _, statement in found:
                for p in statement.properties:
                    condition = values.get(p.condition)
                    if p.condition is None or p.condition == 'sharing' and condition is not None:
                        pass
                    elif not isinstance(condition, tuple) or not _properties.holds((p.asked or p).word, sized(p.asked or p, on_its_slots(condition, p.condition)), SHARING):
                        continue
                    asked += 1
                    with self.subTest(function=function.__name__, word=p.word, kwargs=str(kwargs)[:80]):
                        self.assertTrue(_properties.holds(p.word, sized(p, y), SHARING, i_d=values.get('ii')))
        return asked

    def test_the_svds(self):
        for tied in (False, True):
            sharing = dict(sharing=SHARING) if tied else {}
            for x in ragged(tied):
                tucker, tt, shape, masks = uniform_t3(x)
                for svd, sweep, y in ((t3_svd.t3svd, t3_svd.t3_rank_adjustment_sweep, (x,)),
                                      (ut3_svd.ut3svd, ut3_svd.ut3_rank_adjustment_sweep, ((tucker, tt), shape, masks))):
                    self.assertGreater(self.ask(svd, *y, **sharing), 0)
                    self.ask(svd, *y, max_tucker_ranks=2, max_tt_ranks=(1, 2, 3, 1), **sharing)
                    for direction in ('left_to_right', 'right_to_left'):
                        self.ask(sweep, *y, direction, **sharing)
                self.ask(t3_svd.t3_share_tucker_factors, x, SHARING, max_tt_ranks=2)
        T = np.random.default_rng(0).standard_normal((2,) + SHAPE)
        self.assertEqual(self.ask(t3_svd.dense_t3svd, T, (2,), 2, 3), 2)

    def test_the_orthogonalizations(self):
        for x in ragged(False):
            for f in (t3_orth.t3_left_orthogonalize, t3_orth.t3_right_orthogonalize):
                self.assertGreater(self.ask(f, x), 0)
            for ii in range(3):
                for f in (t3_orth.t3_orthogonalize_relative_to_tucker_core, t3_orth.t3_orthogonalize_relative_to_tt_core):
                    self.assertGreater(self.ask(f, x, ii), 0)
                for f in ((t3_orth.t3_down_svd_tucker_core, t3_orth.t3_down_svd_tt_core, t3_orth.t3_up_svd_tt_core)
                          + ((t3_orth.t3_left_svd_tt_core,) if ii < 2 else ()) + ((t3_orth.t3_right_svd_tt_core,) if ii > 0 else ())):
                    self.ask(f, x, ii)
            for u in (uniform_t3(x), with_gaps(x)):
                for f in (ut3_orth.ut3_down_orthogonalize_tucker_cores, ut3_orth.ut3_up_orthogonalize_tt_cores,
                          ut3_orth.ut3_left_orthogonalize_tt_cores, ut3_orth.ut3_right_orthogonalize_tt_cores):
                    self.ask(f, u[:2], u[2], u[3])

    def test_the_frames_and_the_conversions(self):
        for x in ragged(False):
            left, right = t3_orth.t3_left_orthogonalize(x), t3_orth.t3_right_orthogonalize(x)
            self.assertGreater(self.ask(fv_conversions.t3_orthogonal_representations, x), 0)
            for u in (uniform_t3(x), with_gaps(x)):
                self.assertGreater(self.ask(ufv_conversions.ut3_orthogonal_representations, u[:2], u[2], u[3]), 0)
                self.ask(ufv_conversions.ut3_corewise_frame, u[:2])
                self.assertEqual(self.ask(ufv_conversions.ut3_corewise_frame_masks, u[3]), int(_properties.holds('squashed', u)))
            self.ask(fv_conversions.t3_orthogonal_representations, left, already_left_orthogonal=True)
            self.ask(fv_conversions.t3_corewise_frame, x)
            frame, centers = fv_conversions.t3_orthogonal_representations(x)
            self.assertGreater(self.ask(ufv_conversions.t3frame_to_ut3frame, frame), 0)
            for index in ((True, 1), (False, 1)):
                self.ask(fv_conversions.fv_to_t3, index, frame, centers)
            for y in (x, left, right):
                self.assertGreater(self.ask(ut3_conversions.t3_to_ut3, y, n=9, r=8), 0)

    def test_the_constructors(self):
        ranks = np.array([[1, 2], [3, 1], [2, 2]]), np.array([[1, 1], [2, 1], [1, 3], [1, 1]])
        self.assertGreater(self.ask(ut3_constructors.ut3_zeros, SHAPE, *ranks, (2,)), 0)
        self.assertGreater(self.ask(ut3_constructors.ut3_corewise_randn, SHAPE, *ranks, (2,)), 0)
        self.assertEqual(self.ask(ut3_constructors.ut3_ones, SHAPE, (2,)), 3)


class TestTheTruncationMasks(unittest.TestCase):

    def test_they_have_the_widths_of_the_cores(self):
        """A mask of width 1 was broadcast, and truncated nothing."""
        x = uniform_t3(next(ragged(False)))
        cores = ut3_masking.ut3_apply_masks(x[:2], x[2], x[3])
        with self.assertRaisesRegex(ValueError, 'padded width n'):
            ut3_svd._ut3svd_supercores(cores, (np.ones((3, 1), bool), np.ones((4, 4), bool)))
        with self.assertRaisesRegex(ValueError, 'padded width r'):
            ut3_svd._ut3svd_supercores(cores, (np.ones((3, 4), bool), np.ones((4, 1), bool)))


if __name__ == '__main__':
    unittest.main()
