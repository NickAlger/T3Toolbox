# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The backend's functions that save uniform objects and load them.

They come in pairs with one law: ``load(file)`` returns the arguments that ``save(file, *arguments)`` was given, in the same order. Those are the arrays, in
one tuple or two, then the mode sizes and the masks. The arrays are read at the real slots, as everywhere.
"""
import importlib.util
import io
import os
import tempfile
import unittest
from functools import partial

import numpy as np

import _uniform_reference as ref
from _uniform_reference import assert_close
import t3toolbox.uniform as ut3
from t3toolbox.backend.algebra.ufv_operations import (ufv_base_point_load, ufv_base_point_save, ufv_coordinates_load, ufv_coordinates_save, ufv_frame_load,
                                                      ufv_frame_save, ufv_load, ufv_save)
from t3toolbox.backend.algebra.ut3_constructors import ut3_corewise_load, ut3_corewise_save, ut3_load, ut3_save

HAS_JAX = importlib.util.find_spec('jax') is not None


def t3(rng, shape, C, K):
    x, masks = ref.random_t3(rng, shape, stack=C)
    return x.supercores, x.shape, masks.data


def corewise_vector(rng, shape, C, K):
    x, masks = ref.random_t3(rng, shape, stack=C)
    return ref.random_corewise_vector(rng, x, masks, K).coordinates, x.shape, masks.data


def frame(rng, shape, C, K):
    f, masks = ref.random_frame(rng, shape, stack=C)
    return f.supercores, f.shape, masks.data


def base_point(rng, shape, C, K):
    f, masks = ref.random_frame(rng, shape, stack=C)
    return f.supercores, ref.random_tangent(rng, f, masks).coordinates, f.shape, masks.data


def tangent(rng, shape, C, K):
    f, masks = ref.random_frame(rng, shape, stack=C)
    return f.supercores, ref.random_tangent(rng, f, masks, K).coordinates, f.shape, masks.data


PAIRS = {                                         # save, load, and what draws the arguments
    'ut3':                          (ut3_save, ut3_load, t3),
    'ut3_corewise':                 (ut3_corewise_save, ut3_corewise_load, corewise_vector),
    'ut3_corewise, a covector':     (partial(ut3_corewise_save, covector=True), partial(ut3_corewise_load, covector=True), corewise_vector),
    'ufv_frame':                    (ufv_frame_save, ufv_frame_load, frame),
    'ufv_base_point':               (ufv_base_point_save, ufv_base_point_load, base_point),
    'ufv_coordinates':              (ufv_coordinates_save, ufv_coordinates_load, tangent),
    'ufv_coordinates, a covector':  (partial(ufv_coordinates_save, covector=True), partial(ufv_coordinates_load, covector=True), tangent),
}
HAVE_K = ('ut3_corewise', 'ut3_corewise, a covector', 'ufv_coordinates', 'ufv_coordinates, a covector')


def assert_same(test, loaded, saved):
    """The same mode sizes and masks, and arrays of the same shapes with the same numbers at the real slots."""
    test.assertEqual([len(part) for part in loaded], [len(part) for part in saved])
    (*parts, shape, masks), (*loaded_parts, loaded_shape, loaded_masks) = saved, loaded
    test.assertEqual(loaded_shape, shape)
    for m_loaded, m in zip(loaded_masks, masks):
        np.testing.assert_array_equal(m_loaded, m)
        test.assertEqual(m_loaded.dtype, bool)
    N = parts[0][0].shape[-1]
    if len(masks) == 2:
        real_slots = ref.real_slots(shape, N, ut3.UT3Masks(*masks))
    else:
        real_slots = ref.frame_real_slots(shape, N, ut3.UT3FrameMasks(*masks)) + ref.coordinate_real_slots(shape, N, ut3.UT3FrameMasks(*masks))
    for B, A, real in zip(sum(loaded_parts, ()), sum(parts, ()), real_slots):
        test.assertEqual(B.shape, A.shape)
        A, B = (np.moveaxis(S, 0, S.ndim - real.ndim) for S in (A, B))              # K + (d,) + C + ...
        real = np.broadcast_to(real, A.shape)
        assert_close(B[real], A[real])


class SaveLoadCase(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = os.path.join(folder.name, 'x.npz')


class TestEachPair(SaveLoadCase):
    def test_round_trip(self):
        """load(save(arguments)) = arguments, for each kind of stack."""
        for name, shape, C, K in [('no stack', (4, 5, 6), (), ()), ('one mode', (4,), (2,), ()), ('a stack C of two axes', (4, 5, 6), (2, 3), ()),
                                  ('a stack K at one point', (4, 5, 6), (), (3, 2)), ('stacks K and C', (4, 5, 6), (2, 3), (4,)),
                                  ('Tucker ranks above the modes', (1, 2, 6), (2, 3), ())]:
            for pair in HAVE_K if K else PAIRS:
                with self.subTest(name, pair=pair):
                    save, load, draw = PAIRS[pair]
                    arguments = draw(self.rng, shape, C, K)
                    save(self.file, *arguments)
                    assert_same(self, load(self.file), arguments)

    def test_open_file(self):
        """The file can be an open one."""
        for pair, (save, load, draw) in PAIRS.items():
            with self.subTest(pair):
                file, arguments = io.BytesIO(), draw(self.rng, (4, 5, 6), (), ())
                save(file, *arguments)
                file.seek(0)
                assert_same(self, load(file), arguments)

    @unittest.skipUnless(HAS_JAX, 'needs jax')
    def test_use_jax(self):
        """The arrays are numpy arrays by default and jax arrays on request; the masks are numpy either way."""
        import jax
        for pair, (save, load, draw) in PAIRS.items():
            save(self.file, *draw(self.rng, (4, 5, 6), (), ()))
            for options, array_type in [({}, np.ndarray), (dict(use_jax=True), jax.Array)]:
                with self.subTest(pair, **options):
                    *parts, _, masks = load(self.file, **options)
                    for A in sum(parts, ()):
                        self.assertIsInstance(A, array_type)
                    for m in masks:
                        self.assertIsInstance(m, np.ndarray)

    def test_load_refuses_a_file_of_another_kind(self):
        """Each load reads the files of its own save, and of no other: a vector is not read as a covector, nor as a point."""
        for saved, (save, _, draw) in PAIRS.items():
            save(self.file, *draw(self.rng, (4, 5, 6), (), ()))
            for pair, (_, load, _) in PAIRS.items():
                if pair != saved:
                    with self.subTest(saved=saved, load=pair), self.assertRaises(ValueError):
                        load(self.file)

    def test_load_refuses_a_file_that_names_no_kind(self):
        """Each pair's own file, without the record of its kind; and a file that the library did not write."""
        for pair, (save, load, draw) in PAIRS.items():
            save(self.file, *draw(self.rng, (4, 5, 6), (), ()))
            with np.load(self.file) as saved:
                without_kind = {name: saved[name] for name in saved.files if name != 'kind'}
            for name, arrays in [('no kind', without_kind), ('not of the library', dict(weights=np.ones((2, 3))))]:
                np.savez(self.file, **arrays)
                with self.subTest(name, pair=pair), self.assertRaisesRegex(ValueError, 'load'):
                    load(self.file)

    def test_save_refuses_parts_that_do_not_fit(self):
        """Each array and each mask in turn has a mode too few, or a stack element too few, and each mask a slot too few; and there is a mode size too few."""
        for pair, (save, _, draw) in PAIRS.items():
            *parts, shape, masks = arguments = draw(self.rng, (4, 5, 6), (2, 3), (4,))
            wrong = {'a mode size': (*parts, shape[1:], masks)}
            for i, part in enumerate(arguments):
                if part is not shape:
                    for k, A in enumerate(part):
                        cuts = {'mode': A[1:], 'stack element': A[:, 1:]}
                        if part is masks:
                            cuts['slot'] = A[..., 1:]
                        for name, cut in cuts.items():
                            wrong['%s of argument %d, array %d' % (name, i, k)] = arguments[:i] + (part[:k] + (cut,) + part[k + 1:],) + arguments[i + 1:]
            for name, bad in wrong.items():
                with self.subTest(name, pair=pair), self.assertRaisesRegex(ValueError, '_save'):
                    save(self.file, *bad)


class TestUfvSaveAndLoad(SaveLoadCase):
    """The pair that the ones for a frame, a point and coordinates are made with. It takes any number of arrays, in one tuple, and the name of their kind."""

    def test_round_trip(self):
        """load(save(arguments)) = arguments: a frame alone, and with coordinates at it."""
        for name, draw, sizes in [('a frame', frame, (4, 5, 6)), ('with coordinates', tangent, (4, 5, 6)), ('down ranks above the modes', tangent, (1, 2, 6))]:
            with self.subTest(name):
                *parts, shape, masks = draw(self.rng, sizes, (2, 3), (4,))
                arguments = sum(parts, ()), shape, masks
                ufv_save(self.file, *arguments)
                assert_same(self, ufv_load(self.file), arguments)

    def test_kind(self):
        """Where a kind is asked for, a file that records another or none is refused. Where none is asked for, it is read."""
        arguments = frame(self.rng, (4, 5, 6), (), ())
        for recorded, asked in [('A', 'A'), ('A', None), (None, None)]:
            with self.subTest(recorded=recorded, asked=asked):
                ufv_save(self.file, *arguments, kind=recorded)
                assert_same(self, ufv_load(self.file, kind=asked), arguments)
        for recorded in ('A', None):
            ufv_save(self.file, *arguments, kind=recorded)
            with self.subTest(recorded=recorded, asked='B'), self.assertRaises(ValueError):
                ufv_load(self.file, kind='B')


if __name__ == '__main__':
    unittest.main()
