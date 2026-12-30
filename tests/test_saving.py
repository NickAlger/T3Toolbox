# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""``t3toolbox.save`` and ``load``, ``ut3.save`` and ``load``: every object of the library comes back as it was, by the class that the file names."""
import io
import os
import tempfile
import unittest

import numpy as np

import t3toolbox as t3t
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
import t3toolbox.backend.algebra.ut3_constructors as ut3_constructors
import t3toolbox.backend.base.common as common
import t3toolbox.uniform as ut3
import t3toolbox.uniform.saving as uniform_saving


def arrays(x):
    """All arrays of an object, in order."""
    if isinstance(x, (tuple, list)):
        return [a for part in x for a in arrays(part)]
    if hasattr(x, 'frame'):
        return arrays(x.frame) + arrays(getattr(x, 'centers', None) or x.coordinates)
    for name in ('supercores', 'coordinates', 'data'):
        if hasattr(x, name) and not isinstance(x, np.ndarray):
            return arrays(getattr(x, name))
    return [np.asarray(x)]


def ragged_objects():
    np.random.seed(0)
    x = t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (2, 2, 3, 1))
    p = t3t.MANIFOLD.base_point(x)
    v, w = t3t.MANIFOLD.randn(p.frame), t3t.COREWISE.randn(x)
    return [x, p.frame, p, v, t3t.T3Cotangent(v.frame, v.coordinates), w, t3t.T3CorewiseCotangent(w.coordinates)]


def uniform_objects():
    np.random.seed(1)
    out = []
    for stack, K in (((), ()), ((2,), (3,))):
        x, m = ut3.randn((4, 5, 6), (2, 3, 2), (2, 2, 3, 1), stack_shape=stack)
        x, m = x.widened(n=4, r=5), m.widened(n=4, r=5)
        p, fm = ut3.MANIFOLD.base_point(x, m)
        v, w = ut3.MANIFOLD.randn(p.frame, fm, K, zero_padding=False), ut3.COREWISE.randn(x, m, K, zero_padding=False)
        out += [(x, m), (p.frame, fm), (p, fm), (v, fm), (ut3.UT3CotangentSupercores(v.frame, v.coordinates), fm), (w, m), (ut3.UT3CorewiseCotangentSupercores(w.coordinates, w.shape), m)]
    return out


class TestSaving(unittest.TestCase):

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = os.path.join(folder.name, 'saved.npz')

    def assert_same(self, x, y):
        self.assertIs(type(x), type(y))
        for a, b in zip(arrays(x), arrays(y), strict=True) if hasattr(zip, 'strict') else zip(arrays(x), arrays(y)):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(len(arrays(x)), len(arrays(y)))
        self.assertEqual(getattr(x, 'shape', None), getattr(y, 'shape', None))

    def test_ragged_objects(self):
        for x in ragged_objects():
            with self.subTest(type(x).__name__):
                t3t.save(self.file, x)
                self.assert_same(x, t3t.load(self.file))
                self.assert_same(x, type(x).load(self.file))                       # the method reads the same file
                x.save(self.file)
                self.assert_same(x, t3t.load(self.file))

    def test_uniform_objects(self):
        for x, masks in uniform_objects():
            for save, load in ((ut3.save, ut3.load), (t3t.save, t3t.load), (t3t.save, ut3.load)):
                with self.subTest(type(x).__name__, stack=x.stack_shape, by=save.__module__):
                    save(self.file, x, masks)
                    y, y_masks = load(self.file)
                    self.assert_same(x, y)
                    self.assertEqual(masks, y_masks)
                    self.assertIs(type(masks), type(y_masks))

    def test_no_masks(self):
        for (x, _), all_real in zip(uniform_objects()[:5], (None,) * 5):
            ut3.save(self.file, x, None)
            y, y_masks = ut3.load(self.file)
            self.assert_same(x, y)
            self.assertTrue(all(m.all() for m in y_masks.data))

    def test_an_open_file(self):
        for x, *masks in [(ragged_objects()[3],), uniform_objects()[3]]:
            f = io.BytesIO()
            t3t.save(f, x, *masks)
            f.seek(0)
            y = t3t.load(f)
            self.assert_same(x, y[0] if masks else y)

    def test_a_name_without_its_ending(self):
        x = ragged_objects()[0]
        t3t.save(self.file[:-4], x)
        self.assert_same(x, t3t.load(self.file[:-4]))

    def test_a_name_that_something_else_has(self):
        """A name without .npz loads what was saved under it, beside a folder and beside an older saved file of that very name."""
        older = t3t.TuckerTensorTrain(*(cores[:1] for cores in ragged_objects()[0].data))
        for x in ragged_objects():
            for beside in ('a folder', 'an older file'):
                with self.subTest(type(x).__name__, beside=beside), tempfile.TemporaryDirectory() as folder:
                    name = os.path.join(folder, 'run')
                    if beside == 'a folder':
                        os.mkdir(name)
                    else:
                        with open(name, 'wb') as f:
                            older.save(f)
                    x.save(name)
                    self.assert_same(x, type(x).load(name))
                    self.assert_same(x, t3t.load(name))

    def test_files_that_name_no_kind(self):
        """The arrays of an object without the record of what they are, and a file that the library did not write: neither is loaded."""
        for x in ragged_objects():
            x.save(self.file)
            with np.load(self.file) as saved:
                without_kind = {name: saved[name] for name in saved.files if name != 'kind'}
            for name, content in (('no kind', without_kind), ('not of the library', dict(weights=np.ones((2, 3))))):
                np.savez(self.file, **content)
                for load in (type(x).load, t3t.load):
                    with self.subTest(name, x=type(x).__name__, by=load.__module__), self.assertRaisesRegex(ValueError, 'load'):
                        load(self.file)

    @unittest.skipUnless(common.jax_available, 'jax not available')
    def test_to_jax(self):
        t3t.save(self.file, ragged_objects()[2])
        self.assertTrue(all(common.is_jax_ndarray(a) for a in t3t.load(self.file, use_jax=True).centers[0]))
        x, masks = uniform_objects()[3]
        t3t.save(self.file, x.to_jax(), masks.to_jax())
        y, y_masks = t3t.load(self.file, use_jax=True)
        self.assertTrue(y.contains_jax and y.frame.contains_jax and isinstance(y_masks.down_mask, np.ndarray))

    def test_files_of_the_classes_that_hold_their_masks(self):
        """Both ways: they are the same files."""
        np.random.seed(2)
        u = t3t.UniformTuckerTensorTrain.from_t3(t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1)))
        p = t3t.MANIFOLD.base_point(u)
        for x in (u, p.frame, p, t3t.MANIFOLD.randn(p.frame, (2,)), t3t.COREWISE.randn(u)):
            with self.subTest(type(x).__name__):
                x.save(self.file)
                y, masks = t3t.load(self.file)
                for a, b in zip(arrays(x), arrays(y)):
                    np.testing.assert_array_equal(a, b)
                ut3.save(self.file, y, masks)
                z = type(x).load(self.file)
                for a, b in zip(arrays(x.data), arrays(z.data)):
                    np.testing.assert_array_equal(a, b)

    def test_refusals(self):
        x, masks = uniform_objects()[0]
        a = ragged_objects()[0]
        for error, words, call in [
            (TypeError, 'with its masks', lambda: t3t.save(self.file, x)),
            (TypeError, 'masks go with', lambda: t3t.save(self.file, a, masks)),
            (TypeError, 'got a ndarray', lambda: t3t.save(self.file, np.ones(3))),
            (TypeError, 't3toolbox.save takes', lambda: ut3.save(self.file, a, None)),
            (ValueError, 'masks', lambda: ut3.save(self.file, x, masks.widened(n=9, r=9))),
            (TypeError, 'masks must be', lambda: ut3.save(self.file, *uniform_objects()[1][:1], masks)),
        ]:
            with self.subTest(words=words), self.assertRaisesRegex(error, words):
                call()
        self.assertFalse(os.path.exists(self.file))
        t3t.save(self.file, a)
        with self.assertRaisesRegex(ValueError, 'TuckerTensorTrain.*t3toolbox.load'):
            ut3.load(self.file)
        common.save_core_families(self.file, a.data)
        with self.assertRaisesRegex(ValueError, 'does not say what it holds'):
            t3t.load(self.file)

    def test_the_backend(self):
        """A function for each kind of raw data; a vector's file is not read as a covector's."""
        (x, m), _, (p, fm), (v, _), _, (w, _), _ = uniform_objects()[7:]
        ufv_operations.ufv_coordinates_save(self.file, v.frame.supercores, v.coordinates, v.shape, fm.data)
        frame, coordinates, shape, masks = ufv_operations.ufv_coordinates_load(self.file)
        np.testing.assert_array_equal(coordinates[1], v.coordinates[1])
        self.assertEqual((len(frame), shape, len(masks)), (4, x.shape, 4))
        with self.assertRaisesRegex(ValueError, 'UT3Tangent, not a UT3Cotangent'):
            ufv_operations.ufv_coordinates_load(self.file, covector=True)
        ut3_constructors.ut3_corewise_save(self.file, w.coordinates, w.shape, m.data, covector=True)
        self.assertEqual(uniform_saving.load(self.file)[0].stack_shape, (3, 2))
        with self.assertRaises(ValueError):
            ufv_operations.ufv_frame_load(self.file)
        ufv_operations.ufv_base_point_save(self.file, p.frame.supercores, p.centers, p.shape, fm.data)
        np.testing.assert_array_equal(ufv_operations.ufv_base_point_load(self.file)[1][0], p.centers[0])


if __name__ == '__main__':
    unittest.main()
