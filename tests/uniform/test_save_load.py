# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""``save`` and ``load``: ``load`` returns the object and the masks that ``save`` was given.

The same object is the same class, the same mode sizes, widths and masks, and the same numbers at the real slots.
"""
import importlib.util
import io
import os
import pathlib
import tempfile
import unittest

import numpy as np

import t3toolbox as t3t
import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close

HAS_JAX = importlib.util.find_spec('jax') is not None

COREWISE = (ut3.UT3CorewiseTangentSupercores, ut3.UT3CorewiseCotangentSupercores)
AT_FRAME = (ut3.UT3BasePointSupercores, ut3.UT3TangentSupercores, ut3.UT3CotangentSupercores)
CLASSES = (ut3.UT3Supercores, ut3.UT3FrameSupercores) + COREWISE + AT_FRAME
VECTORS = COREWISE + AT_FRAME[1:]                 # those that can have a stack K


def random_object(rng, cls, shape=(4, 5, 6), C=(), K=()):
    """An object of the class, and its masks. A stack ``K`` is given to vectors and covectors only."""
    if cls is ut3.UT3Supercores or cls in COREWISE:
        x, masks = ref.random_t3(rng, shape, stack=C)
        return (ref.random_corewise_vector(rng, x, masks, K, cls) if cls in COREWISE else x), masks
    frame, masks = ref.random_frame(rng, shape, stack=C)
    return (ref.random_tangent(rng, frame, masks, K, cls=cls) if cls in AT_FRAME else frame), masks


def arrays_and_real_slots(x, masks):
    """Each array of ``x``, and which of its entries are real, over the stack ``C``."""
    if isinstance(x, ut3.UT3Supercores):
        return zip(x.supercores, ref.real_slots(x.shape, x.N, masks))
    if isinstance(x, COREWISE):
        return zip(x.coordinates, ref.real_slots(x.shape, x.coordinates[0].shape[-1], masks))
    if isinstance(x, ut3.UT3FrameSupercores):
        return zip(x.supercores, ref.frame_real_slots(x.shape, x.N, masks))
    pair = x.centers if isinstance(x, ut3.UT3BasePointSupercores) else x.coordinates
    return zip(x.frame.supercores + pair, ref.frame_real_slots(x.shape, x.frame.N, masks) + ref.coordinate_real_slots(x.shape, x.frame.N, masks))


def assert_same(test, loaded, saved):
    """The two pairs ``(object, masks)`` are the same object."""
    (y, y_masks), (x, x_masks) = loaded, saved
    test.assertEqual((type(y), y.shape, type(y_masks)), (type(x), x.shape, type(x_masks)))
    for m_y, m_x in zip(y_masks.data, x_masks.data):
        np.testing.assert_array_equal(m_y, m_x)
    for (B, _), (A, real) in zip(arrays_and_real_slots(y, x_masks), arrays_and_real_slots(x, x_masks)):
        test.assertEqual(B.shape, A.shape)
        A, B = (np.moveaxis(S, 0, S.ndim - real.ndim) for S in (A, B))              # K + (d,) + C + ...
        real = np.broadcast_to(real, A.shape)
        assert_close(B[real], A[real])


class SaveLoadCase(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.file = os.path.join(self.folder, 'x.npz')


class TestSaveAndLoad(SaveLoadCase):
    def test_round_trip(self):
        """load(save(x, masks)) = (x, masks), for each class of object and each kind of stack."""
        for name, options in {'no stack': dict(), 'one mode': dict(shape=(4,), C=(2,)), 'a stack C of two axes': dict(C=(2, 3)),
                              'a stack K at one point': dict(K=(3, 2)), 'stacks K and C': dict(C=(2, 3), K=(4,)),
                              'Tucker ranks above the modes': dict(shape=(1, 2, 6), C=(2, 3))}.items():
            for cls in VECTORS if 'K' in options else CLASSES:
                with self.subTest(name, cls=cls.__name__):
                    x, masks = random_object(self.rng, cls, **options)
                    ut3.save(self.file, x, masks)
                    assert_same(self, ut3.load(self.file), (x, masks))

    def test_no_masks(self):
        """``None`` says that every slot is real, and so do the masks that come back."""
        for cls in CLASSES:
            if cls not in COREWISE:
                with self.subTest(cls=cls.__name__):
                    x, masks = random_object(self.rng, cls, C=(2,), K=(4,) if cls in VECTORS else ())
                    ut3.save(self.file, x, None)
                    assert_same(self, ut3.load(self.file), (x, type(masks)(*(np.ones_like(m) for m in masks.data))))

    def test_names_and_open_files(self):
        """The file is a name, with or without its ending, a path, or an open file. What ``save`` was given, ``load`` takes."""
        x, masks = random_object(self.rng, ut3.UT3TangentSupercores)
        for name, file in [('a name', self.file), ('a name without .npz', os.path.join(self.folder, 'y')), ('a name with a dot', os.path.join(self.folder, 'z.1')),
                           ('a path', pathlib.Path(self.folder, 'p.npz')), ('a path without .npz', pathlib.Path(self.folder, 'q'))]:
            with self.subTest(name):
                ut3.save(file, x, masks)
                assert_same(self, ut3.load(file), (x, masks))
        with self.subTest('an open file'):
            with open(os.path.join(self.folder, 'open'), 'wb') as file:
                ut3.save(file, x, masks)
            with open(os.path.join(self.folder, 'open'), 'rb') as file:
                assert_same(self, ut3.load(file), (x, masks))
        with self.subTest('a file in memory, read from where it stands'):
            file = io.BytesIO(b'header')
            file.seek(6)
            ut3.save(file, x, masks)
            file.seek(6)
            assert_same(self, ut3.load(file), (x, masks))

    def test_name_that_another_file_has(self):
        """A name without .npz loads what was saved under it, and not an older object in a file of that very name."""
        name = os.path.join(self.folder, 'run')
        with open(name, 'wb') as file:
            ut3.save(file, *random_object(self.rng, ut3.UT3Supercores, shape=(4, 5)))
        x, masks = random_object(self.rng, ut3.UT3Supercores)
        ut3.save(name, x, masks)
        assert_same(self, ut3.load(name), (x, masks))

    def test_name_that_a_folder_has(self):
        """A name without .npz loads what was saved under it, also beside a folder of that very name."""
        name = os.path.join(self.folder, 'run')
        os.mkdir(name)
        x, masks = random_object(self.rng, ut3.UT3Supercores)
        ut3.save(name, x, masks)
        assert_same(self, ut3.load(name), (x, masks))

    def test_rank_zero(self):
        """An edge with no real slot is still one: inside a T3, and at a leg of a frame."""
        for name, (x, masks) in {'a T3': ref.random_t3(self.rng, tucker_ranks=(2, 0, 3)), 'a frame': ref.random_frame(self.rng, legs=(0, 2))}.items():
            with self.subTest(name):
                ut3.save(self.file, x, masks)
                assert_same(self, ut3.load(self.file), (x, masks))

    @unittest.skipUnless(HAS_JAX, 'needs jax')
    def test_use_jax(self):
        """The arrays are numpy arrays by default and jax arrays on request; the masks are numpy either way."""
        import jax
        for cls in CLASSES:
            x, masks = random_object(self.rng, cls)
            ut3.save(self.file, x, masks)
            for options, array_type in [({}, np.ndarray), (dict(use_jax=True), jax.Array)]:
                with self.subTest(cls=cls.__name__, **options):
                    y, y_masks = ut3.load(self.file, **options)
                    for A, _ in arrays_and_real_slots(y, masks):
                        self.assertIsInstance(A, array_type)
                    for m in y_masks.data:
                        self.assertIsInstance(m, np.ndarray)


class TestSaveRefuses(SaveLoadCase):
    def test_masks_that_do_not_fit(self):
        """One of the masks has a slot too few; or all have another stack. Nothing is written."""
        for cls in CLASSES:
            x, masks = random_object(self.rng, cls, C=(2, 3))
            wrong = {'mask %d' % k: masks.data[:k] + (masks.data[k][..., 1:],) + masks.data[k + 1:] for k in range(len(masks.data))}
            wrong['the stack'] = tuple(m[:, 1:] for m in masks.data)
            for name, data in wrong.items():
                with self.subTest(name, cls=cls.__name__), self.assertRaisesRegex(ValueError, 'save'):
                    ut3.save(self.file, x, type(masks)(*data))
        self.assertEqual(os.listdir(self.folder), [])

    def test_masks_of_another_kind(self):
        """A frame's masks for a T3 or a vector of the core space, and a T3's for what is at a frame."""
        t3_masks, frame_masks = (random_object(self.rng, cls)[1] for cls in (ut3.UT3Supercores, ut3.UT3FrameSupercores))
        for cls in CLASSES:
            x, masks = random_object(self.rng, cls)
            with self.subTest(cls=cls.__name__), self.assertRaisesRegex(TypeError, 'save'):
                ut3.save(self.file, x, frame_masks if isinstance(masks, ut3.UT3Masks) else t3_masks)

    def test_vector_of_the_core_space_without_masks(self):
        """Its masks are its point's, and have to be given."""
        for cls in COREWISE:
            with self.subTest(cls=cls.__name__), self.assertRaisesRegex(TypeError, 'save'):
                ut3.save(self.file, random_object(self.rng, cls)[0], None)

    def test_what_is_not_a_uniform_object(self):
        """A ragged T3, and a pair of arrays."""
        x, masks = random_object(self.rng, ut3.UT3Supercores)
        ragged = t3t.TuckerTensorTrain(*ref.real_blocks(x, masks))
        for name, y in [('a ragged T3', ragged), ('arrays', x.supercores)]:
            with self.subTest(name), self.assertRaisesRegex(TypeError, 'save'):
                ut3.save(self.file, y, masks)


class TestLoadRefuses(SaveLoadCase):
    def test_file_of_a_ragged_object(self):
        """The error names what the file holds."""
        t3t.TuckerTensorTrain(*ref.real_blocks(*random_object(self.rng, ut3.UT3Supercores))).save(self.file)
        with self.assertRaisesRegex(ValueError, 'TuckerTensorTrain'):
            ut3.load(self.file)

    def test_file_that_names_no_kind(self):
        """The arrays of a T3 as ``save`` lays them out (the supercores, the masks and the mode sizes), and no word of what they are."""
        x, masks = random_object(self.rng, ut3.UT3Supercores)
        (B, G), (mn, mr) = x.supercores, masks.data
        np.savez(self.file, f0_0=B, f0_1=G, f1_0=mn, f1_1=mr, f2_0=np.array(x.shape))
        with self.assertRaisesRegex(ValueError, 'load'):
            ut3.load(self.file)

    def test_file_that_the_library_did_not_write(self):
        """Any other ``.npz`` file."""
        np.savez(self.file, weights=np.ones((2, 3)))
        with self.assertRaisesRegex(ValueError, 'load'):
            ut3.load(self.file)


if __name__ == '__main__':
    unittest.main()
