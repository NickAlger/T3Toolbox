# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
'''The uniform frontend's per-mode object and batch: ``PackedVectors``, the uniform methods given one, the frontend
``LeastSquaresBatch``, and the custom-loss walk. Every oracle is independent of what it tests: hand-padded arrays
(``np.zeros`` and slice assignment), the ragged layer on the unpacked operands, ``np.einsum`` on dense tensors, and the
norm tests and metrics written out. Packed operands carry finite junk (``1e3``) in their padding.'''
import dataclasses as dc
import inspect
import pickle
import re
import unittest
import warnings

import numpy as np

import t3toolbox as t3t
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m
import t3toolbox.uniform_manifold as ut3m
import t3toolbox.fitting as fitting
import t3toolbox.backend.optimization.fitting as fb
import t3toolbox.backend.sampling.sampling_variables as sv
from t3toolbox import PackedVectors
import t3toolbox.optimizers as topt
from t3toolbox.backend.base.common import jax_available

JUNK = 1e3


def hand_pack(vectors, N, lead=None):
    '''The packed array written out: zeros of (d,)+lead+(N,), each mode's vector put in its real slots.'''
    lead = np.shape(vectors[0])[:-1] if lead is None else lead
    out = np.zeros((len(vectors),) + tuple(lead) + (N,))
    for i, v in enumerate(vectors):
        out[(i,) + tuple(slice(0, n) for n in np.shape(v)[:-1]) + (slice(0, np.shape(v)[-1]),)] = v
    return out


def junked(pv):
    '''The same PackedVectors with JUNK written into its padding.'''
    a = np.array(pv.array, copy=True)
    for i, n in enumerate(pv.mode_sizes):
        a[i, ..., n:] = JUNK
    return PackedVectors(a, pv.mode_sizes)


def padding_is_zero(pv):
    return all(not np.any(np.asarray(pv.array)[i, ..., n:]) for i, n in enumerate(pv.mode_sizes))


def jets(shape, W, order, rng):
    '''Input jets: probe stack W, and for order (1,) jet sizes that differ by mode (2 in mode 0, 1 elsewhere).'''
    if order == ():
        return [rng.standard_normal(W + (N,)) for N in shape]
    return [rng.standard_normal((2 if i == 0 else 1,) + W + (N,)) for i, N in enumerate(shape)]


def close(a, b):
    return bool(np.allclose(np.asarray(a), np.asarray(b), rtol=1e-10, atol=1e-10))


class TestPackedVectors(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.y = [self.rng.standard_normal((3, n)) for n in (4, 5, 6)]

    def test_pack_against_hand_padding(self):
        for N in (6, 9):
            with self.subTest(N=N):
                pv = PackedVectors.pack(self.y, N=N)
                self.assertEqual(pv.mode_sizes, (4, 5, 6))
                self.assertEqual((pv.d, pv.N), (3, N))
                self.assertTrue(np.array_equal(pv.array, hand_pack(self.y, N)))
                for a, b in zip(pv.unpack(), self.y):
                    self.assertTrue(np.array_equal(a, b))

    def test_pack_jets_whose_sizes_differ_by_mode(self):
        ww = jets((4, 5), (3,), (1,), self.rng)                    # jet sizes 2 and 1
        pv = PackedVectors.pack(ww, order=(1,))
        self.assertEqual(pv.array.shape, (2, 2, 3, 5))
        self.assertTrue(np.array_equal(pv.array, hand_pack(ww, 5, lead=(2, 3))))
        back = pv.unpack()
        self.assertTrue(np.array_equal(back[1][0], ww[1][0]))
        self.assertFalse(np.any(back[1][1]))                           # the zero coefficient written out

    def test_sizes_normalized_and_replace_keeps_them(self):
        pv = PackedVectors(hand_pack(self.y, 6), [np.int64(4), np.int32(5), 6])
        self.assertEqual(pv.mode_sizes, (4, 5, 6))
        self.assertTrue(all(type(n) is int for n in pv.mode_sizes))
        self.assertEqual(dc.replace(pv, array=2.0 * pv.array).mode_sizes, (4, 5, 6))

    def test_equality_refused_and_repr(self):
        pv = PackedVectors.pack(self.y)
        with self.assertRaises(TypeError):
            pv == PackedVectors.pack(self.y)
        with self.assertRaises(TypeError):
            hash(pv)
        self.assertEqual(repr(pv), 'PackedVectors(mode_sizes=(4, 5, 6), N=6, array of shape (3, 3, 6), float64)')

    def test_the_refusals(self):
        a = hand_pack(self.y, 6)
        rows = [
            ('P1', TypeError,
             re.escape('PackedVectors: array is one array (numpy or jax), (d,)+lead+(N,); got a list (ragged)'),
             lambda: PackedVectors(list(a), (4, 5, 6))),
            ('P1i', TypeError,
             re.escape('PackedVectors: array is one array (numpy or jax), (d,)+lead+(N,); got a int'),
             lambda: PackedVectors(1, (4, 5, 6))),
            ('P2', ValueError, re.escape('PackedVectors: array has shape (3,)'),
             lambda: PackedVectors(np.zeros(3), (1, 1, 1))),
            ('P3', ValueError, r'PackedVectors: array has shape \(0, 6\): no mode',
             lambda: PackedVectors(np.zeros((0, 6)), ())),
            ('P4', TypeError, 'PackedVectors: mode_sizes is a tuple or a list of integers',
             lambda: PackedVectors(a, np.array([4, 5, 6]))),
            ('P5', TypeError, 'PackedVectors: each entry of mode_sizes is an integer; got 4.0',
             lambda: PackedVectors(a, (4.0, 5, 6))),
            ('P5b', TypeError, 'PackedVectors: each entry of mode_sizes is an integer; got True',
             lambda: PackedVectors(a, (True, 5, 6))),
            ('P6', ValueError, 'PackedVectors: mode_sizes has 2 sizes, where the array has d = 3 modes',
             lambda: PackedVectors(a, (4, 5))),
            ('P7', ValueError, 'PackedVectors: mode size 2 is 7, outside', lambda: PackedVectors(a, (4, 5, 7))),
            ('K1', TypeError, r'PackedVectors.pack: vectors is the ragged form.*got a PackedVectors \(packed already\)',
             lambda: PackedVectors.pack(PackedVectors(a, (4, 5, 6)))),
            ('K2', TypeError, 'PackedVectors.pack: vectors is the ragged form.*got one array: wrap',
             lambda: PackedVectors.pack(a)),
            ('K3', TypeError, 'PackedVectors.pack: vectors is the ragged form.*got a dict',
             lambda: PackedVectors.pack({})),
            ('K4', TypeError, 'PackedVectors.pack: order is the jet shape',
             lambda: PackedVectors.pack(self.y, order=1)),
            ('K5', ValueError, r'PackedVectors.pack: N = 5 is below the width of vectors\[2\], 6',
             lambda: PackedVectors.pack(self.y, N=5)),
            ('P8', TypeError, r'PackedVectors.allclose: other is a PackedVectors; got a tuple \(ragged\)',
             lambda: PackedVectors(a, (4, 5, 6)).allclose(tuple(self.y))),
            ('P9', ValueError,
             r'PackedVectors.allclose: other has the mode sizes \(4, 5, 5\), where this has \(4, 5, 6\)',
             lambda: PackedVectors(a, (4, 5, 6)).allclose(PackedVectors(a, (4, 5, 5)))),
            ('P9b', ValueError, "PackedVectors.allclose: other's array has shape",
             lambda: PackedVectors(a, (4, 5, 6)).allclose(PackedVectors(a[:, :2], (4, 5, 6)))),
        ]
        for row, error, words, call in rows:
            with self.subTest(row=row):
                with self.assertRaisesRegex(error, words):
                    call()

    def test_every_pack_vectors_refusal_is_in_the_method_s_words(self):
        for bad, kw in (([], {}), ([np.ones(4), 'x'], {}), ([np.ones((2, 4)), np.ones((3, 5))], {}),
                        (self.y, {'N': 2.5}), (self.y, {'N': 4})):
            with self.subTest(case=repr(kw) + str(len(bad))):
                with self.assertRaises((TypeError, ValueError)) as cm:
                    PackedVectors.pack(bad, **kw)
                self.assertTrue(str(cm.exception).startswith('PackedVectors.pack: '), str(cm.exception))

    def test_allclose_is_the_norm_test_on_the_real_slots(self):
        p = PackedVectors.pack(self.y)
        q = junked(PackedVectors.pack([v + 1e-9 for v in self.y], N=8))
        diff = np.sqrt(sum(np.sum((u - v) ** 2) for u, v in zip(self.y, q.unpack())))
        ref = max(np.sqrt(sum(np.sum(u ** 2) for u in self.y)), np.sqrt(sum(np.sum(v ** 2) for v in q.unpack())))
        for rtol in (1e-12, 1e-6):
            with self.subTest(rtol=rtol):
                self.assertEqual(bool(p.allclose(q, rtol=rtol)), bool(diff <= rtol * ref))
                self.assertEqual(bool(junked(p).allclose(q, rtol=rtol)), bool(diff <= rtol * ref))   # junk in both
        self.assertEqual(np.shape(p.allclose(q)), ())
        self.assertTrue(p.corewise_equal(PackedVectors.pack(self.y)))
        self.assertTrue(p.corewise_equal(junked(PackedVectors.pack(self.y))))    # only the padding differs: not compared
        self.assertFalse(p.corewise_equal(tuple(self.y)))

    def test_pickle(self):
        """A round trip keeps the mode sizes, the stored bytes and the real slots, whatever the padding holds
        (``inf``, ``-inf`` and ``nan`` here). ``corewise_equal`` compares the real slots only (the corewise mask arc,
        reversing K7's padding-included rule): with ``nan`` in the padding an object is corewise-equal to itself and to
        its round trip."""
        p = PackedVectors.pack(self.y, N=8)
        a = np.array(p.array, copy=True)
        for i, n in enumerate(p.mode_sizes):
            a[i, ..., n:] = np.resize([np.inf, -np.inf, np.nan], a[i, ..., n:].size).reshape(a[i, ..., n:].shape)
        p = PackedVectors(a, p.mode_sizes)
        q = pickle.loads(pickle.dumps(p))
        self.assertEqual(q.mode_sizes, p.mode_sizes)
        self.assertEqual(np.asarray(q.array).tobytes(), a.tobytes())
        for u, v in zip(q.unpack(), self.y):
            self.assertTrue(np.array_equal(u, v))
        self.assertTrue(p.corewise_equal(p))                  # the padding (nan here) is not compared
        self.assertTrue(p.corewise_equal(q))
        finite = junked(PackedVectors.pack(self.y))
        self.assertTrue(finite.corewise_equal(pickle.loads(pickle.dumps(finite))))

    @unittest.skipUnless(jax_available, 'jax')
    def test_jax(self):
        import jax
        p = PackedVectors.pack(self.y)
        f = jax.jit(lambda v: v)
        self.assertEqual(f(p).mode_sizes, (4, 5, 6))
        f(PackedVectors.pack([v + 1.0 for v in self.y]))
        self.assertEqual(f._cache_size(), 1)                           # the same sizes: one compilation key
        f(PackedVectors(p.array, (4, 5, 5)))
        self.assertEqual(f._cache_size(), 2)                           # other sizes: another
        self.assertTrue(bool(jax.jit(lambda u, v: u.allclose(v))(p, p)))
        x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        ww = PackedVectors.pack(jets(x.shape, (7,), (), self.rng))
        out = jax.eval_shape(lambda u, q: u.probe(q), ux, ww)
        self.assertEqual((out.mode_sizes, tuple(out.array.shape)), ((4, 5, 6), (3, 7, 6)))
        mapped = jax.vmap(lambda v: v.array.sum(), in_axes=1)(p)        # the whole object: the axis after the modes
        self.assertTrue(np.allclose(np.asarray(mapped), p.array.sum(axis=(0, 2)), rtol=1e-5))     # float32 under jax
        with self.assertRaisesRegex(TypeError, 'PackedVectors: array is one array'):
            jax.vmap(lambda v: v.array.sum(), in_axes=(PackedVectors(1, (4, 5, 6)),))(p)

    @unittest.skipUnless(jax_available, 'jax')
    def test_vmap_reads_the_structure_and_a_real_rebuild_is_checked(self):
        '''jax may rebuild a pytree with placeholder leaves to read its structure (on every ``vmap`` in older jax):
        both classes' ``vmap`` runs, what comes out is a checked object of real arrays, and a real rebuild of a wrong
        shape is still refused, as is a ``tree_map`` to anything that is not one of jax's placeholders.'''
        import jax
        p = PackedVectors.pack(self.y)
        batch = fitting.LeastSquaresBatch('probe', (), self.y, [2.0 * v for v in self.y]).pack()
        s = np.arange(4.0)
        for label, objects in (('PackedVectors', p), ('batch', batch)):
            with self.subTest(case=label, axes='(None, 0)'):                     # the object held, s mapped
                out = jax.vmap(lambda o, si: si * sum(a.sum() for a in jax.tree_util.tree_leaves(o)),
                               in_axes=(None, 0))(objects, s)
                total = sum(np.sum(a) for a in jax.tree_util.tree_leaves(objects))
                self.assertTrue(np.allclose(np.asarray(out), s * total, rtol=1e-5))
            with self.subTest(case=label, axes='1'):                             # the object mapped on W
                out = jax.vmap(lambda o: o, in_axes=1, out_axes=1)(objects)
                self.assertIs(type(out), type(objects))
                leaves = jax.tree_util.tree_leaves(out)
                self.assertTrue(leaves and all(hasattr(a, 'shape') for a in leaves))   # real arrays, not placeholders
                for a, b in zip(leaves, jax.tree_util.tree_leaves(objects)):
                    self.assertTrue(np.allclose(np.asarray(a), b, rtol=1e-6))
            with self.subTest(case=label, rebuild='a wrong shape'):              # a real rebuild is checked
                with self.assertRaisesRegex(ValueError, 'PackedVectors: mode size 0 is 4, outside'):
                    jax.tree_util.tree_map(lambda a: a[..., :2], objects)
            for rebuild, to in (('shapes', lambda a: a.shape), ('a list', lambda a: [1, 2]), ('None', lambda a: None)):
                with self.subTest(case=label, rebuild=rebuild):                  # not a placeholder: checked
                    with self.assertRaisesRegex(TypeError, 'PackedVectors: array is one array'):
                        jax.tree_util.tree_map(to, objects)
        with self.assertRaisesRegex(TypeError, 'PackedVectors: array is one array'):  # the per-leaf in_axes form
            PackedVectors(1, (4, 5, 6))

    @unittest.skipUnless(jax_available, 'jax')
    def test_an_in_axes_that_does_not_match_meets_jax_s_own_error(self):
        '''Current jax words the error from the object rebuilt with its own placeholder, ``PytreeLeaf``, which
        the rebuild lets through unchecked: the user reads jax's message, not the library's.'''
        import jax
        placeholder = []                                # what this jax rebuilds a tree from to word a bad in_axes
        Spy = type('Spy', (), {})
        jax.tree_util.register_pytree_node(Spy, lambda o: ((0.0,), None),
                                           lambda aux, leaves: placeholder.append(type(leaves[0]).__name__) or Spy())
        with self.assertRaises(ValueError):
            jax.vmap(lambda o: 0.0, in_axes=([0],))(Spy())
        if 'PytreeLeaf' not in placeholder:             # older jax (0.4.30) rebuilds from object() and formats it
            self.skipTest('this jax words a bad in_axes from object(), not from its PytreeLeaf')
        p = PackedVectors.pack(self.y)
        batch = fitting.LeastSquaresBatch('probe', (), self.y, [2.0 * v for v in self.y]).pack()
        for label, objects in (('PackedVectors', p), ('batch', batch)):
            with self.subTest(case=label):
                with self.assertRaisesRegex(ValueError, 'specification must be a tree prefix of the corresponding'):
                    jax.vmap(lambda o: o, in_axes=([0],))(objects)


class TestEveryUniformMethod(unittest.TestCase):
    '''Each method given PackedVectors with junk in their padding, against the ragged layer on the unpacked operands.'''

    def cases(self):
        rng = np.random.default_rng(1)
        for order in ((), (1,)):
            for W in ((), (3,), (2, 3)):
                for C, N in (((), None), ((2,), None), ((), 8)):
                    x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=C)
                    ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=N) if N else ut3.UniformTuckerTensorTrain.from_t3(x)
                    ww = jets(x.shape, W, order, rng)
                    yield (repr(order), repr(W), repr(C), repr(N)), x, ux, ww, order, rng

    def blocks_equal(self, uniform, ragged, x):
        '''The uniform gradient pair against the ragged one, block by block on the real slots.'''
        for i, (gB, gG) in enumerate(zip(ragged[0], ragged[1])):
            self.assertTrue(close(uniform[0][i][..., :gB.shape[-2], :gB.shape[-1]], gB))
            self.assertTrue(close(uniform[1][i][..., :gG.shape[-3], :gG.shape[-2], :gG.shape[-1]], gG))

    def test_ut3_methods(self):
        for label, x, ux, ww, order, rng in self.cases():
            pw = junked(PackedVectors.pack(ww, N=ux.N, order=order))
            F = tuple(n + 1 for n in order)
            with self.subTest(case=label, method='probe'):
                z = ux.probe(pw, order)
                self.assertEqual(z.mode_sizes, x.shape)
                self.assertTrue(padding_is_zero(z))
                for a, b in zip(z.unpack(), x.probe(ww, order)):
                    self.assertTrue(close(a, b))
                if order == () and x.stack_shape == ():
                    dense = x.to_dense()
                    self.assertTrue(close(z.unpack()[0], np.einsum('ijk,...j,...k->...i', dense, ww[1], ww[2])))
            with self.subTest(case=label, method='apply'):
                self.assertTrue(close(ux.apply(pw, order), x.apply(ww, order)))
            zr = x.probe(ww, order)
            c = [rng.standard_normal(np.shape(a)) for a in zr]
            pc = junked(PackedVectors.pack(c, N=ux.N))
            with self.subTest(case=label, method='probe_corewise_transpose'):
                self.blocks_equal(ux.probe_corewise_transpose(pw, pc, order),
                                  x.probe_corewise_transpose(ww, c, order), x)
            ca = rng.standard_normal(np.shape(x.apply(ww, order)))
            with self.subTest(case=label, method='apply_corewise_transpose'):
                self.blocks_equal(ux.apply_corewise_transpose(pw, ca, order),
                                  x.apply_corewise_transpose(ww, ca, order), x)
            dx = t3.TuckerTensorTrain.randn(x.shape, x.tucker_ranks, x.tt_ranks, stack_shape=x.stack_shape)
            ud = ut3.UniformTuckerTensorTrain.from_t3(dx, N=ux.N)
            dirs_u, dirs_r = (ud.data[0], ud.data[1]), dx.data
            with self.subTest(case=label, method='probe_corewise_tangent'):
                z = ux.probe_corewise_tangent(pw, dirs_u, order)
                self.assertTrue(padding_is_zero(z) and z.mode_sizes == x.shape)
                for a, b in zip(z.unpack(), x.probe_corewise_tangent(ww, dirs_r, order)):
                    self.assertTrue(close(a, b))
            with self.subTest(case=label, method='apply_corewise_tangent'):
                self.assertTrue(close(ux.apply_corewise_tangent(pw, dirs_u, order),
                                      x.apply_corewise_tangent(ww, dirs_r, order)))
            with self.subTest(case=label, method='probe_corewise_hessian'):
                self.blocks_equal(ux.probe_corewise_hessian(pw, pc, dirs_u, order),
                                  x.probe_corewise_hessian(ww, c, dirs_r, order), x)
            with self.subTest(case=label, method='apply_corewise_hessian'):
                self.blocks_equal(ux.apply_corewise_hessian(pw, ca, dirs_u, order),
                                  x.apply_corewise_hessian(ww, ca, dirs_r, order), x)

    def test_unscale_coordinates(self):
        rng = np.random.default_rng(2)
        x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        scales = [10.0 ** rng.standard_normal(n) for n in x.shape]
        for N in (6, 8):
            with self.subTest(N=N):
                ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=N)
                out = ux.unscale_coordinates(junked(PackedVectors.pack(scales, N=N)))
                self.assertTrue(close(out.to_dense(), x.unscale_coordinates(scales).to_dense()))

    def test_ut3tangent_methods(self):
        rng = np.random.default_rng(3)
        for order in ((), (1,)):
            for W in ((), (3,)):
                x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
                ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=7)
                v = ut3m.UNIFORM_COREWISE.randn(ut3m.UNIFORM_MANIFOLD.frame(ux))
                vr = v.to_t3tangent()
                ww = jets(x.shape, W, order, rng)
                pw = junked(PackedVectors.pack(ww, N=7, order=order))
                label = (repr(order), repr(W))
                with self.subTest(case=label, method='probe'):
                    z = v.probe(pw, order)
                    self.assertTrue(padding_is_zero(z) and z.mode_sizes == x.shape)
                    for a, b in zip(z.unpack(), vr.probe(ww, order)):
                        self.assertTrue(close(a, b))
                with self.subTest(case=label, method='apply'):
                    self.assertTrue(close(v.apply(pw, order), vr.apply(ww, order)))
                c = [rng.standard_normal(np.shape(a)) for a in vr.probe(ww, order)]
                with self.subTest(case=label, method='probe_transpose'):
                    got = ut3m.UT3Tangent.probe_transpose(v.frame, pw, junked(PackedVectors.pack(c, N=7)), order)
                    want = t3m.T3Tangent.probe_transpose(vr.frame, ww, c, order)
                    self.assertTrue(close(got.to_dense(), want.to_dense()))
                ca = rng.standard_normal(np.shape(vr.apply(ww, order)))
                with self.subTest(case=label, method='apply_transpose'):
                    got = ut3m.UT3Tangent.apply_transpose(v.frame, pw, ca, order)
                    want = t3m.T3Tangent.apply_transpose(vr.frame, ww, ca, order)
                    self.assertTrue(close(got.to_dense(), want.to_dense()))

    def test_entries_methods(self):
        '''The six entries methods given one index array ``(d,) + W``, against the ragged layer at ``tuple(index)``,
        and the values against the dense tensor.'''
        rng = np.random.default_rng(5)
        for W in ((), (3,), (2, 3)):
            for C, N in (((), None), ((2,), None), ((), 8)):
                x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=C)
                ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=N) if N else ut3.UniformTuckerTensorTrain.from_t3(x)
                index = np.stack([rng.integers(0, n, size=W) for n in x.shape])
                label = (repr(W), repr(C), repr(N))
                with self.subTest(case=label, method='entries'):
                    z = ux.entries(index)
                    self.assertTrue(close(z, x.entries(tuple(index))))
                    dense = x.to_dense()
                    want = dense[tuple(index)] if C == () else np.moveaxis(dense[(slice(None),) + tuple(index)], 0, -1)
                    self.assertTrue(close(z, want))
                c = rng.standard_normal(W + C)
                with self.subTest(case=label, method='entries_corewise_transpose'):
                    self.blocks_equal(ux.entries_corewise_transpose(index, c),
                                      x.entries_corewise_transpose(tuple(index), c), x)
                dx = t3.TuckerTensorTrain.randn(x.shape, x.tucker_ranks, x.tt_ranks, stack_shape=C)
                ud = ut3.UniformTuckerTensorTrain.from_t3(dx, N=ux.N)
                dirs_u, dirs_r = (ud.data[0], ud.data[1]), dx.data
                with self.subTest(case=label, method='entries_corewise_tangent'):
                    self.assertTrue(close(ux.entries_corewise_tangent(index, dirs_u),
                                          x.entries_corewise_tangent(tuple(index), dirs_r)))
                with self.subTest(case=label, method='entries_corewise_hessian'):
                    self.blocks_equal(ux.entries_corewise_hessian(index, c, dirs_u),
                                      x.entries_corewise_hessian(tuple(index), c, dirs_r), x)
        x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        v = ut3m.UNIFORM_COREWISE.randn(ut3m.UNIFORM_MANIFOLD.frame(ut3.UniformTuckerTensorTrain.from_t3(x, N=7)))
        vr = v.to_t3tangent()
        index = np.stack([rng.integers(0, n, size=(4,)) for n in x.shape])
        with self.subTest(method='UT3Tangent.entries'):
            self.assertTrue(close(v.entries(index), vr.entries(tuple(index))))
            self.assertTrue(close(v.entries(index), v.to_dense()[tuple(index)]))
        c = rng.standard_normal(4)
        with self.subTest(method='UT3Tangent.entries_transpose'):
            got = ut3m.UT3Tangent.entries_transpose(v.frame, index, c)
            want = t3m.T3Tangent.entries_transpose(vr.frame, tuple(index), c)
            self.assertTrue(close(got.to_dense(), want.to_dense()))

    def test_mode_sizes_and_width_compared(self):
        x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        v = ut3m.UNIFORM_COREWISE.randn(ut3m.UNIFORM_MANIFOLD.frame(ux))
        other = PackedVectors.pack([np.ones((3, n)) for n in (4, 5, 5)])
        wide = PackedVectors.pack([np.ones((3, n)) for n in (4, 5, 6)], N=8)
        rows = [('U4', ValueError,
                 r'UniformTuckerTensorTrain.probe: ww has the mode sizes \(4, 5, 5\), where this tensor '
                 r'has the shape \(4, 5, 6\)', lambda: ux.probe(other)),
                ('U5', ValueError,
                 'UniformTuckerTensorTrain.apply: ww is packed to N = 8, where this tensor is padded to '
                 'N = 6', lambda: ux.apply(wide)),
                ('U4t', ValueError, 'UT3Tangent.probe: ww has the mode sizes .* where this tangent has',
                 lambda: v.probe(other)),
                ('U5f', ValueError, 'UT3Tangent.apply_transpose: ww is packed to N = 8, where the frame is padded',
                 lambda: ut3m.UT3Tangent.apply_transpose(v.frame, wide, np.ones(3))),
                ('U6 (the backend S3)', ValueError, r'ut3_unscale_coordinates: scales has shape \(3, 2, 6\); one '
                 r'scale per coordinate, packed: \(d, N\) = \(3, 6\)',
                 lambda: ux.unscale_coordinates(PackedVectors(np.ones((3, 2, 6)), (4, 5, 6))))]
        for row, error, words, call in rows:
            with self.subTest(row=row):
                with self.assertRaisesRegex(error, words):
                    call()


class TestTheFrontendBatch(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(4)
        self.x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        self.ww = jets(self.x.shape, (10,), (), self.rng)
        self.y = self.x.probe(self.ww)
        self.full = [self.rng.uniform(1, 2, (10, n)) for n in self.x.shape]
        self.bw = self.rng.uniform(1, 2, 3)
        self.batch = fitting.LeastSquaresBatch('probe', (), self.ww, self.y, block_weight=self.bw,
                                               full_weight=self.full)

    def test_pack_against_hand_packing_and_unpack_round_trips(self):
        for N in (None, 9):
            with self.subTest(N=repr(N)):
                p = self.batch.pack(N=N)
                width = 6 if N is None else N
                for name, ragged in (('sample', self.ww), ('y', self.y), ('full_weight', self.full)):
                    member = getattr(p, name)
                    self.assertIsInstance(member, PackedVectors)
                    self.assertEqual(member.mode_sizes, (4, 5, 6))
                    self.assertTrue(np.array_equal(member.array, hand_pack(ragged, width)))
                self.assertIs(p.block_weight, self.bw)
                back = junked_batch(p).unpack()
                for name, ragged in (('sample', self.ww), ('y', self.y), ('full_weight', self.full)):
                    for a, b in zip(getattr(back, name), ragged):
                        self.assertTrue(np.array_equal(a, b))
                again = back.pack(N=N)
                self.assertTrue(np.array_equal(again.y.array, p.y.array))     # zero padding where p's held junk
                #                 (the arrays: corewise_equal no longer reads the padding)

    def test_jets_of_sizes_differing_by_mode_and_y_only(self):
        ww = jets(self.x.shape, (4,), (1,), self.rng)
        y = self.x.probe(ww, (1,))
        p = fitting.LeastSquaresBatch('probe', (1,), ww, y).pack()
        back = p.unpack()
        self.assertTrue(np.array_equal(back.sample[1][0], ww[1][0]) and not np.any(back.sample[1][1]))
        for only in (dict(y=y), dict(full_weight=[np.ones((2, 1, n)) for n in self.x.shape])):
            with self.subTest(member=sorted(only)[0]):
                b = fitting.LeastSquaresBatch('probe', (1,), None, only.get('y'), full_weight=only.get('full_weight'))
                packed = b.pack()
                member = packed.y if 'y' in only else packed.full_weight
                self.assertEqual((member.mode_sizes, member.N), ((4, 5, 6), 6))
                ragged = packed.unpack()
                for a, c in zip(ragged.y if 'y' in only else ragged.full_weight, next(iter(only.values()))):
                    self.assertTrue(np.array_equal(a, c))

    def test_entries_index(self):
        index = tuple(self.rng.integers(0, n, 7) for n in self.x.shape)
        b = fitting.LeastSquaresBatch('entries', (), index, self.x.entries(index))
        p = b.pack()
        self.assertTrue(np.array_equal(p.sample, np.stack(index)))
        self.assertEqual(repr(p), "t3toolbox.fitting.LeastSquaresBatch(kind='entries', order=(), packed)")
        back = p.unpack()
        self.assertIsInstance(back.sample, tuple)
        self.assertTrue(all(np.array_equal(a, c) for a, c in zip(back.sample, index)))
        self.assertIs(back.y, p.y)

    def test_take_n_measurements_and_data_metric(self):
        p = junked_batch(self.batch.pack())
        idx = np.array([7, 2, 5])
        got = p.take(idx)
        self.assertEqual(p.n_measurements, 10)
        self.assertEqual(got.minibatch_scale, 10 / 3)
        self.assertTrue(np.array_equal(got.drawn_indices, idx))
        for a, c in zip(got.y.unpack(), self.y):
            self.assertTrue(np.array_equal(a, c[idx]))
        r = junked(PackedVectors.pack([self.rng.standard_normal((10, n)) for n in self.x.shape]))
        m = p.data_metric(r)
        self.assertTrue(padding_is_zero(m) and m.mode_sizes == (4, 5, 6))
        for i, (a, ri) in enumerate(zip(m.unpack(), r.unpack())):
            self.assertTrue(close(a, self.bw[i] ** 2 * self.full[i] ** 2 * ri))
        ragged_m = self.batch.data_metric(list(r.unpack()))
        for a, c in zip(m.unpack(), ragged_m):
            self.assertTrue(close(a, c))

    def test_check_gives_one_verdict_for_a_batch_and_its_packed_form(self):
        bad_y = [a[:9] for a in self.y]                                 # W of 9 against a sample of 10
        cases = [('good', self.batch), ('bad y', dc.replace(self.batch, y=bad_y)),
                 ('bad block', dc.replace(self.batch, block_weight=np.ones(4)))]
        for label, b in cases:
            with self.subTest(case=label):
                verdicts = []
                for batch in (b, b.pack()):
                    try:
                        batch.check(self.x.shape)
                        verdicts.append(None)
                    except (TypeError, ValueError) as e:
                        verdicts.append((type(e), str(e)))
                self.assertEqual(verdicts[0], verdicts[1])
        with self.assertRaisesRegex(ValueError, r't3toolbox.fitting.LeastSquaresBatch.check: the batch has the mode '
                                                r'sizes \(4, 5, 6\), where shape is \(4, 5, 7\)'):
            self.batch.pack().check((4, 5, 7))

    def test_the_refusals(self):
        W = 't3toolbox.fitting.LeastSquaresBatch'
        p = self.batch.pack()
        y_other = PackedVectors.pack([np.zeros((10, n)) for n in (4, 5, 5)])
        y_wide = PackedVectors.pack(self.y, N=8)
        rows = [
            ('B0', ValueError, W + ": unknown kind 'probes'", lambda: fitting.LeastSquaresBatch('probes', (), self.ww)),
            ('B1', TypeError,
             W + ': the sample of the probe kind is a tuple or a list of d arrays .*got one bare array',
             lambda: fitting.LeastSquaresBatch('probe', (), p.sample.array)),
            ('B2', TypeError, W + ': the index of the entries kind .*got a PackedVectors',
             lambda: fitting.LeastSquaresBatch('entries', (), p.sample)),
            ('B3', TypeError, W + r': the data y of the apply kind is one array .*got a tuple \(ragged\)',
             lambda: fitting.LeastSquaresBatch('apply', (), self.ww, (np.zeros(10),))),
            ('B4', TypeError,
             W + ': the per-mode members of a batch are in one form; got the sample ragged, the data y '
             'packed', lambda: fitting.LeastSquaresBatch('probe', (), self.ww, p.y)),
            ('B5', ValueError, W + r': the data y has the mode sizes \(4, 5, 5\), where the sample has \(4, 5, 6\)',
             lambda: fitting.LeastSquaresBatch('probe', (), p.sample, y_other)),
            ('B6', ValueError, W + ': the data y is packed to N = 8, where the sample is packed to N = 6',
             lambda: fitting.LeastSquaresBatch('probe', (), p.sample, y_wide)),
            ('B7', TypeError, W + '.pack: this batch is packed already', lambda: p.pack()),
            ('B7u', TypeError, W + '.unpack: this batch is ragged already', lambda: self.batch.unpack()),
            ('B7n', ValueError, W + r'.pack: this batch has no per-mode member \(no sample\): there is nothing to pack',
             lambda: fitting.LeastSquaresBatch('apply', (), None, np.zeros(3)).pack()),
            ('B7nu', ValueError, W + '.unpack: this batch has no per-mode member',
             lambda: fitting.LeastSquaresBatch('apply', (), None, np.zeros(3)).unpack()),
            ('B8', ValueError, W + r'.pack: y \(mode 1\) has the mode size 6, where the sample has 5',
             lambda: fitting.LeastSquaresBatch('probe', (), self.ww, [self.y[0], np.zeros((10, 6)), self.y[2]]).pack()),
            ('B9', TypeError, W + '.data_metric: r is a PackedVectors', lambda: p.data_metric(list(self.y))),
            ('B10', ValueError, W + r'.data_metric: r has the mode sizes \(4, 5, 5\), where the batch has',
             lambda: p.data_metric(y_other)),
            ('B11', TypeError,
             W + r'.data_metric: r is in the form of the batch \(ragged: a tuple or a list of d arrays\); '
             'got a PackedVectors', lambda: self.batch.data_metric(p.y)),
            ('B13', TypeError, W + ': == is not defined', lambda: p == p.take(np.arange(2))),
        ]
        for row, error, words, call in rows:
            with self.subTest(row=row):
                with self.assertRaisesRegex(error, words):
                    call()

    def test_where_it_enters_packed(self):
        ux = ut3.UniformTuckerTensorTrain.from_t3(self.x)
        oracle = fitting.LeastSquaresOracle()
        p = self.batch.pack()
        model = fitting.local_model(ut3m.UNIFORM_MANIFOLD, oracle, p, ux)
        ragged = fitting.local_model(t3m.MANIFOLD, oracle, self.batch, self.x)
        self.assertTrue(close(model.objective_value, ragged.objective_value))
        rows = [('E3', ValueError,
                 r'local_model: the batch has the mode sizes \(4, 5, 6\), where the point has the shape',
                 lambda: fitting.local_model(ut3m.UNIFORM_MANIFOLD, oracle, p,
                                             ut3.UniformTuckerTensorTrain.from_t3(
                                                 t3.TuckerTensorTrain.randn((4, 5, 7), (2, 3, 2), (1, 2, 2, 1))))),
                ('E4', ValueError, 'local_model: the batch is packed to N = 9, where the point is padded to N = 6',
                 lambda: fitting.local_model(ut3m.UNIFORM_MANIFOLD, oracle, self.batch.pack(N=9), ux)),
                ('E5', TypeError, 'local_model: a TuckerTensorTrain takes a ragged batch; the batch is packed',
                 lambda: fitting.local_model(t3m.MANIFOLD, oracle, p, self.x)),
                ('checked at entry', ValueError,                                 # the batch's check, not the engine's
                 r'the data y of the probe kind \(mode 0\) has shape \(9, 4\); it is of the type of z',
                 lambda: fitting.local_model(ut3m.UNIFORM_MANIFOLD, oracle,
                                             dc.replace(self.batch, y=[a[:9] for a in self.y]).pack(), ux))]
        for row, error, words, call in rows:
            with self.subTest(row=row):
                with self.assertRaisesRegex(error, words):
                    call()

    def test_repr_and_data(self):
        self.assertEqual(repr(self.batch), "t3toolbox.fitting.LeastSquaresBatch(kind='probe', order=(), ragged)")
        p = self.batch.pack()
        self.assertEqual(repr(p), "t3toolbox.fitting.LeastSquaresBatch(kind='probe', order=(), packed, "
                                  "mode_sizes=(4, 5, 6), N=6)")
        self.assertIs(type(p.data), fb.LeastSquaresBatch)
        self.assertEqual(repr(p.data), "t3toolbox.backend.optimization.fitting.LeastSquaresBatch(kind='probe', order=(), packed)")
        self.assertIs(p.data.sample, p.sample.array)

    @unittest.skipUnless(jax_available, 'jax')
    def test_pytree(self):
        import jax
        p = self.batch.pack()
        f = jax.jit(lambda b: b.data_metric(b.y))
        out = f(p)
        self.assertEqual(out.mode_sizes, (4, 5, 6))
        f(fitting.LeastSquaresBatch('probe', (), [w + 1.0 for w in self.ww], self.y, block_weight=self.bw,
                                    full_weight=self.full).pack())
        self.assertEqual(f._cache_size(), 1)
        back = jax.jit(lambda b: b.unpack())(p)
        self.assertTrue(all(np.allclose(np.asarray(a), c, rtol=1e-5) for a, c in zip(back.y, self.y)))   # float32
        ux = ut3.UniformTuckerTensorTrain.from_t3(self.x)
        shape = jax.eval_shape(lambda u, b: fitting.local_model(ut3m.UNIFORM_COREWISE, fitting.LeastSquaresOracle(),
                                                                b, u).objective_value, ux, p)
        self.assertEqual(tuple(shape.shape), ())


def junked_batch(p):
    '''A packed frontend batch with JUNK in the padding of its PackedVectors members.'''
    return dc.replace(p, **{name: junked(getattr(p, name)) for name in ('sample', 'y', 'full_weight')
                            if isinstance(getattr(p, name), PackedVectors)})


class TestTheCustomLossWalk(unittest.TestCase):

    def test_the_walk(self):
        rng = np.random.default_rng(5)
        x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        ww = jets(x.shape, (8,), (), rng)
        y = [a + 0.1 * rng.standard_normal(a.shape) for a in x.probe(ww)]

        def loss_gradient(z, y):                       # a relative misfit, kept finite in the padding (np.where)
            yy = np.where(y != 0, y, 1.0)
            return (z - y) / yy ** 2

        ww_p = PackedVectors.pack(ww)                          # once
        y_p = PackedVectors.pack(y)
        z = ux.probe(ww_p)                                     # PackedVectors; mode sizes checked against ux.shape
        c = dc.replace(z, array=loss_gradient(z.array, y_p.array))    # any array computation
        g = ux.probe_corewise_transpose(ww_p, c)               # the gradient blocks
        gr = x.probe_corewise_transpose(ww, list(c.unpack()))
        for i, (gB, gG) in enumerate(zip(*gr)):
            self.assertTrue(close(g[0][i][:gB.shape[0], :gB.shape[1]], gB))
            self.assertTrue(close(g[1][i][:gG.shape[0], :gG.shape[1], :gG.shape[2]], gG))


SHAPE = (4, 5, 6)
U_HEAD = '%s: %s is a PackedVectors, the packed array with the mode sizes it was packed from; got '
I_HEAD = '%s: index is one integer array of shape (d,)+W on the uniform layer; got '
I_FIX = "; pack numpy's multi-index (a tuple of d integer arrays) with t3toolbox.backend.sampling.packing.pack_index(index)"
E1_WORDS = ("%s: %s is a t3toolbox.backend.optimization.fitting.LeastSquaresBatch, the backend's; the frontend takes a "
            't3toolbox.fitting.LeastSquaresBatch, made with the same arguments (a packed per-mode member wrapped with '
            'its mode sizes, PackedVectors(array, mode_sizes)), and hands the backend its .data')


def exactly(words):
    '''A regex matching exactly these words (prose §0's), the whole message.'''
    return '^' + re.escape(words) + '$'


def uniform_point(seed=11):
    np.random.seed(seed)
    x = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))
    ux = ut3.UniformTuckerTensorTrain.from_t3(x)
    return x, ux, ut3m.UNIFORM_COREWISE.randn(ut3m.UNIFORM_MANIFOLD.frame(ux))


def dense_probe(D, ww):
    '''probe written out on a dense tensor of three modes: mode i left free, the others contracted with ww.'''
    return [np.einsum('ijk,...j,...k->...i', D, ww[1], ww[2]), np.einsum('ijk,...i,...k->...j', D, ww[0], ww[2]),
            np.einsum('ijk,...i,...j->...k', D, ww[0], ww[1])]


class TestTheRefusals(unittest.TestCase):
    '''Every refusal of the uniform frontend's methods (prose §0: U1 to U3, U7, I1 to I3), by parameter and by each
    wrong form, with its exception and its exact words; then the rows that would differ if the checks ran in another
    order.'''

    def setUp(self):
        self.x, self.ux, self.v = uniform_point()
        rng = np.random.default_rng(12)
        self.ww = [rng.standard_normal((3, n)) for n in SHAPE]
        self.pw = PackedVectors.pack(self.ww)
        self.pc = PackedVectors.pack([rng.standard_normal((3, n)) for n in SHAPE])
        self.ca = rng.standard_normal(3)
        self.dirs = (self.ux.data[0], self.ux.data[1])
        self.index = np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4]])           # (d,)+W, W = (3,)

    def per_mode_calls(self):
        '''(who, the parameter, a call taking it) for every per-mode parameter of the uniform frontend.'''
        ux, v, fr, T, U = self.ux, self.v, self.v.frame, ut3m.UT3Tangent, 'UniformTuckerTensorTrain.'
        pw, pc, ca, dirs = self.pw, self.pc, self.ca, self.dirs
        return [(U + 'apply', 'ww', lambda a: ux.apply(a)),
                (U + 'probe', 'ww', lambda a: ux.probe(a)),
                (U + 'apply_corewise_transpose', 'ww', lambda a: ux.apply_corewise_transpose(a, ca)),
                (U + 'probe_corewise_transpose', 'ww', lambda a: ux.probe_corewise_transpose(a, pc)),
                (U + 'probe_corewise_transpose', 'c', lambda a: ux.probe_corewise_transpose(pw, a)),
                (U + 'probe_corewise_tangent', 'ww', lambda a: ux.probe_corewise_tangent(a, dirs)),
                (U + 'probe_corewise_hessian', 'ww', lambda a: ux.probe_corewise_hessian(a, pc, dirs)),
                (U + 'probe_corewise_hessian', 'c', lambda a: ux.probe_corewise_hessian(pw, a, dirs)),
                (U + 'apply_corewise_tangent', 'ww', lambda a: ux.apply_corewise_tangent(a, dirs)),
                (U + 'apply_corewise_hessian', 'ww', lambda a: ux.apply_corewise_hessian(a, ca, dirs)),
                (U + 'unscale_coordinates', 'scales', lambda a: ux.unscale_coordinates(a)),
                ('UT3Tangent.probe', 'ww', lambda a: v.probe(a)),
                ('UT3Tangent.apply', 'ww', lambda a: v.apply(a)),
                ('UT3Tangent.probe_transpose', 'ww', lambda a: T.probe_transpose(fr, a, pc)),
                ('UT3Tangent.probe_transpose', 'c', lambda a: T.probe_transpose(fr, pw, a)),
                ('UT3Tangent.apply_transpose', 'ww', lambda a: T.apply_transpose(fr, a, ca))]

    def index_calls(self):
        ux, v, fr, T, U = self.ux, self.v, self.v.frame, ut3m.UT3Tangent, 'UniformTuckerTensorTrain.'
        ca, dirs = self.ca, self.dirs
        return [(U + 'entries', lambda i: ux.entries(i)),
                (U + 'entries_corewise_transpose', lambda i: ux.entries_corewise_transpose(i, ca)),
                (U + 'entries_corewise_tangent', lambda i: ux.entries_corewise_tangent(i, dirs)),
                (U + 'entries_corewise_hessian', lambda i: ux.entries_corewise_hessian(i, ca, dirs)),
                ('UT3Tangent.entries', lambda i: v.entries(i)),
                ('UT3Tangent.entries_transpose', lambda i: T.entries_transpose(fr, i, ca))]

    def test_U1_to_U3(self):
        N, shape = self.ux.N, SHAPE
        for who, name, call in self.per_mode_calls():
            fix = 'pack it once with PackedVectors.pack(%s, N=%d)' % (name, N)
            for form, given, words in (
                    ('U1 a tuple', tuple(self.ww), 'a tuple (ragged); ' + fix),
                    ('U1 a list', list(self.ww), 'a list (ragged); ' + fix),
                    ('U2', self.pw.array, 'one bare array; wrap a packed array with its mode sizes, '
                                          'PackedVectors(array, %s)' % (shape,)),
                    ('U3', {}, 'a dict; make it with PackedVectors.pack(%s, N=%d)' % (name, N))):
                with self.subTest(method=who, parameter=name, row=form):
                    with self.assertRaisesRegex(TypeError, exactly(U_HEAD % (who, name) + words)):
                        call(given)
        jets = [np.ones((2, 3, n)) for n in SHAPE]                         # U1 names the jet shape of input jets
        with self.assertRaisesRegex(TypeError, exactly(U_HEAD % ('UniformTuckerTensorTrain.probe', 'ww') + 'a list '
                                                       '(ragged); pack it once with PackedVectors.pack(ww, N=6, '
                                                       'order=(1,))')):
            self.ux.probe(jets, (1,))

    def test_U7(self):
        ux, fr, T, U, pc = self.ux, self.v.frame, ut3m.UT3Tangent, 'UniformTuckerTensorTrain.', self.pc
        calls = [(U + 'apply_corewise_transpose', lambda: ux.apply_corewise_transpose(self.pw, pc)),
                 (U + 'entries_corewise_transpose', lambda: ux.entries_corewise_transpose(self.index, pc)),
                 (U + 'apply_corewise_hessian', lambda: ux.apply_corewise_hessian(self.pw, pc, self.dirs)),
                 (U + 'entries_corewise_hessian', lambda: ux.entries_corewise_hessian(self.index, pc, self.dirs)),
                 ('UT3Tangent.apply_transpose', lambda: T.apply_transpose(fr, self.pw, pc)),
                 ('UT3Tangent.entries_transpose', lambda: T.entries_transpose(fr, self.index, pc))]
        for who, call in calls:
            with self.subTest(method=who):
                with self.assertRaisesRegex(TypeError, exactly('%s: c is one array (it has no mode axis); got a '
                                                               'PackedVectors; its .array is the packed array' % who)):
                    call()

    def test_I1_to_I3_and_the_engine_s_rows(self):
        for who, call in self.index_calls():
            for row, given, words in (
                    ('I1 a tuple', tuple(self.index), 'a tuple (ragged)'),
                    ('I1 a list', self.index.tolist(), 'a list (ragged)'),
                    ('I1 a bool among integers', (True, 0, 1), 'a tuple (ragged)'),
                    ('I2', PackedVectors(self.index, (3, 3, 3)),
                     'a PackedVectors (an index has no edge: it is one bare integer array)'),
                    ('I3', {}, 'a dict')):
                with self.subTest(method=who, row=row):
                    with self.assertRaisesRegex(TypeError, exactly(I_HEAD % who + words + I_FIX)):
                        call(given)
            with self.subTest(method=who, row="the engine's: a bool array"):
                with self.assertRaisesRegex(ValueError, '^sampling_variables: the entries index must be an integer '
                                                        'array; got dtype bool'):
                    call(self.index > 1)
            with self.subTest(method=who, row='one array'):
                call(self.index)

    def test_the_order_of_the_checks(self):
        U, N = 'UniformTuckerTensorTrain.', self.ux.N
        u1 = U_HEAD % (U + 'probe', 'ww') + 'a list (ragged); pack it once with PackedVectors.pack(ww, N=%d)' % N
        rows = [
            ('the container before the order (an integer)', TypeError, exactly(u1),
             lambda: self.ux.probe(list(self.ww), 2)),
            ('the container before the order (a list)', TypeError, exactly(u1),
             lambda: self.ux.probe(list(self.ww), [1])),
            ('the order read after the container', TypeError, '^sampling_variables: order is the jet shape',
             lambda: self.ux.probe(self.pw, 2)),
            ('the container before the count', TypeError, exactly(u1), lambda: self.ux.probe(self.ww[:2])),
            ('the mode sizes before the width', ValueError,
             exactly('%sprobe: ww has the mode sizes (4, 5, 5), where this tensor has the shape (4, 5, 6); data of '
                     'other widths are not data of this tensor' % U),
             lambda: self.ux.probe(PackedVectors.pack([np.ones((3, n)) for n in (4, 5, 5)], N=8))),
            ('ww before c', TypeError, '^' + re.escape(U_HEAD % (U + 'apply_corewise_transpose', 'ww')),
             lambda: self.ux.apply_corewise_transpose(list(self.ww), self.pc)),
            ("the index's container before the engine's d", TypeError,
             exactly(I_HEAD % (U + 'entries') + 'a tuple (ragged)' + I_FIX),
             lambda: self.ux.entries(tuple(self.index[:2])))]
        for row, error, words, call in rows:
            with self.subTest(row=row):
                with self.assertRaisesRegex(error, words):
                    call()

    def test_the_hessians_read_c_before_the_directions(self):
        '''The three Hessians read their arguments in their order: the sample, ``c``, then the directions. Given a
        ``c`` of the wrong form and malformed directions, each refuses ``c`` (the fifth reviewer's Q2).'''
        ux, U = self.ux, 'UniformTuckerTensorTrain.'
        bad_dirs = (1, 2)
        ragged_c = list(self.pc.unpack())
        rows = [('probe_corewise_hessian', lambda: ux.probe_corewise_hessian(self.pw, ragged_c, bad_dirs),
                 U + 'probe_corewise_hessian: c is a PackedVectors, the packed array with the mode sizes it was packed '
                     'from; got a list (ragged)'),
                ('apply_corewise_hessian', lambda: ux.apply_corewise_hessian(self.pw, self.pc, bad_dirs),
                 U + 'apply_corewise_hessian: c is one array (it has no mode axis); got a PackedVectors'),
                ('entries_corewise_hessian', lambda: ux.entries_corewise_hessian(self.index, self.pc, bad_dirs),
                 U + 'entries_corewise_hessian: c is one array (it has no mode axis); got a PackedVectors')]
        for method, call, words in rows:
            with self.subTest(method=method):
                with self.assertRaisesRegex(TypeError, '^' + re.escape(words) + ';'):
                    call()


class _UserBatch:
    '''A user's own batch type, a subclass of neither library batch: it holds a backend batch and reads its fields.'''

    def __init__(self, batch):
        self._held = batch

    def __getattr__(self, name):
        if name == '_held':
            raise AttributeError(name)
        return getattr(self._held, name)


class _RecordingOracle(fb.LeastSquaresOracle):
    '''The library's oracle, recording each batch it is given (a user's own batch is read through what it holds).'''
    received = []

    def query(self, frame, batch, want, *args, **kwargs):
        _RecordingOracle.received.append(batch)
        held = batch._held if isinstance(batch, _UserBatch) else batch
        return super().query(frame, held, want, *args, **kwargs)


class TestWhereABatchEnters(unittest.TestCase):
    '''E1 to E5 at every entry: ``local_model``, the optimizers, ``newton_cg``'s validation batch, a batch a draw
    returns (prose §0); a batch of a user's own type passes to the user's oracle unread.'''

    def setUp(self):
        self.x, self.ux, _ = uniform_point()
        rng = np.random.default_rng(13)
        self.ww = [rng.standard_normal((20, n)) for n in SHAPE]
        self.ragged = fitting.LeastSquaresBatch('apply', (), self.ww, self.x.apply(self.ww))
        self.packed = self.ragged.pack()
        self.oracle = fitting.LeastSquaresOracle()

    def draw_of(self, batch):
        return lambda rng: batch

    def test_the_rows(self):
        o, x, ux, rg, pk = self.oracle, self.x, self.ux, self.ragged, self.packed
        rng = np.random.default_rng
        mine = dc.dataclass(frozen=True, eq=False, init=False)(type('Mine', (fb.LeastSquaresBatch,), {}))
        other_order = fb.LeastSquaresBatch('apply', (1,), self.ww, np.zeros((2, 20)))
        narrow = fitting.LeastSquaresBatch('apply', (), [w[:, :n] for w, n in zip(self.ww, (4, 5, 5))],
                                           np.zeros(20))
        e2 = '%s: a UniformTuckerTensorTrain takes a packed batch; %s is ragged: pack it once with batch.pack(N=6)'
        rows = [
            ('E1 local_model, ragged', TypeError, E1_WORDS % ('local_model', 'the batch'),
             lambda: fitting.local_model(t3m.MANIFOLD, o, rg.data, x)),
            ('E1 local_model, uniform', TypeError, E1_WORDS % ('local_model', 'the batch'),
             lambda: fitting.local_model(ut3m.UNIFORM_MANIFOLD, o, pk.data, ux)),
            ('E1 a subclass of the backend batch', TypeError, E1_WORDS % ('local_model', 'the batch'),
             lambda: fitting.local_model(t3m.MANIFOLD, o, mine('apply', (), self.ww, rg.y), x)),
            ('E1 gradient_descent', TypeError, E1_WORDS % ('gradient_descent', 'the batch'),
             lambda: topt.gradient_descent(t3m.MANIFOLD, o, rg.data, x, n_iter=1)),
            ('E1 newton_cg, the validation batch', TypeError, E1_WORDS % ('newton_cg', 'the validation batch'),
             lambda: topt.newton_cg(t3m.MANIFOLD, o, rg, x, val_batch=rg.data, max_newton=1)),
            ('E1 mc_sgd, a draw', TypeError, E1_WORDS % ('mc_sgd', 'the batch a draw returned'),
             lambda: topt.mc_sgd(t3m.MANIFOLD, o, rg, x, rng(0), 8, draw=self.draw_of(rg.take(np.arange(8)).data),
                                 max_iter=1)),
            ('E1 before the kind and order of a draw', TypeError, E1_WORDS % ('adam', 'the batch a draw returned'),
             lambda: topt.adam(t3m.COREWISE, o, rg, x, rng(0), 8, draw=self.draw_of(other_order), max_iter=1)),
            ('E1 before the kind and order of the validation batch', TypeError,
             E1_WORDS % ('newton_cg', 'the validation batch'),
             lambda: topt.newton_cg(t3m.MANIFOLD, o, rg, x, val_batch=other_order, max_newton=1)),
            ('E2 local_model', TypeError, e2 % ('local_model', 'the batch'),
             lambda: fitting.local_model(ut3m.UNIFORM_MANIFOLD, o, rg, ux)),
            ('E2 newton_cg', TypeError, e2 % ('newton_cg', 'the batch'),
             lambda: topt.newton_cg(ut3m.UNIFORM_MANIFOLD, o, rg, ux, max_newton=1)),
            ('E2 adam', TypeError, e2 % ('adam', 'the batch'),
             lambda: topt.adam(ut3m.UNIFORM_COREWISE, o, rg, ux, rng(0), 8, max_iter=1)),
            ('E2 mc_sgd, a draw', TypeError, e2 % ('mc_sgd', 'the batch a draw returned'),
             lambda: topt.mc_sgd(ut3m.UNIFORM_MANIFOLD, o, pk, ux, rng(0), 8,
                                 draw=self.draw_of(rg.take(np.arange(8))), max_iter=1)),
            ('E3 mc_sgd, a draw of other mode sizes', ValueError,
             'mc_sgd: the batch a draw returned has the mode sizes (4, 5, 5), where the point has the shape (4, 5, 6)',
             lambda: topt.mc_sgd(ut3m.UNIFORM_MANIFOLD, o, pk, ux, rng(0), 8, draw=self.draw_of(narrow.pack(N=6)),
                                 max_iter=1)),
            ('E3 before E4', ValueError,
             'local_model: the batch has the mode sizes (4, 5, 5), where the point has the shape (4, 5, 6)',
             lambda: fitting.local_model(ut3m.UNIFORM_MANIFOLD, o, narrow.pack(N=8), ux)),
            ('E4 newton_cg, the validation batch', ValueError,
             'newton_cg: the validation batch is packed to N = 8, where the point is padded to N = 6; pack its ragged '
             'form with batch.pack(N=6)',
             lambda: topt.newton_cg(ut3m.UNIFORM_MANIFOLD, o, pk, ux, val_batch=rg.pack(N=8), max_newton=1)),
            ('E5 gradient_descent', TypeError,
             'gradient_descent: a TuckerTensorTrain takes a ragged batch; the batch is packed (for a '
             'UniformTuckerTensorTrain): batch.unpack() is the ragged batch',
             lambda: topt.gradient_descent(t3m.MANIFOLD, o, pk, x, n_iter=1))]
        for row, error, words, call in rows:
            with self.subTest(row=row):
                with self.assertRaisesRegex(error, exactly(words)):
                    call()

    def test_a_user_batch_passes_unread_to_the_user_s_oracle(self):
        mine = _UserBatch(self.ragged.data)
        _RecordingOracle.received.clear()
        model = fitting.local_model(t3m.MANIFOLD, _RecordingOracle(), mine, self.x)
        self.assertGreater(len(_RecordingOracle.received), 0)
        self.assertTrue(all(b is mine for b in _RecordingOracle.received))
        self.assertIs(model.batch, mine)
        ragged = fitting.local_model(t3m.MANIFOLD, self.oracle, self.ragged, self.x)
        self.assertTrue(close(model.objective_value, ragged.objective_value))


class TestTheLocalModel(unittest.TestCase):
    '''The frontend model on a uniform point: for the probe kind its residual and Jacobian product are
    ``PackedVectors`` of the frame's mode sizes with zero padding, equal (unpacked) to the dense forward; its batch is
    the frontend batch, packed; for apply and entries they are arrays.'''

    def test_a_uniform_probe_model(self):
        x, ux, _ = uniform_point(14)
        rng = np.random.default_rng(14)
        ww = [rng.standard_normal((10, n)) for n in SHAPE]
        y = [rng.standard_normal((10, n)) for n in SHAPE]
        batch = junked_batch(fitting.LeastSquaresBatch('probe', (), ww, y).pack())
        model = fitting.local_model(ut3m.UNIFORM_MANIFOLD, fitting.LeastSquaresOracle(), batch, ux)
        r = model.residual
        self.assertIsInstance(r, PackedVectors)
        self.assertTrue(r.mode_sizes == SHAPE and padding_is_zero(r))
        for a, z, yi in zip(r.unpack(), dense_probe(x.to_dense(), ww), y):
            self.assertTrue(close(a, z - yi))
        p = ut3m.UNIFORM_MANIFOLD.randn(model.frame)                       # gauged: Π p = p
        Jp = model.jacobian(p)
        self.assertIsInstance(Jp, PackedVectors)
        self.assertTrue(Jp.mode_sizes == SHAPE and padding_is_zero(Jp))
        for a, b in zip(Jp.unpack(), dense_probe(p.to_dense(), ww)):
            self.assertTrue(close(a, b))
        self.assertIsInstance(model.batch, fitting.LeastSquaresBatch)
        self.assertEqual(repr(model.batch), "t3toolbox.fitting.LeastSquaresBatch(kind='probe', order=(), packed, "
                                            "mode_sizes=(4, 5, 6), N=6)")
        m = model.batch.data_metric(r)                                     # composes: no weights, M r = r
        self.assertIsInstance(m, PackedVectors)
        for a, b in zip(m.unpack(), r.unpack()):
            self.assertTrue(close(a, b))

    def test_apply_and_entries_models_return_arrays(self):
        x, ux, _ = uniform_point(15)
        rng = np.random.default_rng(15)
        ww = [rng.standard_normal((10, n)) for n in SHAPE]
        index = tuple(rng.integers(0, n, size=10) for n in SHAPE)          # numpy's multi-index: the batch packs it
        for kind, sample, y in (('apply', ww, rng.standard_normal(10)), ('entries', index, rng.standard_normal(10))):
            with self.subTest(kind=kind):
                batch = fitting.LeastSquaresBatch(kind, (), sample, y).pack()
                model = fitting.local_model(ut3m.UNIFORM_COREWISE, fitting.LeastSquaresOracle(), batch, ux)
                z = x.apply(ww) if kind == 'apply' else x.to_dense()[index]
                self.assertIs(type(model.residual), np.ndarray)
                self.assertTrue(close(model.residual, z - y))
                self.assertIs(type(model.jacobian(ut3m.UNIFORM_COREWISE.randn(model.frame))), np.ndarray)
                self.assertIsInstance(model.batch, fitting.LeastSquaresBatch)


class TestAUniformFitNamesNoBackendModule(unittest.TestCase):
    '''A uniform fit written with the top-level names only: the batch packed once, the optimizer, the model at the
    result. Checked for what a fit promises (the loss decreases; a UniformTuckerTensorTrain comes back), and this
    class's own source is read for the name of the lower tier.'''

    def test_probe_and_entries(self):
        np.random.seed(16)
        target = t3t.TuckerTensorTrain.randn(SHAPE, (2, 2, 2), (1, 2, 2, 1))
        ux0 = t3t.UniformTuckerTensorTrain.from_t3(t3t.TuckerTensorTrain.randn(SHAPE, (2, 2, 2), (1, 2, 2, 1)))
        rng = np.random.default_rng(16)
        ww = [rng.standard_normal((40, n)) / np.sqrt(n) for n in SHAPE]
        index = tuple(rng.integers(0, n, size=80) for n in SHAPE)
        for kind, sample, y in (('probe', ww, target.probe(ww)), ('entries', index, target.entries(index))):
            with self.subTest(kind=kind):
                batch = t3t.LeastSquaresBatch(kind, (), sample, y).pack()
                x, stats = t3t.newton_cg(t3t.UNIFORM_MANIFOLD, t3t.LeastSquaresOracle(), batch, ux0, max_newton=5)
                self.assertIsInstance(x, t3t.UniformTuckerTensorTrain)
                self.assertLess(stats['losses'][-1], stats['losses'][0])
                model = t3t.local_model(t3t.UNIFORM_MANIFOLD, t3t.LeastSquaresOracle(), batch, x)
                self.assertEqual(isinstance(model.residual, t3t.PackedVectors), kind == 'probe')
        self.assertNotIn('back' + 'end', inspect.getsource(TestAUniformFitNamesNoBackendModule))   # the word, split


class TestTheReleasedFormOnAUniformStart(unittest.TestCase):
    '''The optimizers' call form of 2026.5.0 on a uniform start, translated: with a packed sample (2026.5.0's uniform
    layer took one), the fitted tensor of 2026.5.0 (its relative error against the target and its norm, measured on
    ``v2026.5.0``); a start padded wider than its largest mode; a sample of another width refused (T1), a packed sample
    on a ragged start (T2). ``adam`` on a manifold geometry is checked for running and for descent only: its iterates
    depend on the frame's gauge, which rounding chooses at repeated singular values; the corewise geometry is the
    reproducible one.'''

    @classmethod
    def setUpClass(cls):
        np.random.seed(1)
        A = t3.TuckerTensorTrain.randn(SHAPE, (2, 2, 2), (1, 2, 2, 1))
        cls.Ad = Ad = A.to_dense()
        t3.TuckerTensorTrain.randn(SHAPE, (2, 2, 2), (1, 2, 2, 1))                        # the record's draws
        t3.TuckerTensorTrain.randn(SHAPE, (2, 2, 2), (1, 2, 2, 1))
        cls.x0 = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(SHAPE, (2, 2, 2), (1, 2, 2, 1)))
        n = 60
        cls.ww = ww = [np.random.randn(n, N) / np.sqrt(N) for N in SHAPE]
        cls.pp = pp = [np.random.randn(n, N) / np.sqrt(N) for N in SHAPE]
        cls.yp = dense_probe(Ad, ww)
        cls.ya = np.einsum('ijk,wi,wj,wk->w', Ad, *ww)
        cls.yd = [np.stack([a, b]) for a, b in zip(cls.yp, cls._first_order(Ad, ww, pp))]   # the value, d/ds

    @staticmethod
    def _first_order(D, w, p):
        '''d/ds probe(w + s p) at s = 0, mode by mode (the record's jets_probe).'''
        return [np.einsum('ijk,wj,wk->wi', D, p[1], w[2]) + np.einsum('ijk,wj,wk->wi', D, w[1], p[2]),
                np.einsum('ijk,wi,wk->wj', D, p[0], w[2]) + np.einsum('ijk,wi,wk->wj', D, w[0], p[2]),
                np.einsum('ijk,wi,wj->wk', D, p[0], w[1]) + np.einsum('ijk,wi,wj->wk', D, w[0], p[1])]

    @staticmethod
    def packed(vectors, N=6):
        return hand_pack(vectors, N)

    def pinned(self, x, rel_err, norm):
        X = x.to_t3().to_dense()
        self.assertIsInstance(x, ut3.UniformTuckerTensorTrain)
        self.assertAlmostEqual(float(np.linalg.norm(X - self.Ad) / np.linalg.norm(self.Ad)), rel_err,
                               delta=1e-6 * rel_err)
        self.assertAlmostEqual(float(np.linalg.norm(X)), norm, delta=1e-8)

    def test_a_packed_sample_gives_2026_5_0_s_fitted_tensor(self):
        G, x0, ww, pp, ya, P = ut3m.UNIFORM_MANIFOLD, self.x0, self.ww, self.pp, self.ya, self.packed
        n = 60

        def old_draw_packed(rng):
            i = rng.choice(n, 20, replace=False)
            return P([w[i] for w in ww]), ya[i]

        rows = [  # (row, the call, the 2026.5.0 relative error and norm: k4/released_fits_records_r1.txt, === rel)
            ('probe, packed ww, ragged y', lambda: topt.newton_cg(G, 'probe', P(ww), self.yp, x0, max_newton=4),
             1.562520e-01, 39.0682426358),
            ('probe, packed ww, packed y', lambda: topt.newton_cg(G, 'probe', P(ww), P(self.yp), x0, max_newton=4),
             1.562520e-01, 39.0682426358),
            ('apply, packed ww, packed val_sample',
             lambda: topt.newton_cg(G, 'apply', P(ww), ya, x0, max_newton=4, val_sample=P(ww), val_data=ya),
             1.018913e+00, 31.9166611155),
            ('probe_derivatives, packed (ww, pp)',
             lambda: topt.newton_cg(G, 'probe_derivatives', (P(ww), P(pp)), self.yd, x0, order=1, max_newton=4),
             1.205834e-01, 43.1787383920),
            ('probe_derivatives, packed ww, ragged pp',              # measured on v2026.5.0 by the part R build
             lambda: topt.newton_cg(G, 'probe_derivatives', (P(ww), pp), self.yd, x0, order=1, max_newton=4),
             1.205834e-01, 43.1787383920),
            ('mc_sgd, an old draw returning packed arrays',
             lambda: topt.mc_sgd(G, 'apply', P(ww), ya, x0, np.random.default_rng(0), 20, draw=old_draw_packed,
                                 max_iter=10),
             8.191047e-01, 23.6356143512)]
        for row, call, rel_err, norm in rows:
            with self.subTest(row=row):
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    x, _ = call()
                self.pinned(x, rel_err, norm)

    def test_a_start_padded_wider_and_the_refusals(self):
        G, ww, ya, P = ut3m.UNIFORM_MANIFOLD, self.ww, self.ya, self.packed
        wide = ut3.UniformTuckerTensorTrain.from_t3(self.x0.to_t3(), N=8)
        with self.subTest(row='a start padded wider'):
            x, _ = topt.newton_cg(G, 'apply', ww, ya, wide, max_newton=4)
            xr, _ = topt.newton_cg(t3m.MANIFOLD, 'apply', ww, ya, self.x0.to_t3(), max_newton=4)
            self.assertEqual(x.N, 8)
            self.assertTrue(np.allclose(x.to_dense(), xr.to_dense(), rtol=1e-8, atol=1e-8))
        with self.subTest(row='T1'):
            with self.assertRaisesRegex(ValueError, exactly("newton_cg: the old call form's packed sample has the "
                                                            'width 8, where the uniform point is padded to N = 6')):
                topt.newton_cg(G, 'apply', P(ww, 8), ya, self.x0, max_newton=4)
        with self.subTest(row='T2'):
            with self.assertRaisesRegex(TypeError, exactly('newton_cg: the old call form takes a ragged sample on a '
                                                           'TuckerTensorTrain, a tuple or a list of d arrays; got one '
                                                           'array (packed)')):
                topt.newton_cg(t3m.MANIFOLD, 'apply', P(ww), ya, self.x0.to_t3(), max_newton=4)

    def test_a_malformed_old_form_is_refused_in_the_checker_s_words(self):
        '''The old call form on a uniform start checks its batch and its validation batch with the batch's checker
        before it packs them at the start's ``N``, so a malformed call is refused in the checker's words, as before
        part R (the fifth reviewer's Q1): not in the words of ``pack``, nor of the entry's mode-size row, which name
        calls the user never made.'''
        G, x0, ww, ya = ut3m.UNIFORM_MANIFOLD, self.x0, self.ww, self.ya
        narrow = ww[:2] + [ww[2][:, :5]]                                  # mode sizes (4, 5, 5)
        wide = ww[:2] + [np.concatenate([ww[2], ww[2][:, :1]], axis=1)]   # (4, 5, 7): wider than N = 6
        rows = [('other mode sizes', lambda: topt.newton_cg(G, 'apply', narrow, ya, x0, max_newton=1),
                 'vectors[2] has the mode size 5; expected N_2 = 6'),
                ('a sample wider than N', lambda: topt.newton_cg(G, 'apply', wide, ya, x0, max_newton=1),
                 'vectors[2] has the mode size 7; expected N_2 = 6'),
                ('one mode too few', lambda: topt.newton_cg(G, 'apply', ww[:2], ya, x0, max_newton=1),
                 'vectors must have one array per mode: expected 3, got 2'),
                ('probe data of other mode sizes',
                 lambda: topt.newton_cg(G, 'probe', ww, self.yp[:2] + [self.yp[2][:, :5]], x0, max_newton=1),
                 'the data y of the probe kind (mode 2) has shape (60, 5); it is of the type of z'),
                ('a validation sample of other mode sizes',
                 lambda: topt.newton_cg(G, 'apply', ww, ya, x0, max_newton=1, val_sample=narrow, val_data=ya),
                 'vectors[2] has the mode size 5; expected N_2 = 6')]
        for row, call, words in rows:
            with self.subTest(row=row):
                with self.assertRaisesRegex(ValueError, '^' + re.escape(words)):
                    call()

    def test_an_old_draw_and_a_validation_batch_on_a_start_padded_wider(self):
        '''The old call form on a start padded wider than its largest mode (``N = 9``, the mode sizes (4, 5, 6)): an
        old draw's batches and the validation batch are packed to the start's ``N``, and the fit is the fit at the
        tight width on the real modes (to rounding; the fifth reviewer's Q5).'''
        G, ww, ya = ut3m.UNIFORM_MANIFOLD, self.ww, self.ya
        wide = ut3.UniformTuckerTensorTrain.from_t3(self.x0.to_t3(), N=9)

        def old_draw(rng):
            i = rng.choice(60, 20, replace=False)
            return [w[i] for w in ww], ya[i]

        rows = [('mc_sgd, an old draw',
                 lambda x0: topt.mc_sgd(G, 'apply', ww, ya, x0, np.random.default_rng(0), 20, draw=old_draw,
                                        max_iter=6)),
                ('newton_cg, a validation batch',
                 lambda x0: topt.newton_cg(G, 'apply', ww, ya, x0, max_newton=4, val_sample=ww, val_data=ya))]
        for row, fit in rows:
            with self.subTest(row=row):
                x, stats = fit(wide)
                xt, stats_t = fit(self.x0)
                self.assertEqual((x.N, xt.N), (9, 6))
                X, Xt = x.to_dense(), xt.to_dense()
                self.assertTrue(np.allclose(X, Xt, rtol=1e-9, atol=1e-9 * np.linalg.norm(Xt)))

    def test_adam_on_a_manifold_geometry_runs_and_descends(self):
        def loss(x):
            return 0.5 * float(np.sum((np.einsum('ijk,wi,wj,wk->w', x.to_dense(), *self.ww) - self.ya) ** 2))
        with self.assertWarnsRegex(RuntimeWarning, 'ill-advised and unsupported'):
            x, _ = topt.adam(ut3m.UNIFORM_MANIFOLD, 'apply', self.ww, self.ya, self.x0, np.random.default_rng(0), 20,
                             max_iter=10)
        self.assertIsInstance(x, ut3.UniformTuckerTensorTrain)
        self.assertLess(loss(x), loss(self.x0))


class TestAFitAtAPaddedWidth(unittest.TestCase):
    '''A fit through the frontend on a uniform start padded wider than its largest mode (``from_t3(x, N=9)``, the mode
    sizes (4, 5, 6)), with the batch packed once to that ``N``: ``newton_cg`` and the minibatch ``mc_sgd``, of the probe
    and the apply kinds. The padded slots are not part of the tensor, so the fitted tensor equals, on the real modes,
    the same fit at the tight width (``N = 6``) and the ragged fit (to rounding). The part T review's minor 3.'''

    @classmethod
    def setUpClass(cls):
        np.random.seed(3)
        cls.A = t3.TuckerTensorTrain.randn(SHAPE, (2, 2, 2), (1, 2, 2, 1))
        cls.x0 = t3.TuckerTensorTrain.randn(SHAPE, (2, 2, 2), (1, 2, 2, 1))
        cls.ww = [np.random.randn(40, n) / np.sqrt(n) for n in SHAPE]

    def fits(self, batch, start):
        '''(name, the fitted tensor dense) of newton_cg and mc_sgd from ``start`` on ``batch``.'''
        G = ut3m.UNIFORM_MANIFOLD if isinstance(start, ut3.UniformTuckerTensorTrain) else t3m.MANIFOLD
        o = fitting.LeastSquaresOracle()
        xn, _ = topt.newton_cg(G, o, batch, start, max_newton=4)
        xs, _ = topt.mc_sgd(G, o, batch, start, np.random.default_rng(0), 20, max_iter=4)
        return [('newton_cg', xn), ('mc_sgd', xs)]

    def test_the_fit_at_a_padded_width_is_the_fit_on_the_real_modes(self):
        for kind, y in (('probe', list(self.A.probe(self.ww))), ('apply', self.A.apply(self.ww))):
            batch = fitting.LeastSquaresBatch(kind, (), self.ww, y)
            wide = self.fits(batch.pack(N=9), ut3.UniformTuckerTensorTrain.from_t3(self.x0, N=9))
            tight = self.fits(batch.pack(), ut3.UniformTuckerTensorTrain.from_t3(self.x0))
            ragged = self.fits(batch, self.x0)
            for (name, xw), (_, xt), (_, xr) in zip(wide, tight, ragged):
                with self.subTest(kind=kind, optimizer=name):
                    self.assertIsInstance(xw, ut3.UniformTuckerTensorTrain)
                    self.assertEqual((xw.N, xw.shape), (9, SHAPE))
                    Xw, Xt, Xr = xw.to_dense(), xt.to_dense(), xr.to_dense()
                    self.assertTrue(np.allclose(Xw, Xt, rtol=1e-9, atol=1e-9 * np.linalg.norm(Xt)))
                    self.assertTrue(np.allclose(Xw, Xr, rtol=1e-9, atol=1e-9 * np.linalg.norm(Xr)))


class TestARaggedMethodGivenAPackedVectors(unittest.TestCase):
    '''The ragged layer given the frontend's ``PackedVectors`` where the ragged form of a per-mode object is due is told
    its ``.unpack()`` (prose §0, O5a to O5d: the sample, an ambient and a corewise transpose's ``c``, a Hessian's, a
    tangent's, a ragged fit's probe data), and so is the old call form (T2's ending, T3, T4); each a ``TypeError``, the
    layer's exception for a wrong container, with its exact words. The same calls given one bare packed array or a dict
    keep the words they had (the ``unpack_vectors`` clause, then what was given): only a ``PackedVectors`` changes.'''

    PV = '; got a PackedVectors (its .unpack() is the ragged form)'
    UNPACK = '; for one packed array use packing.unpack_vectors(packed, mode_sizes)'
    VECTORS = ('vectors must be a tuple or a list of 3 arrays, one per mode, the i-th of shape W+(Ni,) (the ragged '
               'form: check before packing, since a packed array has lost the widths N_i)')
    HELD = ('sampling_variables: on a ragged frame the held %s (the c of a transpose, the r of a Hessian) is a tuple '
            'or a list of 3 arrays, one per mode')

    def setUp(self):
        self.x, self.ux, v = uniform_point()
        self.vr = v.to_t3tangent()
        rng = np.random.default_rng(13)
        self.ww = [rng.standard_normal((3, n)) for n in SHAPE]
        self.c = [rng.standard_normal((3, n)) for n in SHAPE]

    def calls(self):
        '''(row, the call, the per-mode object it is given in another form, a call taking that form, the words before
        the ending).'''
        x, vr, ww, c, T = self.x, self.vr, self.ww, self.c, t3m.T3Tangent
        return [
            ('O5a', 'TuckerTensorTrain.probe, ww', ww, lambda a: x.probe(a), self.VECTORS),
            ('O5a', 'TuckerTensorTrain.apply, ww', ww, lambda a: x.apply(a), self.VECTORS),
            ('O5a', 'TuckerTensorTrain.probe_corewise_transpose, ww', ww,
             lambda a: x.probe_corewise_transpose(a, c), self.VECTORS),
            ('O5a', 'T3Tangent.probe, ww', ww, lambda a: vr.probe(a), self.VECTORS),
            ('O5b', 'TuckerTensorTrain.probe_ambient_transpose, c', c,
             lambda a: t3.TuckerTensorTrain.probe_ambient_transpose(ww, a),
             't3_probe_ambient_transpose: c is a tuple or a list of d arrays, one per mode'),
            ('O5c', 'TuckerTensorTrain.probe_corewise_transpose, c', c,
             lambda a: x.probe_corewise_transpose(ww, a), self.HELD % 'Jp'),
            ('O5c', 'TuckerTensorTrain.probe_corewise_hessian, c', c,
             lambda a: x.probe_corewise_hessian(ww, a, x.data), self.HELD % 'r'),
            ('O5c', 'T3Tangent.probe_transpose, c', c, lambda a: T.probe_transpose(vr.frame, ww, a), self.HELD % 'Jp'),
            ('O5d', 'a ragged fit, the batch of the backend: check, y', c,
             lambda a: fb.LeastSquaresBatch('probe', (), ww, a).check(SHAPE),
             'the data y of the probe kind is a tuple or a list of d arrays, one per mode (the ragged form: check '
             'before packing, since a packed array has lost the widths N_i)'),
            ('O5d', 'a ragged fit, the engine: y', c,
             lambda a: sv.sampling_variables('probe', vr.frame.data, ww, ('r',), y=a),
             'sampling_variables: on a ragged frame y of the probe kind is a tuple or a list of d arrays, one per '
             'mode')]

    def test_a_packed_vectors_is_told_its_unpack(self):
        for row, call, value, f, words in self.calls():
            with self.subTest(row=row, call=call):
                with self.assertRaisesRegex(TypeError, exactly(words + self.PV)):
                    f(PackedVectors.pack(value))

    def test_one_bare_array_and_a_dict_keep_their_words(self):
        '''A bare packed array meets the words it met before O5; a dict, the same words with what it is. (A dict held as
        the ``c`` of a corewise transpose or a Hessian was a ``KeyError`` or a ``ValueError`` before; its container is
        now read on entry, as ``y``'s is.)'''
        for row, call, value, f, words in self.calls():
            for given, label, a in (('one array (packed)', 'one bare array', PackedVectors.pack(value).array),
                                    ('a dict', 'a dict', {})):
                with self.subTest(row=row, call=call, given=label):
                    with self.assertRaisesRegex(TypeError, exactly(words + self.UNPACK + '; got ' + given)):
                        f(a)

    def test_the_old_call_form(self):
        '''The 2026.5.0 call form is not widened (a ``PackedVectors`` is not one of its forms): T2 on a ragged start
        says what it was given, T3 refuses a sample on a uniform start that is neither of its forms (it met an
        ``IndexError``), T4 the probe data (it met ``unpack_vectors``' words). One bare packed array stays T2's on a
        ragged start and runs on a uniform one, as in 2026.5.0.'''
        x, ux, ww, P = self.x, self.ux, self.ww, PackedVectors.pack
        G, U = t3m.MANIFOLD, ut3m.UNIFORM_MANIFOLD
        y, ya = list(x.probe(ww)), x.apply(ww)
        d = [np.stack([a, a]) for a in y]
        T2 = 'newton_cg: the old call form takes a ragged sample on a TuckerTensorTrain, a tuple or a list of d arrays'
        T3 = ('newton_cg: the old call form takes a sample on a UniformTuckerTensorTrain as a tuple or a list of d '
              'arrays, or one packed array')
        T4 = 'newton_cg: the old call form takes the probe data as a tuple or a list of d arrays, or one packed array'
        rows = [('T2', 'a PackedVectors', lambda: topt.newton_cg(G, 'apply', P(ww), ya, x, max_newton=1), T2 + self.PV),
                ('T2', 'one bare array', lambda: topt.newton_cg(G, 'apply', P(ww).array, ya, x, max_newton=1),
                 T2 + '; got one array (packed)'),
                ('T2', 'a dict', lambda: topt.newton_cg(G, 'apply', {}, ya, x, max_newton=1), T2 + '; got a dict'),
                ('T3', 'a PackedVectors', lambda: topt.newton_cg(U, 'apply', P(ww), ya, ux, max_newton=1),
                 T3 + self.PV),
                ('T3', 'pp a PackedVectors',
                 lambda: topt.newton_cg(U, 'probe_derivatives', (ww, P(ww)), d, ux, order=1, max_newton=1),
                 T3 + self.PV),
                ('T4', 'a PackedVectors, ragged start',
                 lambda: topt.newton_cg(G, 'probe', ww, P(y), x, max_newton=1), T4 + self.PV),
                ('T4', 'a PackedVectors, uniform start',
                 lambda: topt.newton_cg(U, 'probe', ww, P(y), ux, max_newton=1), T4 + self.PV),
                ('T4', 'derivative data, a PackedVectors',
                 lambda: topt.newton_cg(G, 'probe_derivatives', (ww, ww), P(d), x, order=1, max_newton=1),
                 T4 + self.PV),
                ('T4', 'a dict', lambda: topt.newton_cg(G, 'probe', ww, {}, x, max_newton=1), T4 + '; got a dict')]
        for row, label, f, words in rows:
            with self.subTest(row=row, given=label):
                with self.assertRaisesRegex(TypeError, exactly(words)):
                    f()
        with self.subTest(row='a released form', given='one bare array on a uniform start'):
            out, _ = topt.newton_cg(U, 'apply', P(ww).array, ya, ux, max_newton=1)
            self.assertIsInstance(out, ut3.UniformTuckerTensorTrain)


if __name__ == '__main__':
    unittest.main()
