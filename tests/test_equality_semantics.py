# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The explicit-equality design (review R1-13, extended; ruled 2026-08-24).

Part 1 (this file's check classes): the two NAMED equality checks every runtime array-carrying
class offers -- ``allclose`` (mathematical / tolerance-aware, per stack element, norm-based with the
symmetric ``atol + rtol*max`` reference; for trains the represented TENSORS via the stable
norm-of-difference route; for frames the stored cores; for tangents the vectors) and
``corewise_equal`` where a class has it (bitwise representation; elsewhere ``np.array_equal`` on the arrays of ``.data``).
Part 2 (TestExplicitEqOperator): ``==`` is intentionally undefined -- identity-True, else a
directive TypeError -- and the classes are unhashable; hash/eq belongs to the jit-cache-key (aux)
objects only."""
import ast
import collections
import dataclasses as dc
import pathlib
import unittest

import numpy as np

import t3toolbox.experimental.weights as t3w
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.tangent_vectors as bvf
import t3toolbox.uniform_tangent_vectors as ubvf
import t3toolbox.manifold as t3m
import t3toolbox.backend.base.corewise as cw
import t3toolbox.safety as safety
import t3toolbox.backend.base.common as common
import t3toolbox.backend.algebra.ufv_masking as masking


def _fixtures():
    """One instance of each of the fourteen classes (+ a same-value rebuild where meaningful)."""
    np.random.seed(0)
    x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 3), (1, 2, 3, 1))
    p = bvf.t3_orthogonal_representations(x)
    fr = p.frame
    v = t3m.MANIFOLD.randn(fr)
    g = bvf.T3Cotangent(fr, t3m.MANIFOLD.randn(fr, entrywise=True).coordinates)
    W = t3w.T3Weights.from_t3svd(x)
    fw = t3w.T3FrameWeights.from_t3weights(W)
    ux = ut3.UniformTuckerTensorTrain.from_t3(x)
    up = ubvf.ut3_orthogonal_representations(ux)
    uf = up.frame
    uv = t3m.MANIFOLD.randn(uf)
    ug = ubvf.UT3Cotangent(uf, t3m.MANIFOLD.randn(uf, entrywise=True).coordinates)
    uW = t3w.UT3Weights.from_ut3svd(ux)
    ufw = t3w.UT3FrameWeights.from_ut3weights(uW)
    return x, fr, p, v, g, W, fw, ux, uf, up, uv, ug, uW, ufw


def _real_slots_bitwise_equal(a, b):
    """Two uniform frames have equal masks and bitwise equal supercores on the real slots (the padding is not read)."""
    return (cw.corewise_equal(a.masks.data, b.masks.data)
            and cw.corewise_equal(a.supercores, b.supercores, mask=common._supercore_real_slots(
                masking.ufv_apply_frame_masks, a.supercores, (a.shape, a.masks.data))))


def _leaves(tree):
    """The arrays of nested tuples, in order."""
    return [tree] if not isinstance(tree, (tuple, list)) else [a for t in tree for a in _leaves(t)]


class TestNamedEqualityChecks(unittest.TestCase):

    def test_train_tensor_equality_is_gauge_and_padding_invariant(self):
        np.random.seed(0)
        x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 3), (1, 2, 3, 1))
        z = x.t3svd()[0]                                        # same tensor, different gauge
        self.assertTrue(bool(x.allclose(z)))
        self.assertFalse(x.corewise_equal(z))                   # ... but a different representation
        self.assertFalse(bool(x.allclose(x * (1.0 + 1e-3))))
        self.assertTrue(bool(x.allclose(x * (1.0 + 1e-3), rtol=1e-2)))
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        uz = ut3.UniformTuckerTensorTrain.from_t3(x, n=4, r=4)  # same tensor, different padding
        self.assertTrue(bool(ux.widened(r=4).allclose(uz)))
        self.assertFalse(ux.corewise_equal(uz))
        with self.assertRaises(ValueError):                     # different ambient space: raises
            x.allclose(t3.TuckerTensorTrain.randn((4, 4), (2, 2), (1, 2, 1)))

    def test_train_checks_are_per_stack_element(self):
        np.random.seed(0)
        x3 = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 3), (1, 2, 3, 1), stack_shape=(3,))
        got = x3.allclose(x3 * 1.0)
        self.assertEqual(np.shape(got), (3,))
        self.assertTrue(bool(np.all(got)))

    def test_frame_equality_is_the_same_tangent_space_question(self):
        np.random.seed(0)
        x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 3), (1, 2, 3, 1))
        fr = bvf.t3_orthogonal_representations(x).frame
        fr2 = bvf.t3_orthogonal_representations(t3.TuckerTensorTrain(*x.data)).frame   # rebuilt
        fr_other = bvf.t3_orthogonal_representations(
            t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 3), (1, 2, 3, 1))).frame
        self.assertTrue(bool(fr.allclose(fr2).all()))  # the jit-round-trip / rebuild case
        self.assertFalse(bool(fr.allclose(fr_other).all()))
        # the three questions: same POINT (any frame) vs same FRAME (numerically equal cores) vs bitwise
        pg = bvf.t3svd_orthogonal_representations(x)[0]         # same point, t3svd gauge
        frg = pg.frame
        self.assertTrue(bool(bvf.t3_orthogonal_representations(x).to_t3().allclose(pg.to_t3()).all()))  # same point
        self.assertFalse(bool(fr.allclose(frg).all()))          # allclose: the cores differ
        self.assertFalse(safety.frames_equal(fr.data, frg.data))  # frames_equal: different FRAME
        self.assertFalse(all(np.array_equal(a, b) for fa, fb in zip(fr.data, frg.data) for a, b in zip(fa, fb)))
        with self.assertRaises(ValueError):
            fr.allclose(bvf.t3_orthogonal_representations(
                t3.TuckerTensorTrain.randn((4, 4), (2, 2), (1, 2, 1))).frame)
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        uf = ubvf.ut3_orthogonal_representations(ux).frame
        uf2 = ubvf.ut3_orthogonal_representations(
            ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain(*x.data))).frame
        self.assertTrue(bool(uf.allclose(uf2).all()))
        self.assertTrue(_real_slots_bitwise_equal(uf, uf2))     # deterministic sweep: the real slots are bitwise equal too

    def test_tangent_weights_coordinates_checks(self):
        x, fr, p, v, g, W, fw, ux, uf, up, uv, ug, uW, ufw = _fixtures()
        for obj in (fr, p, v, g, W, fw, uf, up, uv, ug, uW, ufw):
            with self.subTest(cls=type(obj).__name__):
                self.assertTrue(bool(np.all(obj.allclose(obj))))
                if hasattr(obj, 'corewise_equal'):
                    self.assertTrue(obj.corewise_equal(obj))
                else:                                            # bitwise: the arrays of .data
                    self.assertTrue(all(np.array_equal(a, b) for a, b in zip(_leaves(obj.data),
                                                                            _leaves(obj.copy().data))))
        self.assertFalse(bool(np.all(v.allclose(v * 1.001))))
        self.assertTrue(bool(np.all(v.allclose(v * (1.0 + 1e-12), rtol=1e-9))))
        vk = t3m.MANIFOLD.randn(fr, tangent_stack_shape=(2,))            # per-element over the tangent stack K
        self.assertEqual(np.shape(vk.allclose(vk * 1.0)), (2,))
        W2 = t3w.T3Weights(tuple(w * 1.001 for w in W.tucker_weights), W.tt_weights)
        self.assertFalse(bool(W.allclose(W2)))
        self.assertFalse(W.corewise_equal(W2))

    def test_corewise_equal_helper(self):
        a = (np.ones(3), (np.zeros((2, 2)),))
        b = (np.ones(3), (np.zeros((2, 2)),))
        self.assertTrue(cw.corewise_equal(a, b))
        self.assertFalse(cw.corewise_equal(a, (np.ones(3),)))            # structure mismatch: False
        self.assertFalse(cw.corewise_equal(a, (np.ones(4), (np.zeros((2, 2)),))))


if __name__ == '__main__':
    unittest.main()


class TestExplicitEqOperator(unittest.TestCase):
    """Part 2: == is intentionally undefined on every runtime array-carrying class -- identity-True,
    else a directive TypeError naming the named checks -- and the classes are unhashable (the ruling
    of 2026-08-24; hash/eq belongs to the jit-cache-key aux objects only)."""

    def test_eq_raises_hash_raises_identity_holds(self):
        objs = _fixtures()
        self.assertEqual(len(objs), 14)
        for obj in objs:
            with self.subTest(cls=type(obj).__name__):
                self.assertTrue(obj == obj)                      # identity fast path
                self.assertFalse(obj != obj)
                with self.assertRaises(TypeError) as cm:
                    obj == 0
                msg = str(cm.exception)
                self.assertIn('allclose', msg)
                self.assertIn('corewise_equal' if hasattr(obj, 'corewise_equal') else 'np.array_equal', msg)
                with self.assertRaises(TypeError):
                    hash(obj)

    def test_value_equal_copies_still_raise(self):
        """The silent-False footgun is gone: a value-equal distinct object raises, directing to the
        named checks, instead of quietly comparing False (identity) or crashing ambiguously (the old
        dataclass eq=True)."""
        np.random.seed(0)
        x = t3.TuckerTensorTrain.randn((4, 5), (2, 2), (1, 2, 1))
        y = t3.TuckerTensorTrain(*x.data)
        with self.assertRaises(TypeError):
            x == y
        self.assertTrue(bool(x.allclose(y)))                     # ... and the named check answers
        self.assertTrue(x.corewise_equal(y))


def _ones_like(ragged):
    """The same ragged object with every core entry one (its ranks and shapes unchanged)."""
    if type(ragged) is tuple:                       # coordinates (V, H)
        return cw.corewise_map(np.ones_like, ragged)
    return type(ragged)(*cw.corewise_map(np.ones_like, ragged.data))


class TestUniformEqualityReadsTheRealSlots(unittest.TestCase):
    """The uniform padding is don't-care (the equivalence contract): ``corewise_equal`` (where a class has it) compares
    the masks and the supercores on the real slots, and the masked ``allclose`` methods and the tangent's coordinate
    reductions ignore junk in the padding. The real slots are derived from the RAGGED objects (the converter applied
    to cores of ones), never from the library's own mask helper."""

    def setUp(self):
        np.random.seed(0)
        x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 3), (1, 2, 3, 1))
        _p = bvf.t3_orthogonal_representations(x)
        fr, var = _p.frame, _p.centers
        W = t3w.T3Weights.from_t3svd(x)
        pads = dict(N=8, nD=4, nU=5, rL=4, rR=5)
        conv = dict(   # name: (ragged, its converter at padded widths)
            train=(x, lambda r: ut3.UniformTuckerTensorTrain.from_t3(r, N=8, n=4, r=5)),
            frame=(fr, lambda r: ubvf.UT3Frame.from_t3frame(r, **pads)),
            weights=(W, lambda r: t3w.UT3Weights.from_t3weights(r, n=4, r=5)),
            frame_weights=(t3w.T3FrameWeights.from_t3weights(W),
                           lambda r: t3w.UT3FrameWeights.from_t3frameweights(r, nD=4, nU=5, rL=4, rR=5)))
        self.clean, self.real = {}, {}
        # the coordinates of a vector are a bare pair (V, H): clean and real slots through the tangent's converter
        ut = lambda r: ubvf.UT3Tangent.from_t3tangent(bvf.T3Tangent(fr, r), **pads).coordinates
        self.clean['coordinates'] = ut(var)
        self.real['coordinates'] = [np.asarray(a) != 0 for a in ut(_ones_like(var))]
        for name, (ragged, to_uniform) in conv.items():
            self.clean[name] = to_uniform(ragged)
            self.real[name] = [np.asarray(a) != 0 for a in _arrays(to_uniform(_ones_like(ragged)))]
        for r in sum(self.real.values(), []):
            self.assertTrue((~r).any())                         # there is padding to junk
        ww = [np.random.randn(3, n) for n in (5, 6, 7)]
        self.clean['packed'] = ut3.PackedVectors.pack(ww, N=8)
        self.real['packed'] = [np.asarray(ut3.PackedVectors.pack([np.ones_like(w) for w in ww], N=8).array) != 0]

    def junked(self, name, junk):
        obj, real = self.clean[name], self.real[name]
        rng = np.random.default_rng(1)
        arrays = obj if name == 'coordinates' else _arrays(obj)
        new = [np.where(r, a, 1e6 * rng.standard_normal(a.shape) if junk == 'finite' else junk)
               for a, r in zip(arrays, real)]
        if name == 'coordinates':
            return tuple(new)
        return dc.replace(obj, **dict(zip(_array_fields(obj), new)))

    def test_corewise_equal_ignores_the_padding(self):
        for name in self.clean:
            if not hasattr(self.clean[name], 'corewise_equal'):         # frames and coordinates: see below
                continue
            for junk in ('finite',):
                with self.subTest(cls=type(self.clean[name]).__name__, junk=repr(junk)):
                    j = self.junked(name, junk)
                    self.assertTrue(j.corewise_equal(j))
                    self.assertTrue(j.corewise_equal(self.clean[name]))
                    self.assertTrue(self.clean[name].corewise_equal(j))
                    self.assertFalse(cw.corewise_equal(_arrays(j), _arrays(self.clean[name])))   # the bitwise route
            with self.subTest(cls=type(self.clean[name]).__name__, real_entry='changed'):
                obj = self.clean[name]
                field, a, r = _array_fields(obj)[0], _arrays(obj)[0], self.real[name][0]
                changed = np.array(a, copy=True)
                changed[tuple(np.argwhere(r)[0])] += 1.0
                self.assertFalse(dc.replace(obj, **{field: changed}).corewise_equal(obj))

    def test_frame_and_coordinates_ignore_the_padding(self):
        """A frame and bare coordinates have no ``corewise_equal``: their real slots are bitwise untouched by the
        junk, and the frame's ``allclose`` does not read the padding."""
        fr, jf = self.clean['frame'], self.junked('frame', 'finite')
        self.assertTrue(_real_slots_bitwise_equal(jf, fr))
        self.assertFalse(cw.corewise_equal(jf.supercores, fr.supercores))               # the bitwise route sees junk
        self.assertTrue(bool(np.all(jf.allclose(fr))) and bool(np.all(fr.allclose(jf))))
        c, jc = self.clean['coordinates'], self.junked('coordinates', 'finite')
        self.assertFalse(cw.corewise_equal(c, jc))
        self.assertTrue(all(np.array_equal(np.where(r, a, 0), np.where(r, b, 0))
                            for a, b, r in zip(c, jc, self.real['coordinates'])))
        changed = np.array(c[0], copy=True)
        changed[tuple(np.argwhere(self.real['coordinates'][0])[0])] += 1.0              # a real entry: seen
        self.assertFalse(bool(np.all(ubvf.UT3Tangent(fr, (changed, c[1])).allclose(ubvf.UT3Tangent(fr, c)))))

    def test_a_different_width_is_still_unequal(self):
        x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 3), (1, 2, 3, 1))
        a, b = (ut3.UniformTuckerTensorTrain.from_t3(x, N=8, n=4, r=r) for r in (4, 5))
        self.assertFalse(a.corewise_equal(b))
        p = self.clean['packed']
        self.assertFalse(p.corewise_equal(ut3.PackedVectors.pack(p.unpack(), N=9)))

    def test_masked_allclose_ignores_the_padding(self):
        for name in ('frame', 'weights', 'frame_weights', 'packed'):
            for junk in ('finite',):
                with self.subTest(cls=type(self.clean[name]).__name__, junk=repr(junk)):
                    j = self.junked(name, junk)
                    self.assertTrue(bool(np.all(j.allclose(self.clean[name]))))
                    self.assertTrue(bool(np.all(self.clean[name].allclose(j))))
                    self.assertTrue(bool(np.all(j.allclose(j))))

    def test_tangent_reductions_ignore_the_padding(self):
        """``UT3Tangent.coordinate_dot`` / ``coordinate_norm`` / ``allclose`` (which gauge or select the real slots):
        the same values, bitwise, as on the clean tangent, whatever the padding of the coordinates or the frame."""
        fr = self.clean['frame']
        t = ubvf.UT3Tangent(fr, self.clean['coordinates'])
        u = t3m.MANIFOLD.randn(fr, entrywise=True)
        for junk in ('finite',):
            with self.subTest(junk=repr(junk)):
                tj = ubvf.UT3Tangent(fr, self.junked('coordinates', junk))
                self.assertEqual(np.asarray(tj.coordinate_norm()).tobytes(), np.asarray(t.coordinate_norm()).tobytes())
                self.assertEqual(np.asarray(tj.coordinate_dot(u)).tobytes(), np.asarray(t.coordinate_dot(u)).tobytes())
                self.assertEqual(np.asarray(u.coordinate_dot(tj)).tobytes(), np.asarray(u.coordinate_dot(t)).tobytes())
                self.assertTrue(bool(np.all(tj.allclose(t))))
                self.assertFalse(bool(np.all(tj.allclose(t * 1.001))))
                jf = self.junked('frame', junk)
                self.assertTrue(bool(np.all(ubvf.UT3Tangent(jf, tj.coordinates).allclose(t))))   # junk frame: same frame

class TestAllcloseOfFramesAndCoordinates(unittest.TestCase):
    """``allclose`` uses the symmetric reference ``max(||a||, ||b||)`` and a default ``rtol`` that follows the array
    type, on frames, base points, tangents and cotangents, ragged and uniform."""

    def setUp(self):
        np.random.seed(0)
        x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 3), (1, 2, 3, 1), stack_shape=(2,))
        p = bvf.t3_orthogonal_representations(x)
        fr = p.frame
        v = t3m.MANIFOLD.randn(fr, entrywise=True)
        g = bvf.T3Cotangent(fr, v.coordinates)
        scaled_frame = lambda s: bvf.T3Frame(*cw.corewise_scale(fr.data, s))
        up = ubvf.ut3_orthogonal_representations(ut3.UniformTuckerTensorTrain.from_t3(x))
        uf = up.frame
        uv = t3m.MANIFOLD.randn(uf, entrywise=True)
        uscaled_frame = lambda s: ubvf.UT3Frame(*(s * sc for sc in uf.supercores), uf.shape, uf.masks)
        self.pairs = dict(   # name: (a, a scaled by s): s -> the same object scaled
            frame=(fr, scaled_frame),
            base_point=(p, lambda s: bvf.T3BasePoint(scaled_frame(s), cw.corewise_scale(p.centers, s))),
            tangent=(v, lambda s: v * s),
            cotangent=(g, lambda s: g * s),
            uniform_frame=(uf, uscaled_frame),
            uniform_base_point=(up, lambda s: ubvf.UT3BasePoint(uscaled_frame(s), tuple(s * c for c in up.centers))),
            uniform_tangent=(uv, lambda s: uv * s),
            uniform_cotangent=(ubvf.UT3Cotangent(uf, uv.coordinates), lambda s: ubvf.UT3Cotangent(uf, uv.coordinates) * s))

    def test_the_reference_is_symmetric(self):
        """``||a - a/2|| = ||a||/2``: within ``0.6 * max(||a||, ||a/2||)``, not within ``0.6 * ||a/2||``."""
        for name, (a, scaled) in self.pairs.items():
            with self.subTest(cls=type(a).__name__):
                b = scaled(0.5)
                self.assertEqual(np.shape(a.allclose(b, rtol=0.6)), (2,))
                self.assertTrue(bool(np.all(a.allclose(b, rtol=0.6))))   # the one-sided reference said False
                self.assertTrue(bool(np.all(b.allclose(a, rtol=0.6))))
                self.assertFalse(bool(np.any(a.allclose(b, rtol=0.4))))
                self.assertFalse(bool(np.any(b.allclose(a, rtol=0.4))))

    @unittest.skipUnless(common.jax_available, 'jax not available')
    def test_the_default_rtol_follows_the_precision(self):
        """A pair 1e-7 apart (relative) is not close in double precision (default 1e-9), numpy or jax, and close in single
        precision, whose rounding is of that size."""
        import jax.numpy as jnp
        for name, (a, scaled) in self.pairs.items():
            with self.subTest(cls=type(a).__name__):
                b = scaled(1.0 + 1e-7)
                self.assertFalse(bool(np.any(a.allclose(b))))
                x, y = a.to_jax(), b.to_jax()
                self.assertEqual(jnp.zeros(1).dtype != np.float64, bool(np.all(x.allclose(y))))      # single unless x64 is on
                self.assertEqual(jnp.zeros(1).dtype != np.float64, bool(np.all(y.allclose(x))))

    def test_a_stack_mismatch_raises(self):
        for name in ('frame', 'base_point', 'tangent', 'cotangent'):
            a = self.pairs[name][0]
            one = (a.unstack() if name in ('frame', 'base_point') else a.unstack_frame())[0]
            for u, w in ((a, one), (one, a)):
                with self.subTest(name=name):
                    with self.assertRaises(ValueError):
                        u.allclose(w)


class TestNoMethodDefinedTwice(unittest.TestCase):
    """No class body in the library defines a method twice: Python keeps the later definition and the earlier one is
    dead code, silently (how three ``allclose`` methods lived on, the intended ones dead, 2026.2.0 to 2026.5.0).
    Property setters and deleters (``@x.setter``) and ``@typing.overload`` stubs are legitimate repeats."""

    def test_no_class_defines_a_method_twice(self):
        root = pathlib.Path(t3.__file__).resolve().parent
        found = []
        for path in sorted(root.rglob('*.py')):
            for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
                if isinstance(node, ast.ClassDef):
                    names = collections.Counter(
                        f.name for f in node.body
                        if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)) and not _is_legitimate_repeat(f))
                    found += ['%s: %s.%s (%d times)' % (path.relative_to(root.parent), node.name, n, k)
                              for n, k in names.items() if k > 1]
        self.assertEqual(found, [])


def _is_legitimate_repeat(f):
    """A property's setter/deleter, or a ``typing.overload`` stub."""
    for dec in f.decorator_list:
        if isinstance(dec, ast.Attribute) and dec.attr in ('setter', 'deleter'):
            return True
        if (isinstance(dec, ast.Name) and dec.id == 'overload') or (isinstance(dec, ast.Attribute)
                                                                    and dec.attr == 'overload'):
            return True
    return False


def _array_fields(obj):
    return [f.name for f in dc.fields(obj) if isinstance(getattr(obj, f.name), np.ndarray)]


def _arrays(obj):
    return tuple(getattr(obj, name) for name in _array_fields(obj))
