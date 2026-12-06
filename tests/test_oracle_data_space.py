# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The least-squares oracle's batch on the data-space rule with its two weights (the data-metric arc, M2 part 4;
K1 part 4): ``y`` is exactly ``z``'s shape but that each ``C`` axis may be 1; the full weight ``z``'s shape but that
each ``W`` and ``C`` axis may be 1; the block weight one number per block, exactly the block shape.

- the batch's ``check(shape, stack_shape)`` passes the stack to every checker, and refuses each wrong part (both
  weights);
- ``take`` draws ``y`` and the full weight against explicit index loops (a full weight full on one ``W`` axis only, one
  constant over ``W``; probe ragged and packed) and passes the block weight through;
- ``pack_batch`` packs ``y`` and the full weight by ``pack_vectors``, against loops, after its three refusals; finite
  garbage in the packed padding of the sample, ``y`` and the full weight changes nothing;
- ``f_resolution`` is ``eps (sqrt(<y, M y>) sqrt(2 f) + |f|)`` with ``<y, M y>`` summed over ``z``'s shape, per element of
  ``C``, against a dense sum (the dense oracle's ``weighted_two``: the block weight placed by a loop, ``y`` and the full
  weight written out by ``np.repeat``);
- the oracle's own sums of the data (``y_block_sumsq``, ``f_resolution``): ``inf`` and ``nan`` in the padding of a
  packed ``y`` and full weight read by nothing, and the engine's rule applied when the engine is not asked
  (``y_block_sumsq`` alone): a size-1 ``W``, jet or edge axis of ``y``, a block weight of another shape, a ragged mode
  wider than its ``N_i`` beside a packed sample;
- the named oracles of the M2 design note, at the oracle, with no block weight and with one: **a sample with full
  weight zero and a nonzero residual gives the ``f``, ``g`` and ``JtJp`` of the batch without it**; **per-element
  stacked data give the separate fits**; **the drawn ``f`` and ``g`` are unbiased**, by exact enumeration of every
  subset, with a full weight full on one ``W`` axis only, against the dense misfit (``tests/oracle_sweeps/oracle.py``)
  and a central difference of it.

K1 part 4: the size-1 patterns these tests drew on ``y``'s ``W``, jet and edge axes, and on the full weight's jet and
edge axes, are refused for good; such arrays are written out (``written_out``: ``np.broadcast_to``, the values
identical), and the refusals are asserted in ``TestTheOraclesOwnSums`` and ``TestCheckBatch``. Garbage in a padding is
finite in the tests of ``pack_batch`` (``pack_vectors``'s house rule); the oracle's own sums mask by selection, so
``inf`` and ``nan`` there are read by nothing. numpy only (jax dispatch is ``tests/test_dispatch.py``'s).
"""
import dataclasses as dc
import itertools
import math
import os
import sys
import unittest

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m
import t3toolbox.uniform_manifold as ut3m
import t3toolbox.backend.sampling.jets as jets
from t3toolbox.backend.optimization.fitting import LeastSquaresOracle, LeastSquaresBatch
from t3toolbox.backend.optimization.uniform_fitting import pack_batch
from t3toolbox.backend.sampling.packing import pack_vectors

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'oracle_sweeps'))
import oracle as dense_oracle                    # noqa: E402  the dense oracle: expand (np.repeat), misfit_full, S_taylor

SHAPE, RANKS = (4, 5, 3), ((2, 3, 2), (1, 2, 2, 1))
NPACK = 6
ORDERS = {'probe': [(), (1,)], 'apply': [(), (1,)], 'entries': [()]}


def leaves(x):
    if isinstance(x, (tuple, list)):
        return [a for item in x for a in leaves(item)]
    return [np.asarray(x)]


def relerr(a, b):
    a, b = leaves(a), leaves(b)
    assert len(a) == len(b), (len(a), len(b))
    num = math.sqrt(sum(float(np.sum((p - q) ** 2)) for p, q in zip(a, b)))
    return num / max(math.sqrt(sum(float(np.sum(q ** 2)) for q in b)), 1e-300)


def z_shapes(kind, order, W, C):
    """The shapes of z's arrays: probe d of them, F+W+C+(N_i,); apply F+W+C; entries W+C."""
    F = tuple(n + 1 for n in order)
    if kind == 'probe':
        return [F + W + C + (N,) for N in SHAPE]
    return [(F + W + C) if kind == 'apply' else (W + C)]


def sample_of(kind, rng, order, W):
    """Input jets with len(order) jet axes of 2 slots (a line), or an index (d arrays of shape W)."""
    if kind == 'entries':
        return tuple(rng.integers(0, N, size=W) for N in SHAPE)
    return [rng.standard_normal((2,) * len(order) + W + (N,)) for N in SHAPE]


def of_type(kind, arrays):
    return list(arrays) if kind == 'probe' else arrays[0]


def patterned(rng, shapes, keeps, positive=False):
    """One array per shape, of size 1 on the axes not kept (a data-space object of the type of z)."""
    out = []
    for shape, keep in zip(shapes, keeps):
        sizes = tuple(n if k else 1 for n, k in zip(shape, keep))
        out.append(0.5 + rng.random(sizes) if positive else rng.standard_normal(sizes))
    return out


def written_out(arrays, shapes, size_one_axes=()):
    """Each array written out to its shape in ``shapes`` by ``np.broadcast_to`` (a copy), on every axis but those in
    ``size_one_axes``: the values identical (K1: ``y`` exact but its ``C`` axes, the full weight but its ``W`` and ``C``
    axes)."""
    return [np.array(np.broadcast_to(a, tuple(a.shape[k] if k in size_one_axes else n for k, n in enumerate(s))))
            for a, s in zip(arrays, shapes)]


def block_of(kind, rng, order):
    """A block weight drawn at random (asymmetric on every jet axis): probe ``(d,) + F``, apply ``F``, entries
    ``()``."""
    F = tuple(n + 1 for n in order)
    if kind == 'entries':
        return np.asarray(0.5 + rng.random())
    return 0.5 + rng.random(((len(SHAPE),) if kind == 'probe' else ()) + F)


def element(kind, value, axis, c):
    """The arrays of a data-space object at element c of its stack axis (an index; size 1 is the same element)."""
    def at(a):
        a = np.asarray(a)
        return np.take(a, c if a.shape[axis] > 1 else 0, axis=axis)
    if value is None:
        return None
    return [at(a) for a in value] if kind == 'probe' else at(value)


def tree_at(value, c):
    """A frame or a point at element c of its stack (every array's first axis)."""
    if isinstance(value, (tuple, list)):
        return tuple(tree_at(v, c) for v in value)
    return np.asarray(value)[c]


class Base(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(29)
        np.random.seed(29)
        self.x, self.target = (t3.TuckerTensorTrain.randn(SHAPE, *RANKS) for _ in range(2))

    def data(self, kind, target, sample, order):
        if kind == 'entries':
            return target.entries(tuple(sample))
        return getattr(target, kind)(sample, order)


class TestCheckBatch(Base):

    def test_the_stack_reaches_both_checkers(self):
        """``stack_shape`` is ``C`` for the data and for the full weight: a shared ``y`` (size-1 ``C``) and a
        per-element full weight pass with it; each of them, full in ``C``, fails without it (by rank), and so does a
        ``C`` axis of another size."""
        C = (2,)
        for kind in ('probe', 'apply', 'entries'):
            order = ORDERS[kind][-1]
            m = len(order)
            W = (3,)
            sample = sample_of(kind, self.rng, order, W)
            full = z_shapes(kind, order, W, C)
            shared_y = of_type(kind, patterned(self.rng, full, [[True] * (m + 1) + [False] + [True] * (len(s) - m - 2)
                                                                for s in full]))
            per_element = of_type(kind, patterned(self.rng, full, [[True] * len(s) for s in full], positive=True))
            unstacked = of_type(kind, patterned(self.rng, z_shapes(kind, order, W, ()),
                                                [[True] * len(s) for s in z_shapes(kind, order, W, ())]))
            oracle = LeastSquaresOracle()
            with self.subTest(kind=kind, case='good'):
                LeastSquaresBatch(kind, order, sample, shared_y, full_weight=per_element).check(SHAPE, stack_shape=C)
                LeastSquaresBatch(kind, order, sample, per_element).check(SHAPE, stack_shape=C)
                LeastSquaresBatch(kind, order, sample, unstacked).check(SHAPE)   # default (): unstacked
            three = of_type(kind, patterned(self.rng, z_shapes(kind, order, W, (3,)),
                                            [[True] * len(s) for s in z_shapes(kind, order, W, (3,))], positive=True))
            bad = {'y full in C, no stack_shape':
                       (LeastSquaresBatch(kind, order, sample, per_element), ()),
                   'full weight full in C, no stack_shape':
                       (LeastSquaresBatch(kind, order, sample, unstacked, full_weight=per_element), ()),
                   'a stacked y against C = ()':
                       (LeastSquaresBatch(kind, order, sample, shared_y), ()),
                   'y with C = 3 against C = 2':
                       (LeastSquaresBatch(kind, order, sample, three), C),
                   'full weight with C = 3 against C = 2':
                       (LeastSquaresBatch(kind, order, sample, shared_y, full_weight=three), C),
                   'an unstacked full weight against C = 2':
                       (LeastSquaresBatch(kind, order, sample, shared_y, full_weight=unstacked), C)}
            for label, (batch, stack) in bad.items():
                with self.subTest(kind=kind, case=label):
                    with self.assertRaisesRegex(ValueError, 'of the type of z'):
                        batch.check(SHAPE, stack_shape=stack)


    def test_each_part_wrong_with_both_weights(self):
        """K1 part 4: both weights good (the block weight of the block shape; a full weight per sample, its ``C`` and
        ``W``'s axis 1 of 1, with ``W = (3, 4)`` and ``C = (2,)``: sizes distinct); then each part wrong, alone: a ``y``
        with a ``W`` axis of 1, a full weight with a jet axis or an edge of 1 (structural), a block weight of another
        shape, a block weight as a tuple (a ``TypeError``), and probe full-weight modes whose size-1 patterns
        disagree (the message naming ``np.broadcast_to``)."""
        C, W = (2,), (3, 4)
        for kind in ('probe', 'apply', 'entries'):
            order = ORDERS[kind][-1]
            m = len(order)
            sample = sample_of(kind, self.rng, order, W)
            shapes = z_shapes(kind, order, W, C)
            y = of_type(kind, [self.rng.standard_normal(s) for s in shapes])
            per_sample = [[True] * m + [True, False, False] + [True] * (kind == 'probe') for _ in shapes]
            full = patterned(self.rng, shapes, per_sample, positive=True)
            block = block_of(kind, self.rng, order)
            with self.subTest(kind=kind, case='good'):
                LeastSquaresBatch(kind, order, sample, y, block_weight=block, full_weight=of_type(kind, full)).check(
                    SHAPE, stack_shape=C)
            y_W1 = of_type(kind, patterned(self.rng, shapes, [[True] * m + [False] + [True] * (len(s) - m - 1)
                                                              for s in shapes]))
            bad = {'y with a W axis of 1': ('the data y', dict(y=y_W1)),
                   'a block weight of another shape': ('block weight',
                                                       dict(block_weight=np.ones(np.shape(block) + (2,)))),
                   'a block weight as a tuple': (TypeError, dict(block_weight=tuple(np.atleast_1d(block))))}
            if m:
                bad['a full weight with a jet axis of 1'] = ('the full weight', dict(full_weight=of_type(
                    kind, patterned(self.rng, shapes, [[False] + [True] * (len(s) - 1) for s in shapes], True))))
            if kind == 'probe':
                bad['a full weight with an edge of 1'] = ('the full weight', dict(full_weight=patterned(
                    self.rng, shapes, [[True] * (len(s) - 1) + [False] for s in shapes], True)))
                disagreeing = [np.ones(s) for s in shapes]
                disagreeing[2] = np.ones(shapes[2][:m] + (1,) + shapes[2][m + 1:])      # W's axis 0 of 1, mode 2 only
                bad['full-weight modes disagreeing in W'] = ('np.broadcast_to', dict(full_weight=disagreeing))
            good = LeastSquaresBatch(kind, order, sample, y, block_weight=block, full_weight=of_type(kind, full))
            for label, (raised, change) in bad.items():
                with self.subTest(kind=kind, case=label):
                    batch = dc.replace(good, **change)
                    if raised is TypeError:
                        with self.assertRaises(TypeError):
                            batch.check(SHAPE, stack_shape=C)
                    else:
                        with self.assertRaisesRegex(ValueError, raised):
                            batch.check(SHAPE, stack_shape=C)


class TestTake(Base):

    W = (2, 3)
    W_KEEPS = [(True, False), (False, True), (False, False), (True, True)]   # full on W's axis 0 only, ..., all full

    def expected(self, array, start, indices):
        """``array`` drawn by an explicit loop: element t of the drawn axis is the sample at flat index indices[t]
        (read at 0 on a W axis of size 1); a W all of size 1 becomes one axis of 1."""
        a = np.asarray(array)
        n_w = len(self.W)
        sizes = a.shape[start:start + n_w]
        lead, tail = (slice(None),) * start, a.shape[start + n_w:]
        if all(s == 1 for s in sizes):
            return a.reshape(a.shape[:start] + (1,) + tail)
        out = []
        for k in indices:
            at = tuple(i if s > 1 else 0 for i, s in zip(np.unravel_index(int(k), self.W), sizes))
            out.append(a[lead + at])
        return np.stack(out, axis=start)

    def test_y_and_the_weight_against_index_loops(self):
        """``y`` and the full weight drawn against index loops, each full weight pattern on ``W`` (one axis of 1, both,
        none) with ``y`` full or constant over ``W``; probe ragged and packed. K1 part 4: the random size-1 patterns
        of the jet axes and the edge, and ``y``'s on ``W``, are written out (``written_out``, the values identical):
        ``y`` is exactly ``z``'s shape, the full weight ``z``'s shape but its ``W`` axes; the block weight passes
        through (the same object)."""
        indices = np.array([4, 0, 5, 1])
        for kind in ('probe', 'apply', 'entries'):
            for order in ORDERS[kind]:
                m = len(order)
                sample = sample_of(kind, self.rng, order, self.W)
                full = z_shapes(kind, order, self.W, ())
                oracle = LeastSquaresOracle()
                for wk in self.W_KEEPS:
                    for yk in ((True, True), (False, False)):          # y full, or constant over W
                        rest = lambda s, keepW: [bool(self.rng.integers(2)) for _ in range(m)] + list(keepW) + \
                            [bool(self.rng.integers(2)) for _ in range(len(s) - m - len(self.W))]
                        y = written_out(patterned(self.rng, full, [rest(s, yk) for s in full]), full)
                        w = written_out(patterned(self.rng, full, [rest(s, wk) for s in full], positive=True), full,
                                        range(m, m + len(self.W)))
                        block = block_of(kind, self.rng, order)
                        forms = [('ragged', of_type(kind, y), of_type(kind, w), m)]
                        if kind == 'probe':
                            forms.append(('packed', pack_vectors(y, NPACK), pack_vectors(w, NPACK), 1 + m))
                        for form, yv, wv, start in forms:
                            with self.subTest(kind=kind, order=order, weight_W=wk, y_W=yk, form=form):
                                sub = LeastSquaresBatch(kind, order, sample, yv, block_weight=block,
                                                        full_weight=wv).take(indices)
                                self.assertIs(sub.block_weight, block)
                                for got, given in ((sub.y, yv), (sub.full_weight, wv)):
                                    if form == 'ragged' and kind == 'probe':
                                        self.assertIsInstance(got, list)
                                        pairs = zip(got, given)
                                    else:
                                        pairs = [(got, given)]
                                    for g, a in pairs:
                                        e = self.expected(a, start, indices)
                                        self.assertEqual(np.shape(g), e.shape)
                                        self.assertTrue(np.array_equal(g, e))

    def test_a_mode_leading_weight_is_drawn_after_its_mode_axis(self):
        """A probe full weight given packed, mode first, per sample on W's axis 1; the block weight passes through.
        (K1 part 4: before, a weight placed by ``blocks_to_weight``, mode first with edges of 1: the block weight
        now; an edge of 1 is refused, so the packed full weight has the edge ``N``.)"""
        order = (1,)
        sample = sample_of('probe', self.rng, order, self.W)
        w = 0.5 + self.rng.random((3, 2, 1, 3, NPACK))             # (d,) + F + W + (N,), full on W's axis 1
        block = 0.5 + self.rng.random((3, 2))
        sub = LeastSquaresBatch('probe', order, sample, None, block_weight=block, full_weight=w).take(np.array([5, 2]))
        self.assertEqual(sub.full_weight.shape, (3, 2, 2, NPACK))
        self.assertTrue(np.array_equal(sub.full_weight, self.expected(w, 2, [5, 2])))
        self.assertIs(sub.block_weight, block)

    def test_an_object_without_the_W_axes_raises(self):
        """A full weight that is not of the type of ``z`` (one value per block: its W axes are missing) raises at the
        draw, instead of being read with its jet axes in W's place."""
        sample = sample_of('apply', self.rng, (1,), self.W)
        oracle = LeastSquaresOracle()
        for label, w in (('blocks', np.ones(2)), ('a W of another size', np.ones((2, 4, 3)))):
            with self.subTest(case=label):
                with self.assertRaisesRegex(ValueError, 'not of the type of z'):
                    LeastSquaresBatch('apply', (1,), sample, None, full_weight=w).take(np.array([0, 1]))


class TestPacking(Base):

    def expected_packed(self, arrays):
        """Packed by loops (K1 part 4, ``pack_data`` deleted): mode ``i``'s array in slice ``i``, entry by entry, its
        edge zero-padded to ``N``; the heads (every axis before the edge) are the same for every mode."""
        out = np.zeros((len(arrays),) + arrays[0].shape[:-1] + (NPACK,))
        for i, a in enumerate(arrays):
            for idx in np.ndindex(*a.shape):
                out[(i,) + idx] = a[idx]
        return out

    def test_pack_batch_packs_the_weight_by_the_rule_of_y(self):
        """``pack_batch`` packs a probe ``y`` and full weight by ``pack_vectors``, against loops: a full weight per
        entry, and one with its ``W`` and ``C`` axes of 1 (kept of 1); the block weight, the scale and the draw pass
        through; a packed batch is refused. Apply and entries: nothing packed. (K1 part 4: before, ``pack_data``'s
        join across the modes and its edges of 1, both gone: an edge of 1 is refused, and modes that disagree are
        refused by ``pack_batch``, ``test_pack_batch_refuses_what_packing_would_hide``.)"""
        order, W, C = (1,), (3,), (2,)
        sample = sample_of('probe', self.rng, order, W)
        full = z_shapes('probe', order, W, C)
        block = block_of('probe', self.rng, order)
        cases = {'per entry': [[True] * 5] * 3, 'W and C of 1': [[True, False, False, True]] * 3}
        for label, keeps in cases.items():
            w = patterned(self.rng, full, keeps, positive=True)
            y = [self.rng.standard_normal(s) for s in full]
            with self.subTest(case=label):
                packed = pack_batch(LeastSquaresBatch('probe', order, sample, y, block_weight=block, full_weight=w,
                                                      minibatch_scale=2.0, drawn_indices=np.array([0])), NPACK)
                self.assertTrue(np.array_equal(packed.full_weight, self.expected_packed(w)))
                self.assertTrue(np.array_equal(packed.y, self.expected_packed(y)))
                self.assertIs(packed.block_weight, block)
                self.assertEqual(packed.minibatch_scale, 2.0)
                with self.assertRaisesRegex(TypeError, 'pack_batch: packs a ragged batch, once'):
                    pack_batch(packed, NPACK)                   # a packed batch: refused, it is packed once
        for kind in ('apply', 'entries'):                                       # no mode edge: not packed
            order = ORDERS[kind][-1]
            s = sample_of(kind, self.rng, order, W)
            (shape,) = z_shapes(kind, order, W, C)
            (y,) = patterned(self.rng, [shape], [[True] * len(shape)])
            (w,) = patterned(self.rng, [shape], [[True] * len(shape)], positive=True)
            block = block_of(kind, self.rng, order)
            with self.subTest(kind=kind):
                packed = pack_batch(LeastSquaresBatch(kind, order, s, y, block_weight=block, full_weight=w), NPACK)
                self.assertIs(packed.full_weight, w)
                self.assertIs(packed.y, y)
                self.assertIs(packed.block_weight, block)

    def test_pack_batch_refuses_what_packing_would_hide(self):
        """K1 part 4: ``pack_batch``'s three refusals, each a ``ValueError`` naming the member and the mode, before any
        packing: members whose mode sizes disagree (a ``y`` mode wider than the sample's, within ``N``; a ``y`` of
        another mode count), the ``d`` arrays of a full weight disagreeing before the edge (naming
        ``np.broadcast_to``), and an ``N`` below a member's largest mode size."""
        order, W = (1,), (3,)
        sample = sample_of('probe', self.rng, order, W)
        shapes = z_shapes('probe', order, W, ())
        y = [self.rng.standard_normal(s) for s in shapes]
        wide = list(y)
        wide[1] = self.rng.standard_normal(shapes[1][:-1] + (SHAPE[1] + 1,))          # 6 = N: within N
        disagreeing = [np.ones(s) for s in shapes]
        disagreeing[2] = np.ones(shapes[2][:1] + (1,) + shapes[2][2:])                 # W of 1 on mode 2 only
        cases = (("a y mode wider than the sample's", LeastSquaresBatch('probe', order, sample, wide), NPACK,
                  r'y \(mode 1\) has the mode size 6, where the sample has 5'),
                 ('a y of another mode count', LeastSquaresBatch('probe', order, sample, y[:2]), NPACK,
                  'y has 2 modes, where the sample has 3'),
                 ('full-weight modes disagreeing before the edge',
                  LeastSquaresBatch('probe', order, sample, y, full_weight=disagreeing), NPACK,
                  r'the full weight agree in everything but the edge: mode 0 .* mode 2 .*np\.broadcast_to'),
                 ('N too small', LeastSquaresBatch('probe', order, sample, y), max(SHAPE) - 1,
                  'N = 4 is below the largest mode size of the sample, 5'))
        for label, batch, N, words in cases:
            with self.subTest(case=label):
                with self.assertRaisesRegex(ValueError, words):
                    pack_batch(batch, N)

    def test_garbage_in_the_packed_padding_changes_nothing(self):
        """Uniform (packed, then finite garbage written into the padding of the sample, ``y`` and the full weight)
        against ragged: ``f``, ``f_resolution``, ``r_block_sumsq`` and every real block of ``g``; with a block weight
        too. (K1 part 4: the old weights' size-1 jet axes and edges written out, the values identical.)"""
        order, W = (1,), (3,)
        xu = ut3.UniformTuckerTensorTrain.from_t3(self.x, N=NPACK, n=4, r=4)
        sample = sample_of('probe', self.rng, order, W)
        y = self.data('probe', self.target, sample, order)
        full = z_shapes('probe', order, W, ())
        weights = {'per entry': patterned(self.rng, full, [[True] * len(s) for s in full], positive=True),
                   'edge 1, per sample': patterned(self.rng, full, [[False, True, False]] * 3, positive=True),
                   'mixed edges': patterned(self.rng, full, [[True, True, True], [True, False, False],
                                                              [False, True, True]], positive=True)}
        weights = {label: (None, written_out(w, full)) for label, w in weights.items()}
        weights['both weights'] = (block_of('probe', self.rng, order), weights['mixed edges'][1])
        want = ('f', 'f_resolution', 'r_block_sumsq', 'g')
        oracle = LeastSquaresOracle()
        for label, (block, w) in weights.items():
            batch = LeastSquaresBatch('probe', order, sample, y, block_weight=block, full_weight=w)
            pb = pack_batch(batch, NPACK)
            garbage = {}
            for name in ('sample', 'y', 'full_weight'):
                a = np.array(getattr(pb, name))
                if a.shape[-1] == NPACK:
                    for i, N in enumerate(SHAPE):
                        a[i, ..., N:] = 1e3 * (1 + i)
                garbage[name] = a
            pb = dc.replace(pb, **garbage)
            with self.subTest(weight=label):
                rag, _ = oracle.query(self.x.data, batch, want)
                uni, _ = oracle.query(xu.data, pb, want)
                for name, a, c in zip(want[:3], uni[:3], rag[:3]):
                    self.assertLess(relerr(a, c), 1e-12, name)
                gB, gG = uni[3]
                for i, (B, G) in enumerate(zip(*rag[3])):
                    self.assertLess(relerr(gB[i][:B.shape[0], :B.shape[1]], B), 1e-12)
                    self.assertLess(relerr(gG[i][:G.shape[0], :G.shape[1], :G.shape[2]], G), 1e-12)


class TestFResolution(Base):

    def test_against_a_dense_sum_over_zs_shape(self):
        """``<y, M y>`` summed over every entry of ``z`` per element of ``C`` (the dense oracle's ``weighted_two``: the
        block weight placed by a loop, ``y`` and the full weight written out to ``z``'s shape by ``np.repeat``): ``y``
        shared by the stack counts once per entry of ``z``, as ``f`` does. On a manifold frame, a corewise point, and
        packed on the uniform layout. K1 part 4: the random size-1 patterns are kept on the stacks only, drawn once
        for the ``d`` modes (one pattern across the modes: ``C`` for ``y``, ``W`` and ``C`` for the full weight),
        every other axis written out (``y`` constant over ``W`` is refused); a fifth trial has both weights."""
        W = (3,)
        eps = np.finfo(float).eps
        n = 0
        for kind in ('probe', 'apply', 'entries'):
            for order in ORDERS[kind]:
                for C in [(), (2,)]:
                    m = len(order)
                    x = t3.TuckerTensorTrain.randn(SHAPE, *RANKS, stack_shape=C)
                    xu = ut3.UniformTuckerTensorTrain.from_t3(x, N=NPACK, n=4, r=4)
                    sample = sample_of(kind, self.rng, order, W)
                    full = z_shapes(kind, order, W, C)
                    oracle = LeastSquaresOracle()
                    stacks_y = range(m + len(W), m + len(W) + len(C))          # y's C axes
                    stacks_w = range(m, m + len(W) + len(C))                   # the full weight's W and C axes
                    for trial in range(5):
                        ky = [[bool(self.rng.integers(2)) for _ in full[0]]] * len(full)     # one pattern, d modes
                        kw = [[bool(self.rng.integers(2)) for _ in full[0]]] * len(full)
                        if trial == 0:                                        # shared by the stack
                            ky = [[True] * m + [False] * (len(s) - m - (kind == 'probe')) + [True] * (kind == 'probe')
                                  for s in full]
                        y = of_type(kind, written_out(patterned(self.rng, full, ky), full, stacks_y))
                        w = None if trial == 1 else of_type(kind, written_out(
                            patterned(self.rng, full, kw, positive=True), full, stacks_w))
                        block = block_of(kind, self.rng, order) if trial == 4 else None
                        batch = LeastSquaresBatch(kind, order, sample, y, block_weight=block, full_weight=w)
                        weighted = dense_oracle.weighted_two(kind, of_type(kind, [np.zeros(s) for s in full]), y,
                                                             block, w)
                        expected_yMy = np.zeros(C)
                        for c in np.ndindex(*C):
                            at = (slice(None),) * (m + len(W)) + c
                            expected_yMy[c] = sum(float(np.sum((a * a)[at]))
                                                  for a in (weighted if kind == 'probe' else [weighted]))
                        calls = [('frame', t3m.MANIFOLD.frame(x).data, batch), ('point', x.data, batch),
                                 ('uniform point', xu.data, pack_batch(batch, NPACK))]
                        for label, frame, b in calls:
                            with self.subTest(kind=kind, order=order, C=C, trial=trial, call=label):
                                (f, fres), _ = oracle.query(frame, b, ('f', 'f_resolution'))
                                self.assertEqual(np.shape(fres), C)
                                f = np.asarray(f)
                                ref = eps * (np.sqrt(expected_yMy) * np.sqrt(2 * f) + np.abs(f))
                                self.assertLess(float(np.max(np.abs(np.asarray(fres) - ref) / ref)), 1e-12)
                                n += 1
        self.assertEqual(n, 5 * 2 * 5 * 3)

    def test_it_needs_y_even_with_a_held_r(self):
        """``f`` can come from a held ``r`` with no ``y``; ``<y, M y>`` cannot: a ``ValueError`` saying so."""
        sample = sample_of('apply', self.rng, (), (4,))
        batch = LeastSquaresBatch('apply', (), sample, self.data('apply', self.target, sample, ()))
        oracle = LeastSquaresOracle()
        (f,), held = oracle.query(self.x.data, batch, ('f',))
        (f_held,), _ = oracle.query(self.x.data, dc.replace(batch, y=None), ('f',), held=held)
        self.assertEqual(float(f_held), float(f))
        with self.assertRaisesRegex(ValueError, "f_resolution .* needs the batch's data y"):
            oracle.query(self.x.data, dc.replace(batch, y=None), ('f', 'f_resolution'), held=held)


class TestTheOraclesOwnSums(Base):
    """K1 part 4: the oracle's own sums of the data, ``y_block_sumsq`` and ``f_resolution``'s ``<y, M y>`` (one private
    helper; the engine is not asked for them)."""

    def test_inf_and_nan_in_the_padding_of_a_packed_y_and_full_weight_are_read_by_nothing(self):
        """A packed ``y`` and full weight whose padding holds ``inf`` and ``nan`` (the mask is a selection, never a
        product): ``y_block_sumsq`` (alone, and beside ``f_resolution``) and ``f_resolution`` are finite and equal the
        ragged ones; ``y_block_sumsq`` equals the dense oracle's block sums (``weighted_two``: loops, ``np.repeat``).
        Both weights; the full weight per entry with its ``C`` of 1; ``C = ()`` and ``(2,)``; order ``(1,)``. The
        ``f`` that ``f_resolution`` needs is the engine's, which masks by multiplication today (``inf`` and ``nan`` in
        the padding of the data are K5's): with ``f_resolution`` the full weight's padding holds finite junk and ``r``
        is held from the batch without junk; ``y_block_sumsq`` alone, which never reaches the engine, has ``inf`` and
        ``nan`` in both."""
        order, W = (1,), (3,)
        for C in ((), (2,)):
            x = t3.TuckerTensorTrain.randn(SHAPE, *RANKS, stack_shape=C)
            xu = ut3.UniformTuckerTensorTrain.from_t3(x, N=NPACK, n=4, r=4)
            sample = sample_of('probe', self.rng, order, W)
            full = z_shapes('probe', order, W, C)
            y = [self.rng.standard_normal(s) for s in full]
            w = patterned(self.rng, full, [[True, True] + [False] * len(C) + [True]] * 3, positive=True)
            block = block_of('probe', self.rng, order)
            batch = LeastSquaresBatch('probe', order, sample, y, block_weight=block, full_weight=w)
            pb = pack_batch(batch, NPACK)
            def with_junk(finite_weight):
                junk = {}
                for name in ('y', 'full_weight'):
                    a = np.array(getattr(pb, name))
                    for i, N in enumerate(SHAPE):
                        a[i, ..., N:] = 1e3 * (1 + i) if finite_weight and name == 'full_weight' else \
                            (np.inf if i % 2 == 0 else np.nan)
                    junk[name] = a
                return dc.replace(pb, **junk)
            self.assertTrue(np.isinf(with_junk(False).y).any() and np.isnan(with_junk(False).full_weight).any())
            oracle = LeastSquaresOracle()
            dense = dense_oracle.block_sumsq_full('probe', dense_oracle.weighted_two(
                'probe', [np.zeros(s) for s in full], y, block, w), len(order))
            (ybs_r, fres_r), _ = oracle.query(x.data, batch, ('y_block_sumsq', 'f_resolution'))
            _, held = oracle.query(xu.data, pack_batch(batch, NPACK), ('f',))          # r held, from the clean batch
            for want in (('y_block_sumsq',), ('y_block_sumsq', 'f_resolution')):
                with self.subTest(C=C, want=want):
                    got, _ = oracle.query(xu.data, with_junk(len(want) == 2), want, held=held)
                    self.assertTrue(all(np.all(np.isfinite(a)) for a in leaves(got)))
                    self.assertLess(relerr(got[0], ybs_r), 1e-13)
                    self.assertLess(relerr(got[0], dense), 1e-13)
                    if len(want) == 2:
                        self.assertLess(relerr(got[1], fres_r), 1e-12)

    def test_inf_and_nan_in_the_padding_reach_no_query(self):
        """Every query of the oracle on a uniform point, ``f``, ``g``, ``y_block_sumsq`` and ``f_resolution``, with
        ``inf``, ``-inf`` and ``nan`` in the padding of a packed ``y`` and full weight (the engine and the oracle's own
        sums select, never multiply), and ``0`` beside ``inf`` (a product there would be ``0 * inf``): finite, equal
        to the ragged query's (``g`` by its real blocks, its padding exactly ``0``), and no floating-point warning,
        so nothing of the padding entered an arithmetic operation, before or after the metric. Both weights; ``C = ()``
        and ``(2,)``; order ``(1,)``."""
        import warnings
        order, W = (1,), (3,)
        for C in ((), (2,)):
            x = t3.TuckerTensorTrain.randn(SHAPE, *RANKS, stack_shape=C)
            xu = ut3.UniformTuckerTensorTrain.from_t3(x, N=NPACK, n=4, r=4)
            full = z_shapes('probe', order, W, C)
            y = [self.rng.standard_normal(s) for s in full]
            w = [0.5 + self.rng.random(s) for s in full]
            batch = LeastSquaresBatch('probe', order, sample_of('probe', self.rng, order, W), y,
                                      block_weight=block_of('probe', self.rng, order), full_weight=w)
            pb = pack_batch(batch, NPACK)
            junk = {}
            for name, fills in (('y', (np.inf, -np.inf, np.nan)), ('full_weight', (0.0, np.nan, np.inf))):
                a = np.array(getattr(pb, name))
                for i, N in enumerate(SHAPE):
                    a[i, ..., N:] = fills[i % 3]                   # y inf where the full weight is 0: 0 * inf
                junk[name] = a
            want = ('f', 'g', 'y_block_sumsq', 'f_resolution')
            ragged, _ = LeastSquaresOracle().query(x.data, batch, want)
            with self.subTest(C=C):
                with warnings.catch_warnings():
                    warnings.simplefilter('error')              # a warning: junk entered an arithmetic operation
                    got, _ = LeastSquaresOracle().query(xu.data, dc.replace(pb, **junk), want)
                for label, a, b in (('f', got[0], ragged[0]), ('y_block_sumsq', got[2], ragged[2]),
                                    ('f_resolution', got[3], ragged[3])):
                    self.assertTrue(np.all(np.isfinite(a)), label)
                    self.assertLess(relerr(a, b), 1e-12, label)
                for blocks, refs, k in zip(got[1], ragged[1], (2, 3)):    # g: the Tucker blocks, the TT blocks
                    for i, ref in enumerate(refs):
                        block = np.array(blocks[i])
                        real = (Ellipsis,) + tuple(slice(0, n) for n in np.shape(ref)[-k:])
                        self.assertLess(relerr(block[real], ref), 1e-12)
                        block[real] = 0
                        self.assertTrue(np.all(block == 0))

    def test_the_engine_s_rule_when_the_engine_is_not_asked(self):
        """``y_block_sumsq`` alone never reaches the engine, so the oracle applies the engine's rule itself (decision
        P4-3) before anything is packed, broadcast or placed; each case is refused for ``y_block_sumsq`` alone, and with
        ``f`` (the engine's own refusal). On a ragged frame: a ``y`` with a ``W`` axis of 1, a jet axis of 1, an edge of
        1 (each otherwise counted once per sample, slot or entry); a full weight with an edge of 1; a padded ``y`` (one
        mode-leading array of width ``N``: read mode by mode against ``N_i``, ruling 70); a block weight of
        another shape, a ``(d,)`` table at ``order = (2,)`` where ``d = 3 = n + 1`` (otherwise read per mode over every
        slot). On a uniform frame: that block weight, a packed ``y`` with a ``W`` of 1, and a ragged ``y`` beside a
        packed sample (refused for its form, a ``TypeError`` naming ``pack_batch``: the batch is packed once)."""
        order, W = (2,), (4,)
        F = (3,)
        x = self.x
        xu = ut3.UniformTuckerTensorTrain.from_t3(x, N=NPACK, n=4, r=4)
        sample = sample_of('probe', self.rng, order, W)
        y = [self.rng.standard_normal(F + W + (N,)) for N in SHAPE]
        good = LeastSquaresBatch('probe', order, sample, y)
        packed = pack_batch(good, NPACK)
        draw = lambda shape: [self.rng.standard_normal(shape(N)) for N in SHAPE]
        wide = list(y)
        wide[2] = self.rng.standard_normal(F + W + (SHAPE[2] + 1,))
        cases = (
            ('ragged', 'y with a W of 1', x.data, dc.replace(good, y=draw(lambda N: F + (1,) + (N,))), 'the data y'),
            ('ragged', 'y with a jet axis of 1', x.data, dc.replace(good, y=draw(lambda N: (1,) + W + (N,))),
             'the data y'),
            ('ragged', 'y with an edge of 1', x.data, dc.replace(good, y=draw(lambda N: F + W + (1,))), 'the data y'),
            ('ragged', 'a full weight with an edge of 1', x.data,
             dc.replace(good, full_weight=[np.ones(F + W + (1,))] * 3), 'the full weight'),
            ('ragged', 'a (d,) block weight at (2,)', x.data, dc.replace(good, block_weight=0.5 + self.rng.random(3)),
             'block weight'),
            ('ragged', 'a padded y on a ragged frame', x.data, dc.replace(good, y=packed.y),
             r'the data y of the probe kind is a tuple or a list of d arrays'),           # one array: a TypeError
            ('uniform', 'a (d,) block weight at (2,)', xu.data,
             dc.replace(packed, block_weight=0.5 + self.rng.random(3)), 'block weight'),
            ('uniform', 'a packed y with a W of 1', xu.data, dc.replace(packed, y=packed.y[:, :, :1]), 'the data y'),
            ('uniform', 'a ragged y on a uniform frame', xu.data, dc.replace(packed, y=wide),
             r'on a uniform frame the data y of the probe kind is one packed array'),         # O1: a TypeError
        )
        oracle = LeastSquaresOracle()
        self.assertEqual(len(oracle.query(x.data, good, ('y_block_sumsq',))[0][0]), 3)       # the good batch passes
        oracle.query(xu.data, packed, ('y_block_sumsq',))
        for layout, label, frame, batch, words in cases:
            for want in (('y_block_sumsq',), ('f',)):
                with self.subTest(layout=layout, case=label, want=want):
                    wrong_container = label in ('a padded y on a ragged frame', 'a ragged y on a uniform frame')
                    with self.assertRaisesRegex(TypeError if wrong_container else ValueError,
                                                words if want == ('y_block_sumsq',) else ''):
                        oracle.query(frame, batch, want)


class TestAZeroWeightDeletesASample(Base):

    def test_f_g_and_JtJp_are_those_of_the_batch_without_it(self):
        """A per-sample full weight with a zero at sample ``j``, whose residual is not zero: ``f``, ``g`` and ``JtJp``
        equal those of the batch with sample ``j`` deleted; with full weight 1 there, ``f`` is visibly another, by
        the block-weighted ``|r_j|^2 / 2``. Three kinds, on a manifold frame (ragged) and the uniform frame (packed);
        with no block weight and with one (K1 part 4: the two weights; the full weight written out on its jet axes and
        edge, the values identical)."""
        W, j = (5,), 2
        frame = t3m.MANIFOLD.frame(self.x)
        v = t3m.COREWISE.randn(frame).variations.data
        xu = ut3.UniformTuckerTensorTrain.from_t3(self.x, N=NPACK, n=4, r=4)
        uframe = ut3m.UNIFORM_MANIFOLD.frame(xu)
        uv = ut3m.UNIFORM_COREWISE.randn(uframe).variations.data[:2]
        want = ('f', 'g', 'JtJp')
        for kind in ('probe', 'apply', 'entries'):
            for order in ORDERS[kind]:
                m = len(order)
                sample = sample_of(kind, self.rng, order, W)
                y = self.data(kind, self.target, sample, order)
                full = z_shapes(kind, order, W, ())
                keep = [[False] * m + [True] + [False] * (len(s) - m - 1) for s in full]      # per sample
                w = written_out(patterned(self.rng, full, keep, positive=True), full, (m,))
                for a in w:
                    a[(slice(None),) * m + (j,)] = 0.0
                weight = of_type(kind, w)
                rest = np.array([k for k in range(W[0]) if k != j])
                cut = lambda a, start: np.take(a, rest, axis=start)
                if kind == 'entries':
                    sample_cut = tuple(a[rest] for a in sample)
                else:
                    sample_cut = [cut(a, m) for a in sample]
                y_cut = [cut(a, m) for a in y] if kind == 'probe' else cut(y, m)
                w_cut = [cut(a, m) for a in w] if kind == 'probe' else cut(weight, m)
                for block in (None, block_of(kind, self.rng, order)):
                    self.assert_deletes(kind, order, m, j, frame, v, uframe, uv, want, sample, y, w, weight,
                                        sample_cut, y_cut, w_cut, block)

    def assert_deletes(self, kind, order, m, j, frame, v, uframe, uv, want, sample, y, w, full, sample_cut, y_cut,
                       w_cut, block):
        """One block weight (``None`` or a table) on the batch with the zero, the batch without the sample, and the
        batch with full weight 1 there."""
        with_zero = LeastSquaresBatch(kind, order, sample, y, block_weight=block, full_weight=full)
        deleted = LeastSquaresBatch(kind, order, sample_cut, y_cut, block_weight=block, full_weight=w_cut)
        oracle = LeastSquaresOracle()
        # the residual at j is not zero (the deletion is visible)
        (r,), _ = oracle.query(frame.data, with_zero, ('r',))
        r_j = [np.take(a, j, axis=m) for a in r] if kind == 'probe' else np.take(r, j, axis=m)
        self.assertGreater(min(float(np.max(np.abs(a))) for a in leaves(r_j)), 1e-3)
        calls = [('ragged', frame.data, v, with_zero, deleted),
                 ('uniform', uframe.data, uv, pack_batch(with_zero, NPACK),
                  pack_batch(deleted, NPACK))]
        for label, fr, dirs, a_batch, b_batch in calls:
            with self.subTest(kind=kind, order=order, layout=label, blocks=block is not None):
                got, _ = oracle.query(fr, a_batch, want, variations=dirs)
                ref, _ = oracle.query(fr, b_batch, want, variations=dirs)
                for name, p, q in zip(want, got, ref):
                    self.assertLess(relerr(p, q), 1e-13, name)
                w_one = [a.copy() for a in w]
                for a in w_one:
                    a[(slice(None),) * m + (j,)] = 1.0
                one = LeastSquaresBatch(kind, order, sample, y, block_weight=block,
                                        full_weight=of_type(kind, w_one))
                one = one if label == 'ragged' else pack_batch(one, NPACK)
                (f_one,), _ = oracle.query(fr, one, ('f',))
                b_r_j = dense_oracle.weighted_two(kind, r_j, r_j, block, None)    # the block row placed by loops
                term_j = 0.5 * sum(float(np.sum(a ** 2)) for a in leaves(b_r_j))  # full weight 1 at j
                self.assertGreater(term_j, 1e-6 * float(got[0]))
                self.assertLess(abs(float(f_one) - float(got[0]) - term_j), 1e-9 * term_j)


class TestStackedDataAreSeparateFits(Base):

    def test_each_element_is_its_own_fit(self):
        """``C = (2,)``, ``y`` and the full weight full in ``C`` and different per element: ``f``, ``g``, ``JtJp`` and
        ``f_resolution`` element by element equal the unstacked queries at that element's frame and data; another
        element's data give another ``f``. Ragged on the stacked manifold frame; uniform on the stacked point against
        the ragged point. With no block weight and with one, the same for every element (K1 part 4: a block weight has
        no ``C``)."""
        C, W = (2,), (4,)
        x = t3.TuckerTensorTrain.randn(SHAPE, *RANKS, stack_shape=C)
        target = t3.TuckerTensorTrain.randn(SHAPE, *RANKS, stack_shape=C)
        frame = t3m.MANIFOLD.frame(x).data
        v = t3m.COREWISE.randn(t3m.MANIFOLD.frame(x)).variations.data
        xu = ut3.UniformTuckerTensorTrain.from_t3(x, N=NPACK, n=4, r=4)
        want = ('f', 'g', 'JtJp', 'f_resolution')
        for kind in ('probe', 'apply', 'entries'):
            for order in ORDERS[kind]:
                m = len(order)
                axis = m + len(W)                                       # the C axis of each array
                sample = sample_of(kind, self.rng, order, W)
                y = self.data(kind, target, sample, order)              # F+W+C(+(N_i,)): one dataset per element
                full = z_shapes(kind, order, W, C)
                weight = of_type(kind, patterned(self.rng, full, [[True] * len(s) for s in full], positive=True))
                for block in (None, block_of(kind, self.rng, order)):
                    oracle = LeastSquaresOracle()
                    stacked, _ = oracle.query(frame, LeastSquaresBatch(kind, order, sample, y, block_weight=block,
                                                                       full_weight=weight), want, variations=v)
                    f_elements = []
                    for c in range(C[0]):
                        with self.subTest(kind=kind, order=order, element=c, blocks=block is not None):
                            b_c = LeastSquaresBatch(kind, order, sample, element(kind, y, axis, c), block_weight=block,
                                                    full_weight=element(kind, weight, axis, c))
                            single, _ = oracle.query(tree_at(frame, c), b_c, want, variations=tree_at(v, c))
                            f_elements.append(float(single[0]))
                            self.assertLess(abs(float(stacked[0][c]) - float(single[0])), 1e-13 * float(single[0]))
                            self.assertLess(relerr(tree_at(stacked[1], c), single[1]), 1e-13)
                            self.assertLess(relerr(tree_at(stacked[2], c), single[2]), 1e-13)
                            self.assertLess(abs(float(stacked[3][c]) - float(single[3])), 1e-13 * float(single[3]))
                            # the other element's data give another f (a mix-up of the elements would show)
                            other = LeastSquaresBatch(kind, order, sample, element(kind, y, axis, 1 - c),
                                                      block_weight=block,
                                                      full_weight=element(kind, weight, axis, 1 - c))
                            (f_other,), _ = oracle.query(tree_at(frame, c), other, ('f',))
                            self.assertGreater(abs(float(f_other) - float(single[0])), 1e-3 * float(single[0]))
                    with self.subTest(kind=kind, order=order, layout='uniform', blocks=block is not None):
                        batch = LeastSquaresBatch(kind, order, sample, y, block_weight=block, full_weight=weight)
                        (f_u, g_u, fres_u), _ = oracle.query(xu.data, pack_batch(batch, NPACK),
                                                             ('f', 'g', 'f_resolution'))
                        (f_r, g_r, fres_r), _ = oracle.query(x.data, batch, ('f', 'g', 'f_resolution'))
                        self.assertLess(relerr(f_u, f_r), 1e-12)
                        self.assertLess(relerr(fres_u, fres_r), 1e-12)
                        for i, (B, G) in enumerate(zip(*g_r)):
                            self.assertLess(relerr(g_u[0][i][..., :B.shape[-2], :B.shape[-1]], B), 1e-12)
                            self.assertLess(relerr(g_u[1][i][..., :G.shape[-3], :G.shape[-2], :G.shape[-1]], G), 1e-12)


class TestUnbiasedOverEverySubset(Base):

    def test_with_a_partly_broadcast_weight(self):
        """``W = (2, 3)``, the full weight full on ``W``'s axis 0 only (and per slot), ``y`` constant over ``W`` or
        full, with no block weight and with a block weight per slot: over every subset of two of the six samples
        (``take``), the mean of the drawn ``f`` and ``g`` is the full batch's, and the full ``f`` is the dense misfit
        (``weighted_residual_two``) while ``<g, p>`` is its central difference along a direction ``p`` in one Tucker
        core (exact: the misfit is quadratic along it). At the corewise point, whose ``g`` is the gradient in the
        cores. K1 part 4: the full weight's edge of 1 and the ``y`` constant over ``W`` are written out (the values
        identical; a ``y`` with a ``W`` of 1 is refused)."""
        W = (2, 3)
        n_w = len(W)
        for kind in ('probe', 'apply', 'entries'):
            for order in ORDERS[kind]:
                m = len(order)
                sample = sample_of(kind, self.rng, order, W)
                pp = None if not order else [self.rng.standard_normal(W + (N,)) for N in SHAPE]
                if order:
                    main = [s[0] for s in sample]                          # the line main + s pp, as input jets
                    sample = jets.affine_jet(main, pp)
                    dense_sample = (main, pp)
                else:
                    dense_sample = sample
                full = z_shapes(kind, order, W, ())
                keeps = [[True] * m + [True, False] + [False] * (kind == 'probe') for _ in full]
                w = of_type(kind, written_out(patterned(self.rng, full, keeps, positive=True), full, (m + 1,)))
                z_target = self.data(kind, self.target, sample, order)
                ys = {'y full': z_target,
                      'y constant over W': of_type(kind, written_out(patterned(
                          self.rng, full, [[True] * m + [False] * n_w + [True] * (kind == 'probe') for _ in full]),
                          full))}
                oracle = LeastSquaresOracle()
                X = self.x.to_dense()
                block = block_of(kind, self.rng, order)
                misfit = lambda X, y, b: 0.5 * dense_oracle.sumsq(dense_oracle.weighted_residual_two(
                    kind, dense_oracle.S_taylor(kind, X, dense_sample, order), y, b, w))
                for (label, y), b in itertools.product(ys.items(), (None, block)):
                    with self.subTest(kind=kind, order=order, y=label, blocks=b is not None):
                        batch = LeastSquaresBatch(kind, order, sample, y, block_weight=b, full_weight=w)
                        (f, g), _ = oracle.query(self.x.data, batch, ('f', 'g'))
                        f_dense = misfit(X, y, b)
                        self.assertLess(abs(float(f) - f_dense), 1e-12 * f_dense)
                        # <g, p> along one Tucker core: (f(1) - f(-1)) / 2, the misfit quadratic in t
                        dB = self.rng.standard_normal(self.x.data[0][1].shape)
                        def f_at(t):
                            B = list(self.x.data[0])
                            B[1] = B[1] + t * dB
                            Xt = t3.TuckerTensorTrain(tuple(B), self.x.data[1]).to_dense()
                            return misfit(Xt, y, b)
                        self.assertLess(abs(float(np.sum(g[0][1] * dB)) - (f_at(1.0) - f_at(-1.0)) / 2),
                                        1e-10 * max(f_dense, 1.0))
                        fs, gs = [], []
                        for subset in itertools.combinations(range(math.prod(W)), 2):
                            (fb, gb), _ = oracle.query(self.x.data, batch.take(np.array(subset)), ('f', 'g'))
                            fs.append(float(fb))
                            gs.append(leaves(gb))
                        self.assertEqual(len(fs), 15)
                        self.assertLess(abs(np.mean(fs) - float(f)) / float(f), 1e-13)
                        mean_g = [np.mean([g_[k] for g_ in gs], axis=0) for k in range(len(gs[0]))]
                        self.assertLess(relerr(mean_g, leaves(g)), 1e-13)


if __name__ == '__main__':
    unittest.main()
