# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The least-squares oracle's batch on the data-space rule with its two weights (the data-metric arc, M2 part 4;
K1 part 4): ``y`` is exactly ``z``'s shape but that each ``C`` axis may be 1; the full weight that shape without the
sample axes ``W``; the block weight one number per block, exactly the block shape.

- the batch's ``check(shape, stack_shape)`` passes the stack to every checker, and refuses each wrong part (both
  weights);
- ``take`` draws ``y`` against explicit index loops (probe ragged and packed) and passes both weights through;
- ``pack_batch`` packs ``y`` and the full weight by ``pack_vectors``, against loops, after its three refusals; finite
  garbage in the packed padding of the sample, ``y`` and the full weight changes nothing;
- ``f_resolution`` is ``eps (sqrt(<y, M y>) sqrt(2 f) + |f|)`` with ``<y, M y>`` summed over ``z``'s shape, per element of
  ``C``, against a dense sum (the dense oracle's ``weighted_two``: the block weight placed by a loop, ``y`` and the full
  weight written out by ``np.repeat``);
- the oracle's own sums of the data (``y_block_norm_sq``, ``f_resolution``): ``inf`` and ``nan`` in the padding of a
  packed ``y`` and full weight read by nothing, and the engine's rule applied when the engine is not asked
  (``y_block_norm_sq`` alone): a size-1 ``W``, jet or edge axis of ``y``, a block weight of another shape, a ragged mode
  wider than its ``N_i`` beside a packed sample;
- the named oracles of the M2 design note, at the oracle, with no block weight and with one: **per-element
  stacked data give the separate fits**; **the drawn ``f`` and ``g`` are unbiased**, by exact enumeration of every
  subset, with a full weight, against the dense misfit (``tests/oracle_sweeps/oracle.py``)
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

from _fits import batch_of, check_batch
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.backend.optimization.fitting as bfit
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m
import t3toolbox.backend.sampling.jets as jets
from t3toolbox.backend.optimization.fitting import ProbeBatch, ApplyBatch
from t3toolbox.backend.optimization.uniform_fitting import pack_batch
from t3toolbox.backend.sampling.packing import pack_vectors
from t3toolbox.backend.algebra.fv_conversions import t3_orthogonal_representations
from t3toolbox.backend.algebra.ufv_conversions import ut3_orthogonal_representations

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
    ``size_one_axes``: the values identical (K1: ``y`` and the full weight are exact but their ``C`` axes)."""
    return [np.array(np.broadcast_to(a, tuple(a.shape[k] if k in size_one_axes else n for k, n in enumerate(s))))
            for a, s in zip(arrays, shapes)]


def over_the_samples(kind, weight, m, n_W):
    """A full weight as the dense oracle takes it, of the rank of ``z``: an axis of 1 for each of the samples' axes."""
    if weight is None:
        return None
    return of_type(kind, [np.expand_dims(a, tuple(range(m, m + n_W))) for a in leaves(weight)])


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

    def test_the_stack_reaches_both(self):
        """The point's stack ``C`` is matched with the data and for the full weight: a shared ``y`` (size-1 ``C``) and a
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
            exact = lambda W, C: of_type(kind, [0.5 + self.rng.random(s) for s in z_shapes(kind, order, W, C)])
            per_element, unstacked = exact(W, C), exact(W, ())
            with self.subTest(kind=kind, case='good'):
                check_batch(kind, order, sample, shared_y, SHAPE, C, full_weight=exact((), C))
                check_batch(kind, order, sample, per_element, SHAPE, C)
                check_batch(kind, order, sample, unstacked, SHAPE)   # default (): unstacked
            bad = {'y full in C, no stack_shape':
                       (per_element, None, ()),
                   'full weight full in C, no stack_shape':
                       (unstacked, exact((), C), ()),
                   'a stacked y against C = ()':
                       (shared_y, None, ()),
                   'y with C = 3 against C = 2':
                       (exact(W, (3,)), None, C),
                   'full weight with C = 3 against C = 2':
                       (shared_y, exact((), (3,)), C),
                   'an unstacked full weight against C = 2':
                       (shared_y, exact((), ()), C),
                   'a full weight per sample':
                       (shared_y, per_element, C),
                   'a full weight with a W of 1':
                       (shared_y, exact((1,), C), C),
                   'an unstacked full weight per sample':
                       (unstacked, exact(W, ()), ())}
            for label, (y, full_weight, stack) in bad.items():
                with self.subTest(kind=kind, case=label):
                    with self.assertRaisesRegex(ValueError, r'\b(y|full_weight)\b|stack|\bC\b'):
                        check_batch(kind, order, sample, y, SHAPE, stack, full_weight=full_weight)


    def test_each_part_wrong_with_both_weights(self):
        """K1 part 4: both weights good (the block weight of the block shape; a full weight with its ``C`` of 1, with
        ``W = (3, 4)`` and ``C = (2,)``: sizes distinct); then each part wrong, alone: a ``y``
        with a ``W`` axis of 1, a full weight with a jet axis or an edge of 1 (structural), a block weight of another
        shape, a block weight as a tuple (a ``TypeError``)."""
        C, W = (2,), (3, 4)
        for kind in ('probe', 'apply', 'entries'):
            order = ORDERS[kind][-1]
            m = len(order)
            sample = sample_of(kind, self.rng, order, W)
            shapes = z_shapes(kind, order, W, C)
            y = of_type(kind, [self.rng.standard_normal(s) for s in shapes])
            one_sample = z_shapes(kind, order, (), C)
            full = patterned(self.rng, one_sample, [[True] * m + [False] + [True] * (kind == 'probe') for _ in shapes],
                             positive=True)
            block = block_of(kind, self.rng, order)
            with self.subTest(kind=kind, case='good'):
                check_batch(kind, order, sample, y, SHAPE, C, block_weight=block, full_weight=of_type(kind, full))
            y_W1 = of_type(kind, patterned(self.rng, shapes, [[True] * m + [False] + [True] * (len(s) - m - 1)
                                                              for s in shapes]))
            bad = {'y with a W axis of 1': (r'\by\b', dict(y=y_W1)),
                   'a block weight of another shape': ('block_weight',
                                                       dict(block_weight=np.ones(np.shape(block) + (2,)))),
                   'a block weight as a tuple': (TypeError, dict(block_weight=tuple(np.atleast_1d(block))))}
            if m:
                bad['a full weight with a jet axis of 1'] = ('full_weight', dict(full_weight=of_type(
                    kind, patterned(self.rng, one_sample, [[False] + [True] * (len(s) - 1) for s in one_sample], True))))
            if kind == 'probe':
                bad['a full weight with an edge of 1'] = ('full_weight', dict(full_weight=patterned(
                    self.rng, one_sample, [[True] * (len(s) - 1) + [False] for s in one_sample], True)))
            good = dict(y=y, block_weight=block, full_weight=of_type(kind, full))
            for label, (raised, change) in bad.items():
                with self.subTest(kind=kind, case=label):
                    with self.assertRaisesRegex(*((TypeError, 'block_weight') if raised is TypeError else (ValueError, raised))):
                        check_batch(kind, order, sample, shape=SHAPE, stack_shape=C, **dict(good, **change))


class TestTake(Base):

    W = (2, 3)

    def test_y_against_index_loops(self):
        """``y`` drawn against index loops; probe ragged and packed. The two weights, the same for every sample, pass
        through (the same objects)."""
        indices = np.array([4, 0, 5, 1])
        for kind in ('probe', 'apply', 'entries'):
            for order in ORDERS[kind]:
                m = len(order)
                sample = sample_of(kind, self.rng, order, self.W)
                y = [self.rng.standard_normal(s) for s in z_shapes(kind, order, self.W, ())]
                w = [0.5 + self.rng.random(s) for s in z_shapes(kind, order, (), ())]
                block = block_of(kind, self.rng, order)
                forms = [('ragged', sample, of_type(kind, y), of_type(kind, w), m)]
                if kind == 'probe':
                    forms.append(('packed', pack_vectors(sample, NPACK, len_P=m), pack_vectors(y, NPACK), pack_vectors(w, NPACK), 1 + m))
                for form, sv_, yv, wv, start in forms:
                    with self.subTest(kind=kind, order=order, form=form):
                        sub = batch_of(bfit, kind, order, sv_, yv, block_weight=block, full_weight=wv).take(indices)
                        self.assertIs(sub.block_weight, block)
                        self.assertIs(sub.full_weight, wv)
                        self.assertEqual(isinstance(sub.y, list), form == 'ragged' and kind == 'probe')
                        for got, given in zip(leaves(sub.y), leaves(yv)):
                            at = [(slice(None),) * start + np.unravel_index(int(k), self.W) for k in indices]
                            self.assertTrue(np.array_equal(got, np.stack([given[k] for k in at], axis=start)))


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
        element of ``C``, and one with its ``C`` axis of 1 (kept of 1); the block weight, the scale and the draw pass
        through; a packed batch is refused. Apply and entries: nothing packed. (K1 part 4: before, ``pack_data``'s
        join across the modes and its edges of 1, both gone: an edge of 1 is refused, and modes that disagree are
        refused by ``pack_batch``, ``test_pack_batch_refuses_what_packing_would_hide``.)"""
        order, W, C = (1,), (3,), (2,)
        sample = sample_of('probe', self.rng, order, W)
        full = z_shapes('probe', order, W, C)
        block = block_of('probe', self.rng, order)
        cases = {'per element': [[True] * 3] * 3, 'C of 1': [[True, False, True]] * 3}
        for label, keeps in cases.items():
            w = patterned(self.rng, z_shapes('probe', order, (), C), keeps, positive=True)
            y = [self.rng.standard_normal(s) for s in full]
            with self.subTest(case=label):
                packed = pack_batch(ProbeBatch(order, sample, y, block_weight=block, full_weight=w),
                                    NPACK)
                self.assertTrue(np.array_equal(packed.full_weight, self.expected_packed(w)))
                self.assertTrue(np.array_equal(packed.y, self.expected_packed(y)))
                self.assertIs(packed.block_weight, block)
                with self.assertRaisesRegex(TypeError, 'pack_batch: this batch is packed already'):
                    pack_batch(packed, NPACK)                   # a packed batch: refused, it is packed once
        for kind in ('apply', 'entries'):                                       # no mode edge: not packed
            order = ORDERS[kind][-1]
            s = sample_of(kind, self.rng, order, W)
            (shape,) = z_shapes(kind, order, W, C)
            (y,) = patterned(self.rng, [shape], [[True] * len(shape)])
            (w,) = [0.5 + self.rng.random(s) for s in z_shapes(kind, order, (), C)]
            block = block_of(kind, self.rng, order)
            with self.subTest(kind=kind):
                packed = pack_batch(batch_of(bfit, kind, order, s, y, block_weight=block, full_weight=w), NPACK)
                self.assertIs(packed.full_weight, w)
                self.assertIs(packed.y, y)
                self.assertIs(packed.block_weight, block)

    def test_what_packing_would_hide_is_refused(self):
        """Members whose mode sizes disagree cannot be made into a batch (a ``y`` mode wider than the sample's, within
        ``N``; a ``y`` of another mode count). ``pack_batch`` refuses the ``d`` arrays of a full weight disagreeing before
        the edge, and an ``N`` below the largest mode size."""
        order, W = (1,), (3,)
        sample = sample_of('probe', self.rng, order, W)
        shapes = z_shapes('probe', order, W, ())
        y = [self.rng.standard_normal(s) for s in shapes]
        wide = list(y)
        wide[1] = self.rng.standard_normal(shapes[1][:-1] + (SHAPE[1] + 1,))          # 6 = N: within N
        stacked_y = [np.zeros(s) for s in z_shapes('probe', order, W, (2,))]
        disagreeing = [np.ones(s) for s in z_shapes('probe', order, (), (2,))]
        disagreeing[2] = disagreeing[2][:, :1]                                         # C of 1 on mode 2 only
        cases = (("a y mode wider than the sample's", lambda: ProbeBatch(order, sample, wide),
                  r'y\[1\] and self\.sample\[1\] disagree on N\[1\]'),
                 ('a y of another mode count', lambda: ProbeBatch(order, sample, y[:2]), 'disagree on d'),
                 ('full-weight modes disagreeing before the edge',
                  lambda: pack_batch(ProbeBatch(order, sample, stacked_y, full_weight=disagreeing), NPACK), 'pack_vectors: '),
                 ('N too small', lambda: pack_batch(ProbeBatch(order, sample, y), max(SHAPE) - 1),
                  'N = 4 is below the largest mode size, 5'))
        for label, call, words in cases:
            with self.subTest(case=label):
                with self.assertRaisesRegex(ValueError, words):
                    call()

    def test_garbage_in_the_packed_padding_changes_nothing(self):
        """Uniform (packed, then finite garbage written into the padding of the sample, ``y`` and the full weight)
        against ragged: ``f``, ``f_resolution``, ``r_block_norm_sq`` and every real block of ``g``; with a block weight
        too. (K1 part 4: the old weights' size-1 jet axes and edges written out, the values identical.)"""
        order, W = (1,), (3,)
        xu = ut3.UniformTuckerTensorTrain.from_t3(self.x, N=NPACK, n=4, r=4)
        sample = sample_of('probe', self.rng, order, W)
        y = self.data('probe', self.target, sample, order)
        full = z_shapes('probe', order, (), ())
        weights = {'per measured number': patterned(self.rng, full, [[True] * len(s) for s in full], positive=True),
                   'mixed edges': patterned(self.rng, full, [[True, True], [True, False], [False, True]], positive=True)}
        weights = {label: (None, written_out(w, full)) for label, w in weights.items()}
        weights['both weights'] = (block_of('probe', self.rng, order), weights['mixed edges'][1])
        want = ('f', 'f_resolution', 'r_block_norm_sq', 'g')
        for label, (block, w) in weights.items():
            batch = ProbeBatch(order, sample, y, block_weight=block, full_weight=w)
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
                rag, _ = bfit.fit_variables(self.x.data, batch, want, bfit.Plan())
                uni, _ = bfit.fit_variables(xu.data, pb, want, bfit.Plan())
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
        for the ``d`` modes (one pattern across the modes: ``C``),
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
                    stacks_y = range(m + len(W), m + len(W) + len(C))          # y's C axes
                    one_sample = z_shapes(kind, order, (), C)                  # the full weight's
                    stacks_w = range(m, m + len(C))                            # its C axes
                    for trial in range(5):
                        ky = [[bool(self.rng.integers(2)) for _ in full[0]]] * len(full)     # one pattern, d modes
                        kw = [[bool(self.rng.integers(2)) for _ in one_sample[0]]] * len(full)
                        if trial == 0:                                        # shared by the stack
                            ky = [[True] * m + [False] * (len(s) - m - (kind == 'probe')) + [True] * (kind == 'probe')
                                  for s in full]
                        y = of_type(kind, written_out(patterned(self.rng, full, ky), full, stacks_y))
                        w = None if trial == 1 else of_type(kind, written_out(
                            patterned(self.rng, one_sample, kw, positive=True), one_sample, stacks_w))
                        block = block_of(kind, self.rng, order) if trial == 4 else None
                        batch = batch_of(bfit, kind, order, sample, y, block_weight=block, full_weight=w)
                        weighted = dense_oracle.weighted_two(kind, of_type(kind, [np.zeros(s) for s in full]), y,
                                                             block, over_the_samples(kind, w, m, len(W)))
                        expected_yMy = np.zeros(C)
                        for c in np.ndindex(*C):
                            at = (slice(None),) * (m + len(W)) + c
                            expected_yMy[c] = sum(float(np.sum((a * a)[at]))
                                                  for a in (weighted if kind == 'probe' else [weighted]))
                        calls = [('frame', t3_orthogonal_representations(x.data), batch), ('point', (x.data, None), batch),
                                 ('uniform point', (xu.data, None), pack_batch(batch, NPACK))]
                        for label, (frame, centers), b in calls:
                            with self.subTest(kind=kind, order=order, C=C, trial=trial, call=label):
                                (f, fres), _ = bfit.fit_variables(frame, b, ('f', 'f_resolution'), bfit.Plan(), centers=centers)
                                self.assertEqual(np.shape(fres), C)
                                f = np.asarray(f)
                                ref = eps * (np.sqrt(expected_yMy) * np.sqrt(2 * f) + np.abs(f))
                                self.assertLess(float(np.max(np.abs(np.asarray(fres) - ref) / ref)), 1e-12)
                                n += 1
        self.assertEqual(n, 5 * 2 * 5 * 3)

    def test_it_needs_y_even_with_a_held_r(self):
        """``f`` can come from a held ``r`` with no ``y``; ``<y, M y>`` (``y_norm_sq``) cannot: the engine's
        ``ValueError``."""
        sample = sample_of('apply', self.rng, (), (4,))
        batch = ApplyBatch((), sample, self.data('apply', self.target, sample, ()))
        (f,), held = bfit.fit_variables(self.x.data, batch, ('f',), bfit.Plan())
        (f_held,), _ = bfit.fit_variables(self.x.data, dc.replace(batch, y=None), ('f',), bfit.Plan(), held=held)
        self.assertEqual(float(f_held), float(f))
        with self.assertRaisesRegex(ValueError, "'y_norm_sq' needs the argument y"):
            bfit.fit_variables(self.x.data, dc.replace(batch, y=None), ('f', 'f_resolution'), bfit.Plan(), held=held)


class TestTheDataSums(Base):
    """The data's own sums, ``y_block_norm_sq`` and ``f_resolution``'s ``<y, M y>`` (``y_norm_sq``): engine variables,
    under the engine's rule like every other."""

    def test_a_batch_that_would_be_miscounted_cannot_be_made(self):
        """Ragged: a ``y`` with a ``W`` axis of 1, a jet axis of 1, an edge of 1 (each otherwise counted once per sample,
        slot or entry); a full weight with an edge of 1; a packed ``y``; a block weight of another shape, a ``(d,)``
        table at ``order = (2,)`` where ``d = 3 = n + 1`` (otherwise read per mode over every slot). Packed: that block
        weight, a ``y`` with a ``W`` of 1, a ragged ``y``. (The engine's own refusals: ``tests/test_packing.py``.)"""
        order, W, F = (2,), (4,), (3,)
        xu = ut3.UniformTuckerTensorTrain.from_t3(self.x, N=NPACK, n=4, r=4)
        sample = sample_of('probe', self.rng, order, W)
        y = [self.rng.standard_normal(F + W + (N,)) for N in SHAPE]
        good = ProbeBatch(order, sample, y)
        packed = pack_batch(good, NPACK)
        draw = lambda shape: [self.rng.standard_normal(shape(N)) for N in SHAPE]
        self.assertEqual(len(bfit.fit_variables(self.x.data, good, ('y_block_norm_sq',), bfit.Plan())[0][0]), 3)
        bfit.fit_variables(xu.data, packed, ('y_block_norm_sq',), bfit.Plan())
        cases = (
            ('y with a W of 1', good, dict(y=draw(lambda N: F + (1,) + (N,))), ValueError),
            ('y with a jet axis of 1', good, dict(y=draw(lambda N: (1,) + W + (N,))), ValueError),
            ('y with an edge of 1', good, dict(y=draw(lambda N: F + W + (1,))), ValueError),
            ('a full weight with an edge of 1', good, dict(full_weight=[np.ones(F + (1,))] * 3), ValueError),
            ('a full weight per sample', good, dict(full_weight=draw(lambda N: F + W + (N,))), ValueError),
            ('packed: a full weight per sample', packed, dict(full_weight=packed.y), ValueError),
            ('a (d,) block weight at (2,)', good, dict(block_weight=0.5 + self.rng.random(3)), ValueError),
            ('a packed y in a ragged batch', good, dict(y=packed.y), TypeError),
            ('packed: a (d,) block weight at (2,)', packed, dict(block_weight=0.5 + self.rng.random(3)), ValueError),
            ('packed: a y with a W of 1', packed, dict(y=packed.y[:, :, :1]), ValueError),
            ('a ragged y in a packed batch', packed, dict(y=y), TypeError))
        for label, batch, change, error in cases:
            with self.subTest(case=label):
                with self.assertRaisesRegex(error, r'\b%s\b' % next(iter(change))):
                    dc.replace(batch, **change)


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
        frame, centers = t3_orthogonal_representations(x.data)
        v = t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(x).frame, entrywise=True).coordinates
        xu = ut3.UniformTuckerTensorTrain.from_t3(x, N=NPACK, n=4, r=4)
        want = ('f', 'g', 'JtJp', 'f_resolution')
        for kind in ('probe', 'apply', 'entries'):
            for order in ORDERS[kind]:
                m = len(order)
                axis = m + len(W)                                       # the C axis of each array
                sample = sample_of(kind, self.rng, order, W)
                y = self.data(kind, target, sample, order)              # F+W+C(+(N_i,)): one dataset per element
                weight = of_type(kind, [0.5 + self.rng.random(s) for s in z_shapes(kind, order, (), C)])
                for block in (None, block_of(kind, self.rng, order)):
                    stacked, _ = bfit.fit_variables(frame, batch_of(bfit, kind, order, sample, y, block_weight=block,
                                                                       full_weight=weight), want, bfit.Plan(), coordinates=v,
                                              centers=centers)
                    f_elements = []
                    for c in range(C[0]):
                        with self.subTest(kind=kind, order=order, element=c, blocks=block is not None):
                            b_c = batch_of(bfit, kind, order, sample, element(kind, y, axis, c), block_weight=block,
                                                    full_weight=element(kind, weight, m, c))
                            single, _ = bfit.fit_variables(tree_at(frame, c), b_c, want, bfit.Plan(), coordinates=tree_at(v, c),
                                                     centers=tree_at(centers, c))
                            f_elements.append(float(single[0]))
                            self.assertLess(abs(float(stacked[0][c]) - float(single[0])), 1e-13 * float(single[0]))
                            self.assertLess(relerr(tree_at(stacked[1], c), single[1]), 1e-13)
                            self.assertLess(relerr(tree_at(stacked[2], c), single[2]), 1e-13)
                            self.assertLess(abs(float(stacked[3][c]) - float(single[3])), 1e-13 * float(single[3]))
                            # the other element's data give another f (a mix-up of the elements would show)
                            other = batch_of(bfit, kind, order, sample, element(kind, y, axis, 1 - c),
                                                      block_weight=block,
                                                      full_weight=element(kind, weight, m, 1 - c))
                            (f_other,), _ = bfit.fit_variables(tree_at(frame, c), other, ('f',), bfit.Plan(), centers=tree_at(centers, c))
                            self.assertGreater(abs(float(f_other) - float(single[0])), 1e-3 * float(single[0]))
                    with self.subTest(kind=kind, order=order, layout='uniform', blocks=block is not None):
                        batch = batch_of(bfit, kind, order, sample, y, block_weight=block, full_weight=weight)
                        (f_u, g_u, fres_u), _ = bfit.fit_variables(xu.data, pack_batch(batch, NPACK),
                                                             ('f', 'g', 'f_resolution'), bfit.Plan())
                        (f_r, g_r, fres_r), _ = bfit.fit_variables(x.data, batch, ('f', 'g', 'f_resolution'), bfit.Plan())
                        self.assertLess(relerr(f_u, f_r), 1e-12)
                        self.assertLess(relerr(fres_u, fres_r), 1e-12)
                        for i, (B, G) in enumerate(zip(*g_r)):
                            self.assertLess(relerr(g_u[0][i][..., :B.shape[-2], :B.shape[-1]], B), 1e-12)
                            self.assertLess(relerr(g_u[1][i][..., :G.shape[-3], :G.shape[-2], :G.shape[-1]], G), 1e-12)


class TestUnbiasedOverEverySubset(Base):

    def test_with_a_full_weight(self):
        """``W = (2, 3)``, a full weight per slot and coordinate, ``y`` constant over ``W`` or
        full, with no block weight and with a block weight per slot: over every subset of two of the six samples
        (``take``), the mean of the drawn ``f`` and ``g`` is the full batch's, and the full ``f`` is the dense misfit
        (``weighted_residual_two``) while ``<g, p>`` is its central difference along a direction ``p`` in one Tucker
        core (exact: the misfit is quadratic along it). At the corewise point, whose ``g`` is the gradient in the
        cores. K1 part 4: the ``y`` constant over ``W`` is written out (the values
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
                w = of_type(kind, [0.5 + self.rng.random(s) for s in z_shapes(kind, order, (), ())])
                z_target = self.data(kind, self.target, sample, order)
                ys = {'y full': z_target,
                      'y constant over W': of_type(kind, written_out(patterned(
                          self.rng, full, [[True] * m + [False] * n_w + [True] * (kind == 'probe') for _ in full]),
                          full))}
                X = self.x.to_dense()
                block = block_of(kind, self.rng, order)
                misfit = lambda X, y, b: 0.5 * dense_oracle.sumsq(dense_oracle.weighted_residual_two(
                    kind, dense_oracle.S_taylor(kind, X, dense_sample, order), y, b,
                    over_the_samples(kind, w, m, n_w)))
                for (label, y), b in itertools.product(ys.items(), (None, block)):
                    with self.subTest(kind=kind, order=order, y=label, blocks=b is not None):
                        batch = batch_of(bfit, kind, order, sample, y, block_weight=b, full_weight=w)
                        (f, g), _ = bfit.fit_variables(self.x.data, batch, ('f', 'g'), bfit.Plan())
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
                        fs, gs, gamma = [], [], math.prod(W) / 2            # the draw's scale, n / b
                        for subset in itertools.combinations(range(math.prod(W)), 2):
                            (fb, gb), _ = bfit.fit_variables(self.x.data, batch.take(np.array(subset)), ('f', 'g'), bfit.Plan())
                            fs.append(gamma * float(fb))
                            gs.append([gamma * a for a in leaves(gb)])
                        self.assertEqual(len(fs), 15)
                        self.assertLess(abs(np.mean(fs) - float(f)) / float(f), 1e-13)
                        mean_g = [np.mean([g_[k] for g_ in gs], axis=0) for k in range(len(gs[0]))]
                        self.assertLess(relerr(mean_g, leaves(g)), 1e-13)


if __name__ == '__main__':
    unittest.main()
