# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""``backend.sampling.sampling_variables`` on the uniform layout: supercores, masks, packed samples.

1. **Equivalence** (`TestEquivalence`): every name of a uniform call, element ``(k, c)`` by element and site by site,
   against the ragged engine on that element's ragged frame, directions, sample and data, on a covering design: the
   nine stack configurations (``_CONFIGS`` of the uniform tests: no stack, ``C``, ``K``, ``K + C``, forced-larger
   padding, forced padding with ``C``, ``C = (2, 3)``, ``K = (2, 3)``; and ranks varying across ``C``) with the four jet
   cases (``()``, a line at ``(2,)``, ``(1, 1)``, modes of different input jet sizes at ``(1, 2)``) once each for probe
   and apply, entries on every configuration at ``()``, the call type alternating; every input carries garbage in every
   masked slot (the padding of every core, of ``V``, ``H``, ``Vc``, ``D_dot``, ``L_dot``, of the mode axis ``N`` of the
   sample and of ``y``); and every output's padding is exactly zero, the real block read off the RAGGED result's shape
   (non-circular). Plus the maximal case per kind, with ``sum_over_samples=False`` on one.
2. **The packed jet zeros are data** (`TestPackedJets`): a nonzero written into a jet slot that packing filled changes
   the result as the ragged call with that slot added to the input jet; ``pack_vectors`` with ``len_P``.
3. **Held variables** (`TestHeld`): held variables with garbage padding give the clean result (``f`` included), finite
   garbage and ``inf``, ``-inf`` and ``nan``.
4. **The index** (`TestTheIndex`): a numpy index out of ``[-N_i, N_i)`` raises as on ragged; a negative one counts
   from ``N_i``; entries' one-hot ``'w'`` has the padded length.
5. **``Kp`` at TT slack** (`TestKpAtTTSlack`): a frame whose masks are a strict subset of its point's; garbage in the
   directions' padding leaves the real blocks alone, and with the directions' mask removed the test turns red (a
   permanent negative control); likewise the exit mask.
6. **The stack check's uniform branch** (`TestTheUniformStackCheck`): a wrong ``d``, a wrong ``N``, a size-1 ``C`` on
   one supercore, each alone.
7. **Junk is never read** (`TestJunkIsNeverRead`): ``+inf``, ``-inf`` and ``nan`` in the padding of each input alone,
   and of every input at once, give every output bitwise the call with zero padding; the covering design of 1 runs
   with that junk too (and, in the slow tier, with ``0``, ``1e3``, ``inf`` and ``nan`` each alone).
8. **The cast** (`TestTheCast`): a float64 ``1e200`` in the padding of the data of a float32 frame is never cast.
9. **The dense reference** (`TestAgainstTheDenseReference`): the packed data-space steps against
   ``sampling_definitions``, which shares no code with the engine.
10. **The carried cases** (`TestTheCarriedCases`, K7): a frame padded to unequal left and right TT widths against
    ragged, every name that reads the right store or ``H``; the one-hot ``'w'``'s dtype; 0/1 float masks bitwise the
    boolean ones; an entries index at ``W = (0,)``.

numpy only; the jit and sharding cases are in ``test_dispatch.py`` and ``test_contractions_sharding.py``.
"""
import itertools
import math
import os
import sys
import unittest
import unittest.mock
import warnings

import numpy as np

import t3toolbox.backend.sampling.jets as jets
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.sampling.sampling_variables as sv
import t3toolbox.backend.algebra.ut3_operations as ut3_operations
import t3toolbox.backend.reference.sampling_definitions as dense
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.backend.algebra.ut3_conversions as ut3_conversions
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.manifold as t3m
import t3toolbox.uniform_tucker_tensor_train as ut3
from t3toolbox.backend.base.common import prefix_mask

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_sampling_definitions as defs

TOL = 1e-12
GARBAGE = 1e3
SLOW = os.environ.get('T3TOOLBOX_SLOW_TESTS')
D_SITES = 3
N, nD, nU, rL, rR = (4, 5, 3), (2, 3, 2), (3, 2, 3), (2, 2, 3, 2), (1, 3, 2, 3)     # tails at both ends of L
SMALLER = dict(nD=(1, 2, 2), nU=(2, 2, 1), rL=(2, 1, 2, 2), rR=(1, 2, 2, 3))          # another element's ranks
CONFIGS = (((), (), False, False), ((2,), (), False, False), ((), (3,), False, False), ((2,), (3,), False, False),
           ((), (), True, False), ((2,), (), True, False), ((2, 3), (), False, False), ((), (2, 3), False, False),
           ((3,), (), False, True))                                                 # (C, K, force_pad, varying)
JET_CASES = (((), None), ((2,), (2,)), ((1, 1), (2, 2)), ((1, 2), ((3, 2), (1, 1), (2, 3))))   # (order, F_in)
BLOCKS = ('V_tilde', 'H_tilde', 'V_tilde_dot', 'H_tilde_dot')
BLOCK_PAIRS = {'g': ('V_tilde', 'H_tilde'), 'JtJp': ('V_tilde', 'H_tilde'), 'Kp': ('V_tilde_dot', 'H_tilde_dot')}


def junk_like(junk, rng, shape):
    """Junk for padded slots: ``'finite'`` (``GARBAGE`` times a normal draw), ``'hostile'`` (``+inf``, ``-inf`` and
    ``nan`` in different slots, by the size and sign of a normal draw), or one number everywhere. The draw is made in
    every case, so the stream after it does not depend on the junk: two cases of one seed differ only in their
    padding."""
    z = rng.standard_normal(shape)
    if isinstance(junk, str) and junk == 'finite':
        return GARBAGE * z
    if isinstance(junk, str) and junk == 'hostile':
        return np.where(z > 0.5, np.inf, np.where(z < -0.5, -np.inf, np.nan))
    return np.full(shape, float(junk))


def ranks_of(c, varying):
    """The ranks of frame element ``c`` (the second and later elements of a varying stack have smaller ones)."""
    if varying and any(c):
        return SMALLER['nD'], SMALLER['nU'], SMALLER['rL'], SMALLER['rR']
    return nD, nU, rL, rR


def core_shapes(ranks):
    """The ragged core shapes of a frame with these ranks, and of its two forms of a direction."""
    n_D, n_U, r_L, r_R = ranks
    d = D_SITES
    return dict(D=[(n_D[i], N[i]) for i in range(d)], U=[(r_L[i], n_U[i], r_R[i + 1]) for i in range(d)],
                L=[(r_L[i], n_D[i], r_L[i + 1]) for i in range(d)], R=[(r_R[i], n_D[i], r_R[i + 1]) for i in range(d)],
                V=[(n_U[i], N[i]) for i in range(d)], H=[(r_L[i], n_D[i], r_R[i + 1]) for i in range(d)],
                D_dot=[(n_D[i], N[i]) for i in range(d)], L_dot=[(r_L[i], n_D[i], r_L[i + 1]) for i in range(d)],
                Vc=[(n_U[i], N[i]) for i in range(d)])


class UniformCase:
    """A uniform call and, per element ``(k, c)``, its ragged twin: random cores of each element's ranks, padded (tight,
    or one more on every axis), the padding filled with garbage: ``junk`` (``junk_like``) in the inputs ``junk_in``
    (their names: ``'D'``, ``'U'``, ``'L'``, ``'R'``, ``'Vc'``, ``'V'``, ``'H'``, ``'D_dot'``, ``'L_dot'``, ``'w'``,
    ``'y'``, ``'full_weight'``; None: all), zero in the others."""

    def __init__(self, kind, C, K, force_pad, varying, order, F_in, call, W=(3,), seed=0, junk='hostile', junk_in=None):
        rng = np.random.default_rng(seed)
        self.junk, self.junk_in = junk, junk_in
        self.kind, self.C, self.K, self.order, self.call, self.W = kind, C, K, order, call, W
        self.m, self.box = len(order), tuple(n + 1 for n in order)
        d = D_SITES
        self.elements = tuple(np.ndindex(*C)) or ((),)
        self.directions_k = tuple(np.ndindex(*K)) or ((),)
        extra = 1 if force_pad else 0
        pads = dict(D=(max(nD) + extra, max(N) + extra), U=(max(rL) + extra, max(nU) + extra, max(rR) + extra),
                    L=(max(rL) + extra, max(nD) + extra, max(rL) + extra),
                    R=(max(rR) + extra, max(nD) + extra, max(rR) + extra))
        pads.update(V=(pads['U'][1], pads['D'][1]), H=(pads['L'][0], pads['D'][0], pads['R'][0]), D_dot=pads['D'],
                    L_dot=pads['L'], Vc=(pads['U'][1], pads['D'][1]))
        self.Np = pads['D'][1]
        # the ragged cores of every element, and the supercores with garbage in their padding
        self.ragged = {}
        for c in self.elements:
            shapes = core_shapes(ranks_of(c, varying))
            self.ragged[c] = {name: [rng.standard_normal(s) for s in shapes[name]]
                              for name in ('D', 'U', 'L', 'R', 'Vc')}
            for k in self.directions_k:
                self.ragged[k, c] = {name: [rng.standard_normal(s) for s in shapes[name]]
                                     for name in ('V', 'H', 'D_dot', 'L_dot')}
        self.supercores = {}
        for name in ('D', 'U', 'L', 'R', 'Vc'):
            self.supercores[name] = self.packed(lambda k, c: self.ragged[c][name], pads[name], (), rng, name)
        for name in ('V', 'H', 'D_dot', 'L_dot'):
            self.supercores[name] = self.packed(lambda k, c: self.ragged[k, c][name], pads[name], K, rng, name)
        # the masks, from the ragged ranks
        def family(size_of, length, pad):
            ranks = np.zeros((length,) + C, dtype=int)
            for c in self.elements:
                ranks[(slice(None),) + c] = size_of(ranks_of(c, varying))
            return prefix_mask(ranks, pad)
        self.masks = (family(lambda r: r[0], d, pads['D'][0]), family(lambda r: r[1], d, pads['U'][1]),
                      family(lambda r: r[2], d + 1, pads['L'][0]), family(lambda r: r[3], d + 1, pads['R'][0]))
        # the sample, the data and the weight; y and the weight of the type of z, one per entry and per element of
        # the stack C (the data-metric rule): each element's ragged twin gets its own slice
        if kind == 'entries':
            self.index = np.stack([rng.integers(-N[i], N[i], size=W) for i in range(d)])
            self.ragged_sample, self.sample = tuple(self.index), self.index
            self.y, self.weight = rng.standard_normal(W + C), 0.5 + rng.random(W + C)
            self.ragged_weight = self.weight
        else:
            sizes = [(F_in if F_in is None or isinstance(F_in[0], int) else F_in[i]) or () for i in range(d)]
            self.ragged_sample = [rng.standard_normal(tuple(sizes[i]) + W + (N[i],)) for i in range(d)]
            packed = np.asarray(packing.pack_vectors(self.ragged_sample, self.Np, len_P=self.m))
            garbage = self.junk_for('w', rng, packed.shape)
            garbage[..., :min(N)] = 0.0
            for i in range(d):
                packed[i, ..., N[i]:] = garbage[i, ..., N[i]:]                    # the mode padding only
            self.sample = packed
            if kind == 'probe':                         # packed, finite garbage in the mode padding of both
                self.ragged_y = [rng.standard_normal(self.box + W + C + (N[i],)) for i in range(d)]
                self.ragged_weight = [0.5 + rng.random(self.box + W + C + (N[i],)) for i in range(d)]
                self.y, self.weight = (self.garbage_padded(ragged, rng, name)
                                       for name, ragged in (('y', self.ragged_y), ('full_weight', self.ragged_weight)))
            else:
                self.ragged_y = self.y = rng.standard_normal(self.box + W + C)
                self.ragged_weight = self.weight = 0.5 + rng.random(self.box + W + C)
        if kind == 'entries':
            self.ragged_y = self.y
        # the block weight (K1): one number per block, the same object on both layouts (it has no edge, no padding);
        # drawn last, so that the draws before it are those of M2's cases
        self.block_weight = 0.5 + rng.random(((d,) if kind == 'probe' else ()) + self.box)

    def junk_for(self, name, rng, shape):
        """The junk of the input ``name``: the case's, or zero if it is not among ``junk_in``."""
        return junk_like(self.junk if self.junk_in is None or name in self.junk_in else 0.0, rng, shape)

    def garbage_padded(self, ragged, rng, name='y'):
        """A probe data-space object packed to ``Np``, garbage in the mode padding (selected away by the engine)."""
        packed = np.asarray(packing.pack_vectors(ragged, self.Np))
        for i in range(D_SITES):
            packed[i, ..., N[i]:] = self.junk_for(name, rng, packed[i, ..., N[i]:].shape)
        return packed

    def at_element(self, value, c):
        """Element ``c`` of a data-space object of the type of ``z``: its ``C`` axes (after ``F + W``) taken."""
        where = (slice(None),) * (self.m + len(self.W)) + tuple(c)
        if self.kind == 'probe':
            return [v[where] for v in value]
        return value[(slice(None),) * len(self.W) + tuple(c)] if self.kind == 'entries' else value[where]

    def packed(self, ragged_of, pad, K, rng, name=None):
        """A supercore ``(d,) + K + C + pad`` of the ragged cores, garbage in every slot they do not fill."""
        out = self.junk_for(name, rng, (D_SITES,) + K + self.C + pad)
        for k in (tuple(np.ndindex(*K)) or ((),)):
            for c in self.elements:
                for i, core in enumerate(ragged_of(k, c)):
                    out[(i,) + k + c + tuple(slice(0, s) for s in core.shape)] = core
        return out

    @property
    def frame(self):
        s = self.supercores
        if self.call == '_manifold':
            return (s['D'], s['U'], s['L'], s['R'], N, self.masks)
        return (s['D'], s['L'], N, (self.masks[0], self.masks[2]))

    def ragged_frame(self, c):
        r = self.ragged[c]
        return (r['D'], r['U'], r['L'], r['R']) if self.call == '_manifold' else (r['D'], r['L'])

    def arguments(self):
        s = self.supercores
        arguments = dict(order=self.order, y=self.y, block_weight=self.block_weight, full_weight=self.weight,
                         core_directions=(s['D_dot'], s['L_dot']))
        if self.call == '_manifold':
            arguments.update(variations=(s['V'], s['H']), Vc=s['Vc'])
        return arguments

    def ragged_arguments(self, k, c):
        r = self.ragged[k, c]
        arguments = dict(order=self.order, y=self.at_element(self.ragged_y, c), block_weight=self.block_weight,
                         full_weight=self.at_element(self.ragged_weight, c), core_directions=(r['D_dot'], r['L_dot']))
        if self.call == '_manifold':
            arguments.update(variations=(r['V'], r['H']), Vc=self.ragged[c]['Vc'])
        return arguments

    def names(self):
        return tuple(sv._names(self.kind, self.call))      # 'w' included: for probe and apply, the echo of the sample

    def with_K(self):
        return {rule.name for rule in sv._GRAPHS[self.kind, self.call] if rule.carries_K}


def check_real_and_zero(test, uniform, ragged, label):
    """``uniform`` (padded) has ``ragged`` in its leading block, read off ``ragged``'s shape, and exactly zero
    elsewhere."""
    uniform = np.asarray(uniform)
    ragged = np.asarray(ragged)
    test.assertEqual(uniform.ndim, ragged.ndim, label)
    real = tuple(slice(0, s) for s in ragged.shape)
    test.assertLessEqual(defs.relative_error(uniform[real], ragged), TOL, label)
    rest = uniform.copy()
    rest[real] = 0.0
    test.assertEqual(float(np.abs(rest).max(initial=0.0)), 0.0, label + ': the padding is not zero')


def compare(test, case, name, value, ragged_by_element, keep_W=False):
    """Compare a uniform output with the ragged ones, element by element and site by site."""
    with_K = case.with_K()
    lead_P = case.m
    if name == 'w':                                 # the sample as read (its jet slots a prefix, zero after them:
                                                    # data) or entries' one-hot vectors: (d,) + [F_in] + W + (N,)
        for i, want in enumerate(next(iter(ragged_by_element.values()))):
            check_real_and_zero(test, np.asarray(value)[i], want, 'w %d' % i)
        return
    for (k, c), ragged in ragged_by_element.items():
        k_ = k if name in with_K else ()
        label = '%s k=%r c=%r' % (name, k, c)
        lead = (slice(None),) + ((slice(None),) * len(case.W) if keep_W else ())   # a block: (d,) + [W] + [K] + C
        if name in BLOCK_PAIRS:
            for family, (got, want) in enumerate(zip(value, ragged)):
                block = np.asarray(got)[lead + k_ + c]
                for i in range(D_SITES):
                    check_real_and_zero(test, block[i], want[i], label + ' family %d site %d' % (family, i))
        elif name in BLOCKS:
            block = np.asarray(value)[lead + k_ + c]
            for i in range(D_SITES):
                check_real_and_zero(test, block[i], ragged[i], label + ' site %d' % i)
        elif name in ('f',):
            test.assertLessEqual(defs.relative_error(np.asarray(value)[c], ragged), TOL, label)
        elif name == 'Jp_norm_sq':
            test.assertLessEqual(defs.relative_error(np.asarray(value)[k + c], ragged), TOL, label)
        elif name == 'r_block_sumsq':
            continue                                # a sum over C: below
        elif isinstance(ragged, tuple):             # an indexed variable: (lead,) + P + W + [K] + C + (size,)
            array = np.asarray(value)
            taken = array[(slice(None),) * (1 + lead_P + len(case.W)) + k_ + c]
            for i in range(len(ragged)):
                check_real_and_zero(test, taken[i], ragged[i], label + ' index %d' % i)
        else:                                       # the apply and entries kinds' one array: P + W + [K] + C
            array = np.asarray(value)
            taken = array[(slice(None),) * (lead_P + len(case.W)) + k_ + c]
            test.assertLessEqual(defs.relative_error(taken, ragged), TOL, label)
    if name == 'r_block_sumsq':
        k0 = next(iter(ragged_by_element))[0]
        expected = sum(ragged_by_element[k0, c] for c in case.elements)
        test.assertLessEqual(defs.relative_error(value, expected), TOL, name)


def run_and_compare(test, case, sum_over_samples=True):
    names = case.names()
    got = dict(zip(names, sv.sampling_variables(case.kind, case.frame, case.sample, names,
                                                sum_over_samples=sum_over_samples, **case.arguments())))
    ragged = {}
    for k in case.directions_k:
        for c in case.elements:
            ragged[k, c] = dict(zip(names, sv.sampling_variables(case.kind, case.ragged_frame(c), case.ragged_sample,
                                                                 names, sum_over_samples=sum_over_samples,
                                                                 **case.ragged_arguments(k, c))))
    for name in names:
        junk = {} if isinstance(case.junk, str) and case.junk == 'finite' else {'junk': repr(case.junk)}
        with test.subTest(kind=case.kind, call=case.call, C=repr(case.C), K=repr(case.K), order=repr(case.order),
                          W=repr(case.W), name=name, **junk):
            compare(test, case, name, got[name], {key: value[name] for key, value in ragged.items()},
                    keep_W=not sum_over_samples)


def covering_cases(junk='finite'):
    cases = []
    for kind in ('probe', 'apply'):
        for (s, config), (j, (order, F_in)) in itertools.product(enumerate(CONFIGS), enumerate(JET_CASES)):
            call = '_manifold' if (s + j) % 2 == 0 else '_corewise'
            cases.append(UniformCase(kind, *config, order, F_in, call, seed=100 * s + 10 * j, junk=junk))
    for s, config in enumerate(CONFIGS):
        cases.append(UniformCase('entries', *config, (), None, '_manifold' if s % 2 == 0 else '_corewise', seed=7 + s,
                                 junk=junk))
    return cases


class TestEquivalence(unittest.TestCase):

    def test_the_covering_design(self):
        cases = covering_cases()
        self.assertEqual(len(cases), 81)
        for case in cases:
            run_and_compare(self, case)

    def test_the_covering_design_with_hostile_junk(self):
        """The covering design with ``+inf``, ``-inf`` and ``nan`` in different padded slots of every input of each
        call: the engine selects the padding away, so every real block is the ragged one and every padded slot of
        every output is exactly zero (a non-finite real block fails the tolerance)."""
        for case in covering_cases(junk='hostile'):
            run_and_compare(self, case)

    @unittest.skipUnless(SLOW, 'the junk matrix value by value: set T3TOOLBOX_SLOW_TESTS=1 (required at release)')
    def test_the_covering_design_value_by_value(self):
        """The covering design with one junk value in every padded slot of every input: ``0``, ``1e3``, ``inf``,
        ``nan``, each alone, so that a failure is told by value."""
        for junk in (0.0, 1e3, np.inf, np.nan):
            for case in covering_cases(junk=junk):
                run_and_compare(self, case)

    def test_the_maximal_case_of_each_kind(self):
        """Forced padding, ranks varying across ``C = (2, 3)``... as far as the generator varies them (every element
        but the first smaller), ``K = (2, 3)``, ``W = (2, 2)``, two jet axes; unsummed on the apply kind."""
        for kind, order, F_in in (('probe', (1, 1), (2, 2)), ('apply', (1, 1), (2, 2)), ('entries', (), None)):
            case = UniformCase(kind, (2, 3), (2, 3), True, True, order, F_in, '_manifold', W=(2, 2), seed=99)
            run_and_compare(self, case, sum_over_samples=kind != 'apply')


class TestPackedJets(unittest.TestCase):

    def test_a_packing_zero_is_a_coefficient(self):
        """At ``(1, 2)`` with modes of input jet sizes ``(3, 2)``, ``(1, 1)``, ``(2, 3)``: writing ``s`` into the slot
        ``(1, 1)`` of mode 1, which packing filled with zero, gives the ragged call whose mode 1 has that slot."""
        case = UniformCase('probe', (), (), False, False, (1, 2), ((3, 2), (1, 1), (2, 3)), '_manifold', seed=5)
        sample = case.sample.copy()
        rng = np.random.default_rng(6)
        slot = rng.standard_normal(sample[1, 1, 1].shape)
        sample[1, 1, 1] = slot
        names = ('z', 'g')
        got = sv.sampling_variables('probe', case.frame, sample, names, **case.arguments())
        w1 = np.zeros((2, 2) + case.W + (N[1],))
        w1[0, 0] = case.ragged_sample[1][0, 0]
        w1[1, 1] = slot[..., :N[1]]
        ragged_sample = [case.ragged_sample[0], w1, case.ragged_sample[2]]
        want = sv.sampling_variables('probe', case.ragged_frame(()), ragged_sample, names,
                                     **case.ragged_arguments((), ()))
        compare(self, case, 'z', got[0], {((), ()): want[0]})
        compare(self, case, 'g', got[1], {((), ()): want[1]})
        unchanged = sv.sampling_variables('probe', case.frame, case.sample, ('z',), **case.arguments())[0]
        self.assertGreater(defs.relative_error(np.asarray(got[0]), np.asarray(unchanged)), 1e-3)

    def test_a_ragged_sample_is_refused_naming_the_packer(self):
        """A uniform call given the ragged input jets of modes of different jet sizes is refused (the engine converts
        no form), naming the packer with the frame's width and the jet shape; that packer, run, gives per element the
        ragged engine's values (zero coefficients on the jet axes, zero mode padding)."""
        case = UniformCase('probe', (2,), (), True, False, (1, 2), ((3, 2), (1, 1), (2, 3)), '_corewise', seed=9)
        names = ('z', 'g', 'xi')
        with self.assertRaisesRegex(TypeError, r'^sampling_variables: on a uniform frame the input jets are one packed '
                                               r'array, \(d,\)\+F_in\+W\+\(N,\); got a list \(ragged\); pack them '
                                               r'once with packing\.pack_vectors\(ww, N=%d, len_P=2\)$' % case.Np):
            sv.sampling_variables('probe', case.frame, list(case.ragged_sample), names, **case.arguments())
        packed = packing.pack_vectors(case.ragged_sample, N=case.Np, len_P=2)                       # the fix, run
        got = sv.sampling_variables('probe', case.frame, packed, names, **case.arguments())
        for name, value in zip(names, got):
            want = {(k, c): sv.sampling_variables('probe', case.ragged_frame(c), case.ragged_sample, (name,),
                                                  **case.ragged_arguments(k, c))[0]
                    for k in case.directions_k for c in case.elements}
            compare(self, case, name, value, want)

    def test_pack_vectors_with_jet_axes(self):
        rng = np.random.default_rng(8)
        modes = [rng.standard_normal((3, 2, 4, 5)), rng.standard_normal((1, 1, 4, 3)),
                 rng.standard_normal((2, 3, 4, 2))]
        packed = packing.pack_vectors(modes, len_P=2)
        self.assertEqual(packed.shape, (3, 3, 3, 4, 5))
        for i, v in enumerate(modes):
            real = (i,) + tuple(slice(0, s) for s in v.shape)
            self.assertTrue(np.array_equal(packed[real], v))
            rest = packed[i].copy()
            rest[tuple(slice(0, s) for s in v.shape)] = 0.0
            self.assertFalse(rest.any())
        old = [rng.standard_normal((4, 5)), rng.standard_normal((4, 3))]
        self.assertTrue(np.array_equal(packing.pack_vectors(old), packing.pack_vectors(old, len_P=0)))
        for len_P in (0, 1):
            with self.subTest(len_P=len_P):
                with self.assertRaisesRegex(ValueError, 'every vector must have the stack shape of the first'):
                    packing.pack_vectors([np.ones((2, 4, 5)), np.ones((2, 3, 3))], len_P=len_P)


class TestHeld(unittest.TestCase):

    def test_held_variables_with_garbage_padding(self):
        """Held ``mu``, ``r`` and ``z`` with garbage in their padding give the clean outputs, ``f`` included."""
        self.check_held('finite')

    def test_held_variables_with_hostile_padding(self):
        """Held ``mu``, ``r`` and ``z``, each alone, with ``+inf``, ``-inf`` and ``nan`` in their padding: the clean
        outputs (a held variable's selection, the only one that reaches its junk)."""
        self.check_held('hostile')

    def check_held(self, junk):
        case = UniformCase('probe', (2,), (), True, False, (2,), (2,), '_manifold', seed=12)
        names = ('f', 'g', 'z')
        clean = sv.sampling_variables('probe', case.frame, case.sample, names, **case.arguments())
        mu, r, z = sv.sampling_variables('probe', case.frame, case.sample, ('mu', 'r', 'z'), **case.arguments())
        rng = np.random.default_rng(13)

        def dirty(array, real_sizes):               # garbage beyond each index's real size on the last axis
            array = np.array(array)
            for i, size in enumerate(real_sizes):
                array[i, ..., size:] = junk_like(junk, rng, array[i, ..., size:].shape)
            return array
        for held in (sv.HeldVariables(mu=dirty(mu, rL)), sv.HeldVariables(r=dirty(r, N)),
                     sv.HeldVariables(z=dirty(z, N))):
            got = sv.sampling_variables('probe', case.frame, case.sample, names, held=held, **case.arguments())
            with self.subTest(held=held.keys()[0]):
                for a, b in zip(defs_arrays(got), defs_arrays(clean)):
                    self.assertLessEqual(defs.relative_error(a, b), TOL)


def defs_arrays(value):
    if isinstance(value, (tuple, list)):
        return [array for item in value for array in defs_arrays(item)]
    return [np.asarray(value)]


class TestTheIndex(unittest.TestCase):

    def test_out_of_range_raises_as_on_ragged(self):
        case = UniformCase('entries', (), (), True, False, (), None, '_manifold', seed=14)
        for bad in (N[1], -N[1] - 1):
            index = case.index.copy()
            index[1, 0] = bad
            with self.subTest(index=bad):
                with self.assertRaises(IndexError):
                    sv.sampling_variables('entries', case.ragged_frame(()), tuple(index), ('z',))
                with self.assertRaisesRegex(IndexError, 'out of range for mode 1 of size %d' % N[1]):
                    sv.sampling_variables('entries', case.frame, index, ('z',))

    def test_the_index_has_one_row_per_mode_on_both_layouts(self):
        """A leading 1 would broadcast to every mode on uniform (``T[i, i, i]``), a leading 4 be silently cut on
        ragged: the length ``d`` is checked on both layouts."""
        case = UniformCase('entries', (), (), True, False, (), None, '_manifold', seed=18)
        for rows in (1, 2, 4):
            index = np.resize(case.index, (rows,) + case.index.shape[1:])
            for layout, frame in (('ragged', case.ragged_frame(())), ('uniform', case.frame)):
                with self.subTest(rows=rows, layout=layout):
                    if layout == 'ragged':                  # one array is refused; its members, by their count
                        with self.assertRaisesRegex(TypeError, r'on a ragged frame the entries index is a tuple or a '
                                                               r'list of 3 integer arrays'):
                            sv.sampling_variables('entries', frame, index, ('z',))
                        with self.assertRaisesRegex(ValueError, r'the entries index has one member per mode, d = 3; '
                                                                r'got %d' % rows):
                            sv.sampling_variables('entries', frame, tuple(index), ('z',))
                    else:
                        with self.assertRaisesRegex(ValueError, r'one row per mode, shape \(d,\) \+ W with d = 3'):
                            sv.sampling_variables('entries', frame, index, ('z',))

    def test_one_hot_w_has_the_padded_length(self):
        case = UniformCase('entries', (), (), True, False, (), None, '_corewise', seed=15)
        (w,) = sv.sampling_variables('entries', case.frame, case.index, ('w',))
        self.assertIsInstance(w, np.ndarray)                                # packed, not a tuple of d vectors
        self.assertEqual(np.shape(w), (D_SITES,) + case.W + (case.Np,))
        expected = jets.index_to_one_hot(tuple(case.index), N)
        for i in range(D_SITES):
            check_real_and_zero(self, w[i], expected[i], 'w %d' % i)


class TestKpAtTTSlack(unittest.TestCase):
    """At TT slack the frame's ``D`` and ``L`` masks are a strict subset of its point's, so a direction from the point
    has values in slots that are padding for the frame (here: garbage, which includes them). The directions take the
    FRAME's masks: then ``Kp`` and the dot variables it reads equal ragged, with zero padding. The masks are layered
    (every input masked on entry, every output on exit; the real blocks are right as long as every OTHER operand is
    masked), so each permanent negative control removes one entry family AND the exit mask: without the directions'
    masks the frame's padding of ``mu_dot`` is not zero; without the sample's mask on ``N``, that of ``Kp``. The
    controls keep finite junk (each builds its own case with ``junk='finite'``; the check takes the hostile default):
    with ``inf`` or ``nan`` there a missing entry selection would fail on the junk itself, not on the padding it
    leaves, so the controls would test nothing of the layering."""

    NAMES = ('Kp', 'mu_dot', 'nu_L_tilde_dot')
    KIND, ORDER, F_IN = 'probe', (2,), (2,)                     # the kind, its jet shape, its input jets' jet sizes

    def setUp(self):
        self.case = UniformCase(self.KIND, (2,), (), True, True, self.ORDER, self.F_IN, '_manifold', seed=16)

    def check(self):
        got = sv.sampling_variables(self.KIND, self.case.frame, self.case.sample, self.NAMES, **self.case.arguments())
        for name, value in zip(self.NAMES, got):
            ragged = {((), c): sv.sampling_variables(self.KIND, self.case.ragged_frame(c), self.case.ragged_sample,
                                                     (name,), **self.case.ragged_arguments((), c))[0]
                      for c in self.case.elements}
            compare(self, self.case, name, value, ragged)

    def test_the_directions_take_the_frames_masks(self):
        self.check()

    def test_without_the_directions_and_exit_masks_the_padding_is_not_zero(self):
        """The directions' masks are the first layer: with them alone (no exit mask) everything is right; without them
        and without the exit mask, the directions' values in the frame's padding reach the padding of ``mu_dot``."""
        self.case = UniformCase(self.KIND, (2,), (), True, True, self.ORDER, self.F_IN, '_manifold', seed=16,
                                junk='finite')                      # a negative control: finite junk (K5 F8)
        identity = lambda name, value, setting: value
        with unittest.mock.patch.object(sv, '_mask_variable', identity):
            self.check()                                                    # the entry masks alone suffice
            table = dict(sv._UNIFORM_MASKS, D_dot=(), L_dot=())
            with unittest.mock.patch.object(sv, '_UNIFORM_MASKS', table):
                with self.assertRaisesRegex(AssertionError, 'the padding is not zero'):
                    self.check()

    def test_without_the_sample_and_exit_masks_the_padding_is_not_zero(self):
        """The masks are layered: the exit mask is the second layer behind the sample's mask on ``N`` (with the sample
        masked, the ``V`` readouts' padded columns are already zero). Without both, the garbage in the sample's mode
        padding reaches the padding of ``Kp``."""
        self.case = UniformCase(self.KIND, (2,), (), True, True, self.ORDER, self.F_IN, '_manifold', seed=16,
                                junk='finite')                      # a negative control: finite junk (K5 F8)
        table = dict(sv._UNIFORM_MASKS, w=())
        with unittest.mock.patch.object(sv, '_UNIFORM_MASKS', table):
            self.check()                                                    # the exit mask alone suffices
            with unittest.mock.patch.object(sv, '_mask_variable', lambda name, value, setting: value):
                with self.assertRaisesRegex(AssertionError, 'the padding is not zero'):
                    self.check()


class TestKpAtTTSlackApply(TestKpAtTTSlack):
    """``TestKpAtTTSlack`` at the apply kind (decision 11): the same point, directions and jet shape ``(2,)``, the same
    check and the same two controls, each of which bites."""

    KIND, ORDER, F_IN = 'apply', (2,), (2,)


class TestKpAtTTSlackEntries(TestKpAtTTSlack):
    """``TestKpAtTTSlack`` at the entries kind (decision 11): the check and the first control (without the directions'
    masks and the exit mask the padding is not zero). The second control has no subject here: the entries index has no
    edge, so the engine holds no sample mask on ``N`` to remove (removed with the exit mask, the check still passes:
    measured), and the test is not run."""

    KIND, ORDER, F_IN = 'entries', (), None
    test_without_the_sample_and_exit_masks_the_padding_is_not_zero = None        # not a test: nothing to remove


INPUTS = {'_manifold': ('D', 'U', 'L', 'R', 'Vc', 'V', 'H', 'D_dot', 'L_dot'),
          '_corewise': ('D', 'L', 'D_dot', 'L_dot')}


def inputs_of(kind, call):
    """The inputs of a call that have padding: the stores, ``Vc`` and the directions; the sample of probe and apply;
    probe's ``y`` and full weight (apply's and entries' data and the entries index have no edge)."""
    return INPUTS[call] + (('w',) if kind != 'entries' else ()) + (('y', 'full_weight') if kind == 'probe' else ())


class TestJunkIsNeverRead(unittest.TestCase):
    """The selection's property: it never computes on a padded slot, so ``+inf``, ``-inf`` and ``nan`` in the padding
    give every output BITWISE the call with zero in every padded slot (two cases of one seed, which differ only in
    their padding, in arrays of one layout). **Each input alone**, every other input's padding zero: a missing
    selection of that input is then the only way its junk reaches an output (with junk everywhere, the Tucker
    supercore's selection on ``N`` hides a missing one of the sample's, and every input's hides the others'). Then
    every input at once, over the stack configurations."""

    def outputs(self, case):
        return sv.sampling_variables(case.kind, case.frame, case.sample, case.names(), **case.arguments())

    def assert_bitwise(self, got, clean):
        for a, b in zip(defs_arrays(got), defs_arrays(clean)):
            self.assertTrue(np.isfinite(a).all(), 'an output is not finite')
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype))
            self.assertEqual(a.tobytes(), b.tobytes(), 'an output is not bitwise the zero-padded call')

    def test_each_input_alone(self):
        for kind, call in itertools.product(('probe', 'apply', 'entries'), ('_manifold', '_corewise')):
            order, F_in = ((), None) if kind == 'entries' else ((2,), (2,))
            spec = (kind, (2,), (2,), True, False, order, F_in, call)
            clean = self.outputs(UniformCase(*spec, seed=21, junk=0.0))
            for name in inputs_of(kind, call):
                with self.subTest(kind=kind, call=call, input=name):
                    hostile = UniformCase(*spec, seed=21, junk='hostile', junk_in=(name,))
                    self.assert_bitwise(self.outputs(hostile), clean)

    def every_input_at_once(self, junk):
        for kind in ('probe', 'apply', 'entries'):
            for s, config in enumerate(CONFIGS):
                order, F_in = ((), None) if kind == 'entries' else JET_CASES[s % len(JET_CASES)]
                spec = (kind,) + config + (order, F_in, '_manifold' if s % 2 == 0 else '_corewise')
                with self.subTest(kind=kind, C=repr(config[0]), K=repr(config[1]), force_pad=config[2],
                                  varying=config[3], junk=repr(junk)):
                    self.assert_bitwise(self.outputs(UniformCase(*spec, seed=30 + s, junk=junk)),
                                        self.outputs(UniformCase(*spec, seed=30 + s, junk=0.0)))

    def test_every_input_at_once(self):
        self.every_input_at_once('hostile')

    @unittest.skipUnless(SLOW, 'the junk values one by one: set T3TOOLBOX_SLOW_TESTS=1 (required at release)')
    def test_every_input_at_once_value_by_value(self):
        for junk in (np.inf, np.nan):
            self.every_input_at_once(junk)


class TestTheCast(unittest.TestCase):
    """The selection comes before the cast (decision 43): a float32 frame, float32 directions and sample, and float64
    data and full weight with ``1e200`` in their padding. Cast first, ``1e200`` would become ``inf`` in float32 and a
    product by the mask ``nan``; selected first, it is never cast, so no overflow is even warned of (a selection after
    the cast would give the same numbers, the selection discarding the ``inf``, but cast the junk: the warning tells
    the order). ``f``, ``g`` and ``JtJp`` are float32, finite and bitwise the call with zero padding."""

    def test_a_float64_1e200_in_the_padding_of_the_data_of_a_float32_frame(self):
        case = UniformCase('probe', (2,), (), True, False, (2,), (2,), '_manifold', seed=19)
        f32 = lambda arrays: tuple(np.asarray(a, dtype=np.float32) for a in arrays)
        frame = f32(case.frame[:4]) + case.frame[4:]
        arguments = case.arguments()
        arguments.update(variations=f32(arguments['variations']), core_directions=f32(arguments['core_directions']),
                         Vc=np.asarray(arguments['Vc'], dtype=np.float32))
        sample = np.asarray(case.sample, dtype=np.float32)
        real = (np.arange(case.Np) < np.asarray(N)[:, None]).reshape((D_SITES,) + (1,) * (case.y.ndim - 2)
                                                                    + (case.Np,))
        out = {}
        for fill in (0.0, 1e200):
            given = dict(arguments, y=np.where(real, case.y, fill), full_weight=np.where(real, case.weight, fill))
            self.assertEqual(given['y'].dtype, np.float64)
            with warnings.catch_warnings():
                warnings.simplefilter('error')              # 'overflow encountered in cast': the junk was cast
                out[fill] = sv.sampling_variables('probe', frame, sample, ('f', 'g', 'JtJp'), **given)
        for a, b in zip(defs_arrays(out[1e200]), defs_arrays(out[0.0])):
            self.assertEqual(a.dtype, np.float32)
            self.assertTrue(np.isfinite(a).all())
            self.assertEqual(a.tobytes(), b.tobytes())


class TestAgainstTheDenseReference(unittest.TestCase):
    """The packed data-space steps (one metric, one flip, one reduction on the packed array) against the dense
    reference ``sampling_definitions``, which shares no code with the engine (``TestEquivalence``'s oracle, the ragged
    engine, shares ``jets._metric`` with it). ``f``, ``r_block_sumsq``, ``g`` and ``Jp_norm_sq`` of the probe kind,
    with both weights, element ``(k, c)`` by element: once with sizes that coincide (``d = 3``, the jet box
    ``F = (3,)``, ``W = (3,)``, ``K = (3,)``), so that two axes swapped cannot pass, and once with sizes that differ by
    mode and by axis (the modes' ``N_i``, input jets of sizes of their own, forced padding, ranks varying across
    ``C``), so that a left-alignment error shows by shape."""

    NAMES = ('f', 'r_block_sumsq', 'g', 'Jp_norm_sq')

    def check(self, case):
        given = dict(case.arguments(), Vc=None)             # z off the base point (D, L), as the reference reads it:
                                                            # the case's random stores are not one consistent frame
        got = dict(zip(self.NAMES, sv.sampling_variables('probe', case.frame, case.sample, self.NAMES, **given)))
        block_sumsq = 0.0
        for k in case.directions_k:
            for c in case.elements:
                r = case.ragged[k, c]
                arguments = dict(variations=(r['V'], r['H']), y=case.at_element(case.ragged_y, c),
                                 block_weight=case.block_weight, full_weight=case.at_element(case.ragged_weight, c))
                frame, sample = case.ragged_frame(c), case.ragged_sample
                with self.subTest(order=repr(case.order), k=repr(k), c=repr(c)):
                    f = dense.f('probe', frame, sample, None, case.order, **arguments)
                    self.assertLessEqual(defs.relative_error(np.asarray(got['f'])[c], f), TOL)
                    Jp_norm_sq = dense.Jp_norm_sq('probe', frame, sample, None, case.order, **arguments)
                    self.assertLessEqual(defs.relative_error(np.asarray(got['Jp_norm_sq'])[k + c], Jp_norm_sq), TOL)
                    for family, (block, want) in enumerate(zip(got['g'], dense.g('probe', frame, sample, None,
                                                                                 case.order, **arguments))):
                        for i in range(D_SITES):
                            check_real_and_zero(self, np.asarray(block)[(i,) + c], want[i],
                                                'g family %d site %d' % (family, i))
                if k == case.directions_k[0]:
                    block_sumsq = block_sumsq + dense.r_block_sumsq('probe', frame, sample, None, case.order,
                                                                    **arguments)
        self.assertLessEqual(defs.relative_error(got['r_block_sumsq'], block_sumsq), TOL)

    def test_sizes_that_coincide(self):
        self.check(UniformCase('probe', (2,), (3,), False, False, (2,), (2,), '_manifold', W=(3,), seed=40))

    def test_sizes_that_differ_by_mode_and_by_axis(self):
        self.check(UniformCase('probe', (2,), (2,), True, True, (1, 2), ((3, 2), (1, 1), (2, 3)), '_manifold',
                               W=(2,), seed=41))


class TestTheUniformStackCheck(unittest.TestCase):
    """The uniform branch of ``_check_stacks`` (removable with it): each family alone."""

    def setUp(self):
        self.case = UniformCase('probe', (2,), (), False, False, (), None, '_manifold', seed=17)

    def test_a_wrong_d_or_N_of_the_packed_sample(self):
        sample = self.case.sample
        with self.assertRaisesRegex(ValueError, "the packed sample must have the frame's d and N"):
            sv.sampling_variables('probe', self.case.frame, sample[:2], ('z',))
        with self.assertRaisesRegex(ValueError, "the packed sample must have the frame's d and N"):
            sv.sampling_variables('probe', self.case.frame, sample[..., :1], ('z',))

    def test_a_size_1_C_on_one_supercore(self):
        D, U, L, R, shape, masks = self.case.frame
        with self.assertRaisesRegex(ValueError, r"every supercore must have the frame's d and its stack C, read off "
                                                r'D: U has shape'):
            sv.sampling_variables('probe', (D, U[:, :1], L, R, shape, masks), self.case.sample, ('z',))

    def test_a_mask_of_another_C(self):
        D, U, L, R, shape, (down, up, left, right) = self.case.frame
        with self.assertRaisesRegex(ValueError, 'the up mask has shape'):
            sv.sampling_variables('probe', (D, U, L, R, shape, (down, up[:, :1], left, right)), self.case.sample,
                                  ('z',))


def ragged_shape_match(test, uniform, ragged, label, rtol=1e-12):
    '''A uniform output against the ragged one: an array of d entries (per mode, per site) against a list of d arrays,
    each ragged array the leading block of its entry (a prefix of every axis, read off the RAGGED shape) and the rest
    exactly zero; anything else (a number, an apply or entries array) the same shape and close.'''
    if isinstance(uniform, (tuple, list)):
        for k, (u, r) in enumerate(zip(uniform, ragged)):
            ragged_shape_match(test, u, r, '%s[%d]' % (label, k), rtol)
        return
    if isinstance(ragged, (tuple, list)):
        test.assertEqual(len(uniform), len(ragged), label)
        for i, r in enumerate(ragged):
            u = np.asarray(uniform[i])
            real = tuple(slice(0, n) for n in np.shape(r))
            test.assertEqual(u.ndim, np.ndim(r), label)
            test.assertTrue(np.allclose(u[real], r, rtol=rtol, atol=rtol * max(1.0, float(np.max(np.abs(r)))),
                                        equal_nan=False), '%s, element %d' % (label, i))
            rest = np.ones(u.shape, dtype=bool)
            rest[real] = False
            test.assertTrue(np.all(u[rest] == 0), '%s, element %d: the padding' % (label, i))
        return
    test.assertEqual(np.shape(uniform), np.shape(ragged), label)
    test.assertTrue(np.allclose(uniform, ragged, rtol=rtol, atol=rtol), label)


class TestTheCarriedCases(unittest.TestCase):
    '''K7: the cases earlier slices carried (decisions 153, K2, K3), each on objects built by the library's converters
    from a ragged tensor, against the ragged engine or written-out values.'''

    SHAPE = (4, 5, 3)

    def setUp(self):
        np.random.seed(0)
        self.rng = np.random.default_rng(0)
        self.x = t3.TuckerTensorTrain.randn(self.SHAPE, (2, 3, 2), (1, 2, 2, 1))
        self.rf = t3m.MANIFOLD.frame(self.x)
        self.rv = t3m.MANIFOLD.randn(self.rf).variations

    def test_unequal_padded_bond_widths(self):
        """Decision 153: a frame whose left and right TT widths differ, every width its own (``N=7, nD=4, nU=5, rL=3,
        rR=5``; the converters' defaults pad both to the same), and its variations at the same widths: every name of
        the manifold call that reads the right store or ``H``, per kind, against the ragged engine (a reader that took
        one width for the other would not run, or would read another block)."""
        widths = dict(N=7, nD=4, nU=5, rL=3, rR=5)
        uf = ufv_conversions.t3frame_to_ut3frame(self.rf.data, **widths)
        uv = ufv_conversions.t3variations_to_ut3variations(self.rv.data, **widths)
        self.assertEqual((uf[2].shape[-3], uf[3].shape[-3], uv[1].shape[-3], uv[1].shape[-1]), (3, 5, 3, 5))
        names = ('z', 'r', 'f', 'r_block_sumsq', 'g', 'Jp', 'Jp_norm_sq', 'JtJp')
        ww = [self.rng.standard_normal((6, n)) for n in self.SHAPE]
        index = tuple(self.rng.integers(0, n, size=6) for n in self.SHAPE)
        y_probe = [self.rng.standard_normal((6, n)) for n in self.SHAPE]
        y = self.rng.standard_normal(6)
        cases = (('probe', ww, packing.pack_vectors(ww, N=7), y_probe, packing.pack_vectors(y_probe, N=7)),
                 ('apply', ww, packing.pack_vectors(ww, N=7), y, y),
                 ('entries', index, packing.pack_index(index), y, y))
        for kind, sample, packed, y_ragged, y_packed in cases:
            got = sv.sampling_variables(kind, uf, packed, names, y=y_packed, variations=uv[:2])
            want = sv.sampling_variables(kind, self.rf.data, sample, names, y=y_ragged, variations=self.rv.data)
            for name, u, r in zip(names, got, want):
                with self.subTest(kind=kind, name=name):
                    ragged_shape_match(self, u, r, name)

    def test_the_uniform_one_hot_w_is_in_the_result_dtype(self):
        """Decision 153: entries' one-hot ``'w'`` on the uniform layout is in the result dtype, as the ragged engine's
        members: float32 on a float32 point, float64 on a float64 one, float32 with a float64 ``y`` on a float32
        point (the lowest floating precision of the counted inputs)."""
        point = ut3_conversions.t3_to_ut3(self.x.data, N=7)
        index = tuple(np.array([0, 1, 2]) for _ in self.SHAPE)
        for dtype in (np.float32, np.float64):
            u = (point[0].astype(dtype), point[1].astype(dtype)) + tuple(point[2:])
            r = tuple(tuple(c.astype(dtype) for c in cores) for cores in self.x.data)
            with self.subTest(point=np.dtype(dtype).name):
                (w,) = sv.sampling_variables('entries', u, packing.pack_index(index), ('w',))
                (w_ragged,) = sv.sampling_variables('entries', r, index, ('w',))
                self.assertEqual(w.dtype, np.dtype(dtype))
                self.assertEqual({a.dtype for a in w_ragged}, {np.dtype(dtype)})
            with self.subTest(point=np.dtype(dtype).name, y='float64'):
                w, f = sv.sampling_variables('entries', u, packing.pack_index(index), ('w', 'f'),
                                             y=np.zeros(3, dtype=np.float64))
                self.assertEqual((w.dtype, np.asarray(f).dtype), (np.dtype(dtype),) * 2)

    def test_float_0_1_masks_are_the_boolean_masks(self):
        """Decision 153: masks given as float 0/1 arrays (a backend user's; the frontend refuses them) select as the
        boolean masks do: every output bitwise the boolean masks' call, with ``inf``, ``-inf`` and ``nan`` in the
        padding of both supercores (so a product by a 0.0 mask would show)."""
        B, G, shape, (tucker_edge, tt_edge) = ut3_conversions.t3_to_ut3(self.x.data, N=7, n=4, r=4)
        hostile = []
        for supercore, cores in ((B, self.x.data[0]), (G, self.x.data[1])):
            real = np.zeros(supercore.shape, dtype=bool)
            for i, core in enumerate(cores):
                real[(i,) + tuple(slice(0, n) for n in core.shape)] = True
            self.assertTrue(np.any(~real))
            junk = np.resize([np.inf, -np.inf, np.nan], supercore.size).reshape(supercore.shape)
            hostile.append(np.where(real, supercore, junk))
        ww = [self.rng.standard_normal((6, n)) for n in self.SHAPE]
        y = [self.rng.standard_normal((6, n)) for n in self.SHAPE]
        names = ('z', 'r', 'f', 'g')
        call = lambda masks: sv.sampling_variables('probe', (hostile[0], hostile[1], shape, masks),
                                                   packing.pack_vectors(ww, N=7), names,
                                                   y=packing.pack_vectors(y, N=7))
        want = call((tucker_edge, tt_edge))
        got = call((tucker_edge.astype(np.float64), tt_edge.astype(np.float64)))
        for name, a, b in zip(names, got, want):
            with self.subTest(name=name):
                for u, v in zip(defs_arrays(a), defs_arrays(b)):
                    self.assertTrue(np.all(np.isfinite(u)))
                    self.assertTrue(np.array_equal(u, v))

    def test_an_entries_index_at_W_0(self):
        """K2, K3: an index of no grid point, ``W = (0,)``, on both layers and both frontends: ``z`` of shape ``(0,)``,
        ``f`` zero, the blocks of ``g`` exactly zero; probe at ``W = (0,)`` likewise."""
        ux = ut3.UniformTuckerTensorTrain.from_t3(self.x, N=7)
        point = ut3_conversions.t3_to_ut3(self.x.data, N=7)
        index = tuple(np.zeros((0,), dtype=int) for _ in self.SHAPE)
        for layout, p, idx in (('ragged', self.x.data, index), ('uniform', point, packing.pack_index(index))):
            with self.subTest(layout=layout, kind='entries'):
                z, f, g = sv.sampling_variables('entries', p, idx, ('z', 'f', 'g'), y=np.zeros((0,)))
                self.assertEqual((np.shape(z), np.shape(f), float(f)), ((0,), (), 0.0))
                self.assertTrue(all(np.all(a == 0) for a in defs_arrays(g)))
            ww = [np.zeros((0, n)) for n in self.SHAPE]
            with self.subTest(layout=layout, kind='probe'):
                sample = ww if layout == 'ragged' else packing.pack_vectors(ww, N=7)
                (z,) = sv.sampling_variables('probe', p, sample, ('z',))
                self.assertEqual([np.shape(a) for a in z] if layout == 'ragged' else np.shape(z),
                                 [(0, n) for n in self.SHAPE] if layout == 'ragged' else (3, 0, 7))
        self.assertEqual(np.shape(self.x.entries(index)), (0,))
        self.assertEqual(np.shape(ux.entries(packing.pack_index(index))), (0,))


if __name__ == '__main__':
    unittest.main()
