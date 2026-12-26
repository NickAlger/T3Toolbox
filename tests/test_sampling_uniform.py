# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""``backend.sampling.sampling_variables`` on the uniform layout: supercores and packed samples, at frames with masks through a caller that
masks (``tests/_masking_caller.py``, and ``fit_variables``).

1. **Equivalence** (`TestEquivalence`): every name of a uniform call, element ``(k, c)`` by element and site by site,
   against the ragged engine on that element's ragged frame, directions, sample and data, on a covering design: the
   nine stack configurations (``_CONFIGS`` of the uniform tests: no stack, ``C``, ``K``, ``K + C``, forced-larger
   padding, forced padding with ``C``, ``C = (2, 3)``, ``K = (2, 3)``; and ranks varying across ``C``) with the four jet
   cases (``()``, a line at ``(2,)``, ``(1, 1)``, modes of different input jet sizes at ``(1, 2)``) once each for probe
   and apply, entries on every configuration at ``()``, the call type alternating; every input carries garbage in every
   masked slot (the padding of every core, of ``V``, ``H``, ``Vc``, ``D_dot``, ``L_dot``, of the mode axis ``N`` of the
   sample and of ``y``); and the padding of an output is exactly zero but for what the engine gives as it is (``compare``), the real block
   read off the RAGGED result's shape (non-circular). Plus the maximal case per kind, with ``sum_over_samples=False`` on one.
2. **The packed jet zeros are data** (`TestPackedJets`): a nonzero written into a jet slot that packing filled changes
   the result as the ragged call with that slot added to the input jet; ``pack_vectors`` with ``len_P``.
3. **Held variables** (`TestHeld`): a held chain with garbage past its real slots gives the clean result.
4. **The index** (`TestTheIndex`): a numpy index out of ``[-N_i, N_i)`` raises as on ragged; a negative one counts
   from ``N_i``; entries' one-hot ``'w'`` has the padded length.
5. **The masking caller** (`TestTheMaskingCaller`): ``fit_variables`` with garbage in every slot that is not real, at a frame whose masks are a
   strict subset of its point's and at a point, against ragged; with one of its masks removed each check turns red (permanent
   negative controls); and no mask is in the key of a compiled call.
6. **The stack check's uniform branch** (`TestTheUniformStackCheck`): a wrong ``d``, a wrong ``N``, a size-1 ``C`` on
   one supercore, each alone; an object with masks is refused, and the refusal names the function that masks it.
7. **The dense reference** (`TestAgainstTheDenseReference`): the packed data-space steps against
   ``sampling_definitions``, which shares no code with the engine.
8. **The carried cases** (`TestTheCarriedCases`, K7): a frame padded to unequal left and right TT widths against
   ragged, every name that reads the right store or ``H``; the one-hot ``'w'``'s dtype; an entries index at ``W = (0,)``.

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
import t3toolbox.backend.optimization.fitting as fitting
import t3toolbox.uniform_tucker_tensor_train as ut3
from t3toolbox.backend.base.common import jax_available, prefix_mask

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_sampling_definitions as defs
from _masking_caller import bare, masked_sampling_variables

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
    """Junk for padded slots: ``'finite'`` (``GARBAGE`` times a normal draw), or one number everywhere. The draw is
    made in every case, so the stream after it does not depend on the junk: two cases of one seed differ only in
    their padding."""
    z = rng.standard_normal(shape)
    if isinstance(junk, str) and junk == 'finite':
        return GARBAGE * z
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
                G_dot=[(r_L[i], n_D[i], (r_L[:-1] + r_R[-1:])[i + 1]) for i in range(d)],      # the point's cores
                Vc=[(n_U[i], N[i]) for i in range(d)], Hc=[(r_L[i], n_D[i], r_R[i + 1]) for i in range(d)])


class UniformCase:
    """A uniform call and, per element ``(k, c)``, its ragged twin: random cores of each element's ranks, padded (tight,
    or one more on every axis), the padding filled with garbage: ``junk`` (``junk_like``) in the inputs ``junk_in``
    (their names: ``'D'``, ``'U'``, ``'L'``, ``'R'``, ``'Vc'``, ``'Hc'``, ``'V'``, ``'H'``, ``'D_dot'``, ``'L_dot'``,
    ``'G_dot'``, ``'w'``,
    ``'y'``, ``'full_weight'``; None: all), zero in the others."""

    def __init__(self, kind, C, K, force_pad, varying, order, F_in, call, W=(3,), seed=0, junk='finite', junk_in=None):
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
                    L_dot=pads['L'], Vc=(pads['U'][1], pads['D'][1]), Hc=(pads['L'][0], pads['D'][0], pads['R'][0]))
        g = max(pads['L'][0], pads['R'][0])                         # the point's cores G: padded to the wider basis
        pads.update(G_dot=(g, pads['D'][0], g))
        self.Np = pads['D'][1]
        # the ragged cores of every element, and the supercores with garbage in their padding
        self.ragged = {}
        for c in self.elements:
            shapes = core_shapes(ranks_of(c, varying))
            self.ragged[c] = {name: [rng.standard_normal(s) for s in shapes[name]]
                              for name in ('D', 'U', 'L', 'R', 'Vc', 'Hc')}
            for k in self.directions_k:
                self.ragged[k, c] = {name: [rng.standard_normal(s) for s in shapes[name]]
                                     for name in ('V', 'H', 'D_dot', 'L_dot', 'G_dot')}
        self.supercores = {}
        for name in ('D', 'U', 'L', 'R', 'Vc', 'Hc'):
            self.supercores[name] = self.packed(lambda k, c: self.ragged[c][name], pads[name], (), rng, name)
        for name in ('V', 'H', 'D_dot', 'L_dot', 'G_dot'):
            self.supercores[name] = self.packed(lambda k, c: self.ragged[k, c][name], pads[name], K, rng, name)
        # the masks, from the ragged ranks
        def family(size_of, length, pad):
            ranks = np.zeros((length,) + C, dtype=int)
            for c in self.elements:
                ranks[(slice(None),) + c] = size_of(ranks_of(c, varying))
            return prefix_mask(ranks, pad)
        self.masks = (family(lambda r: r[0], d, pads['D'][0]), family(lambda r: r[1], d, pads['U'][1]),
                      family(lambda r: r[2], d + 1, pads['L'][0]), family(lambda r: r[3], d + 1, pads['R'][0]))
        # the sample, the data and the weight; y of the type of z, the weight without the samples, one per
        # element of the stack C: each element's ragged twin gets its own slice
        if kind == 'entries':
            self.index = np.stack([rng.integers(-N[i], N[i], size=W) for i in range(d)])
            self.ragged_sample, self.sample = tuple(self.index), self.index
            self.y, self.weight = rng.standard_normal(W + C), 0.5 + rng.random(C)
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
                self.ragged_weight = [0.5 + rng.random(self.box + C + (N[i],)) for i in range(d)]
                self.y, self.weight = (self.garbage_padded(ragged, rng, name)
                                       for name, ragged in (('y', self.ragged_y), ('full_weight', self.ragged_weight)))
            else:
                self.ragged_y = self.y = rng.standard_normal(self.box + W + C)
                self.ragged_weight = self.weight = 0.5 + rng.random(self.box + C)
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

    def at_element(self, value, c, W=None):
        """Element ``c`` of a data-space object: its ``C`` axes (after ``F + W``; a full weight has no ``W``) taken."""
        where = (slice(None),) * (self.m + len(self.W if W is None else W)) + tuple(c)
        return [v[where] for v in value] if self.kind == 'probe' else value[where]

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
        if self.call == '_manifold':                # the raw direction in the shapes of the point's cores G
            arguments.update(coordinates=(s['V'], s['H']), centers=(s['Vc'], s['Hc']),
                             core_directions=(s['D_dot'], s['G_dot']))
        return arguments

    def ragged_arguments(self, k, c):
        r = self.ragged[k, c]
        arguments = dict(order=self.order, y=self.at_element(self.ragged_y, c), block_weight=self.block_weight,
                         full_weight=self.at_element(self.ragged_weight, c, W=()), core_directions=(r['D_dot'], r['L_dot']))
        if self.call == '_manifold':
            arguments.update(coordinates=(r['V'], r['H']), centers=(self.ragged[c]['Vc'], self.ragged[c]['Hc']),
                             core_directions=(r['D_dot'], r['G_dot']))
        return arguments

    def names(self):
        return tuple(sv._names(self.kind, self.call))      # 'w' included: for probe and apply, the echo of the sample

    def with_K(self):
        return {rule.name for rule in sv._GRAPHS[self.kind, self.call] if rule.carries_K}


def check_real_and_zero(test, uniform, ragged, label, zero=True):
    """``uniform`` (padded) has ``ragged`` in its leading block, read off ``ragged``'s shape, and exactly zero
    elsewhere (``zero=False``: anything)."""
    uniform = np.asarray(uniform)
    ragged = np.asarray(ragged)
    test.assertEqual(uniform.ndim, ragged.ndim, label)
    real = tuple(slice(0, s) for s in ragged.shape)
    test.assertLessEqual(defs.relative_error(uniform[real], ragged), TOL, label)
    if not zero:
        return
    rest = uniform.copy()
    rest[real] = 0.0
    test.assertEqual(float(np.abs(rest).max(initial=0.0)), 0.0, label + ': the padding is not zero')


def compare(test, case, name, value, ragged_by_element, keep_W=False):
    """Compare a uniform output with the ragged ones, element by element and site by site. Past the real slots it is zero, but for
    what the engine gives as it is: the sample; a chain, which starts from ones on every slot of its leg; and a block wanted alone
    (the caller masks the pairs ``g``, ``JtJp`` and ``Kp``)."""
    with_K = case.with_K()
    lead_P = case.m
    if name == 'w':                                 # the sample as given (its jet slots a prefix, zero after them:
                                                    # data) or entries' one-hot vectors: (d,) + [F_in] + W + (N,)
        for i, want in enumerate(next(iter(ragged_by_element.values()))):
            check_real_and_zero(test, np.asarray(value)[i], want, 'w %d' % i, zero=case.kind == 'entries')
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
                check_real_and_zero(test, block[i], ragged[i], label + ' site %d' % i, zero=False)
        elif name in ('f', 'y_norm_sq'):
            test.assertLessEqual(defs.relative_error(np.asarray(value)[c], ragged), TOL, label)
        elif name == 'Jp_norm_sq':
            test.assertLessEqual(defs.relative_error(np.asarray(value)[k + c], ragged), TOL, label)
        elif name in ('r_block_norm_sq', 'y_block_norm_sq'):
            continue                                # a sum over C: below
        elif isinstance(ragged, tuple):             # an indexed variable: (lead,) + P + W + [K] + C + (size,)
            array = np.asarray(value)
            taken = array[(slice(None),) * (1 + lead_P + len(case.W)) + k_ + c]
            for i in range(len(ragged)):
                check_real_and_zero(test, taken[i], ragged[i], label + ' index %d' % i, zero=sv._letter(name) not in ('mu', 'nu'))
        else:                                       # the apply and entries kinds' one array: P + W + [K] + C
            array = np.asarray(value)
            taken = array[(slice(None),) * (lead_P + len(case.W)) + k_ + c]
            test.assertLessEqual(defs.relative_error(taken, ragged), TOL, label)
    if name in ('r_block_norm_sq', 'y_block_norm_sq'):
        k0 = next(iter(ragged_by_element))[0]
        expected = sum(ragged_by_element[k0, c] for c in case.elements)
        test.assertLessEqual(defs.relative_error(value, expected), TOL, name)


def run_and_compare(test, case, sum_over_samples=True):
    names = case.names()
    got = dict(zip(names, masked_sampling_variables(case.kind, case.frame, case.sample, names,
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

    @unittest.skipUnless(SLOW, 'the junk matrix value by value: set T3TOOLBOX_SLOW_TESTS=1 (required at release)')
    def test_the_covering_design_value_by_value(self):
        """The covering design with one junk value in every padded slot of every input: ``0`` and ``1e3``, each
        alone, so that a failure is told by value."""
        for junk in (0.0, 1e3):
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
        got = masked_sampling_variables('probe', case.frame, sample, names, **case.arguments())
        w1 = np.zeros((2, 2) + case.W + (N[1],))
        w1[0, 0] = case.ragged_sample[1][0, 0]
        w1[1, 1] = slot[..., :N[1]]
        ragged_sample = [case.ragged_sample[0], w1, case.ragged_sample[2]]
        want = sv.sampling_variables('probe', case.ragged_frame(()), ragged_sample, names,
                                     **case.ragged_arguments((), ()))
        compare(self, case, 'z', got[0], {((), ()): want[0]})
        compare(self, case, 'g', got[1], {((), ()): want[1]})
        unchanged = masked_sampling_variables('probe', case.frame, case.sample, ('z',), **case.arguments())[0]
        self.assertGreater(defs.relative_error(np.asarray(got[0]), np.asarray(unchanged)), 1e-3)

    def test_a_ragged_sample_is_refused(self):
        """A uniform call given the ragged input jets of modes of different jet sizes is refused (the engine converts
        no form), naming the sample; packed at the frame's width and the jet shape, it gives per element the ragged
        engine's values (zero coefficients on the jet axes, zero mode padding)."""
        case = UniformCase('probe', (2,), (), True, False, (1, 2), ((3, 2), (1, 1), (2, 3)), '_corewise', seed=9)
        names = ('z', 'g', 'xi')
        with self.assertRaisesRegex(TypeError, r'\bsample\b'):
            masked_sampling_variables('probe', case.frame, list(case.ragged_sample), names, **case.arguments())
        packed = packing.pack_vectors(case.ragged_sample, N=case.Np, len_P=2)                       # the fix, run
        got = masked_sampling_variables('probe', case.frame, packed, names, **case.arguments())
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
                with self.assertRaisesRegex(ValueError, r'pack_vectors: vectors\[1\] and vectors\[0\] disagree on stack'):
                    packing.pack_vectors([np.ones((2, 4, 5)), np.ones((2, 3, 3))], len_P=len_P)


class TestHeld(unittest.TestCase):

    def test_a_held_chain_with_garbage_past_its_real_slots(self):
        """A held ``mu`` with garbage at slots that are not real gives the clean outputs: there it meets cores that are masked. (A held
        value is read as it is given: ``r`` and ``z`` from a masking caller are zero past each mode's size.)"""
        case = UniformCase('probe', (2,), (), True, False, (2,), (2,), '_manifold', seed=12)
        names = ('f', 'g', 'z')
        clean = masked_sampling_variables('probe', case.frame, case.sample, names, **case.arguments())
        mu, r, z = masked_sampling_variables('probe', case.frame, case.sample, ('mu', 'r', 'z'), **case.arguments())
        rng, dirty = np.random.default_rng(13), np.array(mu)
        for i, size in enumerate(rL[:-1]):
            dirty[i, ..., size:] = junk_like('finite', rng, dirty[i, ..., size:].shape)
        for held in (sv.HeldVariables(mu=dirty), sv.HeldVariables(r=r), sv.HeldVariables(z=z)):
            got = masked_sampling_variables('probe', case.frame, case.sample, names, held=held, **case.arguments())
            with self.subTest(held=held.keys()[0]):
                for a, b in zip(defs_arrays(got), defs_arrays(clean)):
                    self.assertLessEqual(defs.relative_error(a, b), TOL)
        self.assertFalse(any(np.any(value[i, ..., n:]) for value in (r, z) for i, n in enumerate(N)))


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
                    sv.sampling_variables('entries', case.ragged_frame(()), tuple(index), ('xi',))
                with self.assertRaisesRegex(IndexError, 'out of range for mode 1 of size %d' % N[1]):
                    masked_sampling_variables('entries', case.frame, index, ('xi',))
                if bad > 0:                                         # the engine alone reads the index by the width: a zero column
                    self.assertFalse(sv.sampling_variables('entries', bare(case.frame), index, ('xi',))[0][1, 0].any())

    def test_the_index_has_one_row_per_mode_on_both_layouts(self):
        """A leading 1 would broadcast to every mode on uniform (``T[i, i, i]``), a leading 4 be silently cut on
        ragged: the length ``d`` is checked on both layouts."""
        case = UniformCase('entries', (), (), True, False, (), None, '_manifold', seed=18)
        for rows in (1, 2, 4):
            index = np.resize(case.index, (rows,) + case.index.shape[1:])
            for layout, frame in (('ragged', case.ragged_frame(())), ('uniform', bare(case.frame))):
                with self.subTest(rows=rows, layout=layout):
                    if layout == 'ragged':                  # one array is refused; its members, by their count
                        with self.assertRaisesRegex(TypeError, r'frame\.D is ragged and sample is uniform(.|\n)*pass '
                                                               r'tuple\(index\)'):
                            sv.sampling_variables('entries', frame, index, ('xi',))
                        with self.assertRaisesRegex(ValueError, r'sample and frame\.D disagree on d\.\n +sample +has '
                                                                r'%d members' % rows):
                            sv.sampling_variables('entries', frame, tuple(index), ('xi',))
                    else:
                        with self.assertRaisesRegex(ValueError, r'sample and frame\.D disagree on d\.'):
                            sv.sampling_variables('entries', frame, index, ('xi',))

    def test_one_hot_w_has_the_padded_length(self):
        case = UniformCase('entries', (), (), True, False, (), None, '_corewise', seed=15)
        (w,) = masked_sampling_variables('entries', case.frame, case.index, ('w',))
        self.assertIsInstance(w, np.ndarray)                                # packed, not a tuple of d vectors
        self.assertEqual(np.shape(w), (D_SITES,) + case.W + (case.Np,))
        expected = jets.index_to_one_hot(tuple(case.index), N)
        for i in range(D_SITES):
            check_real_and_zero(self, w[i], expected[i], 'w %d' % i)


class TestTheMaskingCaller(unittest.TestCase):
    """``fit_variables`` masks for the engine, which takes every slot as real. With garbage in every slot that is not real, of the frame,
    the centers, the directions, the sample, the data and the full weight, and negative indices, its values are the ragged ones
    with zero padding: at a frame whose masks at TT slack are a strict subset of its point's (a direction from the point has values in
    slots that are padding for the frame), and at a corewise point. Each mask is needed: the negative controls remove one."""

    CASES = (('probe', (2,), (2,)), ('apply', (2,), (2,)), ('entries', (), None))      # (kind, jet shape, the jet sizes of the sample)

    def fit(self, case, want=('f', 'g', 'JtJp', 'Kp', 'Jp_norm_sq'), hold=False):
        given = case.arguments()
        batch = {'probe': lambda *a, **kw: fitting.ProbeBatch(case.order, *a, **kw), 'apply': lambda *a, **kw: fitting.ApplyBatch(case.order, *a, **kw),
                 'entries': fitting.EntriesBatch}[case.kind](case.sample, given['y'], block_weight=given['block_weight'], full_weight=given['full_weight'])
        at = dict(centers=given.get('centers'))
        directions = dict(coordinates=given.get('coordinates'), core_directions=given['core_directions'])
        held = None
        if hold:
            _, held = fitting.fit_variables(case.frame, batch, ('f',), fitting.Plan(), later=('JtJp', 'Kp'), **at)
        return dict(zip(want, fitting.fit_variables(case.frame, batch, want, fitting.Plan(), held=held, **at, **directions)[0]))

    def check(self, case, values):
        for name, value in values.items():
            ragged = {(k, c): sv.sampling_variables(case.kind, case.ragged_frame(c), case.ragged_sample, (name,),
                                                    **case.ragged_arguments(k, c))[0]
                      for k in case.directions_k for c in case.elements}
            compare(self, case, name, value, ragged)

    def cases(self):
        for (kind, order, F_in), call in itertools.product(self.CASES, ('_manifold', '_corewise')):
            with self.subTest(kind=kind, call=call):
                yield UniformCase(kind, (2,), (3,), True, True, order, F_in, call, seed=16)

    def test_against_ragged(self):
        for case in self.cases():
            for hold in (False, True):
                self.check(case, self.fit(case, hold=hold))

    def test_a_result_shaped_like_cores_is_masked(self):
        """Without the mask on the way out ``Kp``, ``g`` and ``JtJp`` are right at the real slots and not zero at the others."""
        for case in self.cases():
            given = [part for pair in case.arguments().values() if isinstance(pair, tuple) for part in pair]
            inputs = lambda masked: lambda frame, pair: masked(frame, pair) if any(pair[0] is part for part in given) else pair
            with unittest.mock.patch.multiple(fitting, _masked_cores=inputs(fitting._masked_cores),
                                              _masked_coordinates=inputs(fitting._masked_coordinates)):
                values = self.fit(case)
            for name in ('Kp', 'g', 'JtJp'):
                with self.assertRaisesRegex(AssertionError, 'the padding is not zero'):
                    self.check(case, {name: values[name]})

    def test_a_direction_is_masked(self):
        """Without the mask on the direction, its garbage past a mode's size meets the sample's there, in ``Jp`` and in ``Kp``. (An index has
        nothing past a mode's size.)"""
        for case in self.cases():
            if case.kind == 'entries':
                continue
            given = [part for name in ('coordinates', 'core_directions') if name in case.arguments() for part in case.arguments()[name]]
            others = lambda masked: lambda frame, pair: pair if any(pair[0] is part for part in given) else masked(frame, pair)
            with unittest.mock.patch.multiple(fitting, _masked_cores=others(fitting._masked_cores),
                                              _masked_coordinates=others(fitting._masked_coordinates)):
                values = self.fit(case)
            for name in ('Kp', 'JtJp'):
                with self.assertRaises(AssertionError):
                    self.check(case, {name: values[name]})

    def test_the_data_are_masked(self):
        """Without the mask on ``y``, what it holds past a mode's size counts in ``f``: the residual is ``z - y``."""
        case = UniformCase('probe', (2,), (), True, True, (2,), (2,), '_manifold', seed=16)
        with unittest.mock.patch.object(fitting, '_masked_data', lambda y, shape: y):
            values = self.fit(case, want=('f',))
        with self.assertRaises(AssertionError):
            self.check(case, values)

    @unittest.skipUnless(jax_available, 'needs jax')
    def test_two_rank_patterns_are_one_program(self):
        """No mask is in the key of a compiled call: frames of one width and other real slots run one program."""
        import jax.numpy as jnp
        to_jax = lambda value: tuple(map(to_jax, value)) if isinstance(value, tuple) else jnp.asarray(value)
        make, programs = sv._program_in_sequence, []

        def spy(call):
            programs.append(make(call))
            return programs[-1]
        with unittest.mock.patch.object(sv, '_program_in_sequence', spy):
            for varying in (False, True):
                case = UniformCase('apply', (2,), (), True, varying, (), None, '_manifold', seed=16)
                given = case.arguments()
                batch = fitting.ApplyBatch((), jnp.asarray(case.sample), jnp.asarray(given['y']))
                fitting.fit_variables(to_jax(case.frame[:4]) + case.frame[4:], batch, ('f', 'g'), fitting.Plan(), centers=to_jax(given['centers']))
        self.assertEqual(len(programs), 2)
        self.assertIs(programs[0], programs[1])
        self.assertEqual(programs[0]._cache_size(), 1)


class TestAgainstTheDenseReference(unittest.TestCase):
    """The packed data-space steps (one metric, one flip, one reduction on the packed array) against the dense
    reference ``sampling_definitions``, which shares no code with the engine (``TestEquivalence``'s oracle, the ragged
    engine, shares ``jets._metric`` with it). ``f``, ``r_block_norm_sq``, ``g`` and ``Jp_norm_sq`` of the probe kind,
    with both weights, element ``(k, c)`` by element: once with sizes that coincide (``d = 3``, the jet box
    ``F = (3,)``, ``W = (3,)``, ``K = (3,)``), so that two axes swapped cannot pass, and once with sizes that differ by
    mode and by axis (the modes' ``N_i``, input jets of sizes of their own, forced padding, ranks varying across
    ``C``), so that a left-alignment error shows by shape."""

    NAMES = ('f', 'r_block_norm_sq', 'g', 'Jp_norm_sq')

    def check(self, case):
        got = dict(zip(self.NAMES, masked_sampling_variables('probe', case.frame, case.sample, self.NAMES,
                                                             **case.arguments())))
        block_sumsq = 0.0
        for k in case.directions_k:
            for c in case.elements:
                r = case.ragged[k, c]
                arguments = dict(coordinates=(r['V'], r['H']), y=case.at_element(case.ragged_y, c),
                                 block_weight=case.block_weight, full_weight=case.at_element(case.ragged_weight, c, W=()),
                                 centers=(case.ragged[c]['Vc'], case.ragged[c]['Hc']))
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
                    block_sumsq = block_sumsq + dense.r_block_norm_sq('probe', frame, sample, None, case.order,
                                                                    **arguments)
        self.assertLessEqual(defs.relative_error(got['r_block_norm_sq'], block_sumsq), TOL)

    def test_sizes_that_coincide(self):
        self.check(UniformCase('probe', (2,), (3,), False, False, (2,), (2,), '_manifold', W=(3,), seed=40))

    def test_sizes_that_differ_by_mode_and_by_axis(self):
        self.check(UniformCase('probe', (2,), (2,), True, True, (1, 2), ((3, 2), (1, 1), (2, 3)), '_manifold',
                               W=(2,), seed=41))


class TestTheUniformStackCheck(unittest.TestCase):
    """The stacks and the widths of a uniform call are exact: the entry's parse, and its check of the padded widths
    (``_check_padded_widths``); each family alone."""

    def setUp(self):
        self.case = UniformCase('probe', (2,), (), False, False, (), None, '_manifold', seed=17)

    def test_a_wrong_d_or_N_of_the_packed_sample(self):
        sample = self.case.sample
        with self.assertRaisesRegex(ValueError, r'sample and frame\.D disagree on d\.'):
            sv.sampling_variables('probe', bare(self.case.frame), sample[:2], ('xi',))
        for wrong in (sample[..., :1], np.concatenate([sample, sample[..., :1]], axis=-1)):   # not the frame's width
            with self.assertRaisesRegex(ValueError, r"padded to the frame's widths: sample has shape .*, where the frame "
                                                    r'gives the last axis \(N\) = \(%d,\); pack the sample with '
                                                    r'packing\.pack_vectors\(ww, N=%d\)' % ((sample.shape[-1],) * 2)):
                sv.sampling_variables('probe', bare(self.case.frame), wrong, ('xi',))

    def test_G_dot_and_Kp_are_in_the_layout_of_the_point_s_cores(self):
        """At a uniform frame ``G_dot`` is as wide as the point's cores (``ufv_point_cores``), ``max(rL, rR)`` on both
        bond axes, whichever of the two is larger; any other width is refused, naming that rule. ``Kp`` comes back in
        the same layout, a linear map from the direction."""
        s = self.case.supercores
        D, U, L, R = bare(self.case.frame)
        widen = lambda A, *axes: np.pad(A, [(0, 2 if k - A.ndim in axes else 0) for k in range(A.ndim)])
        frames = {'left': (D, widen(U, -3), widen(L, -3, -1), R), 'right': (D, widen(U, -1), L, widen(R, -3, -1))}
        G_real = s['G_dot']
        for which, frame in frames.items():
            Hc = widen(s['Hc'], -3 if which == 'left' else -1)
            r = max(frame[2].shape[-1], frame[3].shape[-1])
            to = lambda G, a, b: np.pad(G, [(0, 0)] * (G.ndim - 3) + [(0, a - G.shape[-3]), (0, 0), (0, b - G.shape[-1])])
            call = lambda G, want: sv.sampling_variables('probe', frame, self.case.sample, want, centers=(s['Vc'], Hc),
                                                         core_directions=(s['D_dot'], G), y=self.case.y)
            with self.subTest(wider=which):
                self.assertGreater(r, G_real.shape[-1])
                (dD, dG), = call(to(G_real, r, r), ('Kp',))
                self.assertEqual((dD.shape, dG.shape), (s['D_dot'].shape, to(G_real, r, r).shape))
                for a, b in ((r, r + 2), (r + 2, r + 2), (r, r - 1)):
                    with self.assertRaisesRegex(ValueError, r"padded to the frame's widths: core_directions\.G_dot has "
                                                            r'shape .*rG = max\(rL, rR\)'):
                        call(to(G_real[..., :a, :, :b], a, b), ('Jp',))

    def test_a_size_1_C_on_one_supercore(self):
        D, U, L, R = bare(self.case.frame)
        with self.assertRaisesRegex(ValueError, r'frame\.U and frame\.D disagree on C\.'):
            sv.sampling_variables('probe', (D, U[:, :1], L, R), self.case.sample, ('xi',))

    def test_an_object_with_masks_is_refused(self):
        """The whole ``.data`` of an object with masks: the refusal names the function that masks it."""
        for call, function in (('_manifold', 'ufv_apply_frame_masks'), ('_corewise', 'ut3_apply_masks')):
            case = UniformCase('probe', (2,), (), False, False, (), None, call, seed=17)
            with self.assertRaisesRegex(ValueError, 'its supercores alone(.|\n)*' + function):
                sv.sampling_variables('probe', case.frame, case.sample, ('xi',))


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
        base = t3m.MANIFOLD.base_point(self.x)
        self.rf, self.rc = base.frame, base.centers
        self.rv = t3m.MANIFOLD.randn(self.rf).coordinates

    def test_unequal_padded_bond_widths(self):
        """Decision 153: a frame whose left and right TT widths differ, every width its own (``N=7, nD=4, nU=5, rL=3,
        rR=5``; the converters' defaults pad both to the same), and its coordinates at the same widths: every name of
        the manifold call that reads the right store or ``H``, per kind, against the ragged engine (a reader that took
        one width for the other would not run, or would read another block)."""
        widths = dict(N=7, nD=4, nU=5, rL=3, rR=5)
        uf = ufv_conversions.t3frame_to_ut3frame(self.rf.data, **widths)
        uv = ufv_conversions.t3coordinates_to_ut3coordinates(self.rv, **widths)
        uc = ufv_conversions.t3coordinates_to_ut3coordinates(self.rc, **widths)
        self.assertEqual((uf[2].shape[-3], uf[3].shape[-3], uv[1].shape[-3], uv[1].shape[-1]), (3, 5, 3, 5))
        names = ('z', 'r', 'f', 'r_block_norm_sq', 'g', 'Jp', 'Jp_norm_sq', 'JtJp')
        ww = [self.rng.standard_normal((6, n)) for n in self.SHAPE]
        index = tuple(self.rng.integers(0, n, size=6) for n in self.SHAPE)
        y_probe = [self.rng.standard_normal((6, n)) for n in self.SHAPE]
        y = self.rng.standard_normal(6)
        cases = (('probe', ww, packing.pack_vectors(ww, N=7), y_probe, packing.pack_vectors(y_probe, N=7)),
                 ('apply', ww, packing.pack_vectors(ww, N=7), y, y),
                 ('entries', index, packing.pack_index(index), y, y))
        for kind, sample, packed, y_ragged, y_packed in cases:
            got = masked_sampling_variables(kind, uf, packed, names, y=y_packed, coordinates=uv[:2], centers=uc)
            want = sv.sampling_variables(kind, self.rf.data, sample, names, y=y_ragged, coordinates=self.rv,
                                         centers=self.rc)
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
                (w,) = masked_sampling_variables('entries', u, packing.pack_index(index), ('w',))
                (w_ragged,) = sv.sampling_variables('entries', r, index, ('w',))
                self.assertEqual(w.dtype, np.dtype(dtype))
                self.assertEqual({a.dtype for a in w_ragged}, {np.dtype(dtype)})
            with self.subTest(point=np.dtype(dtype).name, y='float64'):
                w, f = masked_sampling_variables('entries', u, packing.pack_index(index), ('w', 'f'),
                                             y=np.zeros(3, dtype=np.float64))
                self.assertEqual((w.dtype, np.asarray(f).dtype), (np.dtype(dtype),) * 2)

    def test_an_entries_index_at_W_0(self):
        """K2, K3: an index of no grid point, ``W = (0,)``, on both layers and both frontends: ``z`` of shape ``(0,)``,
        ``f`` zero, the blocks of ``g`` exactly zero; probe at ``W = (0,)`` likewise."""
        ux = ut3.UniformTuckerTensorTrain.from_t3(self.x, N=7)
        point = ut3_conversions.t3_to_ut3(self.x.data, N=7)
        index = tuple(np.zeros((0,), dtype=int) for _ in self.SHAPE)
        for layout, p, idx in (('ragged', self.x.data, index), ('uniform', point, packing.pack_index(index))):
            with self.subTest(layout=layout, kind='entries'):
                z, f, g = masked_sampling_variables('entries', p, idx, ('z', 'f', 'g'), y=np.zeros((0,)))
                self.assertEqual((np.shape(z), np.shape(f), float(f)), ((0,), (), 0.0))
                self.assertTrue(all(np.all(a == 0) for a in defs_arrays(g)))
            ww = [np.zeros((0, n)) for n in self.SHAPE]
            with self.subTest(layout=layout, kind='probe'):
                sample = ww if layout == 'ragged' else packing.pack_vectors(ww, N=7)
                (z,) = masked_sampling_variables('probe', p, sample, ('z',))
                self.assertEqual([np.shape(a) for a in z] if layout == 'ragged' else np.shape(z),
                                 [(0, n) for n in self.SHAPE] if layout == 'ragged' else (3, 0, 7))
        self.assertEqual(np.shape(self.x.entries(index)), (0,))
        self.assertEqual(np.shape(ux.entries(packing.pack_index(index))), (0,))


if __name__ == '__main__':
    unittest.main()
