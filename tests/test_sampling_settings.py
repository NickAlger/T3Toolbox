# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""``sampling_variables(..., over_orders=, sites_at_once=)``: how jets are multiplied, and the per-site maps all at once.

The statement tested: every setting gives the plain call's values, to rounding, and ``over_orders`` reaches every step. The
plain call is itself checked against the dense reference elsewhere. The cases are those of
``tests/test_samples_in_sequence.py``. numpy, where ``sites_at_once`` changes nothing; under jax, ``tests/test_dispatch.py``.
"""
import itertools
import os
import sys
import unittest
import unittest.mock

import numpy as np

import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.sampling.sampling_variables as sv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_samples_in_sequence as in_sequence

FORMS = ('loop', 'scan')


def with_input_jets(case, sample, F_in):
    """A random sample like ``sample`` (its padding included) with the jet sizes ``F_in``."""
    rng = np.random.default_rng(1)
    if isinstance(sample, tuple):
        return tuple(rng.standard_normal(F_in + w.shape[case.m:]) for w in sample)
    return rng.standard_normal(sample.shape[:1] + F_in + sample.shape[1 + case.m:])


class TestOverOrders(in_sequence.InSequence):

    def check_forms(self, make, kind, call, order, F_in=None):
        case, frame, sample = make(kind, call, (4, 2), order=order)
        if F_in is not None:
            sample = with_input_jets(case, sample, F_in)
        want = tuple(sv._names(kind, call))
        run = lambda **options: sv.sampling_variables(kind, frame, sample, want, **case.arguments(), **options)
        plain, jet_contract = run(), contractions.jet_contract
        for form, more in itertools.product(FORMS, ({}, {'chunk_ndim': 1})):
            with self.subTest(make=make.__name__, kind=kind, call=call, order=order, F_in=F_in, form=form, **more):
                with unittest.mock.patch.object(contractions, 'jet_contract', wraps=jet_contract) as spy:
                    got = run(over_orders=form, **more)
                self.assertEqual({one.kwargs['over_orders'] for one in spy.call_args_list}, {form})
                for name, a, b in zip(want, got, plain):
                    self.assert_same(a, b, name)

    def test_every_variable(self):
        """Jets of one and two variables, the input a line and a full jet."""
        for make, kind, call in itertools.product(in_sequence.MAKERS, ('probe', 'apply'), in_sequence.CALLS):
            for order, F_in in (((3,), (2,)), ((3,), (4,)), ((1, 2), (2, 2)), ((1, 2), (2, 3))):
                self.check_forms(make, kind, call, order, F_in)

    def test_entries(self):
        for make, call in itertools.product(in_sequence.MAKERS, in_sequence.CALLS):
            self.check_forms(make, 'entries', call, ())

    def test_an_unknown_one_is_refused(self):
        case, frame, sample = in_sequence.ragged_case('probe', '_manifold', (4, 2))
        with self.assertRaisesRegex(ValueError, "over_orders is 'loop', 'scan' or None; got 'fold'"):
            sv.sampling_variables('probe', frame, sample, ('xi',), order=case.order, over_orders='fold')


class TestSitesAtOnce(in_sequence.InSequence):

    def test_nothing_changes_on_numpy(self):
        for make, kind in itertools.product(in_sequence.MAKERS, in_sequence.KINDS):
            with self.subTest(make=make.__name__, kind=kind):
                case, frame, sample = make(kind, '_manifold', (4, 2))
                want = tuple(sv._names(kind, '_manifold'))
                run = lambda **options: sv.sampling_variables(kind, frame, sample, want, **case.arguments(), **options)
                with unittest.mock.patch.object(sv, '_at_all_sites', side_effect=AssertionError('used on numpy')):
                    got = run(sites_at_once=True)
                for name, a, b in zip(want, got, run()):
                    for x, y in zip(in_sequence.arrays_of(a), in_sequence.arrays_of(b)):
                        self.assertTrue(isinstance(x, (np.ndarray, np.generic)) and np.array_equal(x, y), name)


if __name__ == '__main__':
    unittest.main()
