# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""``sampling_variables(..., first_pairs=table)``: which two operands of a three-operand step are contracted first.

The statement tested: every table gives the plain call's values, to rounding, and is followed: each contraction made for a
string of the table is handed its pair, in every step that has the string. The plain call is itself checked against the
dense reference elsewhere. The cases are those of ``tests/test_samples_in_sequence.py``. numpy; under jax,
``tests/test_dispatch.py``.
"""
import ast
import inspect
import os
import sys
import unittest
import unittest.mock

import numpy as np

import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.sampling.sampling_steps as sampling_steps
import t3toolbox.backend.sampling.sampling_variables as sv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_samples_in_sequence as in_sequence

STEPS = sampling_steps.THREE_OPERAND_STEPS
PAIRS = ((0, 1), (0, 2), (1, 2))
MU = 'PWCa,Caib,P~WCi->PWCb'


def recorded(fn):
    """(the value of ``fn()``, the set of (string of the step, ``first`` as ``contract`` is given it) over the
    contractions of three operands it makes)."""
    seen, step, jet_contract, contract = set(), [None], contractions.jet_contract, contractions.contract

    def recording_jet_contract(subscripts, *operands, **statics):
        step[0] = subscripts
        return jet_contract(subscripts, *operands, **statics)

    def recording_contract(subscripts, *operands, first=None, **lens):
        if len(operands) == 3:
            seen.add((step[0], first))
        return contract(subscripts, *operands, first=first, **lens)

    with unittest.mock.patch.object(contractions, 'jet_contract', recording_jet_contract), \
            unittest.mock.patch.object(contractions, 'contract', recording_contract):
        return fn(), seen


class TestTheStrings(unittest.TestCase):

    def test_the_set_is_the_three_operand_literals_of_the_steps(self):
        literals = {call.args[0].value for call in ast.walk(ast.parse(inspect.getsource(sampling_steps)))
                    if isinstance(call, ast.Call) and getattr(call.func, 'attr', None) == 'jet_contract'}
        self.assertEqual({string for string in literals if string.count(',') == 2}, STEPS)


class TestFirstPairs(in_sequence.InSequence):

    def test_every_pair_at_every_step(self):
        """The three kinds, both layouts, a frame and a point, every variable, at once and in sequence."""
        reached = set()
        for make in in_sequence.MAKERS:
            for kind in in_sequence.KINDS:
                for call in in_sequence.CALLS:
                    case, frame, sample = make(kind, call, (4, 2))
                    for summed in (True, False):
                        want = tuple(sv._names(kind, call)) if summed else ('g', 'JtJp', 'Kp')
                        run = lambda **more: sv.sampling_variables(kind, frame, sample, want, sum_over_samples=summed,
                                                                   **case.arguments(), **more)
                        plain = run()
                        for pair in PAIRS:
                            for more in ({}, {'chunk_ndim': 1}):
                                with self.subTest(make=make.__name__, kind=kind, call=call, summed=summed, pair=pair, **more):
                                    got, seen = recorded(lambda: run(first_pairs={step: pair for step in STEPS}, **more))
                                    self.assertEqual({first for _, first in seen}, {pair})
                                    reached |= {step for step, _ in seen}
                                    for name, a, b in zip(want, got, plain):
                                        self.assert_same(a, b, name)
        self.assertEqual(reached, STEPS)

    def test_a_step_that_is_not_in_the_table_follows_the_default(self):
        case, frame, sample = in_sequence.ragged_case('probe', '_manifold', (4, 2))
        _, seen = recorded(lambda: sv.sampling_variables('probe', frame, sample, ('g',), first_pairs={MU: (1, 2)},
                                                         **case.arguments()))
        self.assertGreater(len(seen), 5)
        self.assertEqual({(step, first) for step, first in seen if first is not None}, {(MU, (1, 2))})
        self.assertNotIn((MU, None), seen)

    def test_what_is_refused(self):
        case, frame, sample = in_sequence.ragged_case('probe', '_manifold', (4, 2))
        for table, message in (({'PWCa,Caib,PWCi->PWCb': (0, 1)}, "'PWCa,Caib,PWCi->PWCb'"),       # without its mark
                               ({'PWCi,Cio->PWCo': (0, 1)}, "'PWCi,Cio->PWCo'"),                   # of two operands
                               ({MU: (1, 0)}, r'one of \(0, 1\)'), ({MU: None}, r'one of \(0, 1\)')):
            with self.subTest(table=table), self.assertRaisesRegex(ValueError, message):
                sv.sampling_variables('probe', frame, sample, ('xi',), order=case.order, first_pairs=table)

    def test_equal_tables_share_the_bodies(self):
        """As a mapping in either order, and as its items; another table has bodies of its own."""
        case, frame, sample = in_sequence.uniform_case('probe', '_manifold', (4, 2))
        run = lambda table: sv.sampling_variables('probe', frame, sample, ('g', 'Kp'), first_pairs=table, **case.arguments())
        misses = lambda: (sv._site_body.cache_info().misses, sv._sweep_body.cache_info().misses,
                          contractions._jet_scan_body.cache_info().misses)
        nu = 'Caib,P~WCi,PWKCb->PWKCa'
        run({MU: (0, 1), nu: (1, 2)})
        before = misses()
        run({nu: (1, 2), MU: (0, 1)})
        run(((MU, (0, 1)), (nu, (1, 2))))
        self.assertEqual(misses(), before)
        run({MU: (0, 1), nu: (0, 2)})
        self.assertGreater(misses()[1], before[1])


if __name__ == '__main__':
    unittest.main()
