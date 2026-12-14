"""K6 part T: ``tests/test_jets.py``, ``TestDerivativeData`` (today's tests of the two converters); part A's
``TestTheKindFirstConverters`` calls only the new names and is left alone.

A literal kind: the kind-first name. A kind passed as a variable: two dicts keyed by the kind, once for the module
(inline they pass 120 columns), read at the call. ``test_slot_by_slot_and_the_round_trip``'s ``CASES`` include the
entries kind, for which the converters have no successor: in that test the two dicts gain an entries entry that is
today's call (``derivatives_to_taylor('entries', ...)``, ``taylor_to_derivatives('entries', ...)``), which part R
removes with those cases (decision 163 (2)). Left on today's call form: ``test_the_dtype_is_kept_and_an_unknown_kind_raises``'
unknown kind (part R's node; its dtype rows are the apply face's).

    python3 -B stepT_jets.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_jets.py'
t = F[P]
TO_T, TO_D = 'TO_TAYLOR[kind]', 'TO_DERIVATIVES[kind]'

# the kind-first converters keyed by the kind, once for the module (inline they pass 120 columns)
t = sub(t, """         for W, extra in (((7,), ()), ((), ()), ((2, 3), ()), ((7,), (2, 3)))]     # extra: the stacks K + C
""", """         for W, extra in (((7,), ()), ((), ()), ((2, 3), ()), ((7,), (2, 3)))]     # extra: the stacks K + C
TO_TAYLOR = {'probe': jets.probe_derivatives_to_taylor, 'apply': jets.apply_derivatives_to_taylor}
TO_DERIVATIVES = {'probe': jets.probe_taylor_to_derivatives, 'apply': jets.apply_taylor_to_derivatives}
""")

# test_an_analytic_function: apply
t = sub(t, """        self.assertLessEqual(relerr(jets.derivatives_to_taylor('apply', (6,), derivatives), taylor), TOL)
        self.assertLessEqual(relerr(jets.taylor_to_derivatives('apply', (6,), taylor), derivatives), TOL)
""", """        self.assertLessEqual(relerr(jets.apply_derivatives_to_taylor((6,), derivatives), taylor), TOL)
        self.assertLessEqual(relerr(jets.apply_taylor_to_derivatives((6,), taylor), derivatives), TOL)
""")
t = sub(t, """        self.assertLessEqual(relerr(jets.derivatives_to_taylor('apply', (3, 4), derivatives), taylor), TOL)
        self.assertLessEqual(relerr(jets.taylor_to_derivatives('apply', (3, 4), taylor), derivatives), TOL)
""", """        self.assertLessEqual(relerr(jets.apply_derivatives_to_taylor((3, 4), derivatives), taylor), TOL)
        self.assertLessEqual(relerr(jets.apply_taylor_to_derivatives((3, 4), taylor), derivatives), TOL)
""")
# test_against_mixed_partial_derivatives_of_a_polynomial_in_two_variables: kind in apply, probe
t = sub(t, """                        per_mode(kind, coefficients), per_mode(kind, jets.taylor_to_derivatives(kind, order, coefficients)),
                        per_mode(kind, jets.derivatives_to_taylor(kind, order,
                                                                  jets.taylor_to_derivatives(kind, order, coefficients)))):
""", """                        per_mode(kind, coefficients), per_mode(kind, %s(order, coefficients)),
                        per_mode(kind, %s(order, %s(order, coefficients)))):
""" % (TO_D, TO_T, TO_D))
# test_against_derivatives_of_the_dense_tensor_s_outputs: apply, then probe
t = sub(t, """        self.assertLessEqual(relerr(jets.derivatives_to_taylor('apply', order, apply_derivatives), apply_taylor), 1e-11)
        self.assertLessEqual(relerr(jets.taylor_to_derivatives('apply', order, apply_taylor), apply_derivatives), 1e-11)
""", """        self.assertLessEqual(relerr(jets.apply_derivatives_to_taylor(order, apply_derivatives), apply_taylor), 1e-11)
        self.assertLessEqual(relerr(jets.apply_taylor_to_derivatives(order, apply_taylor), apply_derivatives), 1e-11)
""")
t = sub(t, """        converted = jets.derivatives_to_taylor('probe', order, probe_derivatives)
""", """        converted = jets.probe_derivatives_to_taylor(order, probe_derivatives)
""")
t = sub(t, """            self.assertLessEqual(relerr(jets.taylor_to_derivatives('probe', order, probe_taylor)[i][:3],
""", """            self.assertLessEqual(relerr(jets.probe_taylor_to_derivatives(order, probe_taylor)[i][:3],
""")
# test_slot_by_slot_and_the_round_trip: kind in probe, apply, entries (CASES)
t = sub(t, """        rng = np.random.default_rng(7)
        for kind, order, W, extra in CASES:
            jet = random_jet(rng, kind, order, W, extra)
            taylor = jets.derivatives_to_taylor(kind, order, jet)
            derivatives = jets.taylor_to_derivatives(kind, order, jet)
            back = jets.taylor_to_derivatives(kind, order, taylor)
""", """        rng = np.random.default_rng(7)
        to_taylor = dict(TO_TAYLOR, entries=lambda order, y: jets.derivatives_to_taylor('entries', order, y))
        to_derivatives = dict(TO_DERIVATIVES, entries=lambda order, y: jets.taylor_to_derivatives('entries', order, y))
        for kind, order, W, extra in CASES:
            jet = random_jet(rng, kind, order, W, extra)
            taylor = to_taylor[kind](order, jet)
            derivatives = to_derivatives[kind](order, jet)
            back = to_derivatives[kind](order, taylor)
""")
# test_the_dtype_is_kept_and_an_unknown_kind_raises (part R's node): the dtype rows are the apply face's
t = sub(t, """        self.assertEqual(jets.taylor_to_derivatives('apply', (3,), y32).dtype, np.float32)
""", """        self.assertEqual(jets.apply_taylor_to_derivatives((3,), y32).dtype, np.float32)
""")
t = sub(t, """        self.assertEqual(jets.taylor_to_derivatives('apply', (1, 2), np.ones((2, 3), dtype=np.float32)).dtype, np.float32)
""", """        self.assertEqual(jets.apply_taylor_to_derivatives((1, 2), np.ones((2, 3), dtype=np.float32)).dtype, np.float32)
""")
F[P] = t
F.write()
