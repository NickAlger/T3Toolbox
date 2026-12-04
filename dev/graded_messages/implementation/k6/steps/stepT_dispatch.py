"""K6 part T: ``tests/test_dispatch.py``, today's jax tests of the five functions; part A's ``_kind_first_cases`` and
its four tests call only the new names and are left alone.

- ``_jets_and_preparation_cases`` (read by ``test_jit_jets_and_data_preparation``): its loop over ``label`` (probe,
  apply) reads the five kind-first families from dicts keyed by the kind, made once in the method beside its imports
  (inline they pass 120 columns); the case names (the ``subTest`` labels) are unchanged. The entries kind's norms
  ``entries_data_block_norms``; the coordinates with no jets ``probe_rescale_coordinates``; the apply norms with no
  jets ``apply_data_block_norms``. **Left on today's call form:** the two "a packed probe array" cases of the
  converters (F7's acceptance, pinned: part R makes them refusals raised while tracing; the note's part R table).
- ``test_one_dispatch_over_all_the_inputs_of_a_call``, ``test_a_numpy_float64_array_with_a_jax_array_when_x64_is_off``:
  literal kinds, the kind-first names.
- ``test_the_frontend_rescale_coordinates_under_jit``: the loop over ``kind`` (probe, apply) reads the frontend's and
  the backend's function from dicts keyed by the kind.

    python3 -B stepT_dispatch.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_dispatch.py'
t = F[P]

# _jets_and_preparation_cases
t = sub(t, """        at the jet shapes ``(3,)`` and ``(1, 2)``; the entries kind with no jets.\"\"\"
        import t3toolbox.backend.jets as jets
        import t3toolbox.backend.data_preparation as prep
        rng = np.random.default_rng(0)
""", """        at the jet shapes ``(3,)`` and ``(1, 2)``; the entries kind with no jets.\"\"\"
        import t3toolbox.backend.jets as jets
        import t3toolbox.backend.data_preparation as prep
        to_taylor = {'probe': jets.probe_derivatives_to_taylor, 'apply': jets.apply_derivatives_to_taylor}
        to_derivatives = {'probe': jets.probe_taylor_to_derivatives, 'apply': jets.apply_taylor_to_derivatives}
        block_norms = {'probe': prep.probe_data_block_norms, 'apply': prep.apply_data_block_norms}
        rescale_direction = {'probe': prep.probe_rescale_direction, 'apply': prep.apply_rescale_direction}
        rescale_coordinates = {'probe': prep.probe_rescale_coordinates, 'apply': prep.apply_rescale_coordinates}
        rng = np.random.default_rng(0)
""")
t = sub(t, """                    ('derivatives_to_taylor' + tag, lambda y, kind=label, order=order: jets.derivatives_to_taylor(kind, order, y), (y,)),
                    ('taylor_to_derivatives' + tag, lambda y, kind=label, order=order: jets.taylor_to_derivatives(kind, order, y), (y,)),
                    ('data_block_norms' + tag, lambda y, kind=label, order=order: prep.data_block_norms(kind, order, y), (y,)),
""", """                    ('derivatives_to_taylor' + tag,
                     lambda y, kind=label, order=order: to_taylor[kind](order, y), (y,)),
                    ('taylor_to_derivatives' + tag,
                     lambda y, kind=label, order=order: to_derivatives[kind](order, y), (y,)),
                    ('data_block_norms' + tag, lambda y, kind=label, order=order: block_norms[kind](order, y), (y,)),
""")
t = sub(t, """                     lambda sample, y, kind=label, order=order: prep.rescale_direction(kind, order, sample, y, 3.0), (sample, y)),
""", """                     lambda sample, y, kind=label, order=order: rescale_direction[kind](order, sample, y, 3.0),
                     (sample, y)),
""")
t = sub(t, """                     lambda sample, y, length, kind=label, order=order: prep.rescale_direction(kind, order, sample, y, length),
""", """                     lambda sample, y, length, kind=label, order=order:
                     rescale_direction[kind](order, sample, y, length),
""")
t = sub(t, """                     lambda sample, y, scales, kind=label, order=order: prep.rescale_coordinates(kind, order, sample, y, scales),
""", """                     lambda sample, y, scales, kind=label, order=order:
                     rescale_coordinates[kind](order, sample, y, scales),
""")
t = sub(t, """            ('data_block_norms/entries ()', lambda y: prep.data_block_norms('entries', (), y), (y_entries,)),
            ('rescale_coordinates, no jets/probe',
             lambda ww, y, scales: prep.rescale_coordinates('probe', (), ww, y, scales),
""", """            ('data_block_norms/entries ()', lambda y: prep.entries_data_block_norms(y), (y_entries,)),
            ('rescale_coordinates, no jets/probe',
             lambda ww, y, scales: prep.probe_rescale_coordinates((), ww, y, scales),
""")
t = sub(t, """            ('data_block_norms, no jets/apply', lambda y: prep.data_block_norms('apply', (), y), (f(rng.standard_normal(W)),)),
""", """            ('data_block_norms, no jets/apply', lambda y: prep.apply_data_block_norms((), y),
             (f(rng.standard_normal(W)),)),
""")

# test_one_dispatch_over_all_the_inputs_of_a_call
t = sub(t, """            'derivatives_to_taylor': jets.derivatives_to_taylor('probe', order, mixed),
            'taylor_to_derivatives': jets.taylor_to_derivatives('probe', order, mixed),
            'data_block_norms': prep.data_block_norms('probe', order, mixed),
            'rescale_direction, a jax length': (lambda out: (out[0][1], out[1]))(
                prep.rescale_direction('probe', order, line, y, jnp.asarray(2.0))),
            'rescale_direction, mixed data': (lambda out: (out[0][1], out[1]))(
                prep.rescale_direction('probe', order, line, mixed, 2.0)),
            'rescale_direction, one jax length of two': prep.rescale_direction('apply', (1, 2), plane, y_plane,
                                                                               [2.0, jnp.asarray(3.0)]),
            'rescale_coordinates, mixed scales': prep.rescale_coordinates('probe', order, line, y, jscales),
""", """            'derivatives_to_taylor': jets.probe_derivatives_to_taylor(order, mixed),
            'taylor_to_derivatives': jets.probe_taylor_to_derivatives(order, mixed),
            'data_block_norms': prep.probe_data_block_norms(order, mixed),
            'rescale_direction, a jax length': (lambda out: (out[0][1], out[1]))(
                prep.probe_rescale_direction(order, line, y, jnp.asarray(2.0))),
            'rescale_direction, mixed data': (lambda out: (out[0][1], out[1]))(
                prep.probe_rescale_direction(order, line, mixed, 2.0)),
            'rescale_direction, one jax length of two': prep.apply_rescale_direction((1, 2), plane, y_plane,
                                                                                     [2.0, jnp.asarray(3.0)]),
            'rescale_coordinates, mixed scales': prep.probe_rescale_coordinates(order, line, y, jscales),
""")

# test_a_numpy_float64_array_with_a_jax_array_when_x64_is_off
t = sub(t, """                        prep.rescale_direction('apply', (2,), [np.stack([jet, jet])], jet, jnp.asarray(2.0))[1],
                        prep.rescale_coordinates('apply', (), [jet], jet, [jnp.ones(4)])[0][0])
""", """                        prep.apply_rescale_direction((2,), [np.stack([jet, jet])], jet, jnp.asarray(2.0))[1],
                        prep.apply_rescale_coordinates((), [jet], jet, [jnp.ones(4)])[0][0])
""")

# test_the_frontend_rescale_coordinates_under_jit
t = sub(t, """            fn = lambda line, y, scales: fitting.rescale_coordinates(kind, order, line, y, scales)
            reference = prep.rescale_coordinates(kind, order, line, y, scales)
""", """            fn = lambda line, y, scales: {'probe': fitting.probe_rescale_coordinates,
                                          'apply': fitting.apply_rescale_coordinates}[kind](order, line, y, scales)
            reference = {'probe': prep.probe_rescale_coordinates, 'apply': prep.apply_rescale_coordinates}[kind](
                order, line, y, scales)
""")
F[P] = t
F.write()
