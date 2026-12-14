"""K6 part R, step 12: two additions after part R's reviewer's preparation (decisions 167, 168).

- ``tests/test_data_preparation.py`` (decision 168, the fold of decision 164): part A's
  ``test_the_block_norms_are_the_norms_of_the_blocks_in_the_block_shape`` asserted ``norms.shape == (d,) + F`` for
  the probe norms given as a list AND as a tuple; the fold kept the shape for the list (in
  ``test_the_block_norms_have_the_block_shape``) and only the values for the tuple (in
  ``test_the_block_norms_are_the_norms_of_the_blocks``). The shape assertion goes back into the latter, inside its
  existing subtest, for every kind and container (no subtest added).
- ``tests/test_dispatch.py`` (decision 167): the subtest labels and the local dict names that carried a deleted
  function's name become names that exist: the kind-first function's name where a label is per kind; for the two
  locals that span kinds, a neutral family word (``direction_rescalers``, ``coordinate_rescalers``, beside the
  neighbours ``to_taylor``, ``block_norms``); part A's docstring of ``_kind_first_cases`` names the frontend's two
  functions. No assertion, case or count changes. The labels before and after: ``k6/partR_progress.md``.

    python3 -B stepR12_tests_fold_and_labels.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])

# ----------------------------------------------------------------------------- test_data_preparation: the lost shape
P = 'tests/test_data_preparation.py'
F[P] = sub(F[P], '''                            self.assertIsInstance(norms, np.ndarray)
                            for norms_F, y_FX in zip(rows, per_mode(kind, y)):
''', '''                            self.assertIsInstance(norms, np.ndarray)
                            self.assertEqual(norms.shape, ((D,) if kind == 'probe' else ()) + F_of(order))
                            for norms_F, y_FX in zip(rows, per_mode(kind, y)):
''', 'data_preparation: the shape of the norms, a tuple of probe data too (decision 168)')

# ----------------------------------------------------------------- test_dispatch: labels and locals (decision 167)
P = 'tests/test_dispatch.py'
t = F[P]
t = sub(t, '''        rescale_direction = {'probe': prep.probe_rescale_direction, 'apply': prep.apply_rescale_direction}
        rescale_coordinates = {'probe': prep.probe_rescale_coordinates, 'apply': prep.apply_rescale_coordinates}
''', '''        direction_rescalers = {'probe': prep.probe_rescale_direction, 'apply': prep.apply_rescale_direction}
        coordinate_rescalers = {'probe': prep.probe_rescale_coordinates, 'apply': prep.apply_rescale_coordinates}
''', 'dispatch: the two locals')
t = sub(t, '''                    ('derivatives_to_taylor' + tag,
                     lambda y, kind=label, order=order: to_taylor[kind](order, y), (y,)),
                    ('taylor_to_derivatives' + tag,
                     lambda y, kind=label, order=order: to_derivatives[kind](order, y), (y,)),
                    ('data_block_norms' + tag, lambda y, kind=label, order=order: block_norms[kind](order, y), (y,)),
''', '''                    ('%s_derivatives_to_taylor' % label + tag,
                     lambda y, kind=label, order=order: to_taylor[kind](order, y), (y,)),
                    ('%s_taylor_to_derivatives' % label + tag,
                     lambda y, kind=label, order=order: to_derivatives[kind](order, y), (y,)),
                    ('%s_data_block_norms' % label + tag,
                     lambda y, kind=label, order=order: block_norms[kind](order, y), (y,)),
''', 'dispatch: the converters and the norms, per kind')
t = sub(t, '''                    ('rescale_direction' + tag,
                     lambda sample, y, kind=label, order=order: rescale_direction[kind](order, sample, y, 3.0),
                     (sample, y)),
                    ('rescale_direction, the length an array' + tag,      # traced under jit; closed over in the mixed case
                     lambda sample, y, length, kind=label, order=order:
                     rescale_direction[kind](order, sample, y, length),
                     (sample, y, lengths)),
                    ('rescale_coordinates' + tag,
                     lambda sample, y, scales, kind=label, order=order:
                     rescale_coordinates[kind](order, sample, y, scales),
                     (sample, y, scales)),
''', '''                    ('%s_rescale_direction' % label + tag,
                     lambda sample, y, kind=label, order=order: direction_rescalers[kind](order, sample, y, 3.0),
                     (sample, y)),
                    # the length: traced under jit; closed over in the mixed case
                    ('%s_rescale_direction, the length an array' % label + tag,
                     lambda sample, y, length, kind=label, order=order:
                     direction_rescalers[kind](order, sample, y, length),
                     (sample, y, lengths)),
                    ('%s_rescale_coordinates' % label + tag,
                     lambda sample, y, scales, kind=label, order=order:
                     coordinate_rescalers[kind](order, sample, y, scales),
                     (sample, y, scales)),
''', 'dispatch: the rescalings, per kind')
t = sub(t, '''            ('data_block_norms/entries ()', lambda y: prep.entries_data_block_norms(y), (y_entries,)),
            ('rescale_coordinates, no jets/probe',
''', '''            ('entries_data_block_norms ()', lambda y: prep.entries_data_block_norms(y), (y_entries,)),
            ('probe_rescale_coordinates, no jets',
''', 'dispatch: the entries norms, the coordinates with no jets')
t = sub(t, '''            ('data_block_norms, no jets/apply', lambda y: prep.apply_data_block_norms((), y),
''', '''            ('apply_data_block_norms, no jets', lambda y: prep.apply_data_block_norms((), y),
''', 'dispatch: the apply norms with no jets')
t = sub(t, '''            'derivatives_to_taylor': jets.probe_derivatives_to_taylor(order, mixed),
            'taylor_to_derivatives': jets.probe_taylor_to_derivatives(order, mixed),
            'data_block_norms': prep.probe_data_block_norms(order, mixed),
            'rescale_direction, a jax length': (lambda out: (out[0][1], out[1]))(
''', '''            'probe_derivatives_to_taylor': jets.probe_derivatives_to_taylor(order, mixed),
            'probe_taylor_to_derivatives': jets.probe_taylor_to_derivatives(order, mixed),
            'probe_data_block_norms': prep.probe_data_block_norms(order, mixed),
            'probe_rescale_direction, a jax length': (lambda out: (out[0][1], out[1]))(
''', 'dispatch: one dispatch over all the inputs, the keys (1)')
t = sub(t, '''            'rescale_direction, mixed data': (lambda out: (out[0][1], out[1]))(
''', '''            'probe_rescale_direction, mixed data': (lambda out: (out[0][1], out[1]))(
''', 'dispatch: one dispatch over all the inputs, the keys (2)')
t = sub(t, '''            'rescale_direction, one jax length of two': prep.apply_rescale_direction((1, 2), plane, y_plane,
                                                                                     [2.0, jnp.asarray(3.0)]),
            'rescale_coordinates, mixed scales': prep.probe_rescale_coordinates(order, line, y, jscales),
''', '''            'apply_rescale_direction, one jax length of two': prep.apply_rescale_direction((1, 2), plane, y_plane,
                                                                                           [2.0, jnp.asarray(3.0)]),
            'probe_rescale_coordinates, mixed scales': prep.probe_rescale_coordinates(order, line, y, jscales),
''', 'dispatch: one dispatch over all the inputs, the keys (3)')
t = sub(t, '''        """(name, function of arrays only, numpy arguments) for the eleven kind-first functions of ``backend.jets`` and
        ``backend.data_preparation`` and the frontend's two ``rescale_coordinates``: probe (a tuple per mode) and apply
        at the jet shapes ``(3,)`` and ``(1, 2)``, the entries kind's norms, the coordinates with no jets; the order and
        the length static where a number, the length traced where an array."""
''', '''        """(name, function of arrays only, numpy arguments) for the eleven kind-first functions of ``backend.jets`` and
        ``backend.data_preparation`` and the frontend's ``probe_`` and ``apply_rescale_coordinates``: probe (a tuple
        per mode) and apply at the jet shapes ``(3,)`` and ``(1, 2)``, the entries kind's norms, the coordinates with
        no jets; the order and the length static where a number, the length traced where an array."""
''', 'dispatch: _kind_first_cases, the docstring')
F[P] = t
F.write()
