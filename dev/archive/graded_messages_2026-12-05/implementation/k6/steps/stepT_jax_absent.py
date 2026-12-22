"""K6 part T: ``tests/test_jax_absent.py``, two subprocess scripts (outside the ``ast`` scan: the note's part R table
lists their two nodes as T's).

- The script of ``test_requests_for_jax_run_on_numpy_with_a_warning``: ``jets_.taylor_to_derivatives('probe', ...)``
  becomes ``jets_.probe_taylor_to_derivatives(...)``.
- ``_JETS_SCRIPT`` (``test_jets_the_checkers_and_data_preparation_run_without_jax``), its loop over the kinds probe,
  apply (at two jet shapes) and entries (at ``()``): the converters' round trip reads the kind-first converters from a
  dict keyed by the kind, the entries kind keeping today's call (no successor: decision 163 (2), part R removes it);
  the block norms the entries kind's ``entries_data_block_norms(y)`` or the dict's; the two rescalings (backend) and
  the frontend's ``rescale_coordinates`` (probe and apply only, as today) from dicts keyed by the kind.

    python3 -B stepT_jax_absent.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_jax_absent.py'
t = F[P]
t = sub(t, """derivatives = lambda y: jets_.taylor_to_derivatives('probe', (order,), y.probe(jets_.affine_jet(wwe, ppe), (order,)))
""", """derivatives = lambda y: jets_.probe_taylor_to_derivatives((order,), y.probe(jets_.affine_jet(wwe, ppe), (order,)))
""")
t = sub(t, """        on_numpy(jets.taylor_to_derivatives(kind, order, jets.derivatives_to_taylor(kind, order, y)))
        on_numpy(prep.equalizing_weight(prep.data_block_norms(kind, order, y)))
        if kind != 'entries':
            on_numpy(prep.rescale_direction(kind, order, sample, y, 2.0))
            on_numpy(prep.rescale_coordinates(kind, order, sample, y, scales))
            on_numpy(fitting.rescale_coordinates(kind, order, sample, y, scales))
""", """        if kind == 'entries':                                                   # the converters: no successor
            on_numpy(jets.taylor_to_derivatives(kind, order, jets.derivatives_to_taylor(kind, order, y)))
        else:
            on_numpy({'probe': jets.probe_taylor_to_derivatives, 'apply': jets.apply_taylor_to_derivatives}[kind](
                order, {'probe': jets.probe_derivatives_to_taylor, 'apply': jets.apply_derivatives_to_taylor}[kind](
                    order, y)))
        on_numpy(prep.equalizing_weight(prep.entries_data_block_norms(y) if kind == 'entries' else
                                        {'probe': prep.probe_data_block_norms,
                                         'apply': prep.apply_data_block_norms}[kind](order, y)))
        if kind != 'entries':
            on_numpy({'probe': prep.probe_rescale_direction, 'apply': prep.apply_rescale_direction}[kind](
                order, sample, y, 2.0))
            on_numpy({'probe': prep.probe_rescale_coordinates, 'apply': prep.apply_rescale_coordinates}[kind](
                order, sample, y, scales))
            on_numpy({'probe': fitting.probe_rescale_coordinates, 'apply': fitting.apply_rescale_coordinates}[kind](
                order, sample, y, scales))
""")
F[P] = t
F.write()
