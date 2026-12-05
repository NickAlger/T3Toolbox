"""K6 part A, step 3: ``fitting.py`` (K6_DESIGN_NOTE.md §1, §3.3, §7.1 part A; prose_edits.md §2).

Added, beside today's ``rescale_coordinates`` (not touched): the frontend's own ``probe_rescale_coordinates`` and
``apply_rescale_coordinates`` (before the banner "Layer dispatch for the model"); the nine new backend names
re-exported (the backend functions themselves) beside the names they replace, in the imports and in ``__all__``, with
the frontend's two in ``__all__``.

    python3 -B stepA3.py TREE
"""
import pathlib
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
NEW = pathlib.Path(__file__).parent / 'new_code'
code = lambda name: (NEW / (name + '.py.txt')).read_text()

P = 't3toolbox/fitting.py'
t = F[P]
t = sub(t, '    derivatives_to_taylor,\n    taylor_to_derivatives,\n',
        '    derivatives_to_taylor,\n    taylor_to_derivatives,\n    probe_derivatives_to_taylor,\n'
        '    apply_derivatives_to_taylor,\n    probe_taylor_to_derivatives,\n    apply_taylor_to_derivatives,\n',
        'fitting: the imports from jets')
t = sub(t, '    data_block_norms,\n    equalizing_weight,\n    rescale_direction,\n',
        '    data_block_norms,\n    probe_data_block_norms,\n    apply_data_block_norms,\n'
        '    entries_data_block_norms,\n    equalizing_weight,\n    rescale_direction,\n'
        '    probe_rescale_direction,\n    apply_rescale_direction,\n', 'fitting: the imports from data_preparation')
t = sub(t, "           'derivatives_to_taylor', 'taylor_to_derivatives', 'derivative_block_weight_to_taylor',\n",
        "           'derivatives_to_taylor', 'taylor_to_derivatives', 'derivative_block_weight_to_taylor',\n"
        "           'probe_derivatives_to_taylor', 'apply_derivatives_to_taylor', 'probe_taylor_to_derivatives',\n"
        "           'apply_taylor_to_derivatives',\n", 'fitting: __all__, the converters')
t = sub(t, "           'data_block_norms', 'equalizing_weight', 'rescale_direction', 'rescale_coordinates',\n",
        "           'data_block_norms', 'equalizing_weight', 'rescale_direction', 'rescale_coordinates',\n"
        "           'probe_data_block_norms', 'apply_data_block_norms', 'entries_data_block_norms',\n"
        "           'probe_rescale_direction', 'apply_rescale_direction',\n"
        "           'probe_rescale_coordinates', 'apply_rescale_coordinates',\n", 'fitting: __all__, the preparation')
t = sub(t, '\n# ' + '-' * 98 + '\n# Layer dispatch for the model.',
        '\n' + code('FRONTEND') + '\n\n# ' + '-' * 98 + '\n# Layer dispatch for the model.', 'fitting: the two functions')
F[P] = t
F.write()
