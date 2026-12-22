"""K6 part A, step 2: ``backend/data_preparation.py`` (K6_DESIGN_NOTE.md §1, §3.1 rows 2 to 4, §7.1 part A;
prose_edits.md §2).

Added, beside today's functions (which are not touched): ``probe_data_block_norms``, ``apply_data_block_norms``,
``entries_data_block_norms`` (before ``equalizing_weight``); the readers ``_read_lengths``, ``_read_direction_order``
and ``probe_rescale_direction``, ``apply_rescale_direction`` (before ``rescale_coordinates``);
``probe_rescale_coordinates``, ``apply_rescale_coordinates`` (before ``t3_unscale_coordinates``); their seven names in
``__all__``, each beside the name it replaces; the imports ``numbers``, ``contractions`` (the jet shape's one reader:
the import graph's one new edge, note §7.3) and ``jets``' readers.

    python3 -B stepA2.py TREE
"""
import pathlib
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
NEW = pathlib.Path(__file__).parent / 'new_code'
code = lambda name: (NEW / (name + '.py.txt')).read_text()

P = 't3toolbox/backend/data_preparation.py'
t = F[P]
t = sub(t, 'import typing as typ\n\nimport numpy as np\n\nimport t3toolbox.backend.packing as packing\n'
           'from t3toolbox.backend.jets import _kind_and_order, _lowest_precision_dtype, _require_kind\n',
        'import numbers\nimport typing as typ\n\nimport numpy as np\n\n'
        'import t3toolbox.backend.contractions as contractions\nimport t3toolbox.backend.packing as packing\n'
        'from t3toolbox.backend.jets import _kind_and_order, _lowest_precision_dtype, _require_kind\n'
        'from t3toolbox.backend.jets import _read_jet_axes, _require_one_array, _require_probe_data, _require_ragged\n'
        'from t3toolbox.backend.jets import _require_same_count\n', 'prep: the imports')
t = sub(t, "    'data_block_norms',\n",
        "    'data_block_norms',\n    'probe_data_block_norms',\n    'apply_data_block_norms',\n"
        "    'entries_data_block_norms',\n", 'prep: __all__, the norms')
t = sub(t, "    'rescale_direction',\n",
        "    'rescale_direction',\n    'probe_rescale_direction',\n    'apply_rescale_direction',\n",
        'prep: __all__, the direction')
t = sub(t, "    'rescale_coordinates',\n",
        "    'rescale_coordinates',\n    'probe_rescale_coordinates',\n    'apply_rescale_coordinates',\n",
        'prep: __all__, the coordinates')
t = sub(t, '\ndef equalizing_weight(\n', '\n' + code('BLOCK-NORMS') + '\n\ndef equalizing_weight(\n', 'prep: the norms')
t = sub(t, '\ndef rescale_coordinates(\n', '\n' + code('RESCALE-DIRECTION') + '\n\ndef rescale_coordinates(\n',
        'prep: the direction')
t = sub(t, '\ndef t3_unscale_coordinates(\n', '\n' + code('RESCALE-COORDINATES') + '\n\ndef t3_unscale_coordinates(\n',
        'prep: the coordinates')
F[P] = t
F.write()
