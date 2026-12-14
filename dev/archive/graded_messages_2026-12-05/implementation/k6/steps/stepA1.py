"""K6 part A, step 1: ``backend/jets.py`` (K6_DESIGN_NOTE.md §1, §3.1 row 1, §7.1 part A; prose_edits.md §2).

Added, beside today's functions (which are not touched): the readers ``_is_packed_vectors``, ``_require_ragged``,
``_require_probe_data``, ``_require_one_array``, ``_require_same_count`` (after ``_lowest_precision_dtype``), the core
``_factorial_scaled`` (before ``derivatives_to_taylor``), and the four kind-first converters
``probe_derivatives_to_taylor``, ``apply_derivatives_to_taylor``, ``probe_taylor_to_derivatives``,
``apply_taylor_to_derivatives`` (before ``derivative_block_weight_to_taylor``); their four names in ``__all__``. The
texts are prose_edits.md §2's, from ``new_code/``.

    python3 -B stepA1.py TREE
"""
import pathlib
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
NEW = pathlib.Path(__file__).parent / 'new_code'
code = lambda name: (NEW / (name + '.py.txt')).read_text()

J = 't3toolbox/backend/jets.py'
t = F[J]
t = sub(t, "    'taylor_to_derivatives',\n",
        "    'taylor_to_derivatives',\n    'probe_derivatives_to_taylor',\n    'apply_derivatives_to_taylor',\n"
        "    'probe_taylor_to_derivatives',\n    'apply_taylor_to_derivatives',\n", 'jets: __all__')
t = sub(t, '\ndef _arrays(kind: str, value: typ.Any) -> typ.List[typ.Any]:',
        '\n' + code('PRIVATE-HELPERS') + '\n\ndef _arrays(kind: str, value: typ.Any) -> typ.List[typ.Any]:',
        'jets: the readers')
t = sub(t, '\ndef derivatives_to_taylor(\n', '\n' + code('DERIVATIVE-CORE') + '\n\ndef derivatives_to_taylor(\n',
        'jets: the core')
t = sub(t, '\ndef derivative_block_weight_to_taylor(\n',
        '\n' + code('DERIVATIVE-PUBLIC') + '\n\ndef derivative_block_weight_to_taylor(\n', 'jets: the converters')
F[J] = t
F.write()
