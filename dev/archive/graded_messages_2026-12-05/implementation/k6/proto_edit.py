"""K6's measuring prototype: part A (additive) on a scratch copy of the tree.

Usage: python -B proto_edit.py ROOT A        (ROOT: a copy made by `git archive`; never the working tree)

Part A adds the eleven kind-first backend functions (jets: four; data_preparation: seven), their private readers
and cores, and the frontend's two rescale_coordinates functions, beside today's functions, which are not touched.
The texts are the design's (k6/prose_edits.md); the code is the fragments in k6/proto/. Each replacement is asserted
to occur exactly once. Part R is proto_edit_R.py.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def fragments(name):
    """The fragments of k6/proto/<name>, keyed by the marker line '# KEY (...)'."""
    text = open(os.path.join(HERE, 'proto', name)).read()
    parts = re.split(r'^# ([A-Z-]+) \(.*\)\n', text, flags=re.M)
    return {parts[i]: parts[i + 1].strip('\n') + '\n' for i in range(1, len(parts), 2)}


def edit(root, path, pairs):
    full = os.path.join(root, path)
    text = open(full).read()
    for old, new in pairs:
        n = text.count(old)
        assert n == 1, '%s: %d occurrences of %r' % (path, n, old[:80])
        text = text.replace(old, new)
    open(full, 'w').write(text)


def part_A(root):
    J = fragments('jets_A.py')
    edit(root, 't3toolbox/backend/jets.py', [
        ("    'taylor_to_derivatives',\n",
         "    'taylor_to_derivatives',\n    'probe_derivatives_to_taylor',\n    'apply_derivatives_to_taylor',\n"
         "    'probe_taylor_to_derivatives',\n    'apply_taylor_to_derivatives',\n"),
        ('\ndef _arrays(kind: str, value: typ.Any) -> typ.List[typ.Any]:',
         '\n' + J['PRIVATE-HELPERS'] + '\n\ndef _arrays(kind: str, value: typ.Any) -> typ.List[typ.Any]:'),
        ('\ndef derivatives_to_taylor(\n', '\n' + J['DERIVATIVE-CORE'] + '\n\ndef derivatives_to_taylor(\n'),
        ('\ndef derivative_block_weight_to_taylor(\n',
         '\n' + J['DERIVATIVE-PUBLIC'] + '\n\ndef derivative_block_weight_to_taylor(\n'),
    ])
    P = fragments('prep_A.py')
    edit(root, 't3toolbox/backend/data_preparation.py', [
        ('import typing as typ\n\nimport numpy as np\n\nimport t3toolbox.backend.packing as packing\n'
         'from t3toolbox.backend.jets import _kind_and_order, _lowest_precision_dtype, _require_kind\n',
         'import numbers\nimport typing as typ\n\nimport numpy as np\n\n'
         'import t3toolbox.backend.contractions as contractions\nimport t3toolbox.backend.packing as packing\n'
         'from t3toolbox.backend.jets import _kind_and_order, _lowest_precision_dtype, _require_kind\n'
         'from t3toolbox.backend.jets import _read_jet_axes, _require_one_array, _require_probe_data, _require_ragged\n'
         'from t3toolbox.backend.jets import _require_same_count\n'),
        ("    'data_block_norms',\n",
         "    'data_block_norms',\n    'probe_data_block_norms',\n    'apply_data_block_norms',\n"
         "    'entries_data_block_norms',\n"),
        ("    'rescale_direction',\n",
         "    'rescale_direction',\n    'probe_rescale_direction',\n    'apply_rescale_direction',\n"),
        ("    'rescale_coordinates',\n",
         "    'rescale_coordinates',\n    'probe_rescale_coordinates',\n    'apply_rescale_coordinates',\n"),
        ('\ndef equalizing_weight(\n', '\n' + P['BLOCK-NORMS'] + '\n\ndef equalizing_weight(\n'),
        ('\ndef rescale_coordinates(\n', '\n' + P['RESCALE-DIRECTION'] + '\n\ndef rescale_coordinates(\n'),
        ('\ndef t3_unscale_coordinates(\n', '\n' + P['RESCALE-COORDINATES'] + '\n\ndef t3_unscale_coordinates(\n'),
    ])
    F = fragments('fitting_A.py')
    edit(root, 't3toolbox/fitting.py', [
        ('    derivatives_to_taylor,\n    taylor_to_derivatives,\n',
         '    derivatives_to_taylor,\n    taylor_to_derivatives,\n    probe_derivatives_to_taylor,\n'
         '    apply_derivatives_to_taylor,\n    probe_taylor_to_derivatives,\n    apply_taylor_to_derivatives,\n'),
        ('    data_block_norms,\n    equalizing_weight,\n    rescale_direction,\n',
         '    data_block_norms,\n    probe_data_block_norms,\n    apply_data_block_norms,\n'
         '    entries_data_block_norms,\n    equalizing_weight,\n    rescale_direction,\n'
         '    probe_rescale_direction,\n    apply_rescale_direction,\n'),
        ("           'derivatives_to_taylor', 'taylor_to_derivatives', 'derivative_block_weight_to_taylor',\n",
         "           'derivatives_to_taylor', 'taylor_to_derivatives', 'derivative_block_weight_to_taylor',\n"
         "           'probe_derivatives_to_taylor', 'apply_derivatives_to_taylor', 'probe_taylor_to_derivatives',\n"
         "           'apply_taylor_to_derivatives',\n"),
        ("           'data_block_norms', 'equalizing_weight', 'rescale_direction', 'rescale_coordinates',\n",
         "           'data_block_norms', 'equalizing_weight', 'rescale_direction', 'rescale_coordinates',\n"
         "           'probe_data_block_norms', 'apply_data_block_norms', 'entries_data_block_norms',\n"
         "           'probe_rescale_direction', 'apply_rescale_direction',\n"
         "           'probe_rescale_coordinates', 'apply_rescale_coordinates',\n"),
        ('\n# ' + '-' * 98 + '\n# Layer dispatch for the model.',
         '\n' + F['FRONTEND'] + '\n\n# ' + '-' * 98 + '\n# Layer dispatch for the model.'),
    ])


if __name__ == '__main__':
    root, part = sys.argv[1], sys.argv[2]
    assert os.path.abspath(root) != os.path.abspath(os.path.join(HERE, '..', '..', '..', '..')), 'never the working tree'
    {'A': part_A}[part](root)
    print('part %s applied to %s' % (part, root))
