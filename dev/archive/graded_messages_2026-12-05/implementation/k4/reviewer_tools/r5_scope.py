#!/usr/bin/env python3
"""K4, fifth reviewer: the scope of part R's library diff, unit by unit: K3's `r4_scope.py` (every changed line of
t3toolbox/ by the unit it sits in, NAMED / MAYBE / UNNAMED / MISSING, lines over 120 columns, the signature alignment)
with part R's allowlist, written from K4_DESIGN_NOTE.md rev. 4 §1, §3.2 to §3.10, §7.1 (part R), D18, prose §0 (the
rows O5a to O5d, T1 to T4, U7), §1, §4, §6, and decisions 133 and 134 (O5 built; held per-mode variables read on the
engine's entry), before the build's diff was read line by line.
    python3 r5_scope.py BASE BUILD [-v]          # BASE = part T's tree (git archive HEAD), BUILD = part R's
Part R, by the note: the uniform methods take a PackedVectors only (`_require_packed`, `_require_index_array`,
`_require_no_edge` (R-D1), every sampling method's body, signature and docstring, the module PAIR, `unscale_coordinates`;
`_accept_packed`, `_check_sample` gone; `PackedVectors`' docstring for the two full-path references, R-D2);
`tucker_tensor_train._as_index` gone; `fitting`: `prepare_batch` final, `_is_packed` gone, `LocalModel.batch`,
`residual`, `jacobian` (+ a private helper), texts of the module, the batch class, `LocalModel`, `local_model`;
`optimizers`: the import of the frontend batch, the translation (`_old_fit`, `_old_draw`, `_translate`, the private
readers of an old sample), `_setup`, `_frontend_draw`, `mc_sgd`, `adam` (warning and docstring), `newton_cg` (texts,
its validation batch's order of checks), the module docstring and `_Setup`'s comment; `backend/optimizers.adam`'s
docstring; O5: `packing` (the private end of the ragged refusal, its callers' messages), `probing`'s per-mode reader,
the engine's ragged entry and the held per-mode variables, `_check_form` and the module docstring's sentence.
NOT part R (an UNNAMED there is a finding): anything else in the engine, the twins, `uniform_fitting`, `ut3_sampling`,
the frontend batch's methods, `PackedVectors`' methods, `manifold.py`, `__init__.py`.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'k3', 'reviewer_tools'))
import r4_scope  # noqa: E402

UT3 = 'UniformTuckerTensorTrain.'
TAN = 'UT3Tangent.'
_SAMPLING = ['entries', 'apply', 'probe', 'apply_corewise_transpose', 'entries_corewise_transpose',
             'probe_corewise_transpose', 'probe_corewise_tangent', 'probe_corewise_hessian', 'apply_corewise_tangent',
             'apply_corewise_hessian', 'entries_corewise_tangent', 'entries_corewise_hessian']
r4_scope.ALLOWED = {
    'uniform_tucker_tensor_train.py': (
        ['<module:docstring>', '_require_packed', '_require_index_array', '_require_no_edge', '_accept_packed',
         '_check_sample', 'PackedVectors', UT3 + 'unscale_coordinates'] + [UT3 + m for m in _SAMPLING],
        ['<module:import>', '_given_where_packed']),
    'uniform_manifold.py': (
        [TAN + m for m in ('probe', 'apply', 'entries', 'probe_transpose', 'apply_transpose', 'entries_transpose')],
        ['<module:import>']),
    'tucker_tensor_train.py': (['_as_index'], ['<module:import>']),
    'fitting.py': (
        ['<module:docstring>', 'LeastSquaresBatch', 'LocalModel', 'LocalModel.batch', 'LocalModel.residual',
         'LocalModel.jacobian', 'prepare_batch', '_is_packed', 'local_model'],
        ['<module:import>', 'LocalModel._*']),
    'optimizers.py': (
        ['<module:docstring>', '<module:import>', '_Setup', '_setup', '_frontend_draw', '_old_fit', '_old_draw',
         '_translate', 'mc_sgd', 'adam', 'newton_cg'],
        ['_old_*']),
    'backend/optimizers.py': (['adam'], []),
    'backend/packing.py': (['_ragged_refusal_end', 'check_vectors'], ['check_*', '_*']),
    'backend/probing.py': ([], ['_*']),
    'backend/sampling_variables.py': (['<module:docstring>', '_check_form', 'sampling_variables'], ['_*']),
}

if __name__ == '__main__':
    r4_scope.main()
