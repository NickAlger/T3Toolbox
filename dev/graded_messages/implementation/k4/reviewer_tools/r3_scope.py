#!/usr/bin/env python3
"""K4, third reviewer: the scope of part A's library diff, unit by unit: K3's `r4_scope.py` (every changed line of
t3toolbox/ by the unit it sits in, NAMED / MAYBE / UNNAMED / MISSING, lines over 120 columns, the signature alignment)
with part A's allowlist, written from K4_DESIGN_NOTE.md rev. 4 §1 and §7.1, prose §0 to §3 and §4's preamble, §4.5 to
§4.7, before the build was read.

    python3 r3_scope.py BASE BUILD [-v]

Part A, by the note: PackedVectors (class, pytree, __all__, top-level export, the module sentence); the private
refuser `_require_packed` and its helpers; the uniform methods that take a per-mode `ww` / `c` / `scales` accept a
PackedVectors beside today's forms (the ENTRIES methods are not part A's: they must not change); the frontend
LeastSquaresBatch and `prepare_batch` (who, what); `_setup`, `_frontend_draw`, the optimizers passing `who`; the backend
batch's `__repr__`, `_read_kind_and_order` and one sentence. NOT part A (an UNNAMED or a changed line there is a
finding): the translation (`_old_fit`, `_old_draw`, `_translate`), `LocalModel`, `_as_index`, `_check_sample`,
`_is_packed`, anything else of the backend, the entries methods, `tucker_tensor_train.py`, `manifold.py`.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'k3', 'reviewer_tools'))
import r4_scope  # noqa: E402

UT3 = 'UniformTuckerTensorTrain.'
r4_scope.ALLOWED = {
    'backend/fitting.py': (
        ['LeastSquaresBatch', 'LeastSquaresBatch.__init__', 'LeastSquaresBatch.__repr__', '_read_kind_and_order'],
        ['<module:other>']),
    'uniform_tucker_tensor_train.py': (
        ['<module:docstring>', '<module:import>', '<module:__all__>', '<module:other>',     # the pytree registration
         'PackedVectors', 'PackedVectors.*', '_require_packed', '_given_where_packed', '_accept_packed',
         UT3 + 'apply', UT3 + 'probe', UT3 + 'apply_corewise_transpose', UT3 + 'probe_corewise_transpose',
         UT3 + 'probe_corewise_tangent', UT3 + 'probe_corewise_hessian', UT3 + 'apply_corewise_tangent',
         UT3 + 'apply_corewise_hessian', UT3 + 'unscale_coordinates'],
        ['_real_slots', '_*']),                     # an unnamed private helper of the class: read it
    'uniform_manifold.py': (
        ['UT3Tangent.probe', 'UT3Tangent.apply', 'UT3Tangent.probe_transpose', 'UT3Tangent.apply_transpose'],
        ['<module:import>']),
    '__init__.py': (
        ['<module:docstring>', '<module:import>', '<module:__all__>'],
        []),
    'fitting.py': (
        ['<module:import>', 'LeastSquaresBatch', 'LeastSquaresBatch.*', 'prepare_batch', 'local_model',
         '<module:other>'],                         # the frontend batch's pytree registration
        ['<module:docstring>', '_*']),
    'optimizers.py': (
        ['_setup', '_frontend_draw', 'newton_cg', 'gradient_descent', 'mc_sgd', 'adam'],
        ['<module:import>', '<module:docstring>']),
}

if __name__ == '__main__':
    r4_scope.main()
