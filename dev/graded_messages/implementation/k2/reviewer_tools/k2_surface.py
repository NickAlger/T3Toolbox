#!/usr/bin/env python3
"""K2 reviewer: the public surface of the modules K2 may touch, recorded per tree and diffed (reviewer 10's
r10_surface.py with K2's module list).

    PYTHONPATH=<tree> python -B k2_surface.py OUT.json           # record one tree
    python3 k2_surface.py --diff OLD.json NEW.json                # added / removed / changed

Expected for K2 (plan §3.1, §3.3, §7 K2): added `t3toolbox.backend.packing` (form_of, pack_vectors, unpack_vectors,
pack_index, unpack_index, the checkers), `sampling_variables.frame_stack_shape`, `common.RaggedOrPacked` (and the
union alias if the maintainer wants one); signatures CHANGED only by annotation for xcat, xappend, xprepend,
affine_jet, probe_data_metric; nothing removed (the old checkers and packers stay until K3 / K5), unless the design
note says otherwise, name by name.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'k1', 'reviewer_tools'))
import r10_surface  # noqa: E402

r10_surface.MODULES = (
    't3toolbox',
    't3toolbox.fitting',
    't3toolbox.tucker_tensor_train',
    't3toolbox.uniform_tucker_tensor_train',
    't3toolbox.backend.common',
    't3toolbox.backend.contractions',
    't3toolbox.backend.packing',
    't3toolbox.backend.jets',
    't3toolbox.backend.data_preparation',
    't3toolbox.backend.fitting',
    't3toolbox.backend.uniform_fitting',
    't3toolbox.backend.sampling_variables',
    't3toolbox.backend.ut3_operations',
    't3toolbox.backend.ut3_sampling',
    't3toolbox.backend.utv_sampling',
)

_record = r10_surface.record


def _record_tolerant(path):
    import importlib
    keep = []
    for m in r10_surface.MODULES:
        try:
            importlib.import_module(m)
            keep.append(m)
        except ImportError as exc:                       # packing does not exist before K2
            print('not importable on this tree:', m, '(%s)' % exc)
    r10_surface.MODULES = tuple(keep)
    _record(path)


if __name__ == '__main__':
    if sys.argv[1] == '--diff':
        r10_surface.diff(sys.argv[2], sys.argv[3])
    else:
        _record_tolerant(sys.argv[1])
