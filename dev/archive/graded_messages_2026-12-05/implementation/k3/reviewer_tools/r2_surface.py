#!/usr/bin/env python3
"""K3, second reviewer: the public surface of the modules K3 may touch, recorded per tree and diffed (reviewer 10's
r10_surface.py with K3's module list), plus the private names K3 deletes or keeps (by attribute presence).

    PYTHONPATH=<tree> python -B r2_surface.py OUT.json           # record one tree
    python3 r2_surface.py --diff OLD.json NEW.json                # added / removed / changed

Expected for K3 (design note §7.2): removed jets.check_sample and jets.check_data (public) and the private
jets._check_of_type_of_z, jets._require_input_jets; added the private sampling_variables._require_layout; CHANGED
only by annotation the index arguments (entries.*, the frontends' entries methods, index_to_one_hot, dense_entries,
the engine's `sample`) and the batch's three fields (D9). `tucker_tensor_train._as_index` STAYS (plan §4.2: deleted
in K4 with its last caller, the uniform frontend).
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'k1', 'reviewer_tools'))
import r10_surface  # noqa: E402

r10_surface.MODULES = (
    't3toolbox', 't3toolbox.fitting', 't3toolbox.optimizers', 't3toolbox.tucker_tensor_train', 't3toolbox.manifold',
    't3toolbox.uniform_tucker_tensor_train', 't3toolbox.uniform_manifold',
    't3toolbox.backend.packing', 't3toolbox.backend.jets', 't3toolbox.backend.entries', 't3toolbox.backend.probing',
    't3toolbox.backend.apply', 't3toolbox.backend.sampling_variables', 't3toolbox.backend.sampling_steps',
    't3toolbox.backend.sampling_definitions', 't3toolbox.backend.fitting', 't3toolbox.backend.uniform_fitting',
    't3toolbox.backend.ut3_sampling', 't3toolbox.backend.utv_sampling',
)
PRIVATE = (('t3toolbox.tucker_tensor_train', '_as_index'), ('t3toolbox.tucker_tensor_train', '_sample_shape'),
           ('t3toolbox.backend.jets', '_check_of_type_of_z'), ('t3toolbox.backend.jets', '_require_input_jets'),
           ('t3toolbox.backend.sampling_variables', '_require_layout'),
           ('t3toolbox.backend.packing', '_require_index_members'), ('t3toolbox.backend.packing', '_index_member'),
           ('t3toolbox.uniform_tucker_tensor_train', '_check_sample'), ('t3toolbox.fitting', '_is_packed'))

if __name__ == '__main__':
    if sys.argv[1] == '--diff':
        r10_surface.diff(sys.argv[2], sys.argv[3])
        a, b = (json.load(open(p)).get('__private__', {}) for p in sys.argv[2:4])
        for k in sorted(set(a) | set(b)):
            if a.get(k) != b.get(k):
                print('PRIVATE %s: %s -> %s' % (k, a.get(k), b.get(k)))
    else:
        r10_surface.record(sys.argv[1])
        import importlib
        rec = json.load(open(sys.argv[1]))
        rec['__private__'] = {'%s.%s' % (m, n): hasattr(importlib.import_module(m), n) for m, n in PRIVATE}
        json.dump(rec, open(sys.argv[1], 'w'), indent=1, sort_keys=True)
