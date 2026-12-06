#!/usr/bin/env python3
"""Reviewer 9: part4_sites.py keeps a `weight=` site by its callee's bare NAME, in any file. This lists every KEEP site
whose file is not the one the KEEP reason names (a call of the harness from another test file is expected; anything
else is a site the name-keyed table may have kept by accident).

    python3 k1/part4_sites.py ROOT --detail > SITES.txt; python3 r9_keep_check.py SITES.txt
"""
import re
import sys

KEEPFILE = {'old_vocabulary': 'tests/_fits.py', 'old_model': 'tests/_fits.py', 'factory': 'tests/_fits.py',
            '_fmodel': 'tests/test_dispatch.py', '_model': 'tests/test_fitting.py', '_pair': 'tests/test_fitting.py',
            '_probe_weight': 'tests/backend/test_curvature.py', 'weighted_residual': 'tests/oracle_sweeps/oracle.py',
            'weighted_residual_full': 'tests/oracle_sweeps/oracle.py', 'weighted_full': 'tests/oracle_sweeps/oracle.py',
            'misfit': 'tests/oracle_sweeps/oracle.py', 'misfit_full': 'tests/oracle_sweeps/oracle.py',
            'build_exact_model': 'tests/oracle_sweeps/sweep_exact.py',
            'sampling_matrix': 'tests/oracle_sweeps/sweep_exact.py', 'build_model': 'tests/oracle_sweeps/sweep_models.py',
            'hand_objective': 'tests/oracle_sweeps/sweep_optimizers.py', 'dict': 'tests/oracle_sweeps/sweep_optimizers.py',
            'twin': 'tests/_generic_twin.py', 'loop': 'tests/test_dense_oracle.py',
            'weight_of': 'tests/test_sampling_definitions.py', 'weighted': 'tests/test_sampling_definitions.py',
            'function': 'tests/test_engine_data_space.py', 'mode_weights': 'tests/test_jets.py',
            'objective': 'tests/test_jets.py', 'dense_sums': 'tests/test_block_sums.py',
            'engine_weight': 'tests/test_block_sums.py', 'query': 'tests/test_sampling_typed.py',
            'run': 'tests/test_sampling_typed.py', '_old_gradient_descent': 't3toolbox/optimizers.py',
            '_old_mc_sgd': 't3toolbox/optimizers.py', '_old_newton_cg': 't3toolbox/optimizers.py',
            '_old_fit': 't3toolbox/optimizers.py', '_old_draw': 't3toolbox/optimizers.py',
            '_canonical_weight': 't3toolbox/fitting.py'}
cur, n = None, 0
for line in open(sys.argv[1]):
    m = re.match(r'^(\S+) \| ', line)
    if m:
        cur = m.group(1)
        continue
    m = re.match(r'^\s+(W=|DEF|\.w|\'w\')\s+KEEP\s+(\d+)\s+(\S+)', line)
    if m and m.group(3) in KEEPFILE and cur != KEEPFILE[m.group(3)]:
        n += 1
        print('%s:%s  %s %s  (the reason names %s)' % (cur, m.group(2), m.group(1), m.group(3), KEEPFILE[m.group(3)]))
print('%d KEEP sites outside the file their reason names' % n)
