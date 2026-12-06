#!/usr/bin/env python3
"""K1 part 4, review r1 finding 2: the pins of the old call form's derivative kinds at order 2 with no weight (the
translation's k! table as the block weight), taken on another tree's own test helpers.
    PYTHONPATH=<tree> python -B part4_pin_order2.py <tree>      # <tree>: a git archive of 282b46a9 (or v2026.5.0)
Prints, per case, (the last loss, the norm of the result's dense tensor) as TestTheTranslation.PINNED holds them, from
`newton_cg(MANIFOLD, kind, sample, data, _tr_x0(), weight=None, order=2, max_newton=6)` on `_tr_problem(kind, 2)` of
that tree's tests/test_optimizers_frontend.py (the same helpers and the same `nc` as the pinned weight forms)."""
import os, sys
import numpy as np
tree = sys.argv[1]
sys.path.insert(0, os.path.join(tree, 'tests'))
import test_optimizers_frontend as T                    # noqa: E402  (the tree's own helpers)
import t3toolbox.manifold as t3m                        # noqa: E402
import t3toolbox.optimizers as topt                     # noqa: E402
for name, kind in (('Q_applyd2_noweight', 'apply_derivatives'), ('R_probed2_noweight', 'probe_derivatives')):
    sample, data = T._tr_problem(kind, 2)
    x, stats = topt.newton_cg(t3m.MANIFOLD, kind, sample, data, T._tr_x0(), weight=None, order=2, max_newton=6)
    print("'%s': (%r, %r)," % (name, float(stats['losses'][-1]), float(np.linalg.norm(np.asarray(x.to_dense())))))
