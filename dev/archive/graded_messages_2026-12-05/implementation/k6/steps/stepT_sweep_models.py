"""K6 part T: ``tests/oracle_sweeps/sweep_models.py`` (the model sweep's jacobian check of the two derivative kinds,
``kind`` one of ``'probe_derivatives'``, ``'apply_derivatives'`` there: ``kind.endswith('_derivatives')``).

The kind the converter was given, ``'probe' if kind.startswith('probe') else 'apply'``, now keys a dict of the two
kind-first converters: ``'probe'`` -> ``jets.probe_taylor_to_derivatives`` (``Jp_lib`` a tuple, or a list of the
packed result's real slices), ``'apply'`` -> ``jets.apply_taylor_to_derivatives`` (one array).

    python3 -B stepT_sweep_models.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/oracle_sweeps/sweep_models.py'
t = F[P]
t = sub(t, """        Jp_lib = jets.taylor_to_derivatives('probe' if kind.startswith('probe') else 'apply', (order,), Jp_lib)
""", """        Jp_lib = {'probe': jets.probe_taylor_to_derivatives, 'apply': jets.apply_taylor_to_derivatives}[
            'probe' if kind.startswith('probe') else 'apply']((order,), Jp_lib)
""")
F[P] = t
F.write()
