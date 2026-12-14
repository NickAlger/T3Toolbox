"""K6 part T: ``tests/test_optimizers_frontend.py``, ``TestFrontendOnlyAndUserOracles._fit_body`` (a probe fit from
derivative data through ``t3toolbox.fitting`` alone): ``fitting.taylor_to_derivatives('probe', ...)`` becomes
``fitting.probe_taylor_to_derivatives(...)``.

    python3 -B stepT_optimizers_frontend.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_optimizers_frontend.py'
t = F[P]
t = sub(t, """        derivatives = fitting.taylor_to_derivatives('probe', (order,), target.probe(line, (order,)))   # the data
""", """        derivatives = fitting.probe_taylor_to_derivatives((order,), target.probe(line, (order,)))      # the data
""")
F[P] = t
F.write()
