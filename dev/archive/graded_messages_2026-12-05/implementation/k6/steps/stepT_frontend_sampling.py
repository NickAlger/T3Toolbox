"""K6 part T: ``tests/test_frontend_sampling.py``, ``test_against_an_exact_polynomial_derivative`` (``kind`` in
``('probe', 'apply')``): its two conversions to derivatives read the kind-first converter from a dict keyed by the
kind, once for the module beside its ``MODULES``.

    python3 -B stepT_frontend_sampling.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_frontend_sampling.py'
t = F[P]
t = sub(t, """MODULES = {'probe': probing, 'apply': bapply, 'entries': bentries}
""", """MODULES = {'probe': probing, 'apply': bapply, 'entries': bentries}
TO_DERIVATIVES = {'probe': jets.probe_taylor_to_derivatives, 'apply': jets.apply_taylor_to_derivatives}
""")
t = sub(t, """                    got = jets.taylor_to_derivatives(kind, (n,), getattr(self.x, kind)(jets.affine_jet(ww, pp), (n,)))
""", """                    got = TO_DERIVATIVES[kind]((n,), getattr(self.x, kind)(jets.affine_jet(ww, pp), (n,)))
""")
t = sub(t, """                    self.assertLess(relerr(jets.taylor_to_derivatives(kind, (n,), dense), ref), 1e-10)
""", """                    self.assertLess(relerr(TO_DERIVATIVES[kind]((n,), dense), ref), 1e-10)
""")
F[P] = t
F.write()
