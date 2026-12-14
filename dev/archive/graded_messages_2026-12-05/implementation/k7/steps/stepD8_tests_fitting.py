"""K7 part D, step 8: ``tests/test_fitting.py`` (K7_DESIGN_NOTE.md §2 D, G-1 with m2; §5 "G-1's regression").

A new class ``TestTheUniformSameFrameGuard`` (``new_tests/fitting_G1.py.txt``), after ``TestUniformLayerLocalModel``:
both halves of the bug in the three modes (safe, ``unsafe()``, ``jax.jit``), with the words; the imports it needs.

    python3 -B stepD8_tests_fitting.py TREE
"""
import pathlib
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_fitting.py'
NEW = (pathlib.Path(__file__).parent / 'new_tests' / 'fitting_G1.py.txt').read_text()
t = F[P]
t = sub(t, 'import unittest\n\nimport numpy as np\n',
        'import contextlib\nimport dataclasses as dc\nimport unittest\n\nimport numpy as np\n', 'the imports')
t = sub(t, 'import t3toolbox.corewise as cw\n',
        'import t3toolbox.corewise as cw\nimport t3toolbox.safety as safety\n'
        'from t3toolbox.backend.common import jax_available\n', 'the imports')
t = sub(t, '''        p_other = ut3m.UNIFORM_MANIFOLD.randn(ut3m.UNIFORM_MANIFOLD.frame(other))
        with self.assertRaises(ValueError):
            m.gn_hessian(p_other)
''', '''        p_other = ut3m.UNIFORM_MANIFOLD.randn(ut3m.UNIFORM_MANIFOLD.frame(other))
        with self.assertRaises(ValueError):
            m.gn_hessian(p_other)
''' + NEW, 'the new class')
F[P] = t
F.write()
