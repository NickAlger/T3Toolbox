#!/usr/bin/env python3
"""F14's selection: every test method whose body has an ``assertRaises``/``assertRaisesRegex`` (or ``pytest.raises``)
that may expect a ``TypeError`` (``TypeError``, ``Exception``, or a tuple of them; the argument read as text) and that
names a uniform object or the fitting frontend (``ut3``, ``Uniform``, ``UNIFORM``, ``ux``, ``xu``, ``UT3``,
``fitting.``, ``newton_cg``, ``mc_sgd``, ``adam``, ``gradient_descent``, ``local_model``). Prints pytest node ids.

    python3 f14_select.py REPO
"""
import ast
import os
import re
import sys

REPO = sys.argv[1]
UNI = re.compile(r'\b(ut3m?|Uniform\w*|UNIFORM\w*|ux\w*|xu\w*|UT3\w*|fitting\.|newton_cg|mc_sgd|adam|'
                 r'gradient_descent|local_model)\b')
RAISE = re.compile(r'(assertRaises(Regex)?|raises)\(\s*\(?[^)]*\b(TypeError|Exception)\b')
for d, _, fs in os.walk(os.path.join(REPO, 'tests')):
    for f in sorted(fs):
        if not (f.startswith('test_') and f.endswith('.py')):
            continue
        path = os.path.join(d, f)
        src = open(path).read()
        tree = ast.parse(src)
        for cls in tree.body:
            if not isinstance(cls, ast.ClassDef):
                continue
            for fn in cls.body:
                if isinstance(fn, ast.FunctionDef) and fn.name.startswith('test'):
                    seg = ast.get_source_segment(src, fn) or ''
                    if RAISE.search(seg) and (UNI.search(seg) or "--all" in sys.argv):
                        print('%s::%s::%s' % (os.path.relpath(path, REPO), cls.name, fn.name))
