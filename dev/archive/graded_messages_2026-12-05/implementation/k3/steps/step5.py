"""K3 part A, step 5: the four old checkers deleted from ``backend/jets.py`` (plan §1 step 5; prose §5.3 (a) to (d),
§5.15; note §3.7, D12), with their tests (``tests/test_jets.py``'s ``TestCheckers``: every row of its tables lives in
``tests/test_packing.py`` since K2), the scan's allowance for ``LeastSquaresBatch.check`` moved from the old checkers'
scan to ``packing``'s, and the last callers of the old checkers in the tests (``test_jax_absent``'s script 2) moved
onto ``packing``'s.

    python3 step5.py TREE
"""
import ast
import sys

from _edit import Files, fence, sub, wrap

F = Files(sys.argv[1])

# =============================================================== backend/jets.py (§5.3 (a) to (d))
P = 't3toolbox/backend/jets.py'
t = F[P]
assert 'def check_sample(' in t, 'built already'
t = sub(t, '''"""Jets of the sampling outputs: the dual jet, derivative data, the input jets, and the checkers of a sample and its
data.
''', '''"""Jets of the sampling outputs: the dual jet, derivative data and the input jets.
''')
t = sub(t, '\nFive groups of functions:\n', '\nFour groups of functions:\n')
t = sub(t, """- **Checkers.** :py:func:`check_sample` and :py:func:`check_data` raise a ``ValueError`` that names what is wrong
  with the form or the shape of a sample or its data (the batch's weights: its ``check``). They are checkers, not
  guarantees: no backend function calls them but :py:meth:`~t3toolbox.backend.fitting.LeastSquaresBatch.check`,
  itself a checker. A backend function given a wrong shape computes a wrong answer or fails deep inside; call the
  checker first if you want the error. Shapes are static, so every checker also runs under ``jax.jit``.
""", '\n' + fence('### 5.3 `backend/jets.py`', 0))
t = sub(t, """    # The checkers of a sample and its data
    'check_sample',
    'check_data',
]""", """]""")
start = t.index('######################################################################\n'
                '########    The checkers of a sample, its data and its weight    #####')
tail = t[start:]
names = [n.name for n in ast.parse(tail).body if isinstance(n, ast.FunctionDef)]
assert names == ['_require_input_jets', 'check_sample', '_check_of_type_of_z', 'check_data'], names
t = t[:start].rstrip('\n') + '\n'
F[P] = t

# =============================================================== tests/test_jets.py: TestCheckers
P = 'tests/test_jets.py'
t = F[P]
t = sub(t, '''"""``backend.jets``: the dual jet, derivative data and the checkers, in the jet shape; and their reach from
``t3toolbox.fitting`` and ``t3toolbox``.''', '''"""``backend.jets``: the dual jet and derivative data, in the jet shape; and their reach from ``t3toolbox.fitting``
and ``t3toolbox``.''')
t = sub(t, """5. **The checkers** (`TestCheckers`): each passes every good input and raises on each wrong form; the trap of a
   forgotten jet shape; no backend module calls one; the validators of ``pp`` are gone.""",
        """5. **The module** (`TestTheModule`): the validators of ``pp`` are gone; every public function has an example. (The
   checkers of a sample and its data are :py:mod:`~t3toolbox.backend.packing`'s, tested in ``tests/test_packing.py``.)""")
i = t.index('class TestCheckers(unittest.TestCase):\n')
j = t.index('    def test_the_validators_of_pp_are_gone(self):\n')
assert t.count('class TestCheckers(') == 1 and i < j
t = t[:i] + 'class TestTheModule(unittest.TestCase):\n\n' + t[j:]
F[P] = t

# =============================================================== tests/test_packing.py: the scan's allowance moved (D12)
P = 'tests/test_packing.py'
t = F[P]
t = sub(t, """    def test_no_backend_module_but_packing_names_its_checkers(self):
        names = {name for name in packing.__all__ if name.startswith('check_')}
        self.assertEqual(8, len(names))
        backend = pathlib.Path(t3toolbox.__file__).resolve().parent / 'backend'
        for path in sorted(backend.glob('*.py')):
            if path.name == 'packing.py':
                continue
            tree = ast.parse(path.read_text())
            used = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)} | \\
                {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
            with self.subTest(module=path.name):
                self.assertEqual(set(), used & names)
""", """    def test_no_backend_module_but_packing_names_its_checkers(self):
        \"\"\"Checkers, not guarantees: outside ``packing`` no backend module names one of its checkers but ``fitting.py``,
        inside ``LeastSquaresBatch.check`` only, itself a checker built from them (the allowance the old checkers of
        ``jets`` had, moved with the batch's ``check``); and no backend module calls a batch's ``check``.\"\"\"
        names = {name for name in packing.__all__ if name.startswith('check_')}
        self.assertEqual(8, len(names))
        backend = pathlib.Path(t3toolbox.__file__).resolve().parent / 'backend'
        for path in sorted(backend.glob('*.py')):
            if path.name == 'packing.py':
                continue
            tree = ast.parse(path.read_text())
            used = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)} | \\
                {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
            with self.subTest(module=path.name):
                if path.name == 'fitting.py':                               # only inside the batch's check
                    batch_checker = [node for cls in ast.walk(tree)
                                     if isinstance(cls, ast.ClassDef) and cls.name == 'LeastSquaresBatch'
                                     for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'check']
                    self.assertEqual(len(batch_checker), 1)
                    inner = {id(n) for f in batch_checker for n in ast.walk(f)}
                    inside = {n.attr for n in ast.walk(tree) if id(n) in inner and isinstance(n, ast.Attribute)}
                    outside = {n.attr for n in ast.walk(tree) if id(n) not in inner and isinstance(n, ast.Attribute)} \\
                        | {n.id for n in ast.walk(tree) if id(n) not in inner and isinstance(n, ast.Name)}
                    self.assertEqual(set(), outside & names)
                    self.assertEqual(names, inside & names)
                else:
                    self.assertEqual(set(), used & names)
                calls = {node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, 'id', None)
                         for node in ast.walk(tree) if isinstance(node, ast.Call)}
                self.assertNotIn('check', calls)                            # nothing in the backend calls it
""")
F[P] = t

# =============================================================== tests/test_jax_absent.py: script 2 onto packing's
P = 'tests/test_jax_absent.py'
t = F[P]
t = sub(t, "index = np.stack([rng.integers(0, n, size=W) for n in shape])\nscales =",
        "index = tuple(rng.integers(0, n, size=W) for n in shape)\nscales =")
t = sub(t, """        jets.check_sample(kind, order, sample, shape)
        jets.check_data(kind, order, sample, y)
""", """        if kind == 'entries':                                                   # packing's checkers (K3)
            packing.check_index(sample, shape)
            packing.check_entries_data(y, sample)
        else:
            packing.check_vectors(sample, order, shape)
            getattr(packing, 'check_%s_data' % kind)(y, sample, order)
""")
F[P] = t

# =============================================================== tests/test_frontend_sampling.py: its docstring
P = 'tests/test_frontend_sampling.py'
t = F[P]
lines = t.split('\n')
i, = [k for k, line in enumerate(lines) if line.startswith("- **the frontend's checks:** ``jets.check_sample``")]
j = next(k for k in range(i, len(lines)) if lines[k].endswith('a nested-list index is converted;'))
item = ' '.join(line.strip() for line in lines[i:j + 1]).replace(
    "``jets.check_sample`` through every method", "``packing.check_vectors`` / ``check_index`` through every method")
lines[i:j + 1] = wrap(item, 120, True, subsequent_indent='  ')
t = '\n'.join(lines)
F[P] = t
F.write()
