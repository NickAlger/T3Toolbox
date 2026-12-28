# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The import graph of the package's module files (T18 of the aligned-padded-frame plan).

The graph is built from the source (``ast``), on module FILES, not packages: ``from t3toolbox import safety`` is
an edge to ``t3toolbox/safety.py``, and Python's implicit import of the parent packages (``t3toolbox/__init__.py``
for every ``t3toolbox.*`` import) is not an edge -- it would make every module depend on the whole frontend. An
edge to a package ``__init__`` appears only when a module imports the package itself, or a name defined there.
Every ``import`` statement counts, function-level ones included: a lazy import is still a dependency.

Ten facts are pinned:

- the backend's import graph (everything reachable from ``t3toolbox/backend/``) is acyclic;
- the backend's five folders import downward only: a module imports from its own folder and from the folders
  before it in the order ``base``, ``algebra``, ``sampling``, ``optimization``, ``reference``, and from nothing
  else of the library;
- ``backend/optimization/optimizers.py`` imports from ``base`` and, of ``optimization``, only ``fitting``,
  ``geometry`` and ``regularization``, never from ``algebra`` or ``sampling``; and ``fitting`` does not import the
  optimizers. The optimizers fit T3s to sampling data by least squares: they see a fit through its model at a point
  (``fitting``), and reach T3s only through a geometry and the data only through the engine;
- no module outside ``t3toolbox/experimental/`` imports from it;
- the padded-frame modules import only the modules their plan names (downward; no new cycle);
- no backend module imports ``t3toolbox.safety``: there is no safe mode in the backend, which gives checkers and not
  guarantees, and the frontend enforces (graded messages, P3);
- ``backend/sampling/jets.py``, ``backend/sampling/packing.py`` and ``backend/sampling/data_preparation.py`` import
  only what they are built on;
- the old sampling kernels' module, ``backend/sampling_derivatives.py``, is gone (deleted in K0; the engine,
  ``backend/sampling/sampling_variables.py``, computes every sampling variable);
- ``backend/base/type_patterns.py`` (the language of the signature comments and its parser) imports nothing of the
  library, and the two modules that declare named patterns, ``backend/algebra/algebra_types.py`` and
  ``backend/sampling/sampling_types.py``, import only it;
- every name a module lists in ``__all__`` is defined there, so ``from module import *`` works.
"""
import ast
import importlib
import importlib.util
import os
import pathlib
import unittest

import t3toolbox

PACKAGE_ROOT = pathlib.Path(t3toolbox.__file__).resolve().parent


def module_files():
    """Dotted module name -> source file, for every module file of the package (a package is its __init__)."""
    out = {}
    for path in sorted(PACKAGE_ROOT.rglob('*.py')):
        parts = ('t3toolbox',) + path.relative_to(PACKAGE_ROOT).with_suffix('').parts
        if parts[-1] == '__init__':
            parts = parts[:-1]
        out['.'.join(parts)] = path
    return out


MODULES = module_files()


def resolve(dotted):
    """The module file a dotted name lives in: its longest prefix that is a module of the package (None outside)."""
    parts = dotted.split('.')
    for k in range(len(parts), 0, -1):
        name = '.'.join(parts[:k])
        if name in MODULES:
            return name
    return None


def imports_of(module):
    """The package modules ``module`` imports (every import statement in its source)."""
    tree = ast.parse(MODULES[module].read_text(), filename=str(MODULES[module]))
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            targets = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                raise AssertionError('%s: relative import (the package uses absolute imports only)' % module)
            targets = [node.module + ('' if alias.name == '*' else '.' + alias.name) for alias in node.names]
        else:
            continue
        out.update(r for r in map(resolve, targets) if r is not None)
    out.discard(module)
    return out


GRAPH = {module: imports_of(module) for module in MODULES}


def find_cycle(graph, roots):
    """A cycle reachable from ``roots`` as a list of modules (first == last), or None."""
    state = {}                      # 1 = on the current path, 2 = done

    def visit(u, path):
        state[u] = 1
        path.append(u)
        for v in sorted(graph[u]):
            if state.get(v) == 1:
                return path[path.index(v):] + [v]
            if v not in state:
                cycle = visit(v, path)
                if cycle:
                    return cycle
        path.pop()
        state[u] = 2
        return None

    for root in sorted(roots):
        if root not in state:
            cycle = visit(root, [])
            if cycle:
                return cycle
    return None


class TestImportGraph(unittest.TestCase):

    def test_the_graph_is_on_module_files(self):
        """``from t3toolbox import safety`` resolves to the module file, not to the package's __init__ (the package's
        own ``__init__`` is the one module that imports this way since P16 part 3 dropped the display's import of
        ``corewise`` in that form); a dotted import resolves to its module."""
        display = 't3toolbox.backend.optimization.optimizer_display'
        self.assertIn('t3toolbox.safety', GRAPH['t3toolbox'])
        self.assertNotIn('t3toolbox', GRAPH['t3toolbox'])
        self.assertIn('t3toolbox.backend.optimization.optimizers', GRAPH[display])
        self.assertNotIn('t3toolbox', GRAPH[display])

    def test_the_backend_graph_is_acyclic(self):
        backend = [m for m in MODULES if m.startswith('t3toolbox.backend.')]
        self.assertGreater(len(backend), 30)
        self.assertIsNone(find_cycle(GRAPH, backend))

    def test_the_backend_folders_import_downward(self):
        """A backend module imports from its own folder and from the folders before it, and from nothing else of the
        library (the frontend included). Every backend module is in one of the five folders."""
        order = ('base', 'algebra', 'sampling', 'optimization', 'reference')
        folder_of = {m: m.split('.')[2] for m in MODULES if m.startswith('t3toolbox.backend.')}
        self.assertEqual(set(folder_of.values()), set(order))
        self.assertGreater(sum(1 for m in folder_of if m.count('.') == 3), 40)       # the modules, not the packages
        for module, folder in sorted(folder_of.items()):
            with self.subTest(module=module):
                for imported in sorted(GRAPH[module]):
                    self.assertIn(imported, folder_of, '%s imports %s, outside the backend' % (module, imported))
                    self.assertLessEqual(order.index(folder_of[imported]), order.index(folder),
                                         '%s imports %s, from a later folder' % (module, imported))

    def test_the_cycle_finder_finds_a_cycle(self):
        self.assertEqual(find_cycle({'a': {'b'}, 'b': {'c'}, 'c': {'a'}}, ['a']), ['a', 'b', 'c', 'a'])
        self.assertIsNone(find_cycle({'a': {'b', 'c'}, 'b': {'c'}, 'c': set()}, ['a']))

    def test_the_optimizers_sit_above_fitting(self):
        """The algorithms above, the fit below: the optimizers reach T3s only through a geometry and the data only
        through the model at a point, so they import nothing of ``algebra`` or ``sampling``; and the fit does not
        import the algorithms."""
        optimizers = 't3toolbox.backend.optimization.optimizers'
        allowed = {'t3toolbox.backend.optimization.' + n for n in ('fitting', 'geometry', 'regularization')}
        for imported in sorted(GRAPH[optimizers]):
            with self.subTest(imported=imported):
                self.assertTrue(imported.startswith('t3toolbox.backend.base.') or imported in allowed,
                                '%s imports %s' % (optimizers, imported))
        self.assertIn('t3toolbox.backend.optimization.fitting', GRAPH[optimizers])
        self.assertNotIn(optimizers, GRAPH['t3toolbox.backend.optimization.fitting'])

    def test_nothing_imports_the_experimental_modules(self):
        """The library does not rest on what may change without notice; the experimental modules import from it."""
        experimental = [m for m in MODULES if m.startswith('t3toolbox.experimental')]
        self.assertGreater(len(experimental), 1)
        for module in sorted(set(MODULES) - set(experimental)):
            with self.subTest(module=module):
                self.assertEqual([m for m in GRAPH[module] if m.startswith('t3toolbox.experimental')], [])
        self.assertNotIn('t3toolbox.safety', GRAPH['t3toolbox.experimental.weights_backend'])

    def test_the_augmented_frame_modules_import_downward(self):
        base = {'t3toolbox.backend.base.' + n for n in ('common', 'contractions', 'linalg', 'type_patterns')}
        allowed = {
            'augmented_frames': ('ranks', 'sharing', 'fv_operations', 'algebra_types'),
            'uniform_augmented_frames': ('ranks', 'sharing', 'ut3_masking', 'ufv_masking', 'ufv_operations', 'fv_operations',
                                      'augmented_frames'),
        }
        for module, names in allowed.items():
            with self.subTest(module=module):
                self.assertLessEqual(GRAPH['t3toolbox.backend.algebra.' + module],
                                     base | {'t3toolbox.backend.algebra.' + n for n in names})

    def test_no_backend_module_imports_safety(self):
        """There is no safe mode in the backend: no module under ``t3toolbox/backend/`` imports ``t3toolbox.safety``,
        in either import form or inside a function, directly or through another backend module. (The frontend
        modules do, and call the backend's checkers.)"""
        backend = sorted(m for m in MODULES if m.startswith('t3toolbox.backend'))
        self.assertGreater(len(backend), 30)
        self.assertIn('t3toolbox.safety', MODULES)
        for module in backend:
            with self.subTest(module=module):
                self.assertNotIn('t3toolbox.safety', GRAPH[module])
                reached, frontier = set(), {module}                     # everything the module reaches
                while frontier:
                    reached |= frontier
                    frontier = set().union(*(GRAPH[m] for m in frontier)) - reached
                self.assertNotIn('t3toolbox.safety', reached)
        self.assertIn('t3toolbox.safety', GRAPH['t3toolbox.fitting'])   # the finder sees the import where it is

    def test_the_import_finder_sees_safety_in_both_import_forms(self):
        """The two spellings a backend module could use resolve to the safety module (so the test above cannot
        be walked around by the other form)."""
        self.assertEqual(resolve('t3toolbox.safety'), 't3toolbox.safety')                  # import t3toolbox.safety, and
        #                                                           from t3toolbox import safety (module + '.' + name)
        self.assertEqual(resolve('t3toolbox.safety.checks_active'), 't3toolbox.safety')    # from t3toolbox.safety import ...
        self.assertIn('t3toolbox.safety', GRAPH['t3toolbox.manifold'])                     # a module that uses it today

    def test_the_jet_and_preparation_modules_import_downward(self):
        # jets and data_preparation read the jet shape through packing (packing._box, contractions' one reader, P4d) and
        # parse with the parser; contractions does not import jets; packing imports only common, contractions and the
        # parser
        common, contractions = 't3toolbox.backend.base.common', 't3toolbox.backend.base.contractions'
        parser = 't3toolbox.backend.base.type_patterns'
        jets, packing = 't3toolbox.backend.sampling.jets', 't3toolbox.backend.sampling.packing'
        self.assertEqual(GRAPH[jets], {common, packing, parser})
        self.assertEqual(GRAPH[packing], {common, contractions, parser})
        self.assertNotIn(jets, GRAPH[contractions])
        self.assertEqual(GRAPH['t3toolbox.backend.sampling.data_preparation'], {common, jets, packing, parser})

    def test_the_uniform_sampling_backend_does_not_import_ut3_operations(self):
        # the packers are packing's (the re-export from ut3_operations is gone): the engine, the oracle's module and
        # the twins import packing for them, if anything
        for module in ('sampling.sampling_variables', 'optimization.fitting', 'sampling.ut3_sampling',
                       'sampling.utv_sampling'):
            with self.subTest(module=module):
                self.assertNotIn('t3toolbox.backend.algebra.ut3_operations', GRAPH['t3toolbox.backend.' + module])

    def test_the_type_pattern_modules_import_only_the_language(self):
        """The language and its parser stand alone; a declaration module states patterns and imports nothing else
        (so the patterns of an object can be read without loading the functions on it)."""
        type_patterns = 't3toolbox.backend.base.type_patterns'
        self.assertEqual(GRAPH[type_patterns], set())
        self.assertEqual(GRAPH['t3toolbox.backend.algebra.algebra_types'], {type_patterns})
        self.assertEqual(GRAPH['t3toolbox.backend.sampling.sampling_types'], {type_patterns})

    def test_the_old_sampling_kernels_are_gone(self):
        self.assertEqual([m for m in MODULES if m.split('.')[-1] == 'sampling_derivatives'], [])
        self.assertIsNone(importlib.util.find_spec('t3toolbox.backend.sampling.sampling_derivatives'))

    def test_every_name_in_all_exists(self):
        for name in MODULES:
            module = importlib.import_module(name)
            with self.subTest(module=name):
                self.assertEqual([n for n in getattr(module, '__all__', ()) if not hasattr(module, n)], [])


class TestTheUniformFrontend(unittest.TestCase):
    """The files of ``t3toolbox.uniform`` stand in a line, the T3 first: each imports only from those before it, and ``__init__`` only gathers names."""
    LINE = ('masks', 'packed_vectors', 'tucker_tensor_train', 'corewise_vectors', 'tangent_vectors', 'tangent_sampling', 'manifold', 'augmented_frames', 'saving')

    def test_the_files_stand_in_a_line(self):
        folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 't3toolbox', 'uniform')
        self.assertEqual({name[:-3] for name in os.listdir(folder) if name.endswith('.py')}, {'__init__', *self.LINE})
        for k, name in enumerate(self.LINE):
            with open(os.path.join(folder, name + '.py'), encoding='utf-8') as f:
                imported = [node for node in ast.walk(ast.parse(f.read())) if isinstance(node, (ast.Import, ast.ImportFrom))]
            modules = {a.name for node in imported if isinstance(node, ast.Import) for a in node.names} | {
                node.module for node in imported if isinstance(node, ast.ImportFrom)}
            inside = {m.split('.')[-1] for m in modules if m and m.startswith('t3toolbox.uniform.')}
            self.assertLessEqual(inside, set(self.LINE[:k]), name)
        with open(os.path.join(folder, '__init__.py'), encoding='utf-8') as f:
            self.assertFalse([node for node in ast.parse(f.read()).body if isinstance(node, (ast.FunctionDef, ast.ClassDef))])


if __name__ == '__main__':
    unittest.main()
