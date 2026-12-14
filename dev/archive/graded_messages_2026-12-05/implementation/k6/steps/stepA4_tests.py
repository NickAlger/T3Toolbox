"""K6 part A, step 4: the tests (K6_DESIGN_NOTE.md §5.1's items of part A, §5.2's two pinned lists, §7.1 part A).

- ``tests/test_data_preparation.py``: ``TestTheKindFirstFunctions`` (items 3, 4, 5 and 10: the norms against
  ``numpy.linalg.norm``, the rescalings against the dense functions, the round trip, the dtype and the length's forms,
  the frontend's two against the backend's, the counts on a cubic tensor) and ``TestTheRaggedOnlyHelpers`` (item 1:
  the rows J1 to J5, J7 to J10, S2, F1's sample rows and F2, every message whole and every fix run), from
  ``new_tests/partA_data_preparation.py.txt``; ``TestPublicNames``: ``__all__`` with both sets (the pinned list part A
  extends), its test renamed ``test_the_public_names_are_these`` (fourteen now, eleven after part R: a count in the
  name would be false at one of them).
- ``tests/test_jets.py``: ``TestTheKindFirstConverters`` (item 2 and item 1's converter rows), from
  ``new_tests/partA_jets.py.txt``; ``TestFrontendReach::test_the_kind_first_names_of_t3toolbox_fitting`` (item 6).
- ``tests/test_import_graph.py``: ``data_preparation`` imports ``contractions`` (the pinned list part A extends).
- ``tests/test_dispatch.py``: the kind-first functions under jit, the packed array refused while tracing, one dispatch
  over all the inputs, the frontend's two under jit (item 8), from ``new_tests/partA_dispatch.py.txt``.

    python3 -B stepA4_tests.py TREE
"""
import pathlib
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
NEW = pathlib.Path(__file__).parent / 'new_tests'
text = lambda name: (NEW / name).read_text().rstrip('\n')
MAIN = '''

if __name__ == '__main__':
'''

# ---------------------------------------------------------------------------------------------- test_data_preparation
P = 'tests/test_data_preparation.py'
t = F[P]
t = sub(t, '4. **The uniform twin** (`TestUniformUnscaleCoordinates`)',
        '''4. **The kind-first functions** (`TestTheKindFirstFunctions`): ``probe_``, ``apply_`` and
   ``entries_data_block_norms``, ``probe_`` and ``apply_rescale_direction``, ``probe_`` and
   ``apply_rescale_coordinates`` and the frontend's two, against the same oracles: ``numpy.linalg.norm``, the dense
   functions, ``t3_unscale_coordinates``; the frontend's two give the backend's arrays and refuse wrong scales; per-mode
   arguments paired by index have one count (a cubic tensor, where a short one would be read silently). Their refusals
   (`TestTheRaggedOnlyHelpers`), each with its whole message and its fix run.
5. **The uniform twin** (`TestUniformUnscaleCoordinates`)''', 'dp: the module docstring')
t = sub(t, 'import math\nimport re\n', 'import inspect\nimport math\nimport re\n', 'dp: import inspect')
t = sub(t, '''    def test_the_public_names_are_these_seven(self):
        self.assertEqual(
            tuple(prep.__all__),
            (
                'data_block_norms',
                'equalizing_weight',
                'rescale_direction',
                'rescale_coordinates',
                't3_unscale_coordinates',
''', '''    def test_the_public_names_are_these(self):
        self.assertEqual(
            tuple(prep.__all__),
            (
                'data_block_norms',
                'probe_data_block_norms',
                'apply_data_block_norms',
                'entries_data_block_norms',
                'equalizing_weight',
                'rescale_direction',
                'probe_rescale_direction',
                'apply_rescale_direction',
                'rescale_coordinates',
                'probe_rescale_coordinates',
                'apply_rescale_coordinates',
                't3_unscale_coordinates',
''', 'dp: __all__')
t = sub(t, '\n\nclass TestPublicNames(unittest.TestCase):',
        '\n\n' + text('partA_data_preparation.py.txt') + '\n\n\nclass TestPublicNames(unittest.TestCase):',
        'dp: the new classes')
F[P] = t

# ----------------------------------------------------------------------------------------------------------- test_jets
J = 'tests/test_jets.py'
t = F[J]
t = sub(t, '''   apply ``F`` and for probe ``(d,) + F``; the entries kind with ``()`` returns its data as they are, and with a jet
   shape raises.
''', '''   apply ``F`` and for probe ``(d,) + F``; the entries kind with ``()`` returns its data as they are, and with a jet
   shape raises. The four kind-first converters (`TestTheKindFirstConverters`) against the same oracles, and their
   refusals, each with its whole message and its fix run.
''', 'jets: the module docstring')
t = sub(t, 'import math\nimport pathlib\nimport unittest\n', 'import math\nimport pathlib\nimport re\nimport unittest\n',
        'jets: import re')
t = sub(t, 'import t3toolbox.fitting as fitting\n',
        'import t3toolbox.fitting as fitting\nimport t3toolbox.uniform_tucker_tensor_train as ut3\n', 'jets: import ut3')
t = sub(t, 'import t3toolbox.backend.jets as jets\n',
        'import t3toolbox.backend.jets as jets\nimport t3toolbox.backend.packing as packing\n', 'jets: import packing')
t = sub(t, '\n\nclass TestTheModule(unittest.TestCase):',
        '\n\n' + text('partA_jets.py.txt') + '\n\n\nclass TestTheModule(unittest.TestCase):', 'jets: the new class')
t = sub(t, '''    def test_the_input_jet_helpers_are_reachable_from_t3toolbox(self):''',
        '''    def test_the_kind_first_names_of_t3toolbox_fitting(self):
        """The kind-first names are reachable from ``t3toolbox.fitting``: nine are the backend functions themselves, and
        two, ``probe_rescale_coordinates`` and ``apply_rescale_coordinates``, are the frontend's own, with the backend's
        names and parameters (they check the scales, then call the backend's). Each is in its module's ``__all__``."""
        import t3toolbox.backend.data_preparation as data_preparation
        from_jets = ('probe_derivatives_to_taylor', 'apply_derivatives_to_taylor', 'probe_taylor_to_derivatives',
                     'apply_taylor_to_derivatives')
        from_preparation = ('probe_data_block_norms', 'apply_data_block_norms', 'entries_data_block_norms',
                            'probe_rescale_direction', 'apply_rescale_direction')
        for module, names in ((jets, from_jets), (data_preparation, from_preparation)):
            for name in names:
                with self.subTest(name=name):
                    self.assertIs(getattr(fitting, name), getattr(module, name))
                    self.assertIn(name, fitting.__all__)
                    self.assertIn(name, module.__all__)
        for name in ('probe_rescale_coordinates', 'apply_rescale_coordinates'):
            with self.subTest(own=name):
                own, backend = getattr(fitting, name), getattr(data_preparation, name)
                self.assertIsNot(own, backend)
                self.assertEqual(own.__module__, 't3toolbox.fitting')
                self.assertEqual(list(inspect.signature(own).parameters), list(inspect.signature(backend).parameters))
                self.assertIn(name, fitting.__all__)
                self.assertIn(name, data_preparation.__all__)
        self.assertEqual(len(fitting.__all__), len(set(fitting.__all__)))

    def test_the_input_jet_helpers_are_reachable_from_t3toolbox(self):''', 'jets: the frontend names')
F[J] = t

# ---------------------------------------------------------------------------------------------------- test_import_graph
G = 'tests/test_import_graph.py'
t = F[G]
t = sub(t, '''        # jets reads the jet shape with contractions' one reader (P4d); contractions does not import jets; jets reads
        # the rule of the data with packing's core (K2), and packing imports only common and contractions
''', '''        # jets reads the jet shape with contractions' one reader (P4d); contractions does not import jets; jets reads
        # the rule of the data with packing's core (K2), and packing imports only common and contractions;
        # data_preparation reads the jet shape with the same reader (K6)
''', 'graph: the comment')
t = sub(t, '''        self.assertEqual(GRAPH['t3toolbox.backend.data_preparation'],
                         {'t3toolbox.backend.common', 't3toolbox.backend.jets', 't3toolbox.backend.packing'})
''', '''        self.assertEqual(GRAPH['t3toolbox.backend.data_preparation'],
                         {'t3toolbox.backend.common', 't3toolbox.backend.contractions', 't3toolbox.backend.jets',
                          't3toolbox.backend.packing'})
''', 'graph: data_preparation')
F[G] = t

# -------------------------------------------------------------------------------------------------------- test_dispatch
D = 'tests/test_dispatch.py'
t = F[D]
t = sub(t, '''    def test_the_checkers_run_under_jit(self):''',
        text('partA_dispatch.py.txt') + '''

    def test_the_checkers_run_under_jit(self):''', 'dispatch: the kind-first tests')
F[D] = t

F.write()
