"""K4 part R, step R_new_tests: the remaining new tests of note §5.1 in ``tests/test_packed_frontend.py`` (D11: one
file), from ``k4/steps/new_tests/partR_*.py.txt``.

- ``TestEveryUniformMethod.test_entries_methods`` (item 2's entries half: the six entries methods against the ragged
  layer and the dense tensor).
- ``TestTheRefusals`` (item 3: U1 to U3 by parameter and form, U7, I1 to I3 and the engine's bool row, the order of
  the checks), ``TestWhereABatchEnters`` (item 5: E1 to E5 at every entry; a user's batch unread),
  ``TestTheLocalModel`` (item 6), ``TestAUniformFitNamesNoBackendModule`` (item 8),
  ``TestTheReleasedFormOnAUniformStart`` (item 9: the packed-sample forms pinned to 2026.5.0's numbers, a start padded
  wider, T1, T2, adam on a manifold geometry for running and descent). Item 9 is a class of its own in this file
  rather than rows of ``test_optimizers_frontend.TestTheTranslation``: the new tests stay in one file.
- ``TestAFitAtAPaddedWidth`` (part T's review, minor 3; added by part R's closer): ``newton_cg`` and ``mc_sgd`` on a
  uniform start padded to ``N = 9`` against the same fits at the tight width and on the ragged layer.

    python3 -B stepR_new_tests.py TREE
"""
import pathlib
import sys

from _edit import Files, sub

HERE = pathlib.Path(__file__).resolve().parent / 'new_tests'
F = Files(sys.argv[1])
P = 'tests/test_packed_frontend.py'
t = F[P]
assert 'class TestTheRefusals(' not in t, 'built already'
t = sub(t, 'import dataclasses as dc\nimport pickle\nimport re\nimport unittest\n',
        'import dataclasses as dc\nimport inspect\nimport pickle\nimport re\nimport unittest\nimport warnings\n',
        'imports')
t = sub(t, 'from t3toolbox.backend.common import jax_available\n',
        'import t3toolbox.optimizers as topt\nfrom t3toolbox.backend.common import jax_available\n', 'import topt')
t = sub(t, '    def test_mode_sizes_and_width_compared(self):\n',
        (HERE / 'partR_entries_methods.py.txt').read_text() + '    def test_mode_sizes_and_width_compared(self):\n',
        'the entries methods')
t = sub(t, "\nif __name__ == '__main__':\n", '\n' + (HERE / 'partR_classes.py.txt').read_text().rstrip('\n') +
        "\n\n\nif __name__ == '__main__':\n", 'the new classes')
F[P] = t
F.write()
