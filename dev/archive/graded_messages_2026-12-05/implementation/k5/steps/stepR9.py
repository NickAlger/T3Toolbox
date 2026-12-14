"""K5 part R, step 9: three points of the build reviewer's preparation (the part R closer, 2026-12-04). After R8_item5.
Tests only.

- ``tests/test_ragged_sequences.py::TestTheUniformBackend``: ``test_each_twin_refuses_each_of_its_per_mode_arguments``
  (new; ``new_tests/partR_review_prep.py.txt``): through each twin, each argument it hands the engine besides its
  point or frame and its sample, ragged and alone (a probe ``c`` held as ``Jp`` or ``r``: E5; an apply or entries
  ``c`` as a tuple: E6; the core directions: E9; the variations: E8). A mutant in which ``ut3_probe_corewise_hessian``
  packs a ragged ``c`` itself survived every test before.
- ``tests/test_sampling_typed.py::TestTheTwinsWithJunk``: ``ut3_full_sum`` is one engine call (``apply`` with ones),
  so it gets the junk like the other 18 (its docstring said it masked by a product; measured: ``inf`` and ``nan`` in
  its point's padding give the clean sum).
- ``tests/test_packing.py``: ``TestABackendUsersWalk`` moved after ``TestTheModule``'s last test (R5_tests had split
  that class, two of its tests ran under the walk's name).

    python3 -B stepR9.py TREE
"""
import pathlib
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
NEW = pathlib.Path(__file__).parent / 'new_tests'

RS = 'tests/test_ragged_sequences.py'
F[RS] = sub(F[RS], '''    # -------------------------------------------------------------------- pack_batch, the oracle, the batch: B, O, W
''', (NEW / 'partR_review_prep.py.txt').read_text() + '''
    # -------------------------------------------------------------------- pack_batch, the oracle, the batch: B, O, W
''', 'rs: each twin, each argument')

ST = 'tests/test_sampling_typed.py'
t = F[ST]
t = sub(t, '''    entry and every output's on exit). ``ut3_full_sum`` is not the engine's and masks by a product (the padding of the
    cores of a uniform tensor must be finite there): it is checked against ``np.sum`` of the dense tensor on the clean
    point."""''', '''    entry and every output's on exit). ``ut3_full_sum`` (one engine call, ``apply`` with ones) against ``np.sum`` of
    the dense tensor."""''', 'st: the docstring')
t = sub(t, '''             lambda: bentries.tv_entries_transpose(rf, index, c_entries_K), 'blocks'),
        )
        self.assertEqual(sorted([name for name, *_ in rows] + ['ut3_full_sum']),''', '''             lambda: bentries.tv_entries_transpose(rf, index, c_entries_K), 'blocks'),
            ('ut3_full_sum', lambda: ut3s.ut3_full_sum(u), lambda: np.sum(self.x.to_dense(), axis=(1, 2, 3)),
             'array'),
        )
        self.assertEqual(sorted(name for name, *_ in rows),''', 'st: ut3_full_sum with junk')
t = sub(t, '''        self.assertLess(_rel(ut3s.ut3_full_sum(self.u.data),
                             np.sum(self.x.to_dense(), axis=tuple(range(1, 4)))), 1e-12)
''', '', 'st: the clean full sum goes')
F[ST] = t

# test_packing: R5_tests put the walk's class in the middle of TestTheModule, so that module's last two tests ran under
# the walk's class name (found by the suite's tally against part S's): the class goes after them, the tests unchanged.
PK = 'tests/test_packing.py'
t = F[PK]
start = t.index('\n\nclass TestABackendUsersWalk(unittest.TestCase):')
end = t.index('\n    def test_it_imports_only_common_and_the_jet_shape_reader(self):')
walk = t[start:end]
assert t.count(walk) == 1 and walk.count('    def test_') == 1, 'pk: the walk class'
t = t[:start] + t[end:]
t = sub(t, '''                self.assertNotIn('check', calls)                            # nothing in the backend calls it
''', '''                self.assertNotIn('check', calls)                            # nothing in the backend calls it
''' + walk.rstrip('\n') + '\n', 'pk: the walk after TestTheModule')
F[PK] = t
F.write()
