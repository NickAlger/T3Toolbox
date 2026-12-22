"""K5 part R, step 8: the design's test item 5 (K5_DESIGN_NOTE.md §5.1, part R's by §7.1), which the build had not
written (the part R closer, 2026-12-04). After R7.

- ``tests/test_sampling_typed.py``: ``TestTheTwinsWithJunk`` (new): each of the 19 twins with ``inf``, ``-inf`` and
  ``nan`` in every padded slot of its point or frame, its per-mode arguments and its directions, against its ragged
  twin; the result's padding exactly ``0``; ``ut3_full_sum`` against the dense sum (``new_tests/partR_item5_twins``).
- ``tests/test_oracle_data_space.py``: ``TestTheOraclesOwnSums::test_inf_and_nan_in_the_padding_reach_no_query``
  (new): ``f``, ``g``, ``y_block_sumsq``, ``f_resolution`` with ``inf``, ``-inf``, ``nan`` and ``0`` beside ``inf`` in
  the padding of a packed ``y`` and full weight, against the ragged query, under ``warnings`` as errors (which pins
  the oracle's selection before its metric: the design's mutant M13 gives the same numbers, as F-S1 found for the
  engine's cast) (``new_tests/partR_item5_oracle``).

    python3 -B stepR8_item5.py TREE
"""
import pathlib
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
NEW = pathlib.Path(__file__).parent / 'new_tests'

ST = 'tests/test_sampling_typed.py'
F[ST] = sub(F[ST], '''

if __name__ == '__main__':
''', '''

''' + (NEW / 'partR_item5_twins.py.txt').read_text().rstrip('\n') + '''


if __name__ == '__main__':
''', 'st: TestTheTwinsWithJunk')

OD = 'tests/test_oracle_data_space.py'
F[OD] = sub(F[OD], '''    def test_the_engine_s_rule_when_the_engine_is_not_asked(self):
''', (NEW / 'partR_item5_oracle.py.txt').read_text() + '''
    def test_the_engine_s_rule_when_the_engine_is_not_asked(self):
''', 'od: the queries with junk')
F.write()
