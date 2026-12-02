"""K3 part A, step 6: the new tests (plan §2; note §5.1): one new file, ``tests/test_ragged_sequences.py``, copied from
``new_tests/`` (its source here; the file must not exist in the tree yet).

    python3 step6.py TREE
"""
import pathlib
import shutil
import sys

SRC = pathlib.Path(__file__).resolve().parent / 'new_tests' / 'test_ragged_sequences.py'
DST = pathlib.Path(sys.argv[1]) / 'tests' / 'test_ragged_sequences.py'
assert not DST.exists(), 'built already'
assert all(len(line) <= 120 for line in SRC.read_text().splitlines())
shutil.copyfile(SRC, DST)
print('written: tests/test_ragged_sequences.py')
