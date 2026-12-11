"""K4 part A, step A4: the new tests of part A (note §5.1 items 1, 2, 4, 7), one file, ``tests/test_packed_frontend.py``
(D11), placed from ``k4/steps/new_tests/``.

    python3 -B stepA4.py TREE
"""
import pathlib
import shutil
import sys

src = pathlib.Path(__file__).resolve().parent / 'new_tests' / 'test_packed_frontend.py'
dst = pathlib.Path(sys.argv[1]) / 'tests' / 'test_packed_frontend.py'
assert not dst.exists(), 'built already'
for i, line in enumerate(src.read_text().split('\n')):
    assert len(line) <= 120, (i + 1, len(line))
shutil.copyfile(src, dst)
print('written:', dst.relative_to(sys.argv[1]))
