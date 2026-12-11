"""K7 part ABC, step 1: the two new test modules (K7_DESIGN_NOTE.md §2 A and B; prose §3.1, §3.2).

``tests/_hostile.py`` (the junk module, from ``new_tests/hostile.py.txt``) and ``tests/test_junk_coverage.py`` (the
registry and ``TestTheHelpersJunk``, from ``new_tests/junk_coverage.py.txt``), each a new file: asserted absent before,
every line within 120 columns.

    python3 -B stepABC1_new_test_modules.py TREE
"""
import pathlib
import sys

ROOT = pathlib.Path(sys.argv[1])
HERE = pathlib.Path(__file__).parent / 'new_tests'
NEW = {'tests/_hostile.py': 'hostile.py.txt', 'tests/test_junk_coverage.py': 'junk_coverage.py.txt'}
texts = {}
for rel, source in NEW.items():
    assert not (ROOT / rel).exists(), ('a new file exists already', rel)
    t = (HERE / source).read_text()
    long = [i + 1 for i, line in enumerate(t.split('\n')) if len(line) > 120]
    assert not long, ('lines over 120 columns', rel, long)
    texts[rel] = t
for rel, t in texts.items():
    (ROOT / rel).write_text(t)
print('written:', ', '.join(sorted(texts)))
