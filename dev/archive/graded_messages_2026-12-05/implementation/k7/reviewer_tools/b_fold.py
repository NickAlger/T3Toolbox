"""K7 build reviewer (Claude), 2026-12-05: K6's fold check (`k6/reviewer_tools/c_fold.py`) on the test files a part
changes, named on the command line, or found as the test files that differ between the two trees.

    python3 b_fold.py OLD_TREE NEW_TREE [tests/a.py ...]

Prints, per file, per class and method, every assertion of OLD with no verbatim match in NEW (read by hand: a word
changed by the table, a renamed local, a loop rewritten, or an assertion lost)."""
import filecmp
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'k6', 'reviewer_tools'))
import c_fold  # noqa: E402

old, new = sys.argv[1:3]
files = sys.argv[3:]
if not files:
    for root, _, names in os.walk(os.path.join(old, 'tests')):
        for n in names:
            if n.endswith('.py'):
                rel = os.path.relpath(os.path.join(root, n), old)
                if os.path.exists(os.path.join(new, rel)) and not filecmp.cmp(os.path.join(old, rel),
                                                                              os.path.join(new, rel), shallow=False):
                    files.append(rel)
print('files:', ' '.join(sorted(files)))
c_fold.FILES = tuple(sorted(files))
c_fold.main(old, new)
