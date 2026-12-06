#!/usr/bin/env python3
"""K4's text scan: every line of the library (code, comments, docstrings), the pages, the examples and the README that
names something K4 removes or changes. Patterns (each line once, with the first pattern that matches):

  REMOVED   _is_packed, _check_sample, _as_index
  MIRROR    the uniform frontend mirroring a sample's form ('MIRRORS', 'mirrors the sample', 'Mirrors the sample',
            'mirrors ww', 'mirrors the input', 'packedness mirror')
  EITHER    a uniform per-mode argument accepted in either form ('; or packed', 'or packed', 'ragged or packed',
            'packed or ragged', 'ragged (len=d) or packed')
  AUTOPACK  the frontend packing for the user ('packs the batch', 'packed for a uniform', 'packed for it',
            'is packed for', 'packs it for', 'the frontend packs', 'pack_batch' in a frontend module, 'nested list is
            converted', 'packs a ragged')
  BATCHTIER the batch as one class for both tiers ('one class each', 'both tiers')

    python3 text_scan.py REPO        # prints file:line FAMILY text
"""
import os
import re
import sys

REPO = sys.argv[1]
PATTERNS = [
    ('REMOVED', r'_is_packed|_check_sample|_as_index'),
    ('MIRROR', r'MIRRORS|[Mm]irrors? (the sample|ww|the input|its input)|packedness mirror|mirror(s|ing)? the (form|packedness)'),
    ('EITHER', r'; or packed|ragged or packed|packed or ragged|ragged \(len=d\) or packed|ragged ``ww`` in|(ragged|packed) ``?ww``? (in|gives)'),
    ('AUTOPACK', r'packs the batch|packed for a uniform|packed for it|is packed for|packs it for|the frontend packs|'
                 r'nested list is converted|packs a ragged|packed (once )?for the uniform layer by the frontend'),
    ('BATCHTIER', r'one class each|both tiers'),
]
FRONT = ('t3toolbox/uniform_tucker_tensor_train.py', 't3toolbox/uniform_manifold.py', 't3toolbox/fitting.py',
         't3toolbox/optimizers.py', 't3toolbox/__init__.py', 't3toolbox/tucker_tensor_train.py', 't3toolbox/manifold.py')
files = []
for top in ('t3toolbox', 'docs', 'examples'):
    for d, _, fs in os.walk(os.path.join(REPO, top)):
        if '_build' in d or 'autoapi' in d:
            continue
        files += [os.path.join(d, f) for f in fs if f.endswith(('.py', '.md', '.rst'))]
files.append(os.path.join(REPO, 'README.md'))
for path in sorted(files):
    rel = os.path.relpath(path, REPO)
    for i, line in enumerate(open(path, errors='replace'), 1):
        for fam, pat in PATTERNS:
            if re.search(pat, line):
                if fam == 'AUTOPACK' and 'pack_batch' in pat and rel not in FRONT:
                    continue
                print('%s:%d %s %s' % (rel, i, fam, line.strip()[:150]))
                break
