#!/usr/bin/env python3
"""K5's text scan: every line of the library (code, comments, docstrings), the pages, the examples and the README that
names something K5 removes or makes false. Each line once, with the first family that matches:

  DELETED   pack_if_ragged, is_packed, pack_sample, pack_data, the packers through ut3_operations
  MIRROR    the backend mirroring a form (K4's MIRROR)
  EITHER    a uniform per-mode argument accepted in either form (K4's EITHER)
  AUTOPACK  the uniform backend packing for its caller ('packs a ragged', 'packed here', 'the engine packs',
            '(packed here)', 'ragged (packed here)', 'a ragged ``c`` packed')
  FINITE    the promise of finite junk only ('any finite value', 'must be finite', 'FINITE', 'finite junk',
            'finite garbage', '0 * inf', '0 × NaN')
  PRODUCT   masking by a product ('by a product', 'by multiplication', 'one multiply', 'times its masks', 'x times')
  ECHO      the 'w' echo returned as given ('returned as given', 'as the caller passed')
  SEQINDEX  a sequence read as one array on the uniform layout ('read as one array', 'a sequence first')

    python3 text_scan.py REPO        # prints file:line FAMILY text
"""
import os
import re
import sys

REPO = sys.argv[1]
PATTERNS = [
    ('DELETED', r'pack_if_ragged|\bis_packed\b|\bpack_sample\b|\bpack_data\b|ut3_operations\.(un)?pack_vectors'),
    ('MIRROR', r'MIRRORS|[Mm]irrors? (the sample|ww|the input|its input)|packedness mirror|'
               r'mirror(s|ing)? (the|a) (form|packedness|ragged)'),
    ('EITHER', r'; or packed|ragged or packed|packed or ragged|ragged \(len=d\) or packed|ragged ``ww`` in|'
               r'(ragged|packed) ``?ww``? (in|gives)|may come (packed|ragged)'),
    ('AUTOPACK', r'packs a ragged|packed here|[Tt]he engine packs|ragged ``c`` packed|is packed \(``pack|'
                 r'once checked, is packed'),
    ('FINITE', r'any finite value|must be finite|FINITE|finite junk|finite garbage|0 \* inf|0 × NaN|0·NaN'),
    ('PRODUCT', r'by a product|by multiplication|one multiply|times (its|their) masks|masks act by'),
    ('ECHO', r'returned as given|as the caller passed|the caller passed \(returned'),
    ('SEQINDEX', r'read as one array|a sequence first'),
]
ROOTS = ['t3toolbox', 'docs', 'examples', 'README.md']


def files():
    for root in ROOTS:
        path = os.path.join(REPO, root)
        if os.path.isfile(path):
            yield root
            continue
        for dirpath, dirnames, filenames in os.walk(path):
            dirnames[:] = [d for d in dirnames if d not in ('__pycache__', '_build', 'autoapi', 'build')]
            for name in sorted(filenames):
                if name.endswith(('.py', '.md', '.rst', '.tex')):
                    yield os.path.relpath(os.path.join(dirpath, name), REPO)


for rel in files():
    with open(os.path.join(REPO, rel), errors='replace') as f:
        for n, line in enumerate(f, 1):
            for family, pattern in PATTERNS:
                if re.search(pattern, line):
                    print('%s:%d %s %s' % (rel, n, family, line.strip()[:150]))
                    break
