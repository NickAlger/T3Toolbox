#!/usr/bin/env python3
"""K5's measuring shim for part T (plan phase): the tests' own uses of the names K5 deletes, repointed to `packing`,
the way part T converts them (approximately: the build writes the conversions file by file, reviewed). Applied to the
prototype's tests, the red that remains is what the library change itself breaks (part R's list, and the tests that
hand the uniform backend a ragged object, which part T converts by hand).

    python3 partT_shim.py TREE
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(sys.argv[1])
P = "__import__('t3toolbox.backend.packing', fromlist=['form_of'])"
RULES = [
    (r'from t3toolbox\.backend\.ut3_operations import pack_vectors', 'from t3toolbox.backend.packing import pack_vectors'),
    (r'\b(ut3_operations|ut3o)\.pack_if_ragged\(', P + '.pack_vectors('),
    (r'\b(ut3_operations|ut3o)\.pack_vectors\(', P + '.pack_vectors('),
    (r'\b(ut3_operations|ut3o)\.unpack_vectors\(', P + '.unpack_vectors('),
    (r'\b(ut3_operations|ut3o)\.is_packed\(([^()]*(?:\([^()]*\))?[^()]*)\)', '(' + P + r".form_of(\2) == 'packed')"),
]
changed = 0
for path in sorted((ROOT / 'tests').rglob('*.py')):
    text = path.read_text()
    new = text
    for pattern, repl in RULES:
        new = re.sub(pattern, repl, new)
    if new != text:
        path.write_text(new)
        changed += 1
        print('shim:', path.relative_to(ROOT))
print('partT_shim: %d files' % changed)
