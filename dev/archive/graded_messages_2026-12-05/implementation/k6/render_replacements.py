"""Render, as markdown, every exact replacement part R makes in the library's texts and code (the pairs of
proto_edit_R.py and partT_pages_examples.py), and every block it deletes, from a scratch tree with part A applied, so that
k6/prose_edits.md shows each change in full and as it ran.

Usage: python -B render_replacements.py PART_A_ROOT > replacements.md
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import proto_edit                                                       # noqa: E402
import proto_edit_R                                                     # noqa: E402

ROOT = sys.argv[1]
records = []


def record_edit(root, path, pairs):
    for old, new in pairs:
        records.append(('replace', path, old, new))


def record_cut(root, path, start, end):
    text = open(os.path.join(root, path)).read()
    i = text.index(start)
    j = text.index(end, i + len(start))
    first = text[i:j].splitlines()[0]
    records.append(('delete', path, '%s ... (%d lines, up to `%s`)' % (first, text[i:j].count('\n'), end.strip()), None))


proto_edit_R.edit = record_edit
proto_edit_R.cut_def = record_cut
for step in (proto_edit_R.jets, proto_edit_R.preparation, proto_edit_R.fitting, proto_edit_R.tensors,
             proto_edit_R.geometry, proto_edit_R.pages):
    step(ROOT)
current = None
n = 0
for kind, path, old, new in records:
    if path != current:
        print('\n#### `%s`\n' % path)
        current = path
    n += 1
    if kind == 'delete':
        print('R%d. **Delete** %s\n' % (n, old))
        continue
    print('R%d. Replace\n\n```\n%s\n```\n\nwith\n\n```\n%s\n```\n' % (n, old.rstrip('\n'), new.rstrip('\n') or '(nothing)'))
print('\n(The three dead nested copies in `backend/sampling_steps.py` are deleted by `proto_edit_R.steps`: each from its '
      'banner comment to the line before the function\'s final `return`; `k6/dead_copies_record.txt`.)')
