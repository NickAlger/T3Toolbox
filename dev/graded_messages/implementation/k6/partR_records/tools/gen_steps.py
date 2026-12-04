"""One-off: write part R's library steps from the designer's prototype k6/proto_edit_R.py, its pairs verbatim."""
import ast, pathlib, sys
K6 = pathlib.Path('/home/nick/repos/T3Toolbox/dev/graded_messages/implementation/k6')
src = (K6 / 'proto_edit_R.py').read_text()
tree = ast.parse(src)
fns = {n.name: ast.get_source_segment(src, n) for n in tree.body if isinstance(n, ast.FunctionDef)}
HEAD = '''import sys

from _edit import Files, sub

F = Files(sys.argv[1])


def edit(root, path, pairs):
    """The prototype's edit, in memory: each old text exactly once."""
    t = F[path]
    for old, new in pairs:
        t = sub(t, old, new, path)
    F[path] = t


def cut_def(root, path, start, end):
    """Delete from the line ``start`` (exactly once) up to, not including, the next occurrence of ``end`` after it."""
    t = F[path]
    assert t.count(start) == 1, (path, start)
    i = t.index(start)
    j = t.index(end, i + len(start))
    F[path] = t[:i] + t[j:]

'''
STEPS = [('R1_jets', 'jets', 't3toolbox/backend/jets.py'),
         ('R2_data_preparation', 'preparation', 't3toolbox/backend/data_preparation.py'),
         ('R3_fitting', 'fitting', 't3toolbox/fitting.py'),
         ('R4_tensors', 'tensors', 't3toolbox/tucker_tensor_train.py, t3toolbox/uniform_tucker_tensor_train.py'),
         ('R5_geometry_optimizers', 'geometry', 't3toolbox/backend/geometry.py, t3toolbox/backend/optimizers.py'),
         ('R7_pages', 'pages', 'docs/fitting_and_optimization.md, docs/aligned_padded_frame.md, docs/glossary.md')]
for name, fn, files in STEPS:
    doc = ('"""K6 part R, step %s: %s (K6_DESIGN_NOTE.md §1, §3, §7.1 part R; prose_edits.md §3).\n\n'
           'The replacements of the designer\'s prototype ``k6/proto_edit_R.py``, its function ``%s``, verbatim (each\n'
           'old text asserted exactly once, in memory; nothing written if one fails).\n\n'
           '    python3 -B step%s.py TREE\n"""\n') % (name.split('_')[0][1:], files, fn, name)
    body = fns[fn]
    out = doc + HEAD + '\n' + body + '\n\n\n' + fn + '(sys.argv[1])\nEXTRA\nF.write()\n'
    (pathlib.Path(sys.argv[1]) / ('step%s.py' % name)).write_text(out)
    print(name, len(out.splitlines()))
