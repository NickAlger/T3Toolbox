"""K2 build step 1: t3toolbox/backend/packing.py from the draft, the core's docstring jets' with prose §2.4's two
replacements. Refuses to run twice."""
import ast, pathlib
R = pathlib.Path('/home/nick/repos/T3Toolbox')
dst = R / 't3toolbox/backend/packing.py'
assert not dst.exists(), 'built already'
draft = (R / 'dev/graded_messages/implementation/k2/packing_draft.py').read_text()
jets = (R / 't3toolbox/backend/jets.py').read_text()
node = next(n for n in ast.parse(jets).body if isinstance(n, ast.FunctionDef) and n.name == '_check_against_z')
lines = jets.splitlines(True)
doc = ''.join(lines[node.body[0].lineno - 1:node.body[0].end_lineno])
def sub(t, old, new):
    assert t.count(old) == 1, old[:70]
    return t.replace(old, new)
doc = sub(doc, """    '''The rule of a data-space object, ``y`` or the full weight, against ``z``'s shape: its one statement for the
    checkers (:py:func:`check_data`, through :py:func:`_check_of_type_of_z`, and the batch's ``check``) and for the
    oracle's own sums of the data, which read ``y`` and the full weight without the engine.
""", """    '''The rule of a data-space object, ``y`` or the full weight, against ``z``'s shape: its one statement for the
    checkers of this module (``check_*_data``, ``check_*_full_weight``), for the old checkers of
    :py:mod:`~t3toolbox.backend.jets` and the batch's ``check`` that use it, and for the oracle's own sums of the data,
    which read ``y`` and the full weight without the engine.
""")
doc = sub(doc, """    against its own edge. The caller reads the shapes, off the sample (:py:func:`_check_of_type_of_z`) or off the
    frame (the oracle). A ``ValueError`` naming the mode and the shapes. The engine states the same rule for itself,
    in its own words, in ``sampling_variables._check_y`` and ``_check_full_weight``.'''
""", """    against its own edge. The caller reads the shapes: off a ragged sample (this module's checkers;
    ``jets._check_of_type_of_z``) or off the frame (the oracle). A ``ValueError`` naming the mode and the shapes. The
    engine states the same rule for itself, in its own words, in ``sampling_variables._check_y`` and
    ``_check_full_weight``.'''
""")
out = sub(draft, "    '''(moved verbatim from jets; body unchanged)'''\n", doc)
assert max(len(l) for l in out.splitlines()) <= 120
dst.write_text(out)
print('packing.py written', len(out.splitlines()), 'lines')
