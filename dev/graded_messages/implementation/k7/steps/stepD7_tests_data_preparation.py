"""K7 part D, step 7: ``tests/test_data_preparation.py`` (K7_DESIGN_NOTE.md §2 D; prose_edits.md §0 rows F5, F5b, F5c).

``TestTheRaggedOnlyHelpers.rows`` gains rows F5 (the two frontend rescalings), F5b (the four backend ones) and F5c (a
number on the four backend ones), each member kind alone in mode 1 (``None``, a string, a list, a tuple, a dict): the
exception and the whole message; the fix, the member as an array (``np.asarray``), run for a list and a tuple, against
the backend function's result on the arrays; for a number, an array of the member's mode shape. The class docstring
names the rows.

    python3 -B stepD7_tests_data_preparation.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_data_preparation.py'
t = F[P]

t = sub(t, '''    and of ``t3_unscale_coordinates`` (``k6/prose_edits.md`` §0, rows J1 to J5, J7 to J10, S2, F1 to F3, D1, D2, M4):
''', '''    and of ``t3_unscale_coordinates`` (``k6/prose_edits.md`` §0, rows J1 to J5, J7 to J10, S2, F1 to F3, D1, D2, M4;
    ``k7/prose_edits.md`` §0, rows F5, F5b, F5c: a member of the sample that is not an array, or a number):
''', 'the docstring')
t = sub(t, '''        # D1: the scales' containers, through the checker and the three functions that call it
''', '''        # F5, F5b, F5c (K7): a member of the sample that is not an array, on the frontend's two rescalings and the
        # backend's four (a TypeError), or a number on the backend's four (a ValueError); the fix, the member as an
        # array, against the backend function on the arrays
        members = (('None', None), ('a str', 'abc'), ('a list', ww[1].tolist()),
                   ('a tuple', tuple(map(tuple, ww[1].tolist()))), ('a dict', {'a': 1}))
        backend = {'probe_rescale_direction': lambda s: prep.probe_rescale_direction(order, s, y, 2.0),
                   'apply_rescale_direction': lambda s: prep.apply_rescale_direction(order, s, ya, 2.0),
                   'probe_rescale_coordinates': lambda s: prep.probe_rescale_coordinates(order, s, y, scales),
                   'apply_rescale_coordinates': lambda s: prep.apply_rescale_coordinates(order, s, ya, scales)}
        faces = [('F5b', name, name, f) for name, f in backend.items()] + [
            ('F5', 'fitting.probe_rescale_coordinates', 'probe_rescale_coordinates',
             lambda s: fitting.probe_rescale_coordinates(order, s, y, scales)),
            ('F5', 'fitting.apply_rescale_coordinates', 'apply_rescale_coordinates',
             lambda s: fitting.apply_rescale_coordinates(order, s, ya, scales))]
        with_member = lambda m: [ww[0], m, ww[2]]
        for row, name, short, f in faces:
            for kind, member in members:
                fixable = isinstance(member, (list, tuple))
                rows.append(('%s %s a member %s' % (row, name, kind), lambda f=f, m=member: f(with_member(m)),
                             TypeError, '%s: sample (mode 1) is one array (numpy or jax) of shape F_in_i+W+(N_i,); '
                             'got a %s' % (short, type(member).__name__),
                             (lambda f=f, m=member: f(with_member(np.asarray(m)))) if fixable else None,
                             (lambda b=backend[short]: b(ww)) if fixable else None))
        for name, f in backend.items():
            rows.append(('F5c %s a member a number' % name, lambda f=f: f(with_member(3.0)), ValueError,
                         '%s: sample (mode 1) has shape (); an input jet has at least one axis, its mode edge last'
                         % name, lambda f=f: f(with_member(np.array(ww[1]))), lambda f=f: f(ww)))
        # D1: the scales' containers, through the checker and the three functions that call it
''', 'F5 rows')
F[P] = t
F.write()
