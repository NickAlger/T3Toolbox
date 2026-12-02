"""K3 part A, after the build review (prose §9, revision 7): the refusal table's "uneven nested list" rows by numpy's
version; the page passage and ``TuckerTensorTrain.entries``' docstring free of how numpy reads a list (a version note
instead); two comments of the page's block; the engine's check of the sample renamed ``_require_ragged_engine_sample``,
it and ``packing._require_ragged_sample`` each naming the other.

    python3 step8.py TREE
"""
import sys

from _edit import Files, fence, sub

F = Files(sys.argv[1])
S8 = '## 8. The ways of asking for entries'
S9 = '## 9. After the build review (revision 7)'
H7 = "**(h) The oracle's own sums read the sample by the engine's rule"

# (a), (b) the page: the passage's text and its doctest block
P = 'docs/entries_apply_probe.md'
F[P] = sub(F[P], fence(S8, 0), fence(S9, 0), 'the passage text')
F[P] = sub(F[P], fence(S8, 1), fence(S9, 1), 'the passage block')

# (c) the docstring's parameter index
P = 't3toolbox/tucker_tensor_train.py'
F[P] = sub(F[P], fence(S9, 2), fence(S9, 3), 'entries: index')

# (d), (f) the engine's check of the sample, renamed; its docstring names packing's
P = 't3toolbox/backend/sampling_variables.py'
F[P] = sub(F[P], fence(H7, 0), fence(S9, 4), 'the helper')
F[P] = sub(F[P], """        _require_ragged_sample(kind, sample, d)         # the container, then an index's count
""", fence(S9, 6), 'the engine\'s call')
assert '_require_ragged_sample(' not in F[P]

# (e) the oracle's call
P = 't3toolbox/backend/fitting.py'
F[P] = sub(F[P], fence(H7, 1), fence(S9, 5), 'query')
assert '_require_ragged_sample(' not in F[P]

# (g) packing's helper gains a docstring naming the engine's
P = 't3toolbox/backend/packing.py'
F[P] = sub(F[P], """def _require_ragged_sample(
        kind:    str,                       # 'probe' | 'apply' | 'entries'
        sample:  typ.Any,                   # as given
) -> None:
""", fence(S9, 7), 'packing')

# the refusal table: numpy before 1.24 reads an uneven nested list as an object array
P = 'tests/test_ragged_sequences.py'
t = F[P]
t = sub(t, """    i0, i1, i2 = idx
    rows = []
""", """    i0, i1, i2 = idx
    # numpy before 1.24 reads an uneven nested list as an object array (from 1.24 it raises): the member is then
    # refused by its dtype ('got dtype object': R1, D2 in the reference), not as unreadable (R3, D2b)
    uneven_is_object = np.lib.NumpyVersion(np.__version__) < '1.24.0'
    rows = []
""")
t = sub(t, """            ('an uneven nested list', ([[1, 2], [3]], i1, i2), ValueError,
             prefix + 'index[0] is neither an integer array nor an integer or a (nested) list of integers of one '
             'shape: numpy cannot read it as one array'),
""", """            ('an uneven nested list', ([[1, 2], [3]], i1, i2), ValueError,
             prefix + 'index[0] must be an integer array' if uneven_is_object else
             prefix + 'index[0] is neither an integer array nor an integer or a (nested) list of integers of one '
             'shape: numpy cannot read it as one array'),
""")
t = sub(t, """            ('an uneven nested list', ([[1, 2], [3]], i1, i2), ValueError,
             'the dense reference: index[0] is not one array of integers (numpy cannot read it)')]:
""", """            ('an uneven nested list', ([[1, 2], [3]], i1, i2), ValueError,
             'the dense reference: index[0] is an integer array (not bool)' if uneven_is_object else
             'the dense reference: index[0] is not one array of integers (numpy cannot read it)')]:
""")
t = sub(t, """            ('an uneven nested list', ([[1, 2], [3]], i1, i2), ValueError,
             'LeastSquaresBatch: index[0] is neither an integer array nor an integer or a (nested) list of integers of '
             'one shape: numpy cannot read it as one array')]:
""", """            ('an uneven nested list', ([[1, 2], [3]], i1, i2), ValueError,
             'LeastSquaresBatch: index[0] must be an integer array' if uneven_is_object else
             'LeastSquaresBatch: index[0] is neither an integer array nor an integer or a (nested) list of integers of '
             'one shape: numpy cannot read it as one array')]:
""")
t = sub(t, """                                               'sampling_variables: on a ragged frame the full weight of the probe'))
            else r + (None,) for r in rows]
""", """                                               'sampling_variables: on a ragged frame the full weight of the probe'))
            else r + ('; got dtype object',) if uneven_is_object and r[1] == 'an uneven nested list'
            else r + (None,) for r in rows]
""")
F[P] = t
F.write()
