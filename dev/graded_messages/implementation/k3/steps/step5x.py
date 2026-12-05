"""K3 part A, decision 109: the ways of asking for entries (prose §8): the page passage with its doctest block, the
docstring's example of many entries written out and its pointer to the page, the quickstart's pointer.

    python3 step5x.py TREE
"""
import sys

from _edit import Files, fence, refill, sub

F = Files(sys.argv[1])
S8 = '## 8. The ways of asking for entries'

# (a) the page: after the entries entry of §1
P = 'docs/entries_apply_probe.md'
passage = (fence(S8, 0) + '\n```python\n' + fence(S8, 1) + '\n```\n\n' + fence(S8, 2))
F[P] = sub(F[P], """sweep as `apply`. Frontend: `TuckerTensorTrain.entries`. Dense check: `result == X.to_dense()[index]`.
""", """sweep as `apply`. Frontend: `TuckerTensorTrain.entries`. Dense check: `result == X.to_dense()[index]`.

""" + passage)

# (b) the docstring
P = 't3toolbox/tucker_tensor_train.py'
F[P] = refill(F[P], 'A member may be a Python integer or a (nested) list of integers. For a tuple',
              'A member may be a Python integer or a (nested) list of integers. Every way of writing one (a grid, flat '
              "positions, random samples, lists, a stack) is shown on the user guide's page on entries, applies and "
              'probes. For a tuple', keep_literals=True)
F[P] = sub(F[P], """        >>> result2 = x.to_dense()[9, 4, 7]
        >>> print(np.allclose(result, result2))
        True
""", """        >>> result2 = x.to_dense()[9, 4, 7]
        >>> print(np.allclose(result, result2))
        True
""" + fence(S8, 3))

# (c) the quickstart
P = 'docs/getting_started.rst'
F[P] = sub(F[P], """	>>> print(bool(np.isclose(e, x_dense[3, 1, 2])))
	True

""", """	>>> print(bool(np.isclose(e, x_dense[3, 1, 2])))
	True

""" + fence(S8, 4) + '\n')
F.write()
