"""K4 part R, step R7: the short Sphinx references K4 wrote that render unlinked on the built pages (part R's closer,
from reading the gate's Sphinx build; `docs/conf.py` has no `nitpicky`, so an unresolved short name renders as plain
code with no warning). The rendered words do not change (R-D2's rule).

- ``uniform_tucker_tensor_train.py``: ``:py:class:`PackedVectors``` (17 places) resolves on the class's own page but
  not on a method's page, where Sphinx looks for ``UniformTuckerTensorTrain.PackedVectors``: written
  ``:py:class:`~.PackedVectors``` (the leading dot searches by suffix; one class has the name). A line pushed past 120
  columns has its paragraph re-filled from that line.
- ``fitting.py``: ``LeastSquaresBatch.unpack``'s first line (``:py:meth:`pack```, shown on the class's page in its
  method table, where it does not resolve) and ``LocalModel.batch``'s ``:py:class:`LeastSquaresBatch``` (shown on
  ``LocalModel``'s page) written with their full paths and ``~``.

    python3 -B stepR7.py TREE
"""
import sys

from _edit import Files, refill, sub

F = Files(sys.argv[1])
U, P = 't3toolbox/uniform_tucker_tensor_train.py', 't3toolbox/fitting.py'
OLD, NEW = ':py:class:`PackedVectors`', ':py:class:`~.PackedVectors`'
t = F[U]
assert NEW not in t, 'built already'
assert t.count(OLD) == 17, t.count(OLD)
t = sub(t, '            If ``scales`` is not a :py:class:`PackedVectors` (a tuple or a list: '
        '``PackedVectors.pack(scales, N=x.N)``).\n        ValueError\n',
        '            If ``scales`` is not a :py:class:`~.PackedVectors` (a tuple or a list:\n'
        '            ``PackedVectors.pack(scales, N=x.N)``).\n        ValueError\n',
        "unscale_coordinates' Raises line (its own line, before the next entry: not a paragraph to re-fill)")
for line in dict.fromkeys(l for l in t.split('\n') if OLD in l):   # each distinct line once (some repeat)
    fixed = line.replace(OLD, NEW)
    if len(fixed) <= 120:
        t = sub(t, line + '\n', fixed + '\n', 'in place', count=t.count(line + '\n'))
    else:                                               # re-fill the paragraph from this line
        t = refill(t, line.strip(), fixed.strip(), keep_literals=True)
assert OLD not in t
F[U] = t

t = F[P]
t = sub(t, '        """This batch ragged, the inverse of :py:meth:`pack`: each\n',
        '        """This batch ragged, the inverse of :py:meth:`~t3toolbox.fitting.LeastSquaresBatch.pack`: each\n',
        "unpack's first line")
t = sub(t, """        '''The batch (read-only): the frontend :py:class:`LeastSquaresBatch`, rebuilt from the backend model's,
        packed on the uniform layer with the frame's mode sizes; a batch of a user's own type as the backend model holds
        it.'''
""", """        '''The batch (read-only): the frontend :py:class:`~t3toolbox.fitting.LeastSquaresBatch`, rebuilt from the
        backend model's, packed on the uniform layer with the frame's mode sizes; a batch of a user's own type as the
        backend model holds it.'''
""", "LocalModel.batch's class")
F[P] = t
F.write()
