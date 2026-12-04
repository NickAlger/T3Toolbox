"""K5 part T: ``tests/_derivative_data.py`` (the harness most derivative fits reach; no node of the red list is its
own, but every user of ``_scale`` on a probe value reaches ``ut3_operations.is_packed``, which K5 deletes: the
design's shim class, 153 red nodes in the prototype's first run without it).

- ``_scale``: ``ut3o.is_packed(value)`` becomes ``packing.form_of(value) == 'packed'`` (the library's one reader of
  the container; the values reaching it are a ragged tuple or one array, read the same by both);
- the import of ``ut3_operations`` becomes ``packing``'s.

    python3 -B stepT_derivative_data.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/_derivative_data.py'
t = F[P]
t = sub(t, """import t3toolbox.backend.ut3_operations as ut3o
""", """import t3toolbox.backend.packing as packing
""")
t = sub(t, """    if kind == 'probe' and ut3o.is_packed(value):
""", """    if kind == 'probe' and packing.form_of(value) == 'packed':
""")
F[P] = t
F.write()
