"""K5 part T: the tests that import ``pack_vectors`` from ``ut3_operations`` (the re-export K5 deletes) as a tool, not
as their subject (the design's shim class; none is red in its record run because the shim repointed them):
``tests/test_data_metric.py`` (3 local imports), ``tests/test_jets.py`` (2), ``tests/test_optimizers_frontend.py``
(1), ``tests/test_frontend_sampling.py`` (``ut3o.pack_vectors``, its only use of ``ut3_operations``). Each reads
``packing``'s ``pack_vectors``, the same function.

    python3 -B stepT_imports.py TREE
"""
import sys

from _edit import Files, sub

OLD = '        from t3toolbox.backend.ut3_operations import pack_vectors\n'
NEW = '        from t3toolbox.backend.packing import pack_vectors\n'

F = Files(sys.argv[1])
for path, count in (('tests/test_data_metric.py', 3), ('tests/test_jets.py', 2), ('tests/test_optimizers_frontend.py', 1)):
    F[path] = sub(F[path], OLD, NEW, path, count=count)
P = 'tests/test_frontend_sampling.py'
t = F[P]
t = sub(t, """import t3toolbox.backend.ut3_operations as ut3o
""", """import t3toolbox.backend.packing as packing
""")
t = sub(t, """[('packed', ut3o.pack_vectors(s, 6, len_P=len(order)))])""",
        """[('packed', packing.pack_vectors(s, 6, len_P=len(order)))])""")
F[P] = t
F.write()
