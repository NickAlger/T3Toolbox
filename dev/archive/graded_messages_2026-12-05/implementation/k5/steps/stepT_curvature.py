"""K5 part T: ``tests/backend/test_curvature.py`` (1 node of the red list, NAME:
``TestPlainKindsTwoHole.test_uniform_supercores`` packs with ``ut3_operations.pack_vectors``, the re-export K5
deletes).

Its local import of ``ut3_operations`` becomes ``packing``'s and its two ``pack_vectors`` calls read ``packing``'s
(the same function).

    python3 -B stepT_curvature.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/backend/test_curvature.py'
t = F[P]
t = sub(t, """        import t3toolbox.backend.ut3_operations as u3o
""", """        import t3toolbox.backend.packing as packing
""")
t = sub(t, """                        s_u = sample if kind == 'entries' else u3o.pack_vectors(sample, N)
                        z_u = u3o.pack_vectors(z, N) if kind == 'probe' else z
""", """                        s_u = sample if kind == 'entries' else packing.pack_vectors(sample, N)
                        z_u = packing.pack_vectors(z, N) if kind == 'probe' else z
""")
F[P] = t
F.write()
