"""K5 part T: ``tests/backend/test_uniform_curvature.py`` (1 node of the red list, ENG:
``TestUniformPlainKindsTwoHole.test_per_element_vs_ragged``, whose clean uniform call takes the ragged sample and
probe residual that the ragged two-hole also reads; and NAME: its dirty call's ``ut3_operations.pack_if_ragged``).

- the clean uniform call gets the sample and the probe residual packed at the call, to the frame's ``N``
  (``uframe[0].shape[-1]``, read once, before the call now; the entries index is packed by the test already);
- the dirty call's packer is ``packing.pack_vectors`` (its operands are ragged: ``pack_if_ragged`` of them is that
  call); the import of ``ut3_operations`` becomes ``packing``'s (its only use).

    python3 -B stepT_uniform_curvature.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/backend/test_uniform_curvature.py'
t = F[P]
t = sub(t, """import t3toolbox.backend.ut3_operations as ut3o
import t3toolbox.backend.ut3_sampling as ut3s
""", """import t3toolbox.backend.packing as packing
import t3toolbox.backend.ut3_sampling as ut3s
""")
t = sub(t, """                        out = hess(z, s, theta, D)
                        ref = [ragged_hess(z_of(c), tuple(s), (rframes[c][0], rframes[c][2]), D_r[c]) for c in range(n)]
                        for j in range(2):
                            _compare(self, out[j], lambda c, j=j: ref[c][j], K, n, 'two-hole %d' % j)
                        # garbage everywhere padded: theta (the frame), the residual and the vectors (beyond N_i)
                        N = uframe[0].shape[-1]
                        dirty_theta = _dirty_ut3(theta[:2], theta[2], theta[3], seed=3) + theta[2:]
                        pk = lambda v, sd_: _dirty_packed_vectors(ut3o.pack_if_ragged(v, N), shape, sd_)
""", """                        N = uframe[0].shape[-1]                                  # the uniform calls: packed
                        su = s if kind == 'entries' else packing.pack_vectors(s, N=N)
                        zu = packing.pack_vectors(z, N=N) if kind == 'probe' else z
                        out = hess(zu, su, theta, D)
                        ref = [ragged_hess(z_of(c), tuple(s), (rframes[c][0], rframes[c][2]), D_r[c]) for c in range(n)]
                        for j in range(2):
                            _compare(self, out[j], lambda c, j=j: ref[c][j], K, n, 'two-hole %d' % j)
                        # garbage everywhere padded: theta (the frame), the residual and the vectors (beyond N_i)
                        dirty_theta = _dirty_ut3(theta[:2], theta[2], theta[3], seed=3) + theta[2:]
                        pk = lambda v, sd_: _dirty_packed_vectors(packing.pack_vectors(v, N), shape, sd_)
""")
F[P] = t
F.write()
