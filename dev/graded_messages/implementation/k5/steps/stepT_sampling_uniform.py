"""K5 part T: ``tests/test_sampling_uniform.py`` (the engine's uniform cases; ``UniformCase`` is reached by most of the
file's nodes).

- ``UniformCase.__init__`` and ``UniformCase.garbage_padded``: the ragged sample and the ragged probe data packed
  with ``packing.pack_vectors`` (``ut3_operations.pack_if_ragged`` of a ragged object is that call; K5 deletes it).
- ``TestPackedJets.test_a_ragged_sample_is_packed_by_the_engine``: its own packing of the sample (the reference
  call) by ``packing.pack_vectors``; the node is left for part R (its subject, the engine packing a ragged sample,
  is the conversion K5 deletes: R turns it into E1's row with its fix run).
- ``TestPackedJets.test_pack_vectors_with_jet_axes``: its ``pack_vectors`` rows read ``packing.pack_vectors`` (the
  re-export K5 deletes is the same function); converted in part: its ``pack_if_ragged`` line (the subject, a packed
  input returned as it is) is left for part R, which deletes it.

    python3 -B stepT_sampling_uniform.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_sampling_uniform.py'
t = F[P]
t = sub(t, """import t3toolbox.backend.jets as jets
import t3toolbox.backend.sampling_variables as sv
""", """import t3toolbox.backend.jets as jets
import t3toolbox.backend.packing as packing
import t3toolbox.backend.sampling_variables as sv
""")
t = sub(t, """            packed = np.asarray(ut3_operations.pack_if_ragged(self.ragged_sample, self.Np, len_P=self.m))
""", """            packed = np.asarray(packing.pack_vectors(self.ragged_sample, self.Np, len_P=self.m))
""")
t = sub(t, """        packed = np.asarray(ut3_operations.pack_if_ragged(ragged, self.Np))
""", """        packed = np.asarray(packing.pack_vectors(ragged, self.Np))
""")
t = sub(t, """        packed = np.asarray(ut3_operations.pack_if_ragged(case.ragged_sample, case.Np, len_P=2))
""", """        packed = np.asarray(packing.pack_vectors(case.ragged_sample, case.Np, len_P=2))
""")
t = sub(t, """        packed = ut3_operations.pack_vectors(modes, len_P=2)
""", """        packed = packing.pack_vectors(modes, len_P=2)
""")
t = sub(t, """        self.assertTrue(np.array_equal(ut3_operations.pack_vectors(old), ut3_operations.pack_vectors(old, len_P=0)))
""", """        self.assertTrue(np.array_equal(packing.pack_vectors(old), packing.pack_vectors(old, len_P=0)))
""")
t = sub(t, """                    ut3_operations.pack_vectors([np.ones((2, 4, 5)), np.ones((2, 3, 3))], len_P=len_P)
""", """                    packing.pack_vectors([np.ones((2, 4, 5)), np.ones((2, 3, 3))], len_P=len_P)
""")
F[P] = t
F.write()
