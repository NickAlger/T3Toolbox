"""K5 part T: ``tests/backend/test_uniform_fitting.py`` (3 nodes of the red list, NAME:
``TestUniformSamplingTakesPackedVectors``' three tests make their "one bare packed array" case with
``ut3_operations.pack_vectors``, the re-export K5 deletes).

- the three ``uops.pack_vectors`` calls read ``packing.pack_vectors`` (the same function); the module's import of
  ``ut3_operations`` becomes ``packing``'s (no other use).
- Not converted, left for part R: ``TestPackSampleAndData.test_the_forms`` (its subject is ``pack_sample``, which K5
  deletes: its ``pack_sample`` rows go, its ``pack_batch`` rows stay).

    python3 -B stepT_uniform_fitting.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/backend/test_uniform_fitting.py'
t = F[P]
t = sub(t, """import t3toolbox.backend.ut3_operations as uops
""", """import t3toolbox.backend.packing as packing
""")
t = sub(t, """        self._refused(self.x.probe, ww_r, uops.pack_vectors(ww_r, self.N), 'UniformTuckerTensorTrain.probe')
""", """        self._refused(self.x.probe, ww_r, packing.pack_vectors(ww_r, self.N), 'UniformTuckerTensorTrain.probe')
""")
t = sub(t, """        self._refused(self.x.apply, ww_r, uops.pack_vectors(ww_r, self.N), 'UniformTuckerTensorTrain.apply')
""", """        self._refused(self.x.apply, ww_r, packing.pack_vectors(ww_r, self.N), 'UniformTuckerTensorTrain.apply')
""")
t = sub(t, """            dd.forward(self.x, 'probe', uops.pack_vectors(ww_r, self.N), uops.pack_vectors(pp_r, self.N), 3)
""", """            dd.forward(self.x, 'probe', packing.pack_vectors(ww_r, self.N), packing.pack_vectors(pp_r, self.N), 3)
""")
F[P] = t
F.write()
