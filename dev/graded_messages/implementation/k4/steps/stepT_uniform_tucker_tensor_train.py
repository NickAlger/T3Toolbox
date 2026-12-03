"""K4 part T: ``tests/test_uniform_tucker_tensor_train.py`` (2 nodes of the red list). Each test hands one object to the
uniform method and to the ragged one it is compared with, so the conversion is at the uniform call:

- ``TestUniformTuckerTensorTrain::test_entries`` (I1): the uniform call gets the index packed,
  ``packing.pack_index(idx)`` (the fix the I1 refusal names; ``[i, j, k]`` gives ``(d,)``, the list of arrays
  ``(d, 3)``), the ragged call keeps the list;
- ``TestUniformTuckerTensorTrain::test_apply_and_probe`` (CALL-U): the uniform calls get ``PackedVectors.pack(vecs,
  N=ux.N)``, the probe result read back with ``.unpack()`` (the tuple the method returned before).

    python3 -B stepT_uniform_tucker_tensor_train.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_uniform_tucker_tensor_train.py'
t = F[P]
t = sub(t, """import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
""", """import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.backend.packing as packing
""")
t = sub(t, """                idx = [min(2, N - 1) for N in shape]
                self.assertLessEqual(relerr(ux.entries(idx), x.entries(idx)), TOL)
                idxm = [np.array([0, N // 2, N - 1]) for N in shape]
                self.assertLessEqual(relerr(ux.entries(idxm), x.entries(idxm)), TOL)
""", """                idx = [min(2, N - 1) for N in shape]
                self.assertLessEqual(relerr(ux.entries(packing.pack_index(idx)), x.entries(idx)), TOL)
                idxm = [np.array([0, N // 2, N - 1]) for N in shape]
                self.assertLessEqual(relerr(ux.entries(packing.pack_index(idxm)), x.entries(idxm)), TOL)
""")
t = sub(t, """                    self.assertLessEqual(relerr(ux.apply(vecs), x.apply(vecs)), TOL)
                    uzz, xzz = ux.probe(vecs), x.probe(vecs)
""", """                    pv = ut3.PackedVectors.pack(vecs, N=ux.N)
                    self.assertLessEqual(relerr(ux.apply(pv), x.apply(vecs)), TOL)
                    uzz, xzz = ux.probe(pv).unpack(), x.probe(vecs)
""")
F[P] = t
F.write()
