"""K5 part T: ``tests/test_sampling_functions.py`` (3 nodes of the red list, ENG; and NAME: the helper
``packed_with_garbage``'s ``ut3_operations.pack_vectors``).

- ``packed_with_garbage``: ``packing.pack_vectors`` (the re-export K5 deletes is the same function); the import of
  ``ut3_operations`` becomes ``packing``'s (its only use).
- ``TestTheCoreSizesOfTheDirections.test_a_core_axis_of_size_one_raises``: ``self.ww`` serves both layouts, so the
  uniform layout's calls get it packed at the call, to the uniform point's ``N`` (``xu.N``).
- ``TestTheUniformTwins.test_the_point_twins`` and ``test_the_tangent_twins`` are NOT converted: their ``'ragged'``
  rows test the old form itself (a ragged sample to each twin; for probe, ``assertIsInstance(got, tuple)``: the
  mirror, which K5 deletes), and their ``'packed'`` rows are the conversion already. Left for part R (the
  ``'ragged'`` rows become the refusal's, E1 with its fix run), as K4 part T's closer left
  ``test_frontend_sampling::test_the_uniform_classes``' ``ragged`` case.

    python3 -B stepT_sampling_functions.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_sampling_functions.py'
t = F[P]
t = sub(t, """import t3toolbox.backend.ut3_operations as ut3o
""", """import t3toolbox.backend.packing as packing
""")
t = sub(t, """    packed = np.array(ut3o.pack_vectors(vectors, N, len_P=len_P))
""", """    packed = np.array(packing.pack_vectors(vectors, N, len_P=len_P))
""")
t = sub(t, """        for layout, (point_data, frame_data) in layouts.items():
            for corewise, frame in ((True, point_data), (False, frame_data)):
                cores = dict(self.operands(frame, corewise, layout == 'uniform', self.rng))
                self.call(frame, self.ww, corewise, cores, 'D_dot', cores['D_dot'])         # the good call runs
""", """        for layout, (point_data, frame_data) in layouts.items():
            ww = self.ww if layout == 'ragged' else packing.pack_vectors(self.ww, N=xu.N)   # the uniform calls: packed
            for corewise, frame in ((True, point_data), (False, frame_data)):
                cores = dict(self.operands(frame, corewise, layout == 'uniform', self.rng))
                self.call(frame, ww, corewise, cores, 'D_dot', cores['D_dot'])              # the good call runs
""")
t = sub(t, """                                    self.call(frame, self.ww, corewise, cores, name, bad)
""", """                                    self.call(frame, ww, corewise, cores, name, bad)
""")
F[P] = t
F.write()
