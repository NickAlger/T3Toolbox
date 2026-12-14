"""K5 part T: ``tests/test_least_squares_oracle.py`` (1 node of the red list, ENG:
``TestTheEngineAdditions.test_computed_names_is_what_the_engine_runs``; and NAME: ``ut3_operations.is_packed`` in
``test_the_uniform_layout_after_pack_batch``).

- ``test_computed_names_is_what_the_engine_runs``: the batch serves both layouts, so each layout gets its own form,
  the ragged batch or ``pack_batch(b, 6)`` (the uniform point's ``N``; the backend's packer of a batch: the sample,
  the entries index, a probe ``y`` and full weight), and the engine calls read the sample and the data off it.
- ``test_the_uniform_layout_after_pack_batch``: ``ut3o.is_packed(pb.sample)`` becomes
  ``packing.form_of(pb.sample) == 'packed'``; the import of ``ut3_operations`` becomes ``packing``'s.

    python3 -B stepT_least_squares_oracle.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_least_squares_oracle.py'
t = F[P]
t = sub(t, """import t3toolbox.backend.ut3_operations as ut3o
""", """import t3toolbox.backend.packing as packing
""")
t = sub(t, """                        self.assertTrue(ut3o.is_packed(pb.sample))
""", """                        self.assertTrue(packing.form_of(pb.sample) == 'packed')
""")
t = sub(t, """            b = self.batch(kind, order)
            for (layout, call), (frame, dirs) in layouts.items():
                for want in patterns:
                    args = dict(order=order, y=b.y, block_weight=b.block_weight, full_weight=b.full_weight,
                                **dirs)                                    # the oracle's form (K1 part 4)
""", """            batches = dict(ragged=self.batch(kind, order))
            batches['uniform'] = pack_batch(batches['ragged'], 6)          # the uniform calls: packed, to xu's N
            for (layout, call), (frame, dirs) in layouts.items():
                b = batches[layout]
                for want in patterns:
                    args = dict(order=order, y=b.y, block_weight=b.block_weight, full_weight=b.full_weight,
                                **dirs)                                    # the oracle's form (K1 part 4)
""")
F[P] = t
F.write()
