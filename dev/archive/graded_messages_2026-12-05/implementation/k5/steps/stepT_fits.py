"""K5 part T: ``tests/_fits.py`` (the harness; no node of the red list is its own, but ``uniform`` packs every batch
with ``pack_batch``, and a batch whose entries index is given as one array is packed already: ``pack_batch`` keeps it
today and refuses it under K5, B1. The design's record run shows it in
``backend/test_optimizers::TestOracleSeam::test_point_data_reads_garbage_padding_as_nothing``, its entries rows).

- ``uniform``: the batch is packed when its sample is ragged; a batch whose sample is one array (an entries index
  ``(d,) + W``, the uniform layer's) is handed over as it is, the rule ``frontend_batch`` already follows. On today's
  library the two are the same batch (``pack_batch`` keeps a packed sample, and an entries batch has nothing else to
  pack).

    python3 -B stepT_fits.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/_fits.py'
t = F[P]
t = sub(t, """- :func:`uniform` -- the same fit on the uniform layout: the geometry ``from_point`` of the packed start, the batch
  ``pack_batch``-ed, and the start's bare supercore pair.
""", """- :func:`uniform` -- the same fit on the uniform layout: the geometry ``from_point`` of the packed start, the batch
  ``pack_batch``-ed when its sample is ragged (an entries index given as one array is the packed form already), and
  the start's bare supercore pair.
""")
t = sub(t, """    batch = uf.pack_batch(ragged.batch, ux.N)
    return Fit(geom, ragged.oracle, batch, ragged.regularizer), (ux.data[0], ux.data[1])
""", """    batch = ragged.batch
    if isinstance(batch.sample, (tuple, list)):                  # one array (an entries index) is packed already
        batch = uf.pack_batch(batch, ux.N)
    return Fit(geom, ragged.oracle, batch, ragged.regularizer), (ux.data[0], ux.data[1])
""")
F[P] = t
F.write()
