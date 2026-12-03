"""K4 part T: the test harness ``tests/_fits.py`` (the design's §5.2, CALL-B: converted by flow, not by import). The
harness is a backend harness (``Fit`` calls ``backend.optimizers`` with its batch; ``uniform()`` packs with
``pack_batch``; ``old_vocabulary`` returns a backend batch) and keeps the backend class. What changes is the hand-over
to a frontend entry, through one new harness function, ``frontend_batch(batch, x)``: the frontend batch of a backend
batch's members, packed with ``pack(N=x.N)`` for a uniform point (what the frontend did with a ragged backend batch:
``pack_batch(batch, x.N)`` after the same check). ``old_model`` hands ``fitting.local_model`` that batch; the tests that
hand an ``old_vocabulary`` batch to a frontend entry (``test_fitting``'s ``_model`` and ``_pair``, the sweeps' models,
``test_dispatch``, ``test_optimizers_frontend``) call it at their frontend calls (each file's step); their backend calls
keep the backend batch. (The design's §5.2 said ``old_model`` alone covers the 22 nodes of ``test_fitting``: they reach
``local_model`` through ``test_fitting``'s own ``_model`` and ``_pair`` on ``old_vocabulary``'s batch instead.)

    python3 -B stepT_fits.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/_fits.py'
t = F[P]
t = sub(t, """    oracle, batch = old_vocabulary(kind, sample, y, tuple(rx.shape), order, weight)
    shared = shared_over(Fit(None, oracle, batch), tuple(rx.stack_shape))
    return fitting.local_model(geometry, oracle, shared.batch, x, **kwargs)
""", """    oracle, batch = old_vocabulary(kind, sample, y, tuple(rx.shape), order, weight)
    shared = shared_over(Fit(None, oracle, batch), tuple(rx.stack_shape))
    return fitting.local_model(geometry, oracle, frontend_batch(shared.batch, x), x, **kwargs)
""")
t = sub(t, """def old_model(
""", """def frontend_batch(
        batch:  LeastSquaresBatch,            # a backend batch (ragged), as the harness makes them
        x=None,                               # the point it goes to: a UniformTuckerTensorTrain -> packed to its N
):                                            # the frontend t3toolbox.fitting.LeastSquaresBatch of the same members
    \"\"\"The frontend batch of a backend batch, for a frontend entry (``fitting.local_model``, the frontend optimizers):
    the same members (K4: the frontend takes its own batch and hands the backend its ``.data``), packed with
    ``pack(N=x.N)`` for a uniform point when its sample is ragged (what the frontend did with a ragged backend batch:
    ``pack_batch(batch, x.N)``); an entries index given as one array ``(d,) + W`` is the packed form already (the
    uniform layer's index), so such a batch is handed over as it is. The backend calls of the harness keep the backend
    batch.\"\"\"
    import t3toolbox.fitting as fitting
    import t3toolbox.uniform_tucker_tensor_train as ut3
    front = fitting.LeastSquaresBatch(batch.kind, batch.order, batch.sample, batch.y, block_weight=batch.block_weight,
                                      full_weight=batch.full_weight, minibatch_scale=batch.minibatch_scale,
                                      drawn_indices=batch.drawn_indices)
    if isinstance(x, ut3.UniformTuckerTensorTrain) and isinstance(batch.sample, (tuple, list)):
        return front.pack(N=x.N)
    return front


def old_model(
""")
F[P] = t
F.write()
