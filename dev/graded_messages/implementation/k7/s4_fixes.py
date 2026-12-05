# K7 revision 1 (S4): the named fixes of rows C3, C4c and C8 run on hostile PackedVectors (inf, -inf, nan in the
# padding), on a tree with proto_lib.py's S4. Run: PYTHONPATH=<tree> python -B k7/s4_fixes.py
import re
import warnings
import numpy as np
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.backend.packing as packing
import t3toolbox.backend.jets as jets

warnings.simplefilter('ignore')
np.seterr(all='ignore')
SHAPE, rng = (4, 5, 3), np.random.default_rng(40)
order = (2,)
y = [rng.standard_normal((3, 7, N)) for N in SHAPE]
full = [1.0 + rng.random((3, 1, N)) for N in SHAPE]
ww = [rng.standard_normal((7, N)) for N in SHAPE]


def hostile(pv, finite=False):
    a = np.array(pv.array, copy=True)
    pad = ~(np.arange(a.shape[-1]) < np.asarray(pv.mode_sizes).reshape((-1,) + (1,) * (a.ndim - 1)))
    z = rng.standard_normal(a.shape)
    junk = 1e3 * z if finite else np.where(z > 0.5, np.inf, np.where(z < -0.5, -np.inf, np.nan))
    a[np.broadcast_to(pad, a.shape)] = junk[np.broadcast_to(pad, a.shape)]
    return ut3.PackedVectors(a, pv.mode_sizes), np.broadcast_to(pad, a.shape)


metric = lambda r, w=None: jets.probe_data_metric(order, r, None, w, None)
same = lambda a, b: all(np.array_equal(p, q) for p, q in zip(a, b))
pv, _ = hostile(ut3.PackedVectors.pack(y))
for label, call in (('C3', lambda: metric(pv)), ('C8 ww', lambda: jets.affine_jet(pv, ww)),
                    ('C4c', lambda: metric(packing.pack_vectors(y), hostile(ut3.PackedVectors.pack(full))[0]))):
    try:
        call()
    except TypeError as e:
        print('%-6s refused: %s' % (label, e))
print('C3 fix  .unpack() of a hostile PackedVectors, equal to the ragged call:', same(metric(pv.unpack()), metric(y)))
pw, _ = hostile(ut3.PackedVectors.pack(ww))
print('C8 fix  .unpack() of a hostile PackedVectors, equal to the ragged call:',
      same(jets.affine_jet(pw.unpack(), ww), jets.affine_jet(ww, ww)))
r = packing.pack_vectors(y)                                          # zero padding (no plugin here)
ref = metric(y, full)
for finite in (True, False):
    w, pad = hostile(ut3.PackedVectors.pack(full), finite=finite)
    out = metric(r, w.array)
    real = packing.unpack_vectors(out, SHAPE)
    padding = out[np.broadcast_to(~(np.arange(out.shape[-1]) < np.asarray(SHAPE).reshape(-1, 1, 1, 1)), out.shape)]
    print('C4c fix .array, %s junk in the weight\'s padding, r zero-padded: real slots equal the ragged call: %s; '
          'padding zero: %s; padding finite: %s' % ('finite' if finite else 'inf/nan', same(real, ref),
                                                    bool(np.all(padding == 0)), bool(np.all(np.isfinite(padding)))))
