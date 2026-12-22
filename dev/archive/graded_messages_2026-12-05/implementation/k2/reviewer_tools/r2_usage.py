#!/usr/bin/env python3
"""K2, second reviewer: the module used as the later slices will use it, on today's functions where they exist.

    PYTHONPATH=<tree> python -B r2_usage.py

  A  K3: the ragged frontend's check-then-sample (check_vectors / check_index, then the engine), and the batch's
     `check` composed of the new checkers, against today's `LeastSquaresBatch.check` on reviewer 10's cases (y and the
     full weight; entries index given to the new checkers as a tuple)
  B  K4: a model of PackedVectors.pack / unpack on pack_vectors / unpack_vectors; the custom-loss walk of the plan's
     §4.1 on the backend twins; a uniform tensor padded wider than its largest mode (from_t3(x, N=8)) given a sample
     packed with the default N
  C  a backend user holding a frame: frame_shape and frame_stack_shape on the four forms (C = (), (2,), (2, 3))
     feeding the checkers; pack with the frame's N; sample; unpack
Prints what it observes; exit 1 only on a disagreement in A or a wrong value in B or C.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'k1', 'reviewer_tools'))
import r10_rule_table as r10                       # noqa: E402

import t3toolbox as t3                              # noqa: E402
import t3toolbox.backend.fitting as bfit            # noqa: E402
import t3toolbox.backend.packing as packing         # noqa: E402
import t3toolbox.backend.sampling_variables as sv   # noqa: E402
import t3toolbox.backend.probing as probing         # noqa: E402
import t3toolbox.backend.ut3_sampling as ut3s       # noqa: E402
import t3toolbox.backend.entries as bentries        # noqa: E402
import t3toolbox.manifold as t3m                    # noqa: E402
import t3toolbox.uniform_frame_variations_format as ubv   # noqa: E402

bad = []


def verdict(fn):
    try:
        fn()
        return 'ACCEPT'
    except (TypeError, ValueError) as e:
        return type(e).__name__


# ------------------------------------------------------------------------------------------------ A
def composed_check(kind, order, sample, y, full, shape, C):
    '''The batch's check as K3 would compose it of packing's checkers (the block weight aside).'''
    if kind == 'entries':
        packing.check_index(sample, shape)
        packing.check_entries_data(y, sample, C)
        if full is not None:
            packing.check_entries_full_weight(full, sample, C)
        return
    packing.check_vectors(sample, order, shape)
    {'probe': packing.check_probe_data, 'apply': packing.check_apply_data}[kind](y, sample, order, C)
    if full is not None:
        {'probe': packing.check_probe_full_weight, 'apply': packing.check_apply_full_weight}[kind](
            full, sample, order, C)


n = 0
for kind, order in (('probe', ()), ('probe', (2,)), ('probe', (1,)), ('apply', (2,)), ('apply', (1, 1)),
                    ('entries', ())):
    for C in ((), (2,)):
        rng, x, sample = r10._setup(kind, order, C)
        z = r10._z_shapes(kind, order, C)
        y_good = r10._object(rng, kind, z, lambda i, s: s)
        ragged_sample = tuple(sample) if kind == 'entries' else sample
        for label, which, change, expected in r10.cases(kind, order, C):
            if which == 'block':
                continue
            obj = r10._object(rng, kind, z, change)
            y, full = (obj, None) if which == 'y' else (y_good, obj)
            old = verdict(lambda: bfit.LeastSquaresBatch(kind, order, sample, y, full_weight=full).check(
                r10.SHAPE, stack_shape=C))
            new = verdict(lambda: composed_check(kind, order, ragged_sample, y, full, r10.SHAPE, C))
            n += 1
            if old != new or new != expected:
                bad.append('A %s%s C=%s %s %s: old %s, composed %s, table %s' % (kind, order, C, which, label, old,
                                                                                new, expected))
print('A: the batch check composed of the new checkers: %d cases, %d disagree' % (n, len(bad)))
for b in bad:
    print('  ', b)

# the ragged frontend's two lines, K3's form, on today's engine
np.random.seed(0)
x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
ww = [np.random.randn(7, n) for n in x.shape]
packing.check_vectors(ww, (), x.shape)
z = probing.t3_probe(x.data, ww)
idx = np.nonzero(np.random.rand(4, 5, 6) > 0.8)                      # numpy's multi-index: K3's ragged index
packing.check_index(idx, x.shape)
ze = bentries.t3_entries(x.data, packing.pack_index(idx))            # today's engine still wants the array
dense = x.to_dense()
if not np.allclose(ze, dense[idx]):
    bad.append('A: entries at np.nonzero differ from dense[idx]')
print('A: check_vectors + t3_probe, check_index + t3_entries(pack_index(idx)) == dense[idx]: ok')

# ------------------------------------------------------------------------------------------------ B
class PV:                                                              # a model of K4's PackedVectors
    def __init__(self, array, mode_sizes):
        self.array, self.mode_sizes = array, tuple(int(n) for n in mode_sizes)

    @classmethod
    def pack(cls, vectors, N=None, order=()):
        array = packing.pack_vectors(vectors, N, len_P=len(order))
        return cls(array, [np.shape(v)[-1] for v in vectors])       # the widths: read again, by the caller

    def unpack(self):
        return packing.unpack_vectors(self.array, self.mode_sizes)


ux = t3.UniformTuckerTensorTrain.from_t3(x)
ww_p, y_p = PV.pack(ww), PV.pack([np.random.randn(7, n) for n in x.shape])
zp = ut3s.ut3_probe(ux.data, ww_p.array)
zpv = PV(zp, ux.shape)
c = PV(zpv.array - y_p.array, zpv.mode_sizes)                        # a custom loss's gradient, on the array
g = ut3s.ut3_probe_corewise_transpose(ux.data, ww_p.array, c.array)
gr = probing.t3_probe_corewise_transpose(x.data, ww, list(c.unpack()))
ok = all(np.allclose(a, b) for a, b in zip(zpv.unpack(), z))
print('B: PackedVectors model, probe on the twin == ragged probe: %s; the transpose ran (%s)' % (
    ok, type(g).__name__))
if not ok:
    bad.append('B: packed probe differs')

ux8 = t3.UniformTuckerTensorTrain.from_t3(x, N=8)
for label, sample in (('default N (6)', packing.pack_vectors(ww)), ('N = 8', packing.pack_vectors(ww, N=8))):
    try:
        out = ut3s.ut3_probe(ux8.data, sample)
        print('B: from_t3(x, N=8) given a sample packed with %s: ACCEPT, out %s' % (label, out.shape))
    except Exception as e:                          # noqa: BLE001
        print('B: from_t3(x, N=8) given a sample packed with %s: %s: %s' % (label, type(e).__name__, str(e)[:200]))

# ------------------------------------------------------------------------------------------------ C
for C in ((), (2,), (2, 3)):
    xC = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=C)
    fr = t3m.MANIFOLD.frame(xC)
    forms = {'ragged frame': fr.data, 'ragged point': xC.data,
             'uniform frame': ubv.UT3Frame.from_t3frame(fr).data,
             'uniform point': t3.UniformTuckerTensorTrain.from_t3(xC, N=8).data}
    for name, frame in forms.items():
        shape, stack = sv.frame_shape(frame), sv.frame_stack_shape(frame)
        if shape != (4, 5, 6) or stack != C or not all(type(n) is int for n in shape + stack):
            bad.append('C: %s C=%s: frame_shape %s, frame_stack_shape %s' % (name, C, shape, stack))
    frame = forms['uniform point']
    shape, stack = sv.frame_shape(frame), sv.frame_stack_shape(frame)
    y = [np.random.randn(*((7,) + stack + (n,))) for n in shape]
    packing.check_vectors(ww, (), shape)
    packing.check_probe_data(y, ww, (), stack)
    N = int(np.shape(frame[0])[-1])                                   # the frame's N: no reader for it
    z = sv.sampling_variables('probe', frame, packing.pack_vectors(ww, N=N), ('z',))[0]
    zr = packing.unpack_vectors(z, shape)
    want = probing.t3_probe(xC.data, ww)
    if not all(np.allclose(a, b) for a, b in zip(zr, want)):
        bad.append('C: unpacked uniform probe differs, C=%s' % (C,))
print('C: frame_shape / frame_stack_shape on four forms x three C, check, pack (N read off frame[0]), sample, '
      'unpack: %s' % ('ok' if not [b for b in bad if b.startswith('C')] else 'FAIL'))
print('RESULT:', 'PASS' if not bad else 'FAIL (%d)' % len(bad))
sys.exit(1 if bad else 0)
