# K5 reviewer (Claude), 2026-12-03: what a caller of a released (2026.5.0) uniform-backend name meets, tree by tree.
#
#   PYTHONPATH=<tree> python -B k5_released.py record OUT.json
#   python3 k5_released.py diff A.json B.json
#
# The released names K5 touches that still exist on the branch: ut3_operations.pack_vectors, unpack_vectors,
# is_packed, pack_if_ragged; uniform_fitting.pack_sample; ut3_sampling.ut3_entries, ut3_full_sum (the twins whose
# 2026.5.0 call form still runs; the others changed their argument order in P12 and K0 and fail on the branch
# already: rows R20+ record that, so the table shows where K5 changes nothing a released caller could still reach).
# Each row records: RAN with the result's type, shape and a value digest on the real entries, or RAISED with the type
# and the first words.  Built from plain numpy and the frontend constructors only, so it runs on v2026.5.0.
import hashlib
import inspect
import json
import sys

import numpy as np


def digest(v):
    if isinstance(v, (tuple, list)):
        return '(' + ','.join(digest(a) for a in v) + ')'
    if isinstance(v, (bool, np.bool_)):
        return 'bool:%s' % bool(v)
    a = np.asarray(v)
    if a.dtype == object:
        return 'object'
    a = np.round(a.astype(np.float64), 9) + 0.0
    return '%s:%s' % (a.shape, hashlib.sha1(a.tobytes()).hexdigest()[:10])


def rows():
    import t3toolbox.tucker_tensor_train as t3
    import t3toolbox.uniform_tucker_tensor_train as ut3
    import t3toolbox.backend.ut3_operations as uo
    import t3toolbox.backend.ut3_sampling as ut3s
    import t3toolbox.backend.uniform_fitting as uf
    np.random.seed(0)
    rng = np.random.default_rng(0)
    shape = (4, 5, 6)
    x = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1))
    ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=7)
    data = ux.data
    ww = [rng.standard_normal((3, n)) for n in shape]
    ww_equal = [rng.standard_normal((3, 7)) for n in shape]              # members all of the padded width
    packed = np.stack([np.pad(w, ((0, 0), (0, 7 - w.shape[-1]))) for w in ww])
    index = np.stack([rng.integers(0, n, size=(3,)) for n in shape])
    new_order = list(inspect.signature(ut3s.ut3_probe).parameters)[0] == 'x'
    R = []
    R.append(('R1 ut3_operations.pack_vectors(ragged, 7)', lambda: uo.pack_vectors(ww, 7)))
    R.append(('R2 ut3_operations.unpack_vectors(packed, shape)', lambda: uo.unpack_vectors(packed, shape)))
    R.append(('R3 ut3_operations.is_packed(ragged)', lambda: uo.is_packed(ww)))
    R.append(('R4 ut3_operations.is_packed(packed)', lambda: uo.is_packed(packed)))
    R.append(('R5 ut3_operations.pack_if_ragged(ragged, 7)', lambda: uo.pack_if_ragged(ww, 7)))
    R.append(('R6 ut3_operations.pack_if_ragged(packed) is packed', lambda: uo.pack_if_ragged(packed) is packed))
    R.append(('R7 uniform_fitting.pack_sample(2026.5.0 form: name, sample, N)', lambda: uf.pack_sample('probe', ww, 7)))
    R.append(('R8 ut3_entries(data, index array)', lambda: ut3s.ut3_entries(data, index)))
    R.append(('R9 ut3_entries(data, tuple(index))', lambda: ut3s.ut3_entries(data, tuple(index))))
    R.append(('R10 ut3_entries(data, index.tolist())', lambda: ut3s.ut3_entries(data, index.tolist())))
    R.append(('R11 ut3_full_sum(data)', lambda: ut3s.ut3_full_sum(data)))
    # the 2026.5.0 argument orders of the twins (vectors first): what they meet on the branch
    R.append(('R20 ut3_probe(ww ragged, data) [2026.5.0 order]', lambda: ut3s.ut3_probe(ww, data)))
    R.append(('R21 ut3_probe(packed, data) [2026.5.0 order]', lambda: ut3s.ut3_probe(packed, data)))
    R.append(('R22 ut3_apply(data, ww ragged) [2026.5.0 order]', lambda: ut3s.ut3_apply(data, ww)))
    R.append(('R23 ut3_apply(data, packed) [2026.5.0 order]', lambda: ut3s.ut3_apply(data, packed)))
    R.append(('R24 ut3_apply(data, ragged members all of width N=7) [silent width?]', lambda: ut3s.ut3_apply(data, ww_equal)))
    R.append(('R25 ut3_probe_corewise_transpose(ragged c, ww, data) [2026.5.0 order]',
              lambda: ut3s.ut3_probe_corewise_transpose([w[None] if False else w for w in ww], ww, data)))
    # the branch's call forms that K5 changes (not released; for the design's table)
    if new_order:
        R.append(('B1 ut3_probe(x, ww ragged) [branch]', lambda: ut3s.ut3_probe(data, ww)))
        R.append(('B2 ut3_probe(x, packed) [branch]', lambda: ut3s.ut3_probe(data, packed)))
        R.append(('B3 ut3_apply(x, ragged of width N) [branch; masked silently]', lambda: ut3s.ut3_apply(data, ww_equal)))
        R.append(('B4 ut3_probe(x, ragged of width N) [branch; masked silently]', lambda: ut3s.ut3_probe(data, ww_equal)))
    return R


def record(path):
    import warnings
    warnings.simplefilter('ignore')
    out = {}
    for label, fn in rows():
        try:
            v = fn()
            out[label] = 'RAN %s %s' % (type(v).__name__, digest(v))
        except Exception as e:                                   # noqa
            out[label] = 'RAISED %s: %s' % (type(e).__name__, str(e)[:110])
        print('%-80s %s' % (label, out[label]))
    json.dump(out, open(path, 'w'), indent=1)


def diff(a, b):
    A, B = json.load(open(a)), json.load(open(b))
    for k in sorted(set(A) | set(B)):
        va, vb = A.get(k, '-'), B.get(k, '-')
        print('%-7s %-78s\n          A: %s\n          B: %s' % ('SAME' if va == vb else 'CHANGED', k, va, vb))


if __name__ == '__main__':
    if sys.argv[1] == 'record':
        record(sys.argv[2])
    else:
        diff(sys.argv[2], sys.argv[3])
