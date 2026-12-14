# K5 reviewer (Claude), 2026-12-03: a values record of the uniform surface on clean packed inputs, and its comparison.
#
#   PYTHONPATH=<tree> python -B k5_values.py record OUT.npz [--seeds 0,1]
#   python k5_values.py compare A.npz B.npz [-v]
#
# Records, for seeds 0 and 1 of k5_common's case: every public name of the engine (3 kinds x 2 call types, all
# wanted at once, every input given), the 19 twins, LeastSquaresOracle.query on a uniform frame (three kinds) and
# ut3_unscale_coordinates; every output array WHOLE (padding included), keyed by row and output.  All calls pass
# packed arrays (the form both trees take).
#
# compare: SAME (np.array_equal: equal values; -0.0 == 0.0), of which BITWISE or SIGNED-ZERO-ONLY (equal values, bytes
# differ only by the sign of a zero); ROUNDING (np.allclose at rtol 1e-12, the max relative difference reported);
# DIFFER; and keys on one side only.  K5 claims equal values, signed zeros aside: SAME everywhere, ROUNDING only where
# a reduction is regrouped (the data-space steps of the plan's section 6), each such key to be named by the design.
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit('/', 1)[0])


def _flat(prefix, value, out):
    if value is None:
        return
    if isinstance(value, (tuple, list)):
        for k, v in enumerate(value):
            _flat('%s.%d' % (prefix, k), v, out)
        return
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        value = np.asarray(value)
    if hasattr(value, 'shape') and hasattr(value, 'dtype'):
        out[prefix] = np.asarray(value)


def record(path, seeds):
    import k5_common as kc
    import k5_junk_matrix as jm
    import t3toolbox.backend.sampling_variables as sv
    import t3toolbox.backend.data_preparation as prep
    out = {}
    for seed in seeds:
        cs = kc.build(seed)
        for kind in ('probe', 'apply', 'entries'):
            for call in ('manifold', 'corewise'):
                _, (ref, clean, names, call_with, rframe, uframe) = jm.engine_case_clean(cs, kind, call)
                for name, v in zip(names, clean):
                    _flat('s%d/engine/%s/%s/%s' % (seed, kind, call, name), v, out)
        T, objs, (x_r, x_u, fr_r, fr_u, BG, VH) = jm.twin_specs(cs)
        for name, obj, fu, fr, padded_args, argf in T:
            xu = x_u if obj == 'point' else fr_u
            uni = dict(x=xu, cd=(BG[0][1], BG[1][1]), vh=(VH[0][1], VH[1][1]), **{k: v[1] for k, v in objs.items()})
            res = fu(*argf(uni))
            if name.startswith('utv_') and name.endswith('_transpose'):
                res = res[:2]
            _flat('s%d/twin/%s' % (seed, name), res, out)
        for kind, vals in jm.oracle_clean(cs):
            for name, v in vals.items():
                _flat('s%d/query/%s/%s' % (seed, kind, name), v, out)
        _flat('s%d/unscale' % seed, prep.ut3_unscale_coordinates(cs['ux'].data, cs['scales'][1])[:2], out)
    np.savez_compressed(path, **out)
    print('recorded %d arrays to %s' % (len(out), path))


def compare(a_path, b_path, verbose=False):
    A, B = np.load(a_path), np.load(b_path)
    ka, kb = set(A.files), set(B.files)
    counts = dict(BITWISE=0, SIGNED_ZERO_ONLY=0, ROUNDING=0, DIFFER=0, SHAPE_OR_DTYPE=0)
    worst = 0.0
    notes = []
    for k in sorted(ka & kb):
        a, b = A[k], B[k]
        if a.shape != b.shape or a.dtype != b.dtype:
            counts['SHAPE_OR_DTYPE'] += 1
            notes.append('SHAPE_OR_DTYPE %s %s %s / %s %s' % (k, a.shape, a.dtype, b.shape, b.dtype))
            continue
        if a.tobytes() == b.tobytes():
            counts['BITWISE'] += 1
        elif np.array_equal(a, b, equal_nan=True):
            counts['SIGNED_ZERO_ONLY'] += 1
            if verbose:
                notes.append('SIGNED_ZERO_ONLY %s' % k)
        elif np.allclose(a, b, rtol=1e-12, atol=1e-14 * max(1.0, float(np.max(np.abs(a))))):
            counts['ROUNDING'] += 1
            rel = float(np.max(np.abs(a - b)) / max(1e-300, float(np.max(np.abs(a)))))
            worst = max(worst, rel)
            notes.append('ROUNDING %s rel %.1e' % (k, rel))
        else:
            counts['DIFFER'] += 1
            notes.append('DIFFER %s max|a-b| %.3e' % (k, float(np.max(np.abs(a - b)))))
    print('common %d; only in A %d; only in B %d' % (len(ka & kb), len(ka - kb), len(kb - ka)))
    print(counts, 'worst rounding rel %.1e' % worst)
    for n in notes[:200]:
        print('  ' + n)
    for k in sorted(ka - kb)[:20]:
        print('  ONLY-A', k)
    for k in sorted(kb - ka)[:20]:
        print('  ONLY-B', k)


if __name__ == '__main__':
    if sys.argv[1] == 'record':
        seeds = (0, 1)
        if '--seeds' in sys.argv:
            seeds = tuple(int(s) for s in sys.argv[sys.argv.index('--seeds') + 1].split(','))
        record(sys.argv[2], seeds)
    else:
        compare(sys.argv[2], sys.argv[3], '-v' in sys.argv)
