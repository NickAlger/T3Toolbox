"""Capture the outputs of the 18 wrappers that compute J^T c or the second-order transpose, to check that the seed
route changes no number.

    capture.py save FILE.npz            run every case on the library as it is, save every output
    capture.py compare BEFORE AFTER     the largest difference, and whether the two files are bitwise equal

Run from the repository root with PYTHONPATH=$PWD. The cases: the 18 wrappers (ragged tv_* and t3_*, uniform utv_*
and ut3_*; probe, apply, entries) at the jet shapes () and (2,) where the kind has jets; c with and without a stack
K of directions (a second-order transpose's c without; its direction with and without K); with and without a stack C
of base points; sum_over_samples both ways; c in float64 and float32. Mode sizes, Tucker ranks and TT ranks differ.
A case that raises is saved as its exception type (bitwise part of the comparison); its message is reported, not
compared, since the slot named in a message may change.
"""
import itertools
import sys

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m
import t3toolbox.uniform_frame_variations_format as uvf
import t3toolbox.backend.sampling.probing as probing
import t3toolbox.backend.sampling.apply as apply
import t3toolbox.backend.sampling.entries as entries
import t3toolbox.backend.sampling.utv_sampling as utv
import t3toolbox.backend.sampling.ut3_sampling as ut3s
import t3toolbox.backend.sampling.packing as packing

SHAPE, TUCKER, TT = (4, 5, 6), (2, 3, 2), (1, 2, 3, 1)
PAD = dict(N=7, n=4, r=4)                   # the uniform point's padded sizes; the frame's N likewise
W = (3,)
KS = ((), (2,))
CS = ((), (2,))
DTYPES = (np.float64, np.float32)


def setting(C, seed):
    """The ragged point and frame and their uniform twins, at the stack C."""
    np.random.seed(seed)
    x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT, stack_shape=C)
    frame = t3m.MANIFOLD.frame(x)
    ux = ut3.UniformTuckerTensorTrain.from_t3(x, **PAD)
    uframe = uvf.UT3Frame.from_t3frame(frame, N=PAD['N'])
    return x, frame, ux, uframe


def directions(K, C, seed):
    """A core direction with the stack K + C, ragged and uniform (the point's padded sizes)."""
    np.random.seed(seed)
    xd = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT, stack_shape=K + C)
    return xd.data, ut3.UniformTuckerTensorTrain.from_t3(xd, **PAD).data[:2]


def sample(kind, order, rng):
    if kind == 'entries':
        index = tuple(rng.integers(0, n, size=W) for n in SHAPE)
        return index, packing.pack_index(index)
    m = len(order)
    ww = [rng.standard_normal((2,) * m + W + (n,)) for n in SHAPE]         # F_in = (2,): a line's jet
    return ww, packing.pack_vectors(ww, N=PAD['N'], len_P=m)


def c_of(kind, order, K, C, dtype, rng):
    """c, ragged and packed: probe F+W+[K]+C+(Ni,) per mode; apply F+W+[K]+C; entries W+[K]+C."""
    F = tuple(n + 1 for n in order)
    if kind == 'probe':
        c = [rng.standard_normal(F + W + K + C + (n,)).astype(dtype) for n in SHAPE]
        return c, packing.pack_vectors(c, N=PAD['N'])
    c = rng.standard_normal(F + W + K + C).astype(dtype)
    return c, c


ORDERS = {'probe': ((), (2,)), 'apply': ((), (2,)), 'entries': ((),)}
RAGGED = {'probe': probing, 'apply': apply, 'entries': entries}


def calls(kind, order, x, frame, ux, uframe, ww, uww, c, uc, dirs, udirs, keep):
    """The six wrappers of a kind: name -> a thunk. ``dirs`` None: the second-order transposes are left out."""
    mod = RAGGED[kind]
    o = {} if kind == 'entries' else dict(order=order)
    s = dict(sum_over_samples=not keep)
    out = {
        'tv_%s_transpose' % kind: lambda: getattr(mod, 'tv_%s_transpose' % kind)(frame.data, ww, c, **o, **s),
        't3_%s_corewise_transpose' % kind: lambda: getattr(mod, 't3_%s_corewise_transpose' % kind)(x.data, ww, c,
                                                                                                   **o, **s),
        'utv_%s_transpose' % kind: lambda: getattr(utv, 'utv_%s_transpose' % kind)(uframe.data, uww, uc, **o, **s),
        'ut3_%s_corewise_transpose' % kind: lambda: getattr(ut3s, 'ut3_%s_corewise_transpose' % kind)(
            ux.data, uww, uc, **o, **s),
    }
    if dirs is not None:
        out['t3_%s_corewise_hessian' % kind] = lambda: getattr(mod, 't3_%s_corewise_hessian' % kind)(
            x.data, ww, c, dirs, **o, **s)
        out['ut3_%s_corewise_hessian' % kind] = lambda: getattr(ut3s, 'ut3_%s_corewise_hessian' % kind)(
            ux.data, uww, uc, udirs, **o, **s)
    return out


def leaves(value, prefix):
    """The arrays of a nested output, keyed by their path; the masks and shape of a uniform tangent included."""
    if isinstance(value, (tuple, list)):
        out = {}
        for i, v in enumerate(value):
            out.update(leaves(v, '%s/%d' % (prefix, i)))
        return out
    if value is None:
        return {prefix: np.array('None')}
    return {prefix: np.asarray(value)}


def run_all():
    results, messages = {}, {}
    seed = 0
    for C in CS:
        x, frame, ux, uframe = setting(C, 100 + len(C))
        for kind in ('probe', 'apply', 'entries'):
            for order, K, dtype, keep in itertools.product(ORDERS[kind], KS, DTYPES, (False, True)):
                seed += 1
                rng = np.random.default_rng(seed)
                ww, uww = sample(kind, order, rng)
                c, uc = c_of(kind, order, K, C, dtype, rng)
                hessian_dirs = [(dK,) + directions(dK, C, 1000 + seed) for dK in KS] if K == () else [None]
                for item in hessian_dirs:
                    dK, dirs, udirs = item if item is not None else (None, None, None)
                    for name, thunk in calls(kind, order, x, frame, ux, uframe, ww, uww, c, uc, dirs, udirs,
                                             keep).items():
                        if dirs is not None and 'hessian' not in name and dK != ():
                            continue                       # the transposes once per c, not once per direction
                        key = '%s|C=%s|order=%s|K=%s|%s|keep=%s|dirK=%s' % (
                            name, C, order, K, np.dtype(dtype).name, keep, dK if 'hessian' in name else '-')
                        try:
                            results.update(leaves(thunk(), key))
                        except Exception as error:      # a refusal: its type is compared, its message reported
                            results[key + '/ERROR'] = np.array(type(error).__name__)
                            messages[key] = '%s: %s' % (type(error).__name__, str(error)[:300])
                # a second-order transpose's c with a stack K: refused today, and must stay refused
                if K != ():
                    dK, dirs, udirs = ((),) + directions((), C, 2000 + seed)
                    for name in ('t3_%s_corewise_hessian' % kind, 'ut3_%s_corewise_hessian' % kind):
                        thunk = calls(kind, order, x, frame, ux, uframe, ww, uww, c, uc, dirs, udirs, keep)[name]
                        key = '%s|C=%s|order=%s|K=%s|%s|keep=%s|dirK=()' % (name, C, order, K,
                                                                           np.dtype(dtype).name, keep)
                        try:
                            results.update(leaves(thunk(), key))
                        except Exception as error:
                            results[key + '/ERROR'] = np.array(type(error).__name__)
                            messages[key] = '%s: %s' % (type(error).__name__, str(error)[:300])
    return results, messages


def save(path):
    results, messages = run_all()
    np.savez(path, **results, **{'MESSAGE|' + k: np.array(v) for k, v in messages.items()})
    cases = {k.split('/')[0] for k in results}
    wrappers = {k.split('|')[0] for k in cases}
    errors = sum(1 for k in results if k.endswith('/ERROR'))
    print('saved %s: %d wrappers, %d cases, %d arrays, %d refusals' % (path, len(wrappers), len(cases), len(results),
                                                                       errors))
    for key, message in sorted(messages.items()):
        print('  refused:', key, '->', message[:160])


def compare(before_path, after_path):
    before, after = np.load(before_path), np.load(after_path)
    keys_b = {k for k in before.files if not k.startswith('MESSAGE|')}
    keys_a = {k for k in after.files if not k.startswith('MESSAGE|')}
    if keys_b != keys_a:
        print('DIFFERENT KEYS: only before %d, only after %d' % (len(keys_b - keys_a), len(keys_a - keys_b)))
        for k in sorted(keys_b ^ keys_a)[:20]:
            print('  ', k)
    bitwise, largest, worst = True, 0.0, None
    for k in sorted(keys_b & keys_a):
        a, b = before[k], after[k]
        same = a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
        if not same:
            bitwise = False
            if a.dtype.kind == 'f' and b.dtype.kind == 'f' and a.shape == b.shape:
                diff = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if a.size else 0.0
                if diff >= largest:
                    largest, worst = diff, k
            else:
                print('  differs in dtype, shape or kind:', k, a.dtype, a.shape, b.dtype, b.shape)
    print('arrays compared: %d; bitwise equal: %s; largest difference: %.3e%s'
          % (len(keys_b & keys_a), bitwise and keys_b == keys_a, largest, (' at ' + worst) if worst else ''))
    msgs_b = {k: str(before[k]) for k in before.files if k.startswith('MESSAGE|')}
    msgs_a = {k: str(after[k]) for k in after.files if k.startswith('MESSAGE|')}
    changed = [k for k in msgs_b if msgs_a.get(k) != msgs_b[k]]
    print('refusal messages: %d before, %d after, %d changed (reported, not compared)'
          % (len(msgs_b), len(msgs_a), len(changed)))
    for k in changed[:10]:
        print('  %s\n    before: %s\n    after:  %s' % (k[len('MESSAGE|'):], msgs_b[k][:160], msgs_a.get(k, '')[:160]))
    return 0 if bitwise and keys_b == keys_a else 1


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == 'save':
        save(sys.argv[2])
    elif len(sys.argv) == 4 and sys.argv[1] == 'compare':
        sys.exit(compare(sys.argv[2], sys.argv[3]))
    else:
        print(__doc__)
        sys.exit(2)
