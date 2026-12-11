"""The battery extended to the oracle's query and a few twins (K5 note §2.5, last sentence), on packed inputs:

    PYTHONPATH=TREE python -B battery_oracle.py save OUT.npz
    python -B battery_oracle.py compare BEFORE.npz AFTER.npz       # battery.py's classes, then the moved keys by name

Built on battery.py's objects (same seeds and sizes)."""
import collections
import sys

import numpy as np

sys.path.insert(0, '/home/nick/repos/T3Toolbox/dev/graded_messages/implementation/k5')


def run_all():
    import battery as B
    import t3toolbox.backend.fitting as bfit
    import t3toolbox.backend.ut3_sampling as us
    import t3toolbox.backend.utv_sampling as uv
    out = {}
    for C in ((), (2,)):
        rng, ux, udir, frame, tangent = B.objects(C)
        V, H = tangent.variations.data[:2]
        for kind, order in (('probe', ()), ('probe', (2,)), ('apply', ()), ('apply', (2,)), ('entries', ())):
            F, W = tuple(n + 1 for n in order), (3,)
            if kind == 'entries':
                sample = np.stack([rng.integers(-n, n, size=W) for n in B.SHAPE])
            else:
                sample = B.packing.pack_vectors([rng.standard_normal((2,) * len(order) + W + (n,)) for n in B.SHAPE],
                                                B.N, len_P=len(order))
            if kind == 'probe':
                y = B.pv([rng.standard_normal(F + W + C + (n,)) for n in B.SHAPE])
                full = B.pv([0.5 + rng.random(F + (1,) + C + (n,)) for n in B.SHAPE])
                block = 0.5 + rng.random((len(B.SHAPE),) + F)
            else:
                body = (F if kind == 'apply' else ()) + W + C
                y, full = rng.standard_normal(body), 0.5 + rng.random(body)
                block = 0.5 + rng.random(F if kind == 'apply' else ())
            for weights in ('none', 'both'):
                kw = dict(block_weight=block, full_weight=full) if weights == 'both' else {}
                batch = bfit.LeastSquaresBatch(kind, order, sample, y, **kw)
                want = ('f', 'g', 'JtJp', 'Jp_norm_sq', 'y_block_sumsq', 'f_resolution', 'r_block_sumsq')
                for call, fr, dirs in (('manifold', frame.data, (V, H)), ('corewise', ux.data, udir.data[:2])):
                    values, _ = bfit.LeastSquaresOracle().query(fr, batch, want, variations=tuple(dirs))
                    for name, value in zip(want, values):
                        for j, a in enumerate(B.flat(value)):
                            out['oracle|%s|%s|%s|C%s|%s|%s#%d' % (kind, order, call, C, weights, name, j)] = a
            twins = {'probe': (us.ut3_probe, uv.utv_probe), 'apply': (us.ut3_apply, uv.utv_apply),
                     'entries': (us.ut3_entries, uv.utv_entries)}[kind]
            point_twin, tangent_twin = twins
            args = (sample,) if kind == 'entries' else (sample, order)
            for j, a in enumerate(B.flat(point_twin(ux.data, *args))):
                out['twin|%s|%s|C%s|ut3#%d' % (kind, order, C, j)] = a
            for j, a in enumerate(B.flat(tangent_twin(frame.data, (V, H), *args))):
                out['twin|%s|%s|C%s|utv#%d' % (kind, order, C, j)] = a
    return out


if __name__ == '__main__':
    if sys.argv[1] == 'save':
        np.savez(sys.argv[2], **run_all())
        print('saved')
    else:
        import battery as B
        B.compare(sys.argv[2], sys.argv[3])
        A, Bn = np.load(sys.argv[2]), np.load(sys.argv[3])
        moved = collections.Counter()
        for key in A.files:
            a, b = A[key], Bn[key]
            if a.tobytes() == b.tobytes():
                continue
            if np.array_equal(a, b):
                diff = np.signbit(a) != np.signbit(b)
                assert ((a[diff] == 0) & (b[diff] == 0)).all(), key
                continue
            moved[key.split('|')[0] + ':' + key.split('|')[-1].split('#')[0] + '|' + key.split('|')[1]] += 1
        print('moved (beyond signed zeros), by key:', dict(moved))
