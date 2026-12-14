#!/usr/bin/env python3
"""K5's battery (the plan phase's measurement; the critic's E7 is the model): every public wanted name of the engine
on the uniform layout with packed inputs, before and after K5, compared on VALUES (signed zeros the allowed byte
difference; the data-space reductions regrouped, so those to rounding); and on the after tree the junk matrix.

    PYTHONPATH=TREE python -B battery.py save OUT.npz        # every case's outputs, clean packed inputs
    python -B battery.py compare BEFORE.npz AFTER.npz         # classes: bytes / signed zeros / rounding / DIFFER
    PYTHONPATH=TREE python -B battery.py junk                 # 0.0, 1e3, inf, nan in every padded slot of every input

The inputs are made by functions both trees have (`packing.pack_vectors`, the uniform frame and point, a tangent).
"""
import itertools
import sys

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.uniform_manifold as ut3m
import t3toolbox.backend.sampling_variables as sv
import t3toolbox.backend.packing as packing

SHAPE, N, NPAD, RPAD = (4, 5, 3), 7, 4, 4
TUCKER, TT = (2, 3, 2), (1, 2, 2, 1)


def objects(C=()):
    np.random.seed(1)
    rng = np.random.default_rng(1)
    xs = [t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT, stack_shape=C) for _ in range(2)]
    ux = ut3.UniformTuckerTensorTrain.from_t3(xs[0], N=N, n=NPAD, r=RPAD)
    udir = ut3.UniformTuckerTensorTrain.from_t3(xs[1], N=N, n=NPAD, r=RPAD)
    frame = ut3m.UNIFORM_MANIFOLD.frame(ux)
    tangent = ut3m.UNIFORM_MANIFOLD.randn(frame)
    return rng, ux, udir, frame, tangent


def pv(arrays):
    return packing.pack_vectors(arrays, N)


def cases():
    '''(key, kind, frame_data, sample, want, kwargs, inputs): inputs names every padded input for the junk matrix.'''
    for C in ((), (2,)):
        rng, ux, udir, frame, tangent = objects(C)
        for kind, order in (('probe', ()), ('probe', (2,)), ('apply', ()), ('apply', (2,)), ('entries', ())):
            F = tuple(n + 1 for n in order)
            W = (3,)
            if kind == 'entries':
                sample = np.stack([rng.integers(-n, n, size=W) for n in SHAPE])
            else:
                sample = packing.pack_vectors([rng.standard_normal((2,) * len(order) + W + (n,)) for n in SHAPE], N,
                                              len_P=len(order))
            if kind == 'probe':
                y = pv([rng.standard_normal(F + W + C + (n,)) for n in SHAPE])
                full = pv([rng.standard_normal(F + (1,) + C + (n,)) for n in SHAPE])
                block = rng.standard_normal((len(SHAPE),) + F)
            else:
                body = (F if kind == 'apply' else ()) + W + C
                y, full = rng.standard_normal(body), rng.standard_normal(body)
                block = rng.standard_normal(F if kind == 'apply' else ())
            V, H = tangent.variations.data[:2]
            Dd = rng.standard_normal(np.shape(frame.data[0]))
            Ld = rng.standard_normal(np.shape(frame.data[2]))
            for K in ((), (2,)):
                st = (lambda a: a) if not K else (lambda a: np.stack([a, 0.5 * a], axis=1))
                for call, fr, dirs in (('manifold', frame.data, dict(variations=(st(V), st(H)),
                                                                     core_directions=(st(Dd), st(Ld)))),
                                       ('corewise', ux.data, dict(core_directions=(st(udir.data[0]),
                                                                                   st(udir.data[1]))))):
                    for name in sv._names(kind, '_' + call):
                        kw = dict(order=order, y=y, block_weight=block, full_weight=full, **dirs)
                        key = '%s|%s|%s|C%s|K%s|%s' % (kind, order, call, C, K, name)
                        yield key, kind, fr, sample, (name,), kw
                if call == 'manifold':                  # the held-Jp route of JtJp (the transposes' route)
                    (Jp,) = sv.sampling_variables(kind, fr, sample, ('Jp',), order=order,
                                                  variations=tuple(tangent.variations.data[:2]))
                    yield ('%s|%s|%s|C%s|JtJp<-held' % (kind, order, call, C), kind, fr, sample, ('JtJp',),
                           dict(order=order, held=sv.HeldVariables(Jp=Jp)))


def flat(value):
    if isinstance(value, (tuple, list)):
        return [a for item in value for a in flat(item)]
    return [np.asarray(value)]


def run_all():
    out = {}
    for key, kind, fr, sample, want, kw in cases():
        try:
            (value,) = sv.sampling_variables(kind, fr, sample, want, **kw)
        except (ValueError, TypeError) as e:
            out[key + '#raised'] = np.array(type(e).__name__)
            continue
        for j, a in enumerate(flat(value)):
            out['%s#%d' % (key, j)] = a
    return out


def compare(a_path, b_path):
    A, B = np.load(a_path), np.load(b_path)
    classes = {'bytes': 0, 'signed zeros': 0, 'rounding': 0, 'DIFFER': 0, 'missing': 0}
    worst = 0.0
    for key in sorted(set(A.files) | set(B.files)):
        if key not in A.files or key not in B.files:
            classes['missing'] += 1
            print('missing on one side:', key)
            continue
        a, b = A[key], B[key]
        if a.dtype.kind == 'U' or b.dtype.kind == 'U':
            same = a.dtype.kind == b.dtype.kind and str(a) == str(b)
            classes['bytes' if same else 'DIFFER'] += 1
            if not same:
                print('DIFFER (raised):', key, a, b)
            continue
        if a.shape != b.shape:
            classes['DIFFER'] += 1
            print('DIFFER (shape):', key, a.shape, b.shape)
        elif a.tobytes() == b.tobytes():
            classes['bytes'] += 1
        elif np.array_equal(a, b):
            classes['signed zeros'] += 1
        else:
            scale = max(float(np.abs(a).max()), 1e-300)
            rel = float(np.abs(a - b).max()) / scale
            worst = max(worst, rel)
            if rel < 1e-13:
                classes['rounding'] += 1
            else:
                classes['DIFFER'] += 1
                print('DIFFER:', key, rel)
    print('arrays: %d; %s; worst relative difference of the rounding class %.2e'
          % (sum(classes.values()), ', '.join('%s %d' % kv for kv in classes.items()), worst))


def real_mask(supercore, sizes):
    '''The real slots of a supercore (d,)+stacks+core from the RAGGED sizes of each site's core (a prefix): built
    from the ragged object, not from the uniform masks, so that it does not share the masks it tests.'''
    shape = np.shape(supercore)
    core = len(sizes[0])
    mask = np.zeros(shape, dtype=bool)
    for i, sz in enumerate(sizes):
        mask[(i,) + (slice(None),) * (len(shape) - 1 - core) + tuple(slice(0, n) for n in sz)] = True
    return mask


def junk_matrix():
    '''Every padded slot of every input set to v (0.0, 1e3, inf, nan): the stores, the directions, the sample, y, the
    full weight and a held Jp, the real slots read off the ragged objects. Each output: finite and bitwise the clean
    one (v = 0.0).'''
    import t3toolbox.manifold as t3m
    bad = checked = 0
    for C in ((), (2,)):
        np.random.seed(1)
        x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT, stack_shape=C)
        rf = t3m.MANIFOLD.frame(x).data                 # ragged frame: the real sizes of each store
        sizes = {name: [np.shape(c)[len(C):] for c in rf[k]] for k, name in enumerate('DULR')}
        sizes['V'] = [(np.shape(u)[len(C) + 1], np.shape(dd)[-1]) for u, dd in zip(rf[1], rf[0])]   # (nU_i, N_i)
        sizes['H'] = [(np.shape(l)[len(C)], np.shape(l)[len(C) + 1], np.shape(r)[len(C) + 2])
                      for l, r in zip(rf[2], rf[3])]
        point = {'B': [np.shape(c)[len(C):] for c in x.data[0]], 'G': [np.shape(c)[len(C):] for c in x.data[1]]}
        mode_real = lambda a: (np.arange(N) < np.asarray(SHAPE)[:, None]).reshape(
            (len(SHAPE),) + (1,) * (np.ndim(a) - 2) + (N,))
        for key, kind, fr, sample, want, kw in cases():
            if '|C%s|' % (C,) not in key:
                continue
            variants = {}
            for v in (0.0, 1e3, np.inf, np.nan):
                dirty = lambda a, real: np.where(real, a, v)
                s2 = sample if kind == 'entries' else dirty(sample, mode_real(sample))
                kw2 = dict(kw)
                for name in ('y', 'full_weight'):
                    if kind == 'probe' and kw.get(name) is not None:
                        kw2[name] = dirty(kw[name], mode_real(kw[name]))
                if 'held' in kw and kind == 'probe':
                    kw2['held'] = sv.HeldVariables(Jp=dirty(kw['held']['Jp'], mode_real(kw['held']['Jp'])))
                if len(fr) == 6:
                    fr2 = tuple(dirty(fr[k], real_mask(fr[k], sizes[n])) for k, n in enumerate('DULR')) + fr[4:]
                    if 'variations' in kw:
                        V, H = kw['variations']
                        kw2['variations'] = (dirty(V, real_mask(V, sizes['V'])), dirty(H, real_mask(H, sizes['H'])))
                    Dd, Ld = kw['core_directions']
                    kw2['core_directions'] = (dirty(Dd, real_mask(Dd, sizes['D'])), dirty(Ld, real_mask(Ld, sizes['L'])))
                else:
                    fr2 = (dirty(fr[0], real_mask(fr[0], point['B'])), dirty(fr[1], real_mask(fr[1], point['G'])),
                           fr[2], fr[3])
                    Bd, Gd = kw['core_directions']
                    kw2['core_directions'] = (dirty(Bd, real_mask(Bd, point['B'])), dirty(Gd, real_mask(Gd, point['G'])))
                try:
                    (value,) = sv.sampling_variables(kind, fr2, s2, want, **kw2)
                except (ValueError, TypeError) as e:
                    variants = {'raised': str(e)[:100]}
                    break
                variants[v] = flat(value)
            if 'raised' in variants:
                print('RAISED', key, variants['raised'])
                continue
            clean = variants[0.0]
            for v, arrays in variants.items():
                checked += 1
                finite = all(np.isfinite(a).all() for a in arrays)
                if not (finite and all(a.tobytes() == c.tobytes() for a, c in zip(arrays, clean))):
                    bad += 1
                    if bad <= 30:
                        print('JUNK', v, key, 'finite' if finite else 'NONFINITE')
    print('junk matrix: %d runs, %d not finite or not bitwise the clean run' % (checked, bad))


if __name__ == '__main__':
    if sys.argv[1] == 'save':
        np.savez(sys.argv[2], **run_all())
    elif sys.argv[1] == 'compare':
        compare(sys.argv[2], sys.argv[3])
    else:
        junk_matrix()
