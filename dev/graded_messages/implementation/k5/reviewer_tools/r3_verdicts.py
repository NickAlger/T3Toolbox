# K5, third reviewer (Claude), 2026-12-03: do part S's new reads change a verdict or a message?
#
#   PYTHONPATH=<tree>:<this dir> R3D_T=<dir holding t3toolbox_T> python -B r3_verdicts.py [-v]
#
# Every call below is made on the tree under review (t3toolbox) and on the frozen tree before (t3toolbox_T, made by
# r3_mkT.sh), with the same arguments; the outcomes are compared: both raise with the same type and the same words
# (SAME-RAISE), both run with values classed by r3_dual's classes (BIT, SZ, RND, ZEROED, ...), or a CHANGE (one
# raises and not the other, or the type or the words differ). The calls aim at what part S introduces on the uniform
# path: the whole-supercore reads (np.shape of a store, a direction, Vc, the sample, a held Jp), the selection (asarray,
# the masks read as bool and ANDed, where), the one-hot by comparison, the data-space shapes: each given a ragged
# object, a list, a 0-d array, a wrong dtype, a float or integer mask, a mask of the wrong shape, ...
# Part S's design: no verdict and no message changes (decision 149: two were found and repaired; E16, a
# PackedVectors as the sample or a held Jp, is the known transient left to part R).
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if os.environ.get('R3D_T'):
    sys.path.insert(0, os.environ['R3D_T'])
import k5_common as kc
import r3_dual
import t3toolbox.backend.sampling_variables as sv
import t3toolbox.backend.data_preparation as prep
import t3toolbox_T.backend.sampling_variables as tsv
import t3toolbox_T.backend.data_preparation as tprep
import t3toolbox.uniform_tucker_tensor_train as ut3

r3_dual._T['HV'] = tsv.HeldVariables
cs = kc.build(0)
U = {k: cs[k][1] for k in ('w', 'V', 'H', 'Vc', 'D_dot', 'L_dot', 'y_probe', 'fw_probe', 'c_probe', 'index', 'scales')}
Rg = {k: cs[k][0] for k in ('w', 'V', 'H', 'Vc', 'D_dot', 'L_dot', 'y_probe', 'fw_probe', 'c_probe', 'index', 'scales')}
frame, point = tuple(cs['uframe']), tuple(cs['ux'].data)
ORDER = kc.ORDER
F = cs['F']
d = cs['d']


def with_masks(fr, fn):
    return fr[:-1] + (tuple(fn(m) for m in fr[-1]),)


def pad1(m):
    return np.concatenate([m, np.zeros(m.shape[:-1] + (1,), m.dtype)], axis=-1)


def HV(**kw):
    return sv.HeldVariables(**kw)


CALLS = []


def case(label, fn, *args, **kwargs):
    CALLS.append((label, fn, args, kwargs))


E = 'engine'
for frname, fr in (('manifold', frame), ('corewise', point)):
    p = dict(order=ORDER)
    base = ('probe', fr)
    # the sample
    case('%s probe w packed' % frname, E, 'probe', fr, U['w'], ('z',), **p)
    case('%s probe w ragged tuple' % frname, E, 'probe', fr, tuple(Rg['w']), ('z',), **p)
    case('%s probe w list of lists' % frname, E, 'probe', fr, U['w'].tolist(), ('z',), **p)
    case('%s probe w 0-d' % frname, E, 'probe', fr, np.asarray(1.0), ('z',), **p)
    case('%s probe w 1-d' % frname, E, 'probe', fr, np.ones(7), ('z',), **p)
    case('%s probe w int dtype' % frname, E, 'probe', fr, U['w'].astype(int), ('z',), **p)
    case('%s probe w float32' % frname, E, 'probe', fr, U['w'].astype(np.float32), ('z', 'w'), **p)
    case('%s probe w too few axes' % frname, E, 'probe', fr, U['w'][:, 0], ('z',), **p)
    case('%s probe w wrong d' % frname, E, 'probe', fr, U['w'][:2], ('z',), **p)
    case('%s probe w wrong N' % frname, E, 'probe', fr, U['w'][..., :6], ('z',), **p)
    case('%s probe w PackedVectors' % frname, E, 'probe', fr, ut3.PackedVectors(U['w'], kc.SHAPE), ('z',), **p)
    case('%s probe w a Python float' % frname, E, 'probe', fr, 1.0, ('z',), **p)
    case('%s probe w echo only' % frname, E, 'probe', fr, U['w'], ('w',), **p)
    # y and the full weight
    for nm, key in (('y', 'y_probe'), ('full_weight', 'fw_probe')):
        case('%s probe %s packed' % (frname, nm), E, 'probe', fr, U['w'], ('f',), **p, **{nm: U[key]})
        case('%s probe %s ragged' % (frname, nm), E, 'probe', fr, U['w'], ('f',), **p, **{nm: tuple(Rg[key])})
        case('%s probe %s list' % (frname, nm), E, 'probe', fr, U['w'], ('f',), **p, **{nm: U[key].tolist()})
        case('%s probe %s 0-d' % (frname, nm), E, 'probe', fr, U['w'], ('f',), **p, **{nm: np.asarray(2.0)})
        case('%s probe %s wrong d' % (frname, nm), E, 'probe', fr, U['w'], ('f',), **p, **{nm: U[key][:2]})
        case('%s probe %s wrong N' % (frname, nm), E, 'probe', fr, U['w'], ('f',), **p, **{nm: U[key][..., :6]})
        case('%s probe %s one axis short' % (frname, nm), E, 'probe', fr, U['w'], ('f',), **p, **{nm: U[key][:, 0]})
        case('%s probe %s int' % (frname, nm), E, 'probe', fr, U['w'], ('f',), **p,
             **{nm: np.ones(U[key].shape, int)})
        case('%s probe %s float32' % (frname, nm), E, 'probe', fr, U['w'], ('f', 'g'), **p,
             **{nm: U[key].astype(np.float32)})
        case('%s probe %s PackedVectors' % (frname, nm), E, 'probe', fr, U['w'], ('f',), **p,
             **{nm: ut3.PackedVectors(U[key], kc.SHAPE)})
        case('%s probe %s ragged wrong widths' % (frname, nm), E, 'probe', fr, U['w'], ('f',), **p,
             **{nm: tuple(a[..., :-1] for a in Rg[key])})
    case('%s probe y size-1 W' % frname, E, 'probe', fr, U['w'], ('f',), **p, y=U['y_probe'][:, :, :1])
    case('%s probe fw size-1 W' % frname, E, 'probe', fr, U['w'], ('f',), **p, full_weight=U['fw_probe'][:, :, :1])
    case('%s probe block weight list' % frname, E, 'probe', fr, U['w'], ('f',), **p, y=U['y_probe'],
         block_weight=cs['bw_probe'].tolist())
    case('%s probe block weight tuple of rows' % frname, E, 'probe', fr, U['w'], ('f', 'g'), **p, y=U['y_probe'],
         block_weight=tuple(cs['bw_probe']))
    case('%s probe block weight transposed' % frname, E, 'probe', fr, U['w'], ('f',), **p, y=U['y_probe'],
         block_weight=cs['bw_probe'].T)
    case('%s probe block weight 0-d' % frname, E, 'probe', fr, U['w'], ('f',), **p, y=U['y_probe'],
         block_weight=np.asarray(2.0))
    # held
    for cn, c in (('packed', U['c_probe']), ('ragged', tuple(Rg['c_probe'])), ('wrong d', U['c_probe'][:2]),
                  ('0-d', np.asarray(1.0)), ('wrong N', U['c_probe'][..., :6]),
                  ('PackedVectors', ut3.PackedVectors(U['c_probe'], kc.SHAPE)), ('list', U['c_probe'].tolist())):
        case('%s probe held Jp %s' % (frname, cn), E, 'probe', fr, U['w'], ('JtJp',), **p, held=HV(Jp=c))
    case('%s probe held r tuple' % frname, E, 'probe', fr, U['w'], ('g',), **p, held=HV(r=tuple(Rg['c_probe'])))
    case('%s probe held f tuple' % frname, E, 'probe', fr, U['w'], ('f',), **p, held=HV(f=(1.0,)))
    # the masks
    case('%s probe float 0/1 masks' % frname, E, 'probe', with_masks(fr, lambda m: m.astype(float)), U['w'],
         ('z',), **p)
    case('%s probe int masks' % frname, E, 'probe', with_masks(fr, lambda m: m.astype(int)), U['w'], ('z',), **p)
    case('%s probe masks as lists' % frname, E, 'probe', with_masks(fr, lambda m: m.tolist()), U['w'], ('z',), **p)
    case('%s probe a mask one too wide' % frname, E, 'probe', with_masks(fr, pad1), U['w'], ('z',), **p)
    case('%s probe a mask one too short' % frname, E, 'probe', with_masks(fr, lambda m: m[..., :-1]), U['w'],
         ('z',), **p)
    case('%s probe 0.5 float masks' % frname, E, 'probe', with_masks(fr, lambda m: 0.5 * m), U['w'], ('z',), **p)
    case('%s probe shape as list' % frname, E, 'probe', fr[:-2] + (list(fr[-2]), fr[-1]), U['w'], ('z',), **p)
    # the stores
    case('%s probe a store with a size-1 C' % frname, E, 'probe', (fr[0][:, None],) + fr[1:], U['w'], ('z',), **p)
    case('%s probe a store as a tuple of slices' % frname, E, 'probe', (tuple(fr[0]),) + fr[1:], U['w'], ('z',),
         **p)
    case('%s probe a store as a list' % frname, E, 'probe', (fr[0].tolist(),) + fr[1:], U['w'], ('z',), **p)
    # apply and entries
    w0 = U['w'][:, 0]
    case('%s apply w packed no jets' % frname, E, 'apply', fr, w0, ('z', 'f', 'w'), y=cs['y_apply'][0])
    case('%s apply w ragged' % frname, E, 'apply', fr, tuple(a[0] for a in Rg['w']), ('z',))
    case('%s apply y list' % frname, E, 'apply', fr, w0, ('f',), y=cs['y_apply'][0].tolist())
    case('%s apply y tuple' % frname, E, 'apply', fr, w0, ('f',), y=tuple(cs['y_apply'][0]))
    case('%s apply y 0-d' % frname, E, 'apply', fr, w0, ('f',), y=np.asarray(1.0))
    case('%s apply full weight with inf' % frname, E, 'apply', fr, w0, ('f',), y=cs['y_apply'][0],
         full_weight=np.array([1.0, np.inf, 2.0]))
    for nm, idx in (('packed', U['index']), ('tuple', tuple(Rg['index'])), ('list', U['index'].tolist()),
                    ('float', U['index'].astype(float)), ('bool', U['index'] > 0), ('0-d', np.asarray(1)),
                    ('negative', -1 - U['index']), ('out of range', U['index'] + 7),
                    ('beyond the real size', U['index'] * 0 + np.asarray(kc.SHAPE)[:, None]),
                    ('int32', U['index'].astype(np.int32)), ('wrong d', U['index'][:2])):
        case('%s entries index %s' % (frname, nm), E, 'entries', fr, idx, ('z', 'w'))
    case('%s entries y list' % frname, E, 'entries', fr, U['index'], ('f',), y=cs['y_entries'].tolist())

# directions on the manifold frame
for nm, V, H in (('packed', U['V'], U['H']), ('ragged tuples', tuple(Rg['V']), tuple(Rg['H'])),
                 ('padded tuples', tuple(U['V']), tuple(U['H'])), ('lists', U['V'].tolist(), U['H'].tolist()),
                 ('V 0-d', np.asarray(1.0), U['H']), ('V wrong d', U['V'][:2], U['H']),
                 ('H one axis short', U['V'], U['H'][..., 0]), ('V with K', U['V'][:, None], U['H']),
                 ('V with K, H without', U['V'][:, None], U['H']), ('V wrong N', U['V'][..., :6], U['H']),
                 ('V float32', U['V'].astype(np.float32), U['H'])):
    case('manifold probe variations %s' % nm, E, 'probe', frame, U['w'], ('Jp', 'Jp_norm_sq'), order=ORDER,
         variations=(V, H))
for nm, Dd, Ld in (('packed', U['D_dot'], U['L_dot']), ('ragged tuples', tuple(Rg['D_dot']), tuple(Rg['L_dot'])),
                   ('padded tuples', tuple(U['D_dot']), tuple(U['L_dot'])), ('D_dot 0-d', np.asarray(1.0), U['L_dot']),
                   ('L_dot wrong d', U['D_dot'], U['L_dot'][:2])):
    case('manifold probe core directions %s' % nm, E, 'probe', frame, U['w'], ('Kp',), order=ORDER,
         variations=(U['V'], U['H']), core_directions=(Dd, Ld), held=HV(r=U['c_probe']))
for nm, Vc in (('packed', U['Vc']), ('ragged', tuple(Rg['Vc'])), ('padded tuple', tuple(U['Vc'])),
               ('0-d', np.asarray(1.0)), ('wrong N', U['Vc'][..., :6])):
    case('manifold probe Vc %s' % nm, E, 'probe', frame, U['w'], ('z',), order=ORDER, Vc=Vc)

# ut3_unscale_coordinates
x = point
X = 'unscale'
for nm, sc in (('packed', U['scales']), ('ragged', tuple(Rg['scales'])), ('list', U['scales'].tolist()),
               ('0-d', np.asarray(2.0)), ('wrong d', U['scales'][:2]), ('wrong N', U['scales'][:, :6]),
               ('PackedVectors', ut3.PackedVectors(U['scales'], kc.SHAPE)), ('ragged wrong count', tuple(Rg['scales'][:2])),
               ('float32', U['scales'].astype(np.float32)), ('int', np.ones(U['scales'].shape, int))):
    case('unscale scales %s' % nm, X, x, sc)
case('unscale float masks', X, with_masks(x, lambda m: m.astype(float)), U['scales'])
case('unscale masks as lists', X, with_masks(x, lambda m: m.tolist()), U['scales'])
case('unscale a mask one too wide', X, with_masks(x, pad1), U['scales'])
case('unscale a mask one too short', X, with_masks(x, lambda m: m[..., :-1]), U['scales'])
case('unscale tt one axis short', X, (x[0], x[1][..., 0]) + x[2:], U['scales'])
case('unscale tucker as a tuple', X, (tuple(x[0]),) + x[1:], U['scales'])
case('unscale tt as a tuple', X, (x[0], tuple(x[1])) + x[2:], U['scales'])
case('unscale a 3-tuple', X, x[:3], U['scales'])


def run(fn, args, kwargs, T):
    f = {('engine', False): sv.sampling_variables, ('engine', True): tsv.sampling_variables,
         ('unscale', False): prep.ut3_unscale_coordinates, ('unscale', True): tprep.ut3_unscale_coordinates}[fn, T]
    if T:
        args = tuple(r3_dual._to_T(a) for a in args)
        kwargs = {k: r3_dual._to_T(v) for k, v in kwargs.items()}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with np.errstate(all='ignore'):
            try:
                return 'ran', f(*args, **kwargs)
            except Exception as e:
                return 'raised', '%s: %s' % (type(e).__name__, str(e))


def main():
    verbose = '-v' in sys.argv
    changes = 0
    for label, fn, args, kwargs in CALLS:
        a = run(fn, args, kwargs, True)
        b = run(fn, args, kwargs, False)
        if a[0] == b[0] == 'raised':
            verdict = 'SAME-RAISE' if a[1] == b[1] else 'CHANGE'
        elif a[0] == b[0] == 'ran':
            verdict, _ = r3_dual._classify(a[1][:2] if fn == 'unscale' else a[1], b[1][:2] if fn == 'unscale' else b[1])
            verdict = 'RAN-' + verdict
        else:
            verdict = 'CHANGE'
        changes += verdict == 'CHANGE'
        print('%-11s %-58s %s' % (verdict, label, ('' if verdict.startswith('RAN') and not verbose else
                                                    '| ' + (a[1] if a[0] == 'raised' else 'ran')[:150])))
        if verdict == 'CHANGE' or (verbose and verdict == 'SAME-RAISE'):
            print('            before: %s' % ((a[1] if a[0] == 'raised' else 'ran')[:300],))
            print('            after:  %s' % ((b[1] if b[0] == 'raised' else 'ran')[:300],))
    print('%d calls, %d CHANGE' % (len(CALLS), changes))


if __name__ == '__main__':
    main()
