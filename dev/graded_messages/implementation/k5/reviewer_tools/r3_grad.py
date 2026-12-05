# K5, third reviewer (Claude), 2026-12-04: the gradient through the selection, input by input.
#
#   PYTHONPATH=<tree>:<this dir> python -B r3_grad.py [--f32] [--jit]
#
# jax.grad of a scalar of the engine's outputs with respect to ONE packed input whose padding holds junk (inf, nan,
# -inf), every other input clean, on a uniform frame or point (k5_common's case, its real region known from the ragged
# objects): the gradient must be finite, exactly 0 in the padding, and its real block BITWISE the gradient with zero
# padding (the selection is the first operation on every input, so the backward pass never meets 0 * inf; a
# selection placed after any arithmetic on the input would make 0 * inf = nan in the cotangent: the where-gradient
# trap). The inputs: the stores D, U, L, R (manifold) and B, G (corewise), the sample w, a probe y and full weight,
# V, H, Vc, D_dot, L_dot, a held Jp (JtJp) and a held r (Kp). --f32: float32 (jax without x64); --jit: under jax.jit.
# Run on the tree before part S, every junk row is non-finite (the product).
import os
import sys

F32 = '--f32' in sys.argv
JIT = '--jit' in sys.argv
import jax
jax.config.update('jax_enable_x64', not F32)
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k5_common as kc
import t3toolbox.backend.sampling_variables as sv

cs = kc.build(0)
DT = np.float32 if F32 else np.float64
ORDER = kc.ORDER
frame, point = tuple(cs['uframe']), tuple(cs['ux'].data)
rng = np.random.default_rng(5)


def real_of(key):
    '''(packed clean array, ragged list) of an input, by k5_common's names.'''
    return cs[key][1], cs[key][0]


# each row: (label, the input's key, the call: a function of that input's (jax) array giving a scalar)
def eng(kind, fr, want, **kw):
    def call(**over):
        args = dict(kw)
        args.update(over)
        w = args.pop('w')
        return sv.sampling_variables(kind, fr, w, want, **args)
    return call


def frame_with(fr, i, a):
    return fr[:i] + (a,) + fr[i + 1:]


ROWS = []
base_probe = dict(order=ORDER, y=cs['y_probe'][1], full_weight=cs['fw_probe'][1], block_weight=cs['bw_probe'])
for i, key in enumerate('DULR'):
    ROWS.append(('manifold f wrt %s' % key, key,
                 lambda a, i=i: eng('probe', frame_with(frame, i, a), ('f',), **base_probe)(w=cs['w'][1])[0]))
for i, key in enumerate('BG'):
    ROWS.append(('corewise f wrt %s' % key, key,
                 lambda a, i=i: eng('probe', frame_with(point, i, a), ('f',), **base_probe)(w=cs['w'][1])[0]))
ROWS.append(('manifold f wrt w', 'w', lambda a: eng('probe', frame, ('f',), **base_probe)(w=a)[0]))
ROWS.append(('manifold f wrt y', 'y_probe', lambda a: eng('probe', frame, ('f',), **dict(base_probe, y=a))(
    w=cs['w'][1])[0]))
ROWS.append(('manifold f wrt full weight', 'fw_probe', lambda a: eng('probe', frame, ('f',), **dict(
    base_probe, full_weight=a))(w=cs['w'][1])[0]))
ROWS.append(('apply f wrt w', 'w', lambda a: eng('apply', frame, ('f',), order=ORDER, y=cs['y_apply'],
                                                 full_weight=cs['fw_apply'])(w=a)[0]))
VH = (cs['V'][1], cs['H'][1])
ROWS.append(('manifold Jp_norm_sq wrt V', 'V', lambda a: eng('probe', frame, ('Jp_norm_sq',), order=ORDER,
                                                             variations=(a, VH[1]))(w=cs['w'][1])[0].sum()))
ROWS.append(('manifold Jp_norm_sq wrt H', 'H', lambda a: eng('probe', frame, ('Jp_norm_sq',), order=ORDER,
                                                             variations=(VH[0], a))(w=cs['w'][1])[0].sum()))
PZ = rng.standard_normal(cs['c_probe'][1].shape)
ROWS.append(('manifold z wrt Vc', 'Vc', lambda a: (eng('probe', frame, ('z',), order=ORDER, Vc=a)(
    w=cs['w'][1])[0] * PZ).sum()))


def blocks_scalar(pair, seed):
    r = np.random.default_rng(seed)
    return sum((b * r.standard_normal(b.shape)).sum() for b in pair)


ROWS.append(('manifold JtJp wrt a held Jp', 'c_probe', lambda a: blocks_scalar(eng(
    'probe', frame, ('JtJp',), order=ORDER, held=sv.HeldVariables(Jp=a))(w=cs['w'][1])[0], 1)))
DL = (cs['D_dot'][1], cs['L_dot'][1])
for j, key in enumerate(('D_dot', 'L_dot')):
    ROWS.append(('manifold Kp wrt %s' % key, key, lambda a, j=j: blocks_scalar(eng(
        'probe', frame, ('Kp',), order=ORDER, variations=VH, held=sv.HeldVariables(r=cs['c_probe'][1]),
        core_directions=DL[:j] + (a,) + DL[j + 1:])(w=cs['w'][1])[0], 2)))
ROWS.append(('manifold Kp wrt a held r', 'c_probe', lambda a: blocks_scalar(eng(
    'probe', frame, ('Kp',), order=ORDER, variations=VH, held=sv.HeldVariables(r=a), core_directions=DL)(
    w=cs['w'][1])[0], 2)))


def main():
    bad = 0
    for label, key, fn in ROWS:
        clean, ragged = real_of(key)
        pad = kc.junked(np.zeros(np.shape(clean)), ragged, 1.0) > 0
        g = jax.grad(lambda a: fn(a))
        if JIT:
            g = jax.jit(g)
        ref = np.asarray(g(jnp.asarray(clean, dtype=DT)))
        cells = []
        for junk in (np.inf, -np.inf, np.nan, 1e30):
            a = np.where(pad, junk, clean).astype(DT)
            out = np.asarray(g(jnp.asarray(a)))
            finite = bool(np.isfinite(out).all())
            zero = bool(not out[pad].any()) if finite else False
            same = bool(np.array_equal(out[~pad], ref[~pad])) and out.tobytes() == np.where(pad, 0, ref).astype(
                out.dtype).tobytes() if finite else False
            ok = finite and zero and same
            bad += not ok
            cells.append('%s:%s' % (('inf', '-inf', 'nan', '1e30')[[np.inf, -np.inf].index(junk)] if junk in
                                    (np.inf, -np.inf) else ('nan' if junk != junk else '1e30'),
                                    'ok' if ok else ('NF' if not finite else ('NZ' if not zero else 'CHG'))))
        print('%-36s pad %4d of %5d  ref finite %s  %s' % (label, int(pad.sum()), pad.size,
                                                          bool(np.isfinite(ref).all()), '  '.join(cells)))
    print('%s%s: %d rows, %d bad cells' % ('float32' if F32 else 'float64', ' jit' if JIT else '', len(ROWS), bad))


if __name__ == '__main__':
    main()
