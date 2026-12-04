"""K5, fourth reviewer (Claude), 2026-12-04: prose section 0's refusal table, row by row, with the WHOLE message.

    PYTHONPATH=<tree> python -B r4_table.py [-v] [--nojit]

Written from `k5/prose_edits.md` section 0 (not from the builder's tests): each row is a call, the exception type and
the full message the table gives (the words, `<given>`, the fix with the N it names), compared as whole strings.
Then, for each row that names a fix, the fix is run as the message names it (the packer with the N read back out of
the message) and its result compared with the ragged layer's answer on the ragged objects. Each refusal row of the
engine and the twins is run a second time inside `jax.jit` (the argument under test traced, everything else closed
over): a refusal must not depend on a traced value, so the type and the message must be the same. ACCEPT rows: every
twin with packed arguments against its ragged twin (1e-12), and the junk-free packed calls of the engine.

Exit 0 and "ALL ROWS AS WRITTEN" when every row holds; otherwise each failing row is listed.
"""
import re
import sys

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.manifold as t3m
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.uniform_frame_variations_format as ufv
import t3toolbox.backend.sampling_variables as sv
import t3toolbox.backend.packing as packing
import t3toolbox.backend.ut3_sampling as ut3s
import t3toolbox.backend.utv_sampling as utvs
import t3toolbox.backend.probing as probing
import t3toolbox.backend.apply as apply_
import t3toolbox.backend.entries as entries
import t3toolbox.backend.t3_operations as t3o
import t3toolbox.backend.data_preparation as prep
import t3toolbox.backend.uniform_fitting as uf
from t3toolbox.backend.fitting import LeastSquaresBatch, LeastSquaresOracle

VERBOSE, JIT = '-v' in sys.argv, '--nojit' not in sys.argv
if JIT:
    import jax
    import jax.numpy as jnp

SHAPE, N, W, ORD = (4, 5, 3), 7, (2,), (1,)
rng = np.random.default_rng(4)
np.random.seed(4)
x = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))
u = ut3.UniformTuckerTensorTrain.from_t3(x, N=N)
rf = t3m.MANIFOLD.frame(x)
uf_ = ufv.UT3Frame.from_t3frame(rf, N=N)
rv = t3m.COREWISE.randn(rf, stack_shape=(2,)).variations
uv = ufv.UT3Variations.from_t3variations(rv, N=N)
xd = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))
ud = ut3.UniformTuckerTensorTrain.from_t3(xd, N=N, n=u.data[0].shape[-2], r=u.data[1].shape[-1])
ww = [rng.standard_normal(W + (n,)) for n in SHAPE]
jets = [rng.standard_normal((2,) + W + (n,)) for n in SHAPE]
y = [rng.standard_normal(W + (n,)) for n in SHAPE]
yj = [rng.standard_normal((2,) + W + (n,)) for n in SHAPE]
full = [0.5 + rng.random(W + (n,)) for n in SHAPE]
index = tuple(rng.integers(0, n, size=6) for n in SHAPE)
c_apply = rng.standard_normal((2,) + W)                   # order (1,): F = (2,)
c_entries = rng.standard_normal((6,))
c_probe = [rng.standard_normal((2,) + W + (n,)) for n in SHAPE]
scales = [10.0 ** rng.standard_normal(n) for n in SHAPE]
P = lambda v, **k: packing.pack_vectors(v, N=N, **k)
PI = packing.pack_index
PV = lambda a: ut3.PackedVectors(np.asarray(a), SHAPE)
cdu, cdr = ud.data[:2], xd.data

results = []


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def close(uo, ro):
    '''A uniform output against the ragged one: probe objects unpacked by the mode sizes; supercore pairs by their
    real prefix; arrays directly.'''
    if isinstance(ro, (tuple, list)) and ro and isinstance(ro[0], (tuple, list)):          # (tucker, tt) blocks
        return max(close_prefix(np.asarray(uu), rr) for uu, rr in zip(uo, ro))
    if isinstance(ro, (tuple, list)):                                                       # a probe object
        return max(rel(a, b) for a, b in zip(packing.unpack_vectors(uo, SHAPE), ro))
    return rel(uo, ro)


def close_prefix(uu, rr):
    worst = 0.0
    for i, ri in enumerate(rr):
        ri = np.asarray(ri)
        ui = uu[i]
        sl = tuple([slice(None)] * (ui.ndim - ri.ndim) + [slice(0, s) for s in ri.shape])
        worst = max(worst, rel(ui[sl], ri))
    return worst


def row(name, exc, message, call, fix=None, jit_arg=None):
    '''A refusal row: `call()` raises `exc` with exactly `message`. `fix`: a function of the message that runs the
    named fix and returns the relative error against the ragged answer. `jit_arg`: (value, f) with f(traced value)
    the same call, run inside jax.jit.'''
    bad = []
    try:
        call()
        bad.append('ran')
    except Exception as e:                                 # noqa: BLE001 (the type is the check)
        if type(e) is not exc:
            bad.append('type %s: %s' % (type(e).__name__, str(e)[:160]))
        elif str(e) != message:
            bad.append('words:\n      got  %s\n      want %s' % (str(e), message))
        elif fix is not None:
            err = fix(str(e))
            if not err < 1e-12:
                bad.append('the named fix gives rel err %.2e' % err)
    if jit_arg is not None and JIT:
        value, f = jit_arg
        try:
            jax.jit(f)(jax.tree_util.tree_map(jnp.asarray, value))
            bad.append('jit: ran')
        except Exception as e:                             # noqa: BLE001
            if type(e) is not exc or str(e) != message:
                bad.append('jit: %s: %s' % (type(e).__name__, str(e)[:200]))
    results.append((name, bad))


def accept(name, f):
    try:
        err = f()
        results.append((name, [] if err < 1e-12 else ['rel err %.2e' % err]))
    except Exception as e:                                 # noqa: BLE001
        results.append((name, ['raised %s: %s' % (type(e).__name__, str(e)[:200])]))


def N_of(message):
    return int(re.search(r'N=(\d+)', message).group(1))


def lenP_of(message):
    m = re.search(r'len_P=(\d+)', message)
    return int(m.group(1)) if m else 0


SV = 'sampling_variables: '
END_PV = '; got a PackedVectors (its .array is the packed array)'

# --------------------------------------------------------------------------------------------------- E1 to E5, E14
for kind in ('probe', 'apply'):
    for order, s in (((), ww), (ORD, jets)):
        fixw = 'pack them once with packing.pack_vectors(ww, N=7%s)' % (', len_P=1' if order else '')
        head = SV + 'on a uniform frame the input jets are one packed array, (d,)+F_in+W+(N,)'
        want = sv.sampling_variables(kind, x.data, s, ('z',), order=order)[0]
        for given, g in ((list(s), 'a list (ragged)'), (tuple(s), 'a tuple (ragged)'), (2.0, 'a float'),
                         ({'w': 1}, 'a dict')):
            def fix(msg, kind=kind, order=order, s=s, want=want):
                z = sv.sampling_variables(kind, u.data, packing.pack_vectors(s, N=N_of(msg), len_P=lenP_of(msg)),
                                          ('z',), order=order)[0]
                return close(z, want)
            row('E1 %s order=%s %s' % (kind, order, g), TypeError, head + '; got %s; %s' % (g, fixw),
                lambda kind=kind, given=given, order=order: sv.sampling_variables(kind, u.data, given, ('z',),
                                                                                  order=order),
                fix, None if not isinstance(given, (tuple, list)) else
                (given, lambda v, kind=kind, order=order: sv.sampling_variables(kind, u.data, v, ('z',), order=order)))
        row('E1 %s order=%s PackedVectors' % (kind, order), TypeError, head + END_PV,
            lambda kind=kind, order=order, s=s: sv.sampling_variables(kind, u.data, PV(P(s, len_P=len(order))),
                                                                      ('z',), order=order))
        row('E14 %s order=%s too few axes' % (kind, order), ValueError,
            SV + 'the packed sample must have the mode axis, the %d jet axes of the jet shape and the edge: it has '
            'shape %s, so (d,) + F_in + W + (N,) with at least %d axes is expected'
            % (len(order), (3, N) if order else (3,), 2 + len(order)),
            lambda kind=kind, order=order: sv.sampling_variables(kind, u.data, np.zeros((3, N) if order else (3,)),
                                                                 ('z',), order=order),
            None, (np.zeros((3, N) if order else (3,)),
                   lambda v, kind=kind, order=order: sv.sampling_variables(kind, u.data, v, ('z',), order=order)))

headE2 = SV + "on a uniform frame the entries index is one integer array, (d,)+W"
fixE2 = "pack numpy's multi-index with packing.pack_index(index)"
want_e = sv.sampling_variables('entries', x.data, index, ('z',))[0]
for given, g in ((index, 'a tuple (ragged)'), (list(index), 'a list (ragged)'),
                 ([m.tolist() for m in index], 'a list (ragged)'), ((True, 0, 1), 'a tuple (ragged)'), (3, 'a int')):
    row('E2 entries %s' % g, TypeError, headE2 + '; got %s; %s' % (g, fixE2),
        lambda given=given: sv.sampling_variables('entries', u.data, given, ('z',)),
        lambda msg: close(sv.sampling_variables('entries', u.data, PI(index), ('z',))[0], want_e),
        (index, lambda v: sv.sampling_variables('entries', u.data, v, ('z',))) if given is index else None)
row('E2 entries PackedVectors', TypeError, headE2 + END_PV,
    lambda: sv.sampling_variables('entries', u.data, PV(np.stack(index)), ('z',)))

pw = P(ww)
want_f = sv.sampling_variables('probe', x.data, ww, ('f',), y=y, full_weight=full)[0]
for name, what, ragged in (('y', 'y', y), ('full_weight', 'the full weight', full)):
    head = SV + 'on a uniform frame %s of the probe kind is one packed array, (d,)+F+W+C+(N,)' % what
    others = dict(y=P(y), full_weight=P(full))
    for given, g in ((list(ragged), 'a list (ragged)'), (tuple(ragged), 'a tuple (ragged)')):
        def fix(msg, name=name, ragged=ragged):
            args = dict(others, **{name: packing.pack_vectors(ragged, N=N_of(msg))})
            return close(sv.sampling_variables('probe', u.data, pw, ('f',), **args)[0], want_f)
        row('E%s %s %s' % ('3' if name == 'y' else '4', name, g), TypeError,
            head + '; got %s; pack it with packing.pack_vectors(%s, N=7)' % (g, name),
            lambda name=name, given=given: sv.sampling_variables('probe', u.data, pw, ('f',),
                                                                 **dict(others, **{name: given})),
            fix, (given, lambda v, name=name: sv.sampling_variables('probe', u.data, pw, ('f',),
                                                                    **dict(others, **{name: v}))))
    row('E%s %s PackedVectors' % ('3' if name == 'y' else '4', name), TypeError, head + END_PV,
        lambda name=name: sv.sampling_variables('probe', u.data, pw, ('f',), **dict(others, **{name: PV(others[name])})))

# E5 through the engine (every held name of the type of z) and through the three twins that hold c
for held_name, word in (('Jp', 'c'), ('r', 'c'), ('z', 'z'), ('w_tilde', 'w_tilde')):
    head = SV + 'on a uniform frame the held %s is one packed array, (d,)+F+W+[K]+C+(N,)' % held_name
    want_name = {'Jp': 'JtJp', 'r': 'f', 'z': 'r', 'w_tilde': 'g'}[held_name]
    kw = dict(y=P(y)) if held_name in ('z',) else {}
    row('E5 engine held %s' % held_name, TypeError,
        head + '; got a list (ragged); pack it with packing.pack_vectors(%s, N=7)' % word,
        lambda held_name=held_name, want_name=want_name, kw=kw: sv.sampling_variables(
            'probe', u.data, pw, (want_name,), held=sv.HeldVariables(**{held_name: list(y)}), **kw))
    row('E5 engine held %s PackedVectors' % held_name, TypeError, head + END_PV,
        lambda held_name=held_name, want_name=want_name, kw=kw: sv.sampling_variables(
            'probe', u.data, pw, (want_name,), held=sv.HeldVariables(**{held_name: PV(P(y))}), **kw))

# ------------------------------------------------------------------------------------------------------ E6, E7
row('E6 probe held f a tuple', TypeError, SV + 'the held f is one array of shape (); got a tuple of length 1',
    lambda: sv.sampling_variables('probe', u.data, pw, ('f',), y=P(y), held=sv.HeldVariables(f=(np.zeros(()),))))
row('E6 apply held z a tuple', TypeError, SV + 'the held z is one array of shape (2,); got a tuple of length 2',
    lambda: sv.sampling_variables('apply', u.data, pw, ('r',), y=y[0][..., 0],
                                  held=sv.HeldVariables(z=(np.zeros(()), np.zeros(())))))
row('E6 ragged frame apply held z a list', TypeError, SV + 'the held z is one array of shape (2,); got a list of length 2',
    lambda: sv.sampling_variables('apply', x.data, ww, ('r',), y=y[0][..., 0],
                                  held=sv.HeldVariables(z=[np.zeros(()), np.zeros(())])))
row('E7 probe held f a PackedVectors', TypeError, SV + 'the held f is one array of shape (); got a PackedVectors (an '
    'apply or entries c has no mode axis: its .array is not one either)',
    lambda: sv.sampling_variables('probe', u.data, pw, ('f',), y=P(y), held=sv.HeldVariables(f=PV(P(y)))))
row('E7 apply held Jp a PackedVectors', TypeError, SV + 'the held Jp is one array of shape (2,); got a PackedVectors '
    '(an apply or entries c has no mode axis: its .array is not one either)',
    lambda: ut3s.ut3_apply_corewise_transpose(u.data, pw, PV(P(y))))

# ------------------------------------------------------------------------------------------------- E8 to E10
Vu, Hu = uv.data[:2]
Vr, Hr = rv.data
for name, given_pair, core, fix_words in (
        ('V', (tuple(Vr), Hu), '(nU,N)', "a UT3Variations' .data[:2] is (V, H), and "
         'ufv_conversions.t3variations_to_ut3variations converts ragged variations'),
        ('H', (Vu, tuple(Hr)), '(rL,nD,rR)', "a UT3Variations' .data[:2] is (V, H), and "
         'ufv_conversions.t3variations_to_ut3variations converts ragged variations')):
    row('E8 %s ragged sizes' % name, TypeError, SV + 'on a uniform frame the direction %s is one supercore, '
        '(d,)+K+C+%s; got a tuple (ragged); %s' % (name, core, fix_words),
        lambda gp=given_pair: sv.sampling_variables('probe', uf_.data, pw, ('z',), variations=gp),
        None, (given_pair, lambda v: sv.sampling_variables('probe', uf_.data, pw, ('z',), variations=v)))
    padded_tuple = (tuple(Vu), Hu) if name == 'V' else (Vu, tuple(Hu))
    row('E8 %s padded sizes' % name, TypeError, SV + 'on a uniform frame the direction %s is one supercore, '
        '(d,)+K+C+%s; got a tuple (ragged); %s' % (name, core, fix_words),
        lambda gp=padded_tuple: sv.sampling_variables('probe', uf_.data, pw, ('z',), variations=gp))
Dd, Ld = ud.data[:2]
for name, pair, core in (('D_dot', (tuple(xd.data[0]), Ld), '(nD,N)'), ('L_dot', (Dd, tuple(xd.data[1])), '(rL,nD,rL)')):
    row('E9 %s' % name, TypeError, SV + 'on a uniform frame the direction %s is one supercore, (d,)+K+C+%s; got a tuple '
        "(ragged); a uniform tensor's .data[:2] is (D_dot, L_dot), and ut3_conversions.t3_to_ut3 converts a ragged one"
        % (name, core),
        lambda pair=pair: sv.sampling_variables('probe', u.data, pw, ('z',), core_directions=pair),
        None, (pair, lambda v: sv.sampling_variables('probe', u.data, pw, ('z',), core_directions=v)))
Vc_r = tuple(rf.data[1])
row('E10 Vc', TypeError, SV + 'on a uniform frame Vc is one supercore, (d,)+C+(nU,N); got a tuple (ragged)',
    lambda: sv.sampling_variables('probe', uf_.data, pw, ('JtJp',), Vc=Vc_r, held=sv.HeldVariables(Jp=P([a[0] for a in c_probe]))))
row('E10 Vc PackedVectors', TypeError, SV + 'on a uniform frame Vc is one supercore, (d,)+C+(nU,N)' + END_PV,
    lambda: sv.sampling_variables('probe', uf_.data, pw, ('JtJp',), Vc=PV(np.zeros((3, 2, N))),
                                  held=sv.HeldVariables(Jp=P([a[0] for a in c_probe]))))

# ------------------------------------------------------------------------------------------------ E11 to E13
Ufr = uf_.data[1]
row('E11 Vc of another d', ValueError, SV + "every supercore must have the frame's d and its stack C, read off D: Vc "
    'has shape %s, where d = 3 and C = (), so (d,) + C + (the 2 axes of the core) is expected' % ((2,) + Ufr.shape[1:],),
    lambda: sv.sampling_variables('probe', uf_.data, pw, ('JtJp',), Vc=Ufr[:2],
                                  held=sv.HeldVariables(Jp=P([a[0] for a in c_probe]))))
row('E12 V of other core sizes', ValueError, SV + "every direction must have the frame's d and its core sizes: V has "
    'shape %s, where d = 3 and the stores give the core axes %s' % (Vu[..., :6].shape, Vu.shape[-2:]),
    lambda: sv.sampling_variables('probe', uf_.data, pw, ('z',), variations=(Vu[..., :6], Hu)))
row('E13 H of another K', ValueError, SV + "the directions must share one stack of directions K and the frame's stack "
    'C: H has shape %s, where V gives K = (2,) and the frame C = (), so (d,) + K + C + (the 3 axes of the core) is '
    'expected' % (Hu[:, :1].shape,),
    lambda: sv.sampling_variables('probe', uf_.data, pw, ('z',), variations=(Vu, Hu[:, :1])))

# -------------------------------------------------------------------------------------- T1 and each twin's arguments
TWINS = [   # (name, ragged twin (module path, function), uniform call, ragged call, per-mode args {arg: (ragged, packed, E-row)})
    ('ut3_entries', 'entries.t3_entries', lambda o, a: ut3s.ut3_entries(o, a['index']),
     lambda o, a: entries.t3_entries(o, a['index'])),
    ('ut3_apply', 'apply.t3_apply', lambda o, a: ut3s.ut3_apply(o, a['ww'], ORD),
     lambda o, a: apply_.t3_apply(o, a['ww'], ORD)),
    ('ut3_probe', 'probing.t3_probe', lambda o, a: ut3s.ut3_probe(o, a['ww'], ORD),
     lambda o, a: probing.t3_probe(o, a['ww'], ORD)),
    ('ut3_full_sum', 't3_operations.t3_sum', lambda o, a: ut3s.ut3_full_sum(o), lambda o, a: t3o.t3_sum(o)),
    ('ut3_apply_corewise_tangent', 'apply.t3_apply_corewise_tangent',
     lambda o, a: ut3s.ut3_apply_corewise_tangent(o, a['ww'], a['cd'], ORD),
     lambda o, a: apply_.t3_apply_corewise_tangent(o, a['ww'], a['cd'], ORD)),
    ('ut3_apply_corewise_transpose', 'apply.t3_apply_corewise_transpose',
     lambda o, a: ut3s.ut3_apply_corewise_transpose(o, a['ww'], a['ca'], ORD),
     lambda o, a: apply_.t3_apply_corewise_transpose(o, a['ww'], a['ca'], ORD)),
    ('ut3_entries_corewise_tangent', 'entries.t3_entries_corewise_tangent',
     lambda o, a: ut3s.ut3_entries_corewise_tangent(o, a['index'], a['cd']),
     lambda o, a: entries.t3_entries_corewise_tangent(o, a['index'], a['cd'])),
    ('ut3_entries_corewise_transpose', 'entries.t3_entries_corewise_transpose',
     lambda o, a: ut3s.ut3_entries_corewise_transpose(o, a['index'], a['ce']),
     lambda o, a: entries.t3_entries_corewise_transpose(o, a['index'], a['ce'])),
    ('ut3_probe_corewise_tangent', 'probing.t3_probe_corewise_tangent',
     lambda o, a: ut3s.ut3_probe_corewise_tangent(o, a['ww'], a['cd'], ORD),
     lambda o, a: probing.t3_probe_corewise_tangent(o, a['ww'], a['cd'], ORD)),
    ('ut3_probe_corewise_transpose', 'probing.t3_probe_corewise_transpose',
     lambda o, a: ut3s.ut3_probe_corewise_transpose(o, a['ww'], a['cp'], ORD),
     lambda o, a: probing.t3_probe_corewise_transpose(o, a['ww'], a['cp'], ORD)),
    ('ut3_probe_corewise_hessian', 'probing.t3_probe_corewise_hessian',
     lambda o, a: ut3s.ut3_probe_corewise_hessian(o, a['ww'], a['cp'], a['cd'], ORD),
     lambda o, a: probing.t3_probe_corewise_hessian(o, a['ww'], a['cp'], a['cd'], ORD)),
    ('ut3_apply_corewise_hessian', 'apply.t3_apply_corewise_hessian',
     lambda o, a: ut3s.ut3_apply_corewise_hessian(o, a['ww'], a['ca'], a['cd'], ORD),
     lambda o, a: apply_.t3_apply_corewise_hessian(o, a['ww'], a['ca'], a['cd'], ORD)),
    ('ut3_entries_corewise_hessian', 'entries.t3_entries_corewise_hessian',
     lambda o, a: ut3s.ut3_entries_corewise_hessian(o, a['index'], a['ce'], a['cd']),
     lambda o, a: entries.t3_entries_corewise_hessian(o, a['index'], a['ce'], a['cd'])),
    ('utv_probe', 'probing.tv_probe', lambda o, a: utvs.utv_probe(o, uv.data, a['ww'], ORD),
     lambda o, a: probing.tv_probe(o, rv.data, a['ww'], ORD)),
    ('utv_apply', 'apply.tv_apply', lambda o, a: utvs.utv_apply(o, uv.data, a['ww'], ORD),
     lambda o, a: apply_.tv_apply(o, rv.data, a['ww'], ORD)),
    ('utv_entries', 'entries.tv_entries', lambda o, a: utvs.utv_entries(o, uv.data, a['index']),
     lambda o, a: entries.tv_entries(o, rv.data, a['index'])),
    ('utv_probe_transpose', 'probing.tv_probe_transpose', lambda o, a: utvs.utv_probe_transpose(o, a['ww'], a['cp'], ORD),
     lambda o, a: probing.tv_probe_transpose(o, a['ww'], a['cp'], ORD)),
    ('utv_apply_transpose', 'apply.tv_apply_transpose', lambda o, a: utvs.utv_apply_transpose(o, a['ww'], a['ca'], ORD),
     lambda o, a: apply_.tv_apply_transpose(o, a['ww'], a['ca'], ORD)),
    ('utv_entries_transpose', 'entries.tv_entries_transpose',
     lambda o, a: utvs.utv_entries_transpose(o, a['index'], a['ce']),
     lambda o, a: entries.tv_entries_transpose(o, a['index'], a['ce'])),
]
ARGS_R = dict(index=index, ww=jets, cd=cdr, ca=c_apply, ce=c_entries, cp=c_probe)
ARGS_U = dict(index=PI(index), ww=P(jets, len_P=1), cd=cdu, ca=c_apply, ce=c_entries, cp=P(c_probe))
PER_MODE = {   # an argument the twin passes through to the engine as a per-mode object: the refusal it meets
    'ww': lambda tw: (SV + 'on a uniform frame the input jets are one packed array, (d,)+F_in+W+(N,); got a list '
                      '(ragged); pack them once with packing.pack_vectors(ww, N=7, len_P=1)'),
    'index': lambda tw: (headE2 + '; got a list (ragged); ' + fixE2),
    'cp': lambda tw: (SV + 'on a uniform frame the held %s is one packed array, (d,)+F+W+[K]+C+(N,); got a list '
                      '(ragged); pack it with packing.pack_vectors(c, N=7)' % ('r' if 'hessian' in tw else 'Jp')),
}
for tw, twin, ucall, rcall in TWINS:
    on_frame = tw.startswith('utv')
    uo, ro = (uf_.data, rf.data) if on_frame else (u.data, x.data)
    row('T1 %s' % tw, TypeError, "%s is the uniform layer's function: its point or frame is supercores (a "
        "UniformTuckerTensorTrain's .data, a UT3Frame's); got a ragged one (tuples of cores); for a ragged object call "
        '%s' % (tw, twin), lambda ucall=ucall, ro=ro: ucall(ro, ARGS_U))
    if tw == 'ut3_full_sum':
        accept('ACCEPT %s' % tw, lambda: rel(ut3s.ut3_full_sum(u.data), float(np.sum(x.to_dense()))))
        continue
    accept('ACCEPT %s' % tw, lambda ucall=ucall, rcall=rcall, uo=uo, ro=ro: close(ucall(uo, ARGS_U), rcall(ro, ARGS_R)))
    for arg in PER_MODE:
        # does this twin take `arg`? try it: the packed call ran above, so a KeyError means the twin has no such arg
        try:
            ucall(uo, dict(ARGS_U, **{arg: None}))
            takes = False
        except Exception:                                  # noqa: BLE001
            takes = True
        if not takes:
            continue
        msg = PER_MODE[arg](tw)
        given = list(ARGS_R[arg]) if arg != 'index' else list(index)
        row('T-%s %s ragged' % (tw, arg), TypeError, msg,
            lambda ucall=ucall, uo=uo, arg=arg, given=given: ucall(uo, dict(ARGS_U, **{arg: given})),
            None, (given, lambda v, ucall=ucall, uo=uo, arg=arg: ucall(uo, dict(ARGS_U, **{arg: v}))))

# ------------------------------------------------------------------------------------------- S1 to S5 (unscale)
UNS = 'ut3_unscale_coordinates: '
B_, G_, shp, masks = u.data
want_s = prep.t3_unscale_coordinates(x.data, scales)
row('S1 ragged x', TypeError, "ut3_unscale_coordinates is the uniform layer's function: x is a UniformTuckerTensorTrain's "
    '.data (supercores); got a ragged one (tuples of cores); for a ragged tensor call t3_unscale_coordinates',
    lambda: prep.ut3_unscale_coordinates(x.data, P(scales)))
for given, g in ((list(scales), 'a list (ragged)'), (tuple(scales), 'a tuple (ragged)')):
    row('S2 scales %s' % g, TypeError, UNS + 'scales is one packed array, (d, N) = (3, 7), one scale per coordinate; got '
        '%s; pack it with packing.pack_vectors(scales, N=7)' % g,
        lambda given=given: prep.ut3_unscale_coordinates(u.data, given),
        lambda msg: max(close_prefix(np.asarray(a), b) for a, b in zip(
            prep.ut3_unscale_coordinates(u.data, packing.pack_vectors(scales, N=N_of(msg)))[:2], want_s)),
        (given, lambda v: prep.ut3_unscale_coordinates(u.data, v)))
row('S2 scales PackedVectors', TypeError, UNS + 'scales is one packed array, (d, N) = (3, 7), one scale per coordinate'
    + END_PV, lambda: prep.ut3_unscale_coordinates(u.data, PV(P(scales))))
for bad in ((3, 6), (7, 3), (3, 7, 1), (3,)):
    row('S3 scales %s' % (bad,), ValueError, UNS + 'scales has shape %s; one scale per coordinate, packed: (d, N) = '
        '(3, 7)' % (bad,), lambda bad=bad: prep.ut3_unscale_coordinates(u.data, np.ones(bad)),
        None, (np.ones(bad), lambda v: prep.ut3_unscale_coordinates(u.data, v)))
row('S4 a TT supercore tuple', TypeError, UNS + 'x[1] (the TT supercore) is one array, (d,)+C+(r,n,r); got a tuple '
    '(ragged)', lambda: prep.ut3_unscale_coordinates((B_, tuple(G_), shp, masks), P(scales)))
row('S5 x[0] of 2 axes', ValueError, UNS + 'x[0] (the Tucker supercore) has shape (3, 7); (d,)+C+(n,N), at least 3 '
    'axes, is expected', lambda: prep.ut3_unscale_coordinates((B_[:, 0], G_, shp, masks), P(scales)))
tail = " is expected (d, C and n read off the Tucker supercore x[0], of shape %s; r off the TT supercore's last axis)" \
       % (B_.shape,)
d_, n_, r_ = B_.shape[0], B_.shape[-2], G_.shape[-1]
for label, xx, part, got, due, exp in (
        ('TT rank', (B_, G_[..., :1, :, :], shp, masks), 'x[1] (the TT supercore)', G_[..., :1, :, :].shape,
         '(d,)+C+(r,n,r)', (d_, r_, n_, r_)),
        ('TT n', (B_, G_[..., :1, :], shp, masks), 'x[1] (the TT supercore)', G_[..., :1, :].shape, '(d,)+C+(r,n,r)',
         (d_, r_, n_, r_)),
        ('mode sizes', (B_, G_, shp[:2], masks), 'x[2] (the mode sizes)', (2,), '(d,)', (d_,)),
        ('Tucker mask', (B_, G_, shp, (masks[0][..., :1], masks[1])), 'x[3][0] (the Tucker edge mask)',
         masks[0][..., :1].shape, '(d,)+C+(n,)', (d_, n_)),
        ('TT mask', (B_, G_, shp, (masks[0], masks[1][:3])), 'x[3][1] (the TT edge mask)', masks[1][:3].shape,
         '(d+1,)+C+(r,)', (d_ + 1, r_))):
    row('S5 %s' % label, ValueError, UNS + '%s has shape %s; %s = %s' % (part, got, due, exp) + tail,
        lambda xx=xx: prep.ut3_unscale_coordinates(xx, P(scales)))

# ------------------------------------------------------------------------------------------------ B1, B2
PB = 'pack_batch: packs a ragged batch, once: each per-mode member a tuple or a list of d arrays; '
for label, batch, member in (
        ('sample packed', LeastSquaresBatch('probe', (), P(ww), y), 'the sample is one array (packed already)'),
        ('y packed', LeastSquaresBatch('probe', (), ww, P(y)), 'y is one array (packed already)'),
        ('full weight packed', LeastSquaresBatch('probe', (), ww, y, full_weight=P(full)),
         'the full weight is one array (packed already)'),
        ('entries index packed', LeastSquaresBatch('entries', (), PI(index), np.zeros(6)),
         'the sample is one array (packed already)'),
        ('apply sample packed', LeastSquaresBatch('apply', ORD, P(jets, len_P=1), np.zeros((2,) + W)),
         'the sample is one array (packed already)')):
    row('B1 %s' % label, TypeError, PB + member, lambda batch=batch: uf.pack_batch(batch, N=N))
row('B2 probe', ValueError, 'pack_batch: this batch has no per-mode member (no sample, no y and no full weight): there '
    'is nothing to pack', lambda: uf.pack_batch(LeastSquaresBatch('probe', (), None, None)))
row('B2 apply', ValueError, 'pack_batch: this batch has no per-mode member (no sample): there is nothing to pack',
    lambda: uf.pack_batch(LeastSquaresBatch('apply', (), None, np.zeros(W))))
accept('ACCEPT pack_batch probe y alone, N=None', lambda: float(
    uf.pack_batch(LeastSquaresBatch('probe', (), None, y)).y.shape != (3,) + W + (max(SHAPE),)))

# ------------------------------------------------------------------------------------------------ O1, O2, W1, F1
oracle = LeastSquaresOracle()
ragged_batch = LeastSquaresBatch('probe', (), ww, y, full_weight=full)
want_o = oracle.query(rf.data, ragged_batch, ('y_block_sumsq',))[0]
for what, batch in (('the data y', LeastSquaresBatch('probe', (), P(ww), list(y), full_weight=P(full))),
                    ('the full weight', LeastSquaresBatch('probe', (), P(ww), P(y), full_weight=list(full)))):
    row('O1 %s' % what, TypeError, 'LeastSquaresOracle.query: on a uniform frame %s of the probe kind is one packed '
        'array, (d,)+F+W+C+(N,); got a list (ragged); pack the batch once with uniform_fitting.pack_batch(batch, N=7)'
        % what, lambda batch=batch: oracle.query(uf_.data, batch, ('y_block_sumsq',)),
        lambda msg: rel(oracle.query(uf_.data, uf.pack_batch(ragged_batch, N=N_of(msg)), ('y_block_sumsq',))[0],
                        want_o))
row('O2 a ragged sample, y_block_sumsq alone', TypeError, SV + 'on a uniform frame the input jets are one packed array, '
    '(d,)+F_in+W+(N,); got a list (ragged); pack them once with packing.pack_vectors(ww, N=7)',
    lambda: oracle.query(uf_.data, LeastSquaresBatch('probe', (), list(ww), P(y)), ('y_block_sumsq',)))
row('O2 a ragged index, y_block_sumsq alone', TypeError, headE2 + '; got a tuple (ragged); ' + fixE2,
    lambda: oracle.query(uf_.data, LeastSquaresBatch('entries', (), index, np.zeros(6)), ('y_block_sumsq',)))
row('W1', TypeError, 'LeastSquaresBatch: the sample is a tuple or a list of d arrays (ragged) or one array whose first '
    'axis is the mode (packed); got a PackedVectors (its .unpack() is the ragged form, its .array the packed one)',
    lambda: LeastSquaresBatch('probe', (), PV(P(ww)), P(y)).n_measurements())
row('F1 ragged frame', TypeError, 'frame_padded_width: a ragged frame or point has no padded width (its per-mode '
    'objects are tuples or lists of d arrays, never packed); got a ragged one (tuples of cores)',
    lambda: sv.frame_padded_width(rf.data))
row('F1 ragged point', TypeError, 'frame_padded_width: a ragged frame or point has no padded width (its per-mode '
    'objects are tuples or lists of d arrays, never packed); got a ragged one (tuples of cores)',
    lambda: sv.frame_padded_width(x.data))
accept('ACCEPT frame_padded_width', lambda: float(not (sv.frame_padded_width(u.data) == N == sv.frame_padded_width(uf_.data)
                                                       == sv.frame_padded_width(ut3.UniformTuckerTensorTrain.from_t3(x, N=9).data) - 2)))

# ------------------------------------------------------------------------------------------------ the report
fails = [(n, b) for n, b in results if b]
for n, b in results:
    if b or VERBOSE:
        print('%-4s %s' % ('FAIL' if b else 'ok', n))
        for line in b:
            print('      ' + line)
print('%d rows, %d hold, %d fail%s' % (len(results), len(results) - len(fails), len(fails),
                                       '' if fails else ': ALL ROWS AS WRITTEN'))
sys.exit(1 if fails else 0)
