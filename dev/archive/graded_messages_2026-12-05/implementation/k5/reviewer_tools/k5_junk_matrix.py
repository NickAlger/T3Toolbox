# K5 reviewer (Claude), 2026-12-03: the junk matrix.
#
#   PYTHONPATH=<tree> python -B k5_junk_matrix.py [--out FILE.json] [--only engine,held,twins,oracle,unscale,cast]
#
# For every uniform function K5 owns (the engine on both call types and the three kinds, every public name wanted at
# once; the 19 twins of ut3_sampling and utv_sampling; LeastSquaresOracle.query on a uniform frame;
# ut3_unscale_coordinates), and every input with padding (the cores, the directions, Vc, the sample, a probe y and
# full weight, the c of the transposes and Hessians, the scales, each held variable), it puts junk (1e3, inf, nan) in
# the padding of that ONE input (all of it, then the padding of each trailing axis on its own) and records, for every
# output: the real part against the clean uniform call ('ok' value-equal, 'rnd' close, 'CHG', 'NF' non-finite) and the
# padding ('z' exactly zero, 'NZ', 'NF').  A 'cast' block puts 1e200 in a float64 input of an otherwise float32 call
# (finite in float64, inf in float32: the engine casts before it masks, decision 43).
#
# Everything uniform is built by k5_common from a ragged object by its own padding; the clean uniform call is first
# compared per element with the ragged call (the 'sanity' rows), so the real region is known independently of the
# engine's masks.  Run on any tree: today's (K4) shows what K5 must close; K5's must show 'ok'/'z' everywhere.
# Calls pass PACKED arrays only (the uniform layer's form after K5), so the same script runs on both trees.
import argparse
import json
import sys
import time
import traceback
import warnings

import numpy as np

sys.path.insert(0, __file__.rsplit('/', 1)[0])
import k5_common as kc

import t3toolbox.backend.sampling_variables as sv
import t3toolbox.backend.ut3_sampling as ut3s
import t3toolbox.backend.utv_sampling as utvs
import t3toolbox.backend.probing as prb
import t3toolbox.backend.apply as apl
import t3toolbox.backend.entries as ent
import t3toolbox.backend.data_preparation as prep
from t3toolbox.backend.fitting import LeastSquaresBatch, LeastSquaresOracle

JUNK = (1e3, np.inf, np.nan)
JNAME = {1e3: '1e3', np.inf: 'inf'}


def jname(v):
    return 'nan' if v != v else JNAME[v]


def outcome(fn):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with np.errstate(all='ignore'):
                return ('ok', fn())
    except Exception as e:                                       # noqa
        return ('raise', '%s: %s' % (type(e).__name__, str(e)[:160]))


def judge(out, ref, clean, names):
    '''{name: 'real/pad'} for a tuple of outputs.'''
    cells = {}
    for name, u, r, c in zip(names, out, ref, clean):
        try:
            rv, pv = kc.classify(u, r, c)
        except Exception as e:                                   # noqa
            rv, pv = 'ERR', type(e).__name__
        cells[name] = '%s/%s' % (rv, pv)
    return cells


def families(u, r):
    '''None (every padded slot) and each trailing axis that has padding: the junk families of one input.'''
    fams = [None]
    nd = np.ndim(r[0])
    for ax in range(-nd, 0):
        if kc.n_padded(u, r, ax):
            fams.append(ax)
    return fams


# ------------------------------------------------------------------------------------------------- the engine
def engine_case(cs, kind, call, junk=True):
    F = cs['F']
    order = kc.ORDER if kind != 'entries' else ()
    if call == 'manifold':
        stores = ('D', 'U', 'L', 'R')
        rframe, uframe = cs['frame'], cs['uframe']
        dirs = {'variations': ('V', 'H'), 'core_directions': ('D_dot', 'L_dot')}
    else:
        stores = ('B', 'G')
        rframe, uframe = cs['x'].data, cs['ux'].data
        dirs = {'core_directions': ('B_dot', 'G_dot')}
    sample = 'index' if kind == 'entries' else 'w'
    inputs = {sample: cs[sample]}
    kw_r, kw_u = {}, {}
    if kind == 'probe':
        inputs['y'], inputs['full_weight'] = cs['y_probe'], cs['fw_probe']
        kw_r['block_weight'] = kw_u['block_weight'] = cs['bw_probe']
    else:
        kw_r['y'] = kw_u['y'] = cs['y_' + kind]
        kw_r['full_weight'] = kw_u['full_weight'] = cs['fw_' + kind]
        kw_r['block_weight'] = kw_u['block_weight'] = cs['bw_' + kind]
    if kind == 'probe' and call == 'manifold':
        inputs['Vc'] = cs['Vc']
    for arg, (a, b) in dirs.items():
        inputs[a], inputs[b] = cs[a], cs[b]
    names = tuple(sv._names(kind, '_' + call))

    def call_with(which, form_frame, override=None, held=None, dtype=None):
        override = override or {}
        i = 0 if which == 'ragged' else 1
        fr = list(form_frame)
        for k, s in enumerate(stores):
            if s in override:
                fr[k] = override[s]
        vals = {n: override.get(n, inputs[n][i]) for n in inputs}
        kw = dict(kw_r if which == 'ragged' else kw_u)
        for n in ('y', 'full_weight', 'Vc'):
            if n in vals:
                kw[n] = vals[n]
        for arg, (a, b) in dirs.items():
            kw[arg] = (vals[a], vals[b])
        if dtype is not None:
            cast = lambda v: v.astype(dtype) if hasattr(v, 'astype') and np.issubdtype(v.dtype, np.floating) else v
            fr = [cast(v) if hasattr(v, 'astype') else (tuple(cast(c) for c in v) if isinstance(v, (tuple, list)) else v)
                  for v in fr]
        return sv.sampling_variables(kind, tuple(fr), vals[sample], names, order=order, held=held, **kw)

    ref = call_with('ragged', rframe)
    clean = call_with('uniform', uframe)
    rows = [dict(block='sanity', fn='engine', kind=kind, call=call, input='-', family='-', junk='-',
                 cells=judge(clean, ref, [None] * len(names), names))]
    if not junk:
        return rows, (ref, clean, names, call_with, rframe, uframe)
    # inputs: the stores and every array argument with padding
    padded = {s: (cs[s][0], uframe[k] if call == 'manifold' else cs['ux'].data[k]) for k, s in enumerate(stores)}
    for n in inputs:
        if n != 'index':
            padded[n] = inputs[n]
    for n, (r, u) in padded.items():
        for fam in families(u, r):
            for v in JUNK:
                over = {n: kc.junked(u, r, v, fam)}
                if n in stores:
                    fr = list(uframe)
                    fr[stores.index(n)] = over.pop(n)
                    res = outcome(lambda: call_with('uniform', fr, over))
                else:
                    res = outcome(lambda: call_with('uniform', uframe, over))
                cells = judge(res[1], ref, clean, names) if res[0] == 'ok' else {'*': 'RAISE ' + res[1]}
                rows.append(dict(block='engine', fn='engine', kind=kind, call=call, input=n,
                                 family='all' if fam is None else 'axis%d' % fam, junk=jname(v), cells=cells))
    return rows, (ref, clean, names, call_with, rframe, uframe)


def engine_case_clean(cs, kind, call):
    return engine_case(cs, kind, call, junk=False)


def oracle_clean(cs):
    return oracle_rows(cs, junk=False)


def held_rows(kind, call, ctx):
    ref, clean, names, call_with, rframe, uframe = ctx
    rows = []
    slots = set(sv.HeldVariables.slots())
    for h, r_h, u_h in zip(names, ref, clean):
        if h not in slots or h in ('f', 'r_block_sumsq', 'Jp_norm_sq'):
            continue
        if isinstance(r_h, (tuple, list)) and r_h and isinstance(r_h[0], (tuple, list)):     # a pair of blocks
            pairs = [(r_h[0], u_h[0]), (r_h[1], u_h[1])]
        elif isinstance(r_h, (tuple, list)):
            pairs = [(r_h, u_h)]
        else:
            continue                                             # one array with no padding (apply's z, ...)
        if not any(kc.n_padded(u, r) for r, u in pairs):
            continue
        for v in JUNK:
            junk = [kc.junked(u, r, v) for r, u in pairs]
            value = tuple(junk) if len(junk) == 2 else junk[0]
            res = outcome(lambda: call_with('uniform', uframe, held=sv.HeldVariables(**{h: value})))
            cells = judge(res[1], ref, clean, names) if res[0] == 'ok' else {'*': 'RAISE ' + res[1]}
            rows.append(dict(block='held', fn='engine', kind=kind, call=call, input='held:' + h, family='all',
                             junk=jname(v), cells=cells))
    return rows


def cast_rows(cs, kind, call, ctx):
    '''1e200 in a float64 input of an otherwise float32 call: finite before the cast, inf after.'''
    ref, clean, names, call_with, rframe, uframe = ctx
    f32 = lambda a: np.asarray(a, np.float32)
    rows = []
    # the clean float32 call: every floating input float32
    base_over = {}
    inputs = ['w', 'y', 'full_weight'] if kind == 'probe' else (['w'] if kind == 'apply' else [])
    for n in inputs:
        key = {'w': 'w', 'y': 'y_probe', 'full_weight': 'fw_probe'}[n]
        base_over[n] = f32(cs[key][1])
    dirs = ['V', 'H', 'D_dot', 'L_dot'] if call == 'manifold' else ['B_dot', 'G_dot']
    for n in dirs:
        base_over[n] = f32(cs[n][1])
    if kind == 'probe' and call == 'manifold':
        base_over['Vc'] = f32(cs['Vc'][1])
    fr32 = [f32(a) if k < (4 if call == 'manifold' else 2) else a for k, a in enumerate(uframe)]
    clean32 = outcome(lambda: call_with('uniform', fr32, dict(base_over)))
    if clean32[0] != 'ok':
        return [dict(block='cast', fn='engine', kind=kind, call=call, input='-', family='-', junk='-',
                     cells={'*': 'RAISE ' + clean32[1]})]
    for n in inputs:
        key = {'w': 'w', 'y': 'y_probe', 'full_weight': 'fw_probe'}[n]
        r, u = cs[key]
        over = dict(base_over)
        over[n] = kc.junked(u, r, 1e200)                          # float64, 1e200 in its padding
        res = outcome(lambda: call_with('uniform', fr32, over))
        cells = (judge(res[1], ref, clean32[1], names) if res[0] == 'ok' else {'*': 'RAISE ' + res[1]})
        # float32 against float32: the real part must be value-equal to the clean float32 call
        rows.append(dict(block='cast', fn='engine', kind=kind, call=call, input=n, family='all', junk='1e200(f64)',
                         cells=cells))
    return rows


# ------------------------------------------------------------------------------------------------- the twins
def twin_specs(cs):
    o = kc.ORDER
    x_r, x_u = cs['x'].data, cs['ux'].data
    fr_r, fr_u = cs['frame'], cs['uframe']
    w, idx = cs['w'], cs['index']
    cp = cs['c_probe']
    ca, ce = (cs['y_apply'], cs['y_apply']), (cs['y_entries'], cs['y_entries'])
    BG = (cs['B_dot'], cs['G_dot'])
    VH = (cs['V'], cs['H'])
    P = 'point'
    T = []
    T.append(('ut3_probe', P, ut3s.ut3_probe, prb.t3_probe, ['ww'], lambda a: (a['x'], a['ww'], o)))
    T.append(('ut3_apply', P, ut3s.ut3_apply, apl.t3_apply, ['ww'], lambda a: (a['x'], a['ww'], o)))
    T.append(('ut3_entries', P, ut3s.ut3_entries, ent.t3_entries, ['index'], lambda a: (a['x'], a['index'])))
    T.append(('ut3_probe_corewise_tangent', P, ut3s.ut3_probe_corewise_tangent, prb.t3_probe_corewise_tangent,
              ['ww', 'cd'], lambda a: (a['x'], a['ww'], a['cd'], o)))
    T.append(('ut3_apply_corewise_tangent', P, ut3s.ut3_apply_corewise_tangent, apl.t3_apply_corewise_tangent,
              ['ww', 'cd'], lambda a: (a['x'], a['ww'], a['cd'], o)))
    T.append(('ut3_entries_corewise_tangent', P, ut3s.ut3_entries_corewise_tangent, ent.t3_entries_corewise_tangent,
              ['index', 'cd'], lambda a: (a['x'], a['index'], a['cd'])))
    T.append(('ut3_probe_corewise_transpose', P, ut3s.ut3_probe_corewise_transpose, prb.t3_probe_corewise_transpose,
              ['ww', 'cp'], lambda a: (a['x'], a['ww'], a['cp'], o)))
    T.append(('ut3_apply_corewise_transpose', P, ut3s.ut3_apply_corewise_transpose, apl.t3_apply_corewise_transpose,
              ['ww'], lambda a: (a['x'], a['ww'], a['ca'], o)))
    T.append(('ut3_entries_corewise_transpose', P, ut3s.ut3_entries_corewise_transpose,
              ent.t3_entries_corewise_transpose, ['index'], lambda a: (a['x'], a['index'], a['ce'])))
    T.append(('ut3_probe_corewise_hessian', P, ut3s.ut3_probe_corewise_hessian, prb.t3_probe_corewise_hessian,
              ['ww', 'cp', 'cd'], lambda a: (a['x'], a['ww'], a['cp'], a['cd'], o)))
    T.append(('ut3_apply_corewise_hessian', P, ut3s.ut3_apply_corewise_hessian, apl.t3_apply_corewise_hessian,
              ['ww', 'cd'], lambda a: (a['x'], a['ww'], a['ca'], a['cd'], o)))
    T.append(('ut3_entries_corewise_hessian', P, ut3s.ut3_entries_corewise_hessian, ent.t3_entries_corewise_hessian,
              ['index', 'cd'], lambda a: (a['x'], a['index'], a['ce'], a['cd'])))
    F = 'frame'
    T.append(('utv_probe', F, utvs.utv_probe, prb.tv_probe, ['ww', 'vh'], lambda a: (a['x'], a['vh'], a['ww'], o)))
    T.append(('utv_apply', F, utvs.utv_apply, apl.tv_apply, ['ww', 'vh'], lambda a: (a['x'], a['vh'], a['ww'], o)))
    T.append(('utv_entries', F, utvs.utv_entries, ent.tv_entries, ['index', 'vh'],
              lambda a: (a['x'], a['vh'], a['index'])))
    T.append(('utv_probe_transpose', F, utvs.utv_probe_transpose, prb.tv_probe_transpose, ['ww', 'cp'],
              lambda a: (a['x'], a['ww'], a['cp'], o)))
    T.append(('utv_apply_transpose', F, utvs.utv_apply_transpose, apl.tv_apply_transpose, ['ww'],
              lambda a: (a['x'], a['ww'], a['ca'], o)))
    T.append(('utv_entries_transpose', F, utvs.utv_entries_transpose, ent.tv_entries_transpose, ['index'],
              lambda a: (a['x'], a['index'], a['ce'])))
    T.append(('ut3_full_sum', P, ut3s.ut3_full_sum, None, [], lambda a: (a['x'],)))
    objs = dict(ww=w, index=idx, cp=cp, ca=ca, ce=ce)
    return T, objs, (x_r, x_u, fr_r, fr_u, BG, VH)


def twin_rows(cs):
    T, objs, (x_r, x_u, fr_r, fr_u, BG, VH) = twin_specs(cs)
    rows = []
    for name, obj, fu, fr, padded_args, argf in T:
        xr, xu = (x_r, x_u) if obj == 'point' else (fr_r, fr_u)
        cd = (BG[0][0], BG[1][0]), (BG[0][1], BG[1][1])
        vh = (VH[0][0], VH[1][0]), (VH[0][1], VH[1][1])
        rag = dict(x=xr, cd=cd[0], vh=vh[0], **{k: v[0] for k, v in objs.items()})
        uni = dict(x=xu, cd=cd[1], vh=vh[1], **{k: v[1] for k, v in objs.items()})
        clean = outcome(lambda: fu(*argf(uni)))
        if clean[0] != 'ok':
            rows.append(dict(block='twins', fn=name, kind='-', call=obj, input='-', family='-', junk='-',
                             cells={'*': 'RAISE(clean) ' + clean[1]}))
            continue
        uc = clean[1]
        rc = fr(*argf(rag)) if fr is not None else None
        if name.startswith('utv_') and name.endswith('_transpose'):
            uc = uc[:2]                                            # (V_tilde, H_tilde, shape, masks): the blocks
        wrap = lambda v: v if isinstance(v, tuple) and name.endswith(('transpose', 'hessian')) else (v,)
        if rc is not None:
            rows.append(dict(block='sanity', fn=name, kind='-', call=obj, input='-', family='-', junk='-',
                             cells=judge(wrap(uc), wrap(rc), [None] * len(wrap(rc)), ['out%d' % k for k in range(len(wrap(rc)))])))
        ref = wrap(rc) if rc is not None else wrap(uc)             # ut3_full_sum: no padding; its clean run as reference
        outs = ['out%d' % k for k in range(len(ref))]
        # the inputs with padding: the object's supercores, then the padded arguments
        cores = (['B', 'G'] if obj == 'point' else ['D', 'U', 'L', 'R'])
        targets = [(c, cs[c][0], (xu[k])) for k, c in enumerate(cores)]
        for a in padded_args:
            if a in ('cd', 'vh'):
                pair = BG if a == 'cd' else VH
                targets += [(a + '0', pair[0][0], pair[0][1]), (a + '1', pair[1][0], pair[1][1])]
            elif a != 'index':                                     # the index has no padding
                targets.append((a, objs[a][0], objs[a][1]))
        for tname, r, u in targets:
            for fam in families(u, r):
                for v in JUNK:
                    j = kc.junked(u, r, v, fam)
                    args = dict(uni)
                    if tname in cores:
                        xx = list(xu)
                        xx[cores.index(tname)] = j
                        args['x'] = tuple(xx)
                    elif tname[:2] in ('cd', 'vh'):
                        p = list(args[tname[:2]])
                        p[int(tname[2])] = j
                        args[tname[:2]] = tuple(p)
                    else:
                        args[tname] = j
                    res = outcome(lambda: fu(*argf(args)))
                    if res[0] == 'ok':
                        out = res[1][:2] if name.startswith('utv_') and name.endswith('_transpose') else res[1]
                        cells = judge(wrap(out), ref, wrap(uc), outs)
                    else:
                        cells = {'*': 'RAISE ' + res[1]}
                    rows.append(dict(block='twins', fn=name, kind='-', call=obj, input=tname,
                                     family='all' if fam is None else 'axis%d' % fam, junk=jname(v), cells=cells))
    return rows


# ------------------------------------------------------------------------------------------------- the oracle
def oracle_rows(cs, junk=True):
    rows = []
    o = kc.ORDER
    VH = ((cs['V'][0], cs['H'][0]), (cs['V'][1], cs['H'][1]))
    DL = ((cs['D_dot'][0], cs['L_dot'][0]), (cs['D_dot'][1], cs['L_dot'][1]))
    oracle = LeastSquaresOracle()
    for kind in ('probe', 'apply', 'entries'):
        order = o if kind != 'entries' else ()
        samp = cs['index'] if kind == 'entries' else cs['w']
        if kind == 'probe':
            y, fw, bw = cs['y_probe'], cs['fw_probe'], cs['bw_probe']
        else:
            y = (cs['y_' + kind],) * 2
            fw = (cs['fw_' + kind],) * 2
            bw = cs['bw_' + kind]
        want = ('f', 'g', 'JtJp', 'Jp_norm_sq', 'Kp', 'Jp', 'r', 'r_block_sumsq', 'y_block_sumsq', 'f_resolution')

        def q(which, frame, over=None):
            over = over or {}
            i = 0 if which == 'r' else 1
            b = LeastSquaresBatch(kind, order, over.get('sample', samp[i]), over.get('y', y[i]),
                                  block_weight=bw, full_weight=over.get('full_weight', fw[i]))
            vals, _ = oracle.query(frame, b, want, variations=over.get('vh', VH[i]),
                                   core_directions=over.get('dl', DL[i]))
            return vals
        ref = q('r', cs['frame'])
        clean = q('u', cs['uframe'])
        rows.append(dict(block='sanity', fn='query', kind=kind, call='manifold', input='-', family='-', junk='-',
                         cells=judge(clean, ref, [None] * len(want), want)))
        if not junk:
            rows.append((kind, dict(zip(want, clean))))
            continue
        targets = [(s, cs[s][0], cs['uframe'][k], None) for k, s in enumerate(('D', 'U', 'L', 'R'))]
        if kind != 'entries':
            targets.append(('sample', samp[0], samp[1], None))
        if kind == 'probe':
            targets += [('y', y[0], y[1], None), ('full_weight', fw[0], fw[1], None)]
        targets += [('vh0', VH[0][0], VH[1][0], 'vh'), ('vh1', VH[0][1], VH[1][1], 'vh'),
                    ('dl0', DL[0][0], DL[1][0], 'dl'), ('dl1', DL[0][1], DL[1][1], 'dl')]
        for tname, r, u, pair in targets:
            for v in JUNK:
                j = kc.junked(u, r, v)
                frame = list(cs['uframe'])
                over = {}
                if tname in ('D', 'U', 'L', 'R'):
                    frame[('D', 'U', 'L', 'R').index(tname)] = j
                elif pair:
                    p = list(VH[1] if pair == 'vh' else DL[1])
                    p[int(tname[-1])] = j
                    over[pair] = tuple(p)
                else:
                    over[tname] = j
                res = outcome(lambda: q('u', tuple(frame), over))
                cells = judge(res[1], ref, clean, want) if res[0] == 'ok' else {'*': 'RAISE ' + res[1]}
                rows.append(dict(block='oracle', fn='query', kind=kind, call='manifold', input=tname, family='all',
                                 junk=jname(v), cells=cells))
    return rows if junk else [r for r in rows if isinstance(r, tuple)]


# ------------------------------------------------------------------------------------------------- unscale
def unscale_rows(cs):
    rows = []
    x_r, x_u = cs['x'].data, cs['ux'].data
    sc_r, sc_u = cs['scales']
    ref = prep.t3_unscale_coordinates(x_r, sc_r)
    clean = prep.ut3_unscale_coordinates(x_u, sc_u)[:2]
    rows.append(dict(block='sanity', fn='ut3_unscale_coordinates', kind='-', call='point', input='-', family='-',
                     junk='-', cells=judge(clean, ref, [None, None], ['tucker', 'tt'])))
    for tname, r, u in (('B', x_r[0], x_u[0]), ('G', x_r[1], x_u[1]), ('scales', sc_r, sc_u)):
        for fam in families(u, r):
            for v in JUNK:
                j = kc.junked(u, r, v, fam)
                xx, ss = list(x_u), sc_u
                if tname == 'scales':
                    ss = j
                else:
                    xx[0 if tname == 'B' else 1] = j
                res = outcome(lambda: prep.ut3_unscale_coordinates(tuple(xx), ss)[:2])
                cells = judge(res[1], ref, clean, ['tucker', 'tt']) if res[0] == 'ok' else {'*': 'RAISE ' + res[1]}
                rows.append(dict(block='unscale', fn='ut3_unscale_coordinates', kind='-', call='point', input=tname,
                                 family='all' if fam is None else 'axis%d' % fam, junk=jname(v), cells=cells))
    return rows


def summarize(rows):
    lines = []
    bad_sanity = [r for r in rows if r['block'] == 'sanity' and any(v != 'ok/z' for v in r['cells'].values())]
    lines.append('sanity rows (clean uniform against ragged, per element): %d, not ok/z: %d'
                 % (sum(r['block'] == 'sanity' for r in rows), len(bad_sanity)))
    for r in bad_sanity:
        lines.append('  SANITY %s %s %s %s' % (r['fn'], r['kind'], r['call'],
                                               {k: v for k, v in r['cells'].items() if v != 'ok/z'}))
    for block in ('engine', 'held', 'cast', 'twins', 'oracle', 'unscale'):
        rs = [r for r in rows if r['block'] == block]
        if not rs:
            continue
        good = [r for r in rs if all(v in ('ok/z', 'rnd/z') for v in r['cells'].values())]
        lines.append('')
        lines.append('== %s: %d rows, %d clean (every output ok/z), %d not' % (block, len(rs), len(good),
                                                                              len(rs) - len(good)))
        # by input x junk: the worst verdicts and the outputs they hit
        groups = {}
        for r in rs:
            key = (r['fn'], r['kind'], r['call'], r['input'], r['junk'])
            g = groups.setdefault(key, {})
            for name, v in r['cells'].items():
                if v not in ('ok/z', 'rnd/z'):
                    g.setdefault(v, set()).add(name)
        for key in sorted(groups):
            g = groups[key]
            if not g:
                continue
            desc = '; '.join('%s: %s' % (v, ','.join(sorted(ns))[:150]) for v, ns in sorted(g.items()))
            lines.append('  %-30s %-7s %-8s %-18s %-4s | %s' % (key[0], key[1], key[2], key[3], key[4], desc))
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    ap.add_argument('--only', default='engine,held,cast,twins,oracle,unscale')
    args = ap.parse_args()
    only = set(args.only.split(','))
    t0 = time.time()
    cs = kc.build(0)
    rows = []
    for kind in ('probe', 'apply', 'entries'):
        for call in ('manifold', 'corewise'):
            if only & {'engine', 'held', 'cast'}:
                er, ctx = engine_case(cs, kind, call)
                if 'engine' in only:
                    rows += er
                else:
                    rows += [r for r in er if r['block'] == 'sanity']
                if 'held' in only:
                    rows += held_rows(kind, call, ctx)
                if 'cast' in only:
                    rows += cast_rows(cs, kind, call, ctx)
    if 'twins' in only:
        rows += twin_rows(cs)
    if 'oracle' in only:
        rows += oracle_rows(cs)
    if 'unscale' in only:
        rows += unscale_rows(cs)
    text = summarize(rows)
    print(text)
    print('\n%d rows, %.0f s' % (len(rows), time.time() - t0))
    if args.out:
        with open(args.out, 'w') as fh:
            json.dump(rows, fh, indent=0)


if __name__ == '__main__':
    main()
