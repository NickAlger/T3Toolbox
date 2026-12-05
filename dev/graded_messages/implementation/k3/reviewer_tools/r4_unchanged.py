#!/usr/bin/env python3
"""K3, fourth reviewer: what K3 claims NOT to change -- the probe and apply kinds -- byte for byte, at every public name
that reaches them, on two trees. (k3_values_witness.py covers the entries kind and keeps a few probe/apply rows as a
control; this is the whole probe/apply surface.) K3 adds container checks, a layer check and texts on these paths
and nothing else, so the bar is bitwise: "bitwise where the computation only moves" (plan §8).

    PYTHONPATH=<tree> python -B r4_unchanged.py OUT.json [--jax]
    python3 r4_unchanged.py --diff A.json B.json            # exit 1 on any difference

Rows: the frontend (TuckerTensorTrain: probe, apply, the corewise transposes both ways, the ambient transposes, the
corewise tangents and Hessians; T3Tangent: probe, apply, both transposes), the backend faces (t3_*, tv_*, the ambient
transposes, dense_*), the engine (z, f, g, JtJp, Jp with y, both weights, a held variable), the dense reference, the
oracle's query and the batch's data metric and take on probe and apply batches (ragged; and through pack_batch on a
uniform point), the uniform frontend; at order () and (1,), C = () and (2,), K = (3,), W = (5,) and (2, 3). A value is
recorded as sha1 of its bytes with dtype and shape; an exception as `type: message`. With --jax, the eager jax rows.
"""
import hashlib
import json
import sys


def digest(v):
    import numpy as np
    if isinstance(v, (tuple, list)):
        return [digest(u) for u in v]
    if v is None or isinstance(v, (str, bool, int)):
        return repr(v)
    if hasattr(v, 'data') and type(v).__name__ in ('TuckerTensorTrain', 'T3Tangent', 'T3Variations', 'T3Frame',
                                                   'UniformTuckerTensorTrain', 'UT3Tangent'):
        return digest(v.data)
    if hasattr(v, '__dataclass_fields__'):
        return {k: digest(getattr(v, k)) for k in v.__dataclass_fields__}
    a = np.asarray(v)
    return '%s%s:%s' % (a.dtype, a.shape, hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()[:16])


def record(out, use_jax):
    import numpy as np
    import t3toolbox as t3
    import t3toolbox.manifold as t3m
    import t3toolbox.frame_variations_format as bvf
    import t3toolbox.backend.probing as bp
    import t3toolbox.backend.apply as ba
    import t3toolbox.backend.sampling_variables as sv
    import t3toolbox.backend.sampling_definitions as sdef
    import t3toolbox.backend.fitting as bfit
    import t3toolbox.backend.uniform_fitting as ufit
    rec = {}

    def row(key, f):
        try:
            rec[key] = digest(f())
        except Exception as e:                                          # noqa: BLE001
            rec[key] = 'EXC %s: %s' % (type(e).__name__, str(e)[:300])

    SHAPE, TUCKER, TT = (4, 5, 6), (2, 3, 2), (1, 2, 2, 1)
    for C in ((), (2,)):
        np.random.seed(11)
        x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT, stack_shape=C) if C else t3.TuckerTensorTrain.randn(
            SHAPE, TUCKER, TT)
        if use_jax:
            x = x.to_jax()
        frame, var = bvf.t3_orthogonal_representations(x)
        rng = np.random.default_rng(5)
        Kvar = bvf.T3Variations(*[tuple(np.asarray(rng.standard_normal((3,) + np.shape(a)))
                                        for a in part) for part in var.data])
        if use_jax:
            import jax.numpy as jnp
            Kvar = bvf.T3Variations(*[tuple(jnp.asarray(a) for a in part) for part in Kvar.data])
        v, vK = t3m.T3Tangent(frame, var), t3m.T3Tangent(frame, Kvar)
        cd = tuple(tuple(np.asarray(rng.standard_normal(np.shape(a))) for a in part) for part in x.data)
        for W in ((5,), (2, 3)):
            for order in ((), (1,)):
                F = tuple(n + 1 for n in order)
                ww = [rng.standard_normal(F + W + (n,)) for n in SHAPE]
                if use_jax:
                    import jax.numpy as jnp
                    ww = [jnp.asarray(w) for w in ww]
                cz = [rng.standard_normal(F + W + C + (n,)) for n in SHAPE]
                ca = rng.standard_normal(F + W + C)
                tag = 'C=%s W=%s order=%s' % (C, W, order)
                row('x.probe ' + tag, lambda: x.probe(ww, order))
                row('x.apply ' + tag, lambda: x.apply(ww, order))
                for s in (True, False):
                    row('x.probe_corewise_transpose %s sum=%s' % (tag, s),
                        lambda: x.probe_corewise_transpose(ww, cz, order, s))
                    row('x.apply_corewise_transpose %s sum=%s' % (tag, s),
                        lambda: x.apply_corewise_transpose(ww, ca, order, s))
                row('x.probe_corewise_tangent ' + tag, lambda: x.probe_corewise_tangent(ww, cd, order))
                row('x.apply_corewise_tangent ' + tag, lambda: x.apply_corewise_tangent(ww, cd, order))
                row('x.probe_corewise_hessian ' + tag, lambda: x.probe_corewise_hessian(ww, cz, cd, order))
                row('x.apply_corewise_hessian ' + tag, lambda: x.apply_corewise_hessian(ww, ca, cd, order))
                row('v.probe ' + tag, lambda: v.probe(ww, order))
                row('v.apply ' + tag, lambda: v.apply(ww, order))
                row('vK.probe ' + tag, lambda: vK.probe(ww, order))
                row('vK.apply ' + tag, lambda: vK.apply(ww, order))
                row('T3Tangent.probe_transpose ' + tag, lambda: t3m.T3Tangent.probe_transpose(frame, ww, cz, order))
                row('T3Tangent.apply_transpose ' + tag, lambda: t3m.T3Tangent.apply_transpose(frame, ww, ca, order))
                row('t3_probe ' + tag, lambda: bp.t3_probe(x.data, ww, order))
                row('t3_apply ' + tag, lambda: ba.t3_apply(x.data, ww, order))
                row('tv_probe K ' + tag, lambda: bp.tv_probe(frame.data, Kvar.data, ww, order))
                row('tv_apply K ' + tag, lambda: ba.tv_apply(frame.data, Kvar.data, ww, order))
                row('tv_probe_transpose ' + tag, lambda: bp.tv_probe_transpose(frame.data, ww, cz, order))
                row('tv_apply_transpose ' + tag, lambda: ba.tv_apply_transpose(frame.data, ww, ca, order))
                row('t3_probe_corewise_hessian ' + tag, lambda: bp.t3_probe_corewise_hessian(x.data, ww, cz, cd, order))
                if order == () and C == ():
                    c0 = [rng.standard_normal(W + (n,)) for n in SHAPE]
                    a0 = rng.standard_normal(W)
                    for s in (True, False):
                        row('x.probe_ambient_transpose %s sum=%s' % (tag, s),
                            lambda: t3.TuckerTensorTrain.probe_ambient_transpose(ww, c0, s))
                        row('x.apply_ambient_transpose %s sum=%s' % (tag, s),
                            lambda: t3.TuckerTensorTrain.apply_ambient_transpose(ww, a0, s))
                        row('t3_probe_ambient_transpose %s sum=%s' % (tag, s),
                            lambda: bp.t3_probe_ambient_transpose(ww, c0, s))
                        row('t3_apply_ambient_transpose %s sum=%s' % (tag, s),
                            lambda: ba.t3_apply_ambient_transpose(ww, a0, s))
                    T = x.to_dense()
                    row('dense_probe ' + tag, lambda: bp.dense_probe(T, ww, order))
                    row('dense_apply ' + tag, lambda: ba.dense_apply(T, ww, order))
                if C == ():
                    yp = [rng.standard_normal(F + W + (n,)) for n in SHAPE]
                    ya = rng.standard_normal(F + W)
                    bwp, bwa = rng.uniform(0.5, 2, (3,) + F), rng.uniform(0.5, 2, F)
                    fwp = [rng.uniform(0.5, 2, F + W + (n,)) for n in SHAPE]
                    fwa = rng.uniform(0.5, 2, F + W)
                    for kind, y, bw, fw in (('probe', yp, bwp, fwp), ('apply', ya, bwa, fwa)):
                        row('engine %s %s' % (kind, tag), lambda: sv.sampling_variables(
                            kind, frame.data, ww, ('z', 'f', 'g', 'JtJp', 'Jp'), order=order, y=y, block_weight=bw,
                            full_weight=fw, variations=var.data))
                        row('engine corewise %s %s' % (kind, tag), lambda: sv.sampling_variables(
                            kind, x.data, ww, ('z', 'f', 'g'), order=order, y=y))
                        row('engine held r %s %s' % (kind, tag), lambda: sv.sampling_variables(
                            kind, frame.data, ww, ('g',), order=order, held=sv.HeldVariables(r=sv.sampling_variables(
                                kind, frame.data, ww, ('r',), order=order, y=y)[0])))
                        if not use_jax:
                            row('reference z %s %s' % (kind, tag), lambda: sdef.z(kind, frame.data, ww, None, order))
                            row('reference r %s %s' % (kind, tag), lambda: sdef.r(kind, frame.data, ww, None, order, y=y))
                        batch = bfit.LeastSquaresBatch(kind, order, ww, y, block_weight=bw, full_weight=fw)
                        row('batch n,take %s %s' % (kind, tag), lambda: (batch.n_measurements,
                                                                         batch.take(np.array([0, 3])).y))
                        row('oracle %s %s' % (kind, tag), lambda: bfit.LeastSquaresOracle().query(
                            frame.data, batch, ('f', 'g'))[0])
                        if order == () and not use_jax:
                            ux = t3.UniformTuckerTensorTrain.from_t3(x)
                            row('oracle uniform %s %s' % (kind, tag), lambda: bfit.LeastSquaresOracle().query(
                                ux.data, ufit.pack_batch(batch), ('f',))[0])
                            row('ux.probe/apply %s %s' % (kind, tag), lambda: getattr(ux, kind)(ww))
    json.dump(rec, open(out, 'w'), indent=0, sort_keys=True)
    n_exc = sum(1 for v in rec.values() if isinstance(v, str) and v.startswith('EXC'))
    print('%d rows, %d exceptions' % (len(rec), n_exc))
    for k, v in rec.items():
        if isinstance(v, str) and v.startswith('EXC'):
            print('  EXC', k, v[:200])


def diff(a, b):
    A, Bx = json.load(open(a)), json.load(open(b))
    bad = 0
    for k in sorted(set(A) | set(Bx)):
        if A.get(k) != Bx.get(k):
            bad += 1
            print('DIFF', k, '\n   ', str(A.get(k))[:200], '\n   ', str(Bx.get(k))[:200])
    print('%d keys, %d differ' % (len(set(A) | set(Bx)), bad))
    print('RESULT:', 'PASS' if not bad else 'FAIL')
    return 1 if bad else 0


if __name__ == '__main__':
    if sys.argv[1] == '--diff':
        sys.exit(diff(sys.argv[2], sys.argv[3]))
    record(sys.argv[1], '--jax' in sys.argv)
