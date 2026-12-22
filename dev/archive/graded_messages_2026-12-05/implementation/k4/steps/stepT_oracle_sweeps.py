"""K4 part T: the oracle sweeps (``tests/oracle_sweeps/``; the red list's 3 nodes of ``tests/test_oracle_sweep.py``:
O1 uniform, O2 models, the exact sweep).

- ``o1_uniform.py`` (O1 uniform, CALL-U): every sample and residual is shared by the uniform call and the dense or
  ragged reference, so each is converted at the uniform call: ``pw = ut3.PackedVectors.pack(ww, N=<the point's N>)``
  made once per ``W`` beside ``ww`` (the point ``ux``'s N, which ``frame`` and the tangents share; ``U.N`` in the
  varying-rank sweep, which its tangents' frames share, both 6), a probe residual likewise (``pzt``, ``pztk``), a probe
  result read back ``.unpack()``. The derivative checks go through ``tests/_derivative_data.py``; the entries index is
  one array already (``rand_index``). The check names, cases and tolerances are unchanged.
- ``sweep_models.build_model`` and ``sweep_exact.build_exact_model`` (CALL-B): the frontend call gets
  ``F.frontend_batch(batch, x)`` (``stepT_fits.py``) of ``old_vocabulary``'s batch.

Eight converted lines of ``o1_uniform.py`` pass 120 columns, as the lines they replace did (one-line checks; not
re-flowed); one statement pair of ``varying_rank``'s ``_adj`` that would have passed 120 is split at its ``;``.

    python3 -B stepT_oracle_sweeps.py TREE
"""
import sys

from _editT import Files, sub

F = Files(sys.argv[1])

U = 'tests/oracle_sweeps/o1_uniform.py'
t = F[U]
# the sweep
t = sub(t, """        for W in WS:
            ww = rand_ww(shape, W, 7); pp = rand_ww(shape, W, 8); index = rand_index(shape, W, 9)
            check('u_apply', sname, rep, C, W, (), sh, lambda: relerr(ux.apply(ww), dense_apply(X, ww, d)))
""", """        for W in WS:
            ww = rand_ww(shape, W, 7); pp = rand_ww(shape, W, 8); index = rand_index(shape, W, 9)
            pw = ut3.PackedVectors.pack(ww, N=ux.N)              # the uniform calls' ww (K4); ux, frame, v share N
            check('u_apply', sname, rep, C, W, (), sh, lambda: relerr(ux.apply(pw), dense_apply(X, ww, d)))
""")
t = sub(t, """            check('u_probe', sname, rep, C, W, (), sh, lambda: max(relerr(a, b) for a, b in zip(ux.probe(ww), dense_probe(X, ww, d))))
""", """            check('u_probe', sname, rep, C, W, (), sh, lambda: max(relerr(a, b) for a, b in zip(ux.probe(pw).unpack(), dense_probe(X, ww, d))))
""")
t = sub(t, """            c = np.asarray(rng.randn(*(W + C))); zt = [rng.randn(*(W + C + (N,))) for N in shape]
""", """            c = np.asarray(rng.randn(*(W + C))); zt = [rng.randn(*(W + C + (N,))) for N in shape]
            pzt = ut3.PackedVectors.pack(zt, N=ux.N)
""")
t = sub(t, """                    if kind == 'apply': gu = ux.apply_corewise_transpose(ww, c=c, sum_over_samples=sum_); gr = x.apply_corewise_transpose(ww, c=c, sum_over_samples=sum_)
""", """                    if kind == 'apply': gu = ux.apply_corewise_transpose(pw, c=c, sum_over_samples=sum_); gr = x.apply_corewise_transpose(ww, c=c, sum_over_samples=sum_)
""")
t = sub(t, """                    else: gu = ux.probe_corewise_transpose(ww, c=zt, sum_over_samples=sum_); gr = x.probe_corewise_transpose(ww, c=zt, sum_over_samples=sum_)
""", """                    else: gu = ux.probe_corewise_transpose(pw, c=pzt, sum_over_samples=sum_); gr = x.probe_corewise_transpose(ww, c=zt, sum_over_samples=sum_)
""")
t = sub(t, """                check('utv_apply', sname, rep, C, W, K, sh, lambda: relerr(v.apply(ww), dense_apply(Vd, ww, d)))
""", """                check('utv_apply', sname, rep, C, W, K, sh, lambda: relerr(v.apply(pw), dense_apply(Vd, ww, d)))
""")
t = sub(t, """                check('utv_probe', sname, rep, C, W, K, sh, lambda: max(relerr(a, b) for a, b in zip(v.probe(ww), dense_probe(Vd, ww, d))))
""", """                check('utv_probe', sname, rep, C, W, K, sh, lambda: max(relerr(a, b) for a, b in zip(v.probe(pw).unpack(), dense_probe(Vd, ww, d))))
""")
t = sub(t, """                rk = np.asarray(rng.randn(*(W + K + C))); ztk = [rng.randn(*(W + K + C + (N,))) for N in shape]
""", """                rk = np.asarray(rng.randn(*(W + K + C))); ztk = [rng.randn(*(W + K + C + (N,))) for N in shape]
                pztk = ut3.PackedVectors.pack(ztk, N=ux.N)
""")
t = sub(t, """                        if kind == 'apply': Jv = v.apply(ww); t = ut3m.UT3Tangent.apply_transpose(frame, ww, c=rk, sum_over_samples=sum_); r = rk
""", """                        if kind == 'apply': Jv = v.apply(pw); t = ut3m.UT3Tangent.apply_transpose(frame, pw, c=rk, sum_over_samples=sum_); r = rk
""")
t = sub(t, """                        else: Jv = v.probe(ww); t = ut3m.UT3Tangent.probe_transpose(frame, ww, c=ztk, sum_over_samples=sum_); r = ztk
""", """                        else: Jv = v.probe(pw).unpack(); t = ut3m.UT3Tangent.probe_transpose(frame, pw, c=pztk, sum_over_samples=sum_); r = ztk
""")
# the varying-rank sweep
t = sub(t, """        ww = rand_ww(shape, W, 7); pp = rand_ww(shape, W, 8); index = rand_index(shape, W, 9)
        check('vr_apply', 'vary', 'uniform', C, W, (), None, lambda: relerr(U.apply(ww), dense_apply(Xs, ww, d)))
        check('vr_probe', 'vary', 'uniform', C, W, (), None, lambda: max(relerr(a, b) for a, b in zip(U.probe(ww), dense_probe(Xs, ww, d))))
""", """        ww = rand_ww(shape, W, 7); pp = rand_ww(shape, W, 8); index = rand_index(shape, W, 9)
        pw = ut3.PackedVectors.pack(ww, N=U.N)                   # the uniform calls' ww (K4); U and V share N = 6
        check('vr_apply', 'vary', 'uniform', C, W, (), None, lambda: relerr(U.apply(pw), dense_apply(Xs, ww, d)))
        check('vr_probe', 'vary', 'uniform', C, W, (), None, lambda: max(relerr(a, b) for a, b in zip(U.probe(pw).unpack(), dense_probe(Xs, ww, d))))
""")
t = sub(t, """            check('vr_tv_apply', 'vary', 'uniform', C, W, K, None, lambda: relerr(V.apply(ww), dense_apply(Vd, ww, d)))
            check('vr_tv_probe', 'vary', 'uniform', C, W, K, None, lambda: max(relerr(a, b) for a, b in zip(V.probe(ww), dense_probe(Vd, ww, d))))
""", """            check('vr_tv_apply', 'vary', 'uniform', C, W, K, None, lambda: relerr(V.apply(pw), dense_apply(Vd, ww, d)))
            check('vr_tv_probe', 'vary', 'uniform', C, W, K, None, lambda: max(relerr(a, b) for a, b in zip(V.probe(pw).unpack(), dense_probe(Vd, ww, d))))
""")
t = sub(t, """            ztk = [rng.randn(*(W + K + C + (N,))) for N in shape]
            def _adj(sum_):
                Jv = V.probe(ww); t = ut3m.UT3Tangent.probe_transpose(V.frame, ww, c=ztk, sum_over_samples=sum_)
""", """            ztk = [rng.randn(*(W + K + C + (N,))) for N in shape]
            pztk = ut3.PackedVectors.pack(ztk, N=U.N)
            def _adj(sum_):
                Jv = V.probe(pw).unpack()
                t = ut3m.UT3Tangent.probe_transpose(V.frame, pw, c=pztk, sum_over_samples=sum_)
""")
F[U] = t

M = 'tests/oracle_sweeps/sweep_models.py'
F[M] = sub(F[M], """    oracle, batch = F.old_vocabulary(kind, sample, y, tuple(x.shape), order, weight)
    return fitting.local_model(geom, oracle, batch, x, regularizer=reg)
""", """    oracle, batch = F.old_vocabulary(kind, sample, y, tuple(x.shape), order, weight)
    return fitting.local_model(geom, oracle, F.frontend_batch(batch, x), x, regularizer=reg)
""")
E = 'tests/oracle_sweeps/sweep_exact.py'
F[E] = sub(F[E], """    oracle, batch = SM.F.old_vocabulary(kind, sample, y, tuple(x.shape), order, weight)
    return fitting.local_model(geom, oracle, batch, x, regularizer=reg, hessian='exact', curvature_damping=damping)
""", """    oracle, batch = SM.F.old_vocabulary(kind, sample, y, tuple(x.shape), order, weight)
    return fitting.local_model(geom, oracle, SM.F.frontend_batch(batch, x), x, regularizer=reg, hessian='exact',
                               curvature_damping=damping)
""")
F.write(long_lines=8)
