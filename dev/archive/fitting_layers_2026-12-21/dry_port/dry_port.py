"""Dry port of T3Polynomial: run its main fit through this branch's interface, changing neither repository (U1, piece H;
the first one, of 2026-12-08, is ``dev/archive/dry_port_t3polynomial_2026-12-08/``).

T3Polynomial (read-only here) calls the 2026.5.0 interface. This script replaces, in its own process only:

1. the modules ``t3toolbox.uniform_manifold`` and ``t3toolbox.shared_geometry``, which are gone, and
   ``t3polynomial.fitting._geometry``: ``MANIFOLD``, or ``shared(MANIFOLD, sharing)``, for every backend;
2. ``t3polynomial.fitting._newton_fit``: a ``ProbeBatch`` at jet shape ``(J,)`` on the line ``affine_jet(ww, pp)``, and
   ``newton_cg(geometry, batch, x0)``; ``padded_from`` and ``g0_reference='cone'`` as calls of ``padded_start``;
3. ``TuckerTensorTrain.probe_derivatives``, which T3Polynomial's misfits use.

It then runs T3Polynomial's two continuation ladders on its toy problem and checks the result against the criterion of its
own recovery test, and runs a stochastic optimizer with a draw. One backend per run, so that three can run side by side:

    PYTHONPATH=$PWD <env-python> dev/archive/fitting_layers_2026-12-21/dry_port/dry_port.py <T3Polynomial clone> ragged
"""
import sys
sys.dont_write_bytecode = True          # T3Polynomial is read-only: leave no __pycache__ in it

import argparse
import contextlib
import io
import time
import warnings

import numpy as np


# ----------------------------------------------------------------------------------------------------------------------
# The two replacements
# ----------------------------------------------------------------------------------------------------------------------

def install_replacements():
    import types
    import t3toolbox.tucker_tensor_train as t3
    import t3toolbox.uniform_tucker_tensor_train as ut3
    import t3toolbox.manifold as t3m
    import t3toolbox.optimizers as topt
    from t3toolbox.fitting import (ProbeBatch, affine_jet, local_model, padded_start, prepare_probe_derivative_data,
                                   probe_taylor_to_derivatives)
    for name in ('uniform_manifold', 'shared_geometry'):         # imported by t3polynomial.fitting, gone here
        sys.modules['t3toolbox.' + name] = types.ModuleType(name)
        setattr(sys.modules['t3toolbox'], name, sys.modules['t3toolbox.' + name])
    import t3polynomial.fitting as tpf

    def block_weight_of(weight, d):
        """T3Polynomial's weight as a block table (d, J+1): a (J+1,) weight is the same in every mode."""
        if weight is None:
            return None
        w = np.asarray(weight, dtype=float)
        return np.tile(w, (d, 1)) if w.ndim == 1 else w

    def _newton_fit(X0, sample, data, jet_order, weight, backend, sharing=None, **kwargs):
        """t3polynomial.fitting._newton_fit, on this branch's newton_cg."""
        kwargs.setdefault('gtol_rel', 1e-3)
        kwargs.pop('chunk_size', None)                              # gone on this branch
        val_sample, val_data = kwargs.pop('val_sample', None), kwargs.pop('val_data', None)
        padded_from, cone = kwargs.pop('padded_from', None), kwargs.get('g0_reference') == 'cone'
        if cone:
            kwargs.pop('g0_reference')

        order, geometry = (jet_order,), tpf._geometry(backend, sharing)
        y, block, val_y = prepare_probe_derivative_data(
            order, data, block_weight_of(weight, len(data)), validation=val_data)
        batch = ProbeBatch(order, affine_jet(*sample), y, block_weight=block)
        val_batch = None if val_data is None else ProbeBatch(order, affine_jet(*val_sample), val_y, block_weight=block)

        x0, layer = X0, lambda X: X                                 # layer: a ragged point as this backend takes it
        if backend != 'ragged':
            N = max(X0.shape)
            batch, val_batch = batch.pack(N=N), None if val_batch is None else val_batch.pack(N=N)

            def layer(X):
                ux = ut3.UniformTuckerTensorTrain.from_t3(X, N=N)
                if backend == 'uniform':
                    return ux
                return ut3.UniformTuckerTensorTrain(tpf._as_jax(ux.tucker_supercore), tpf._as_jax(ux.tt_supercore),
                                                    ux.shape, ux.masks)
            x0 = layer(X0)
        jit = backend == 'uniform_jax'
        ranks, extra = (X0.tucker_ranks, X0.tt_ranks), {}
        if cone:                                                    # the gradient at the zero tensor's aligned frame
            d = len(X0.shape)
            zero = t3.TuckerTensorTrain.zeros(X0.shape, (0,) * d, (1,) + (0,) * (d - 1) + (1,))
            start, extra['cone_movements'], _ = padded_start(geometry, batch, layer(zero), *ranks, use_jit=jit)
            point = start.to_t3() if backend == 'ragged' else start.to_ut3()
            model = local_model(geometry, batch, point, base_point=start)
            kwargs['g0norm_newton'] = float(geometry.norm(geometry.riesz(model.gradient)))
        if padded_from is not None:
            start, extra['start_movements'], _ = padded_start(geometry, batch, layer(padded_from), *ranks, use_jit=jit)
            x0 = start.to_t3() if backend == 'ragged' else start.to_ut3()
            kwargs['start_base_point'] = start
        X, stats = topt.newton_cg(geometry, batch, x0, val_batch=val_batch, use_jit=jit, **kwargs)
        stats.update(extra)
        X = X if backend == 'ragged' else X.to_t3()
        return t3.TuckerTensorTrain(*(tuple(np.asarray(c) for c in cores) for cores in X.data)), stats

    def probe_derivatives(self, ww, pp, jet_order):
        """2026.5.0's X.probe_derivatives: the derivatives in s of the probes along ww + s pp, slots 0..J."""
        return probe_taylor_to_derivatives((jet_order,), self.probe(affine_jet(ww, pp), order=(jet_order,)))

    tpf._geometry = lambda backend, sharing: t3m.MANIFOLD if sharing is None else t3m.shared(t3m.MANIFOLD, sharing)
    tpf._newton_fit = _newton_fit
    t3.TuckerTensorTrain.probe_derivatives = probe_derivatives


# ----------------------------------------------------------------------------------------------------------------------
# The checks
# ----------------------------------------------------------------------------------------------------------------------

N, M, DEGREE, JET_ORDER = 6, 3, 4, 3            # tests/test_fitting_recovery.py's toy problem
STATS_READ = ('newton_steps', 'newton_accepted', 'stop_reason', 'history')   # read by both ladders
FAILURES = []


def check(ok, what):
    print(f"    [{'ok' if ok else 'FAIL'}] {what}")
    if not ok:
        FAILURES.append(what)


def toy_problem():
    """As tests/test_fitting_recovery.py builds it: noisy training jets, clean validation jets, fresh test points."""
    from t3polynomial.jets import assemble_probe_fit_data
    from t3polynomial.toy import decaying_symmetric_polynomial, polynomial_values, sample_jet_training_set
    from t3polynomial.fitting import constant_seed
    rng = np.random.default_rng(1)
    A = decaying_symmetric_polynomial(N, M, DEGREE, num_terms=4, decay=0.4, rng=rng)
    tr = sample_jet_training_set(A, n_points=40, dirs_per_point=4, order=JET_ORDER, rng=rng, noise_level=0.01)
    va = sample_jet_training_set(A, n_points=12, dirs_per_point=4, order=JET_ORDER, rng=rng)
    train = assemble_probe_fit_data(tr['zz'], tr['vv'], tr['omegas'], tr['y_fwd'], tr['psi_rev'], DEGREE)
    val = assemble_probe_fit_data(va['zz'], va['vv'], va['omegas'], va['y_fwd'], va['psi_rev'], DEGREE)
    x0 = constant_seed(tr['y_fwd'][0].mean(axis=0), N + 1, DEGREE)
    zz_te = np.random.default_rng(2).standard_normal((300, N))
    return train, val, x0, zz_te, polynomial_values(A, zz_te)


def check_recovery(best, records, x0, zz_te, f_te, tol):
    """tests/test_fitting_recovery.py::_check_recovery: small validation misfit, small fresh-point function error, and
    clearly better than the constant seed."""
    from t3polynomial.fitting import polynomial_predict
    rel = lambda X: float(np.sqrt(np.mean((polynomial_predict(X, zz_te) - f_te) ** 2)) / np.sqrt(np.mean(f_te ** 2)))
    best_val, err, err0 = min(r['val'] for r in records), rel(best), rel(x0)
    check(best_val < tol and err < tol and err < 0.2 * err0,
          f'recovery: best val misfit {best_val:.3e}, test function error {err:.3e} (< {tol}); seed error {err0:.3e}')


def check_stats(records, adaptive, padded=False):
    for r in records:
        hist = r['history']
        check(isinstance(r['newton'], int) and 0 <= r['newton_accepted'] <= r['newton'] and
              isinstance(r['newton_stop_reason'], str) and isinstance(hist, list) and len(hist) > 0 and
              all(np.isfinite(r[k]) for k in ('train', 'val', 'train_fsr', 'val_fsr')),
              f"level {r['level']}: newton_steps {r['newton']}, newton_accepted {r['newton_accepted']}, "
              f"stop_reason {r['newton_stop_reason']!r}, history {len(hist)} rows; g0_reference "
              f"{hist[0].get('g0_reference')!r}, g0norm {hist[0].get('g0norm'):.3e}")
        if adaptive and padded and r['level'] > 0:
            check('start_movements' in r,
                  f"level {r['level']}: start_movements {len(r.get('start_movements', ()))} passes")


def run(name, fn):
    print(f'\n--- {name}')
    t0 = time.perf_counter()
    out = fn()
    print(f'    ({time.perf_counter() - t0:.1f} s)')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('t3polynomial', help='path of the T3Polynomial clone')
    parser.add_argument('backend', choices=('ragged', 'uniform', 'uniform_jax'))
    arguments = parser.parse_args()
    sys.path.insert(0, arguments.t3polynomial)
    BACKENDS = (arguments.backend,)
    install_replacements()

    import t3toolbox
    import t3polynomial.fitting as tpf
    from t3polynomial.jets import per_order_weights, per_block_weights
    print(f't3toolbox {getattr(t3toolbox, "__version__", "?")} from {t3toolbox.__file__}')
    print(f't3polynomial from {tpf.__file__}')

    train, val, x0, zz_te, f_te = toy_problem()
    sample_tr, sample_va = train.sample, val.sample
    w_order = per_order_weights(train.data, train.live)          # (J+1,)
    w_block = per_block_weights(train.data, train.live)          # (degree+1, J+1)
    print(f'toy: n={N}, m={M}, degree={DEGREE}, J={JET_ORDER}, W_train={train.ww[0].shape[0]}, '
          f'W_val={val.ww[0].shape[0]}; weights {w_order.shape} (uniform ladder), {w_block.shape} (adaptive)')

    for backend in BACKENDS:
        best, rec = run(f'fit_rank_continuation, levels (3, 4), per-slot weight, backend {backend!r}',
                        lambda: tpf.fit_rank_continuation(
                            sample_tr, train.data, sample_va, val.data, JET_ORDER, w_order, x0, levels=(3, 4),
                            max_newton=25, backend=backend, newton_kwargs={'chunk_size': None}))
        check_stats(rec, adaptive=False)
        check_recovery(best, rec, x0, zz_te, f_te, tol=0.05)

    for backend in BACKENDS:
        best, rec = run(f'fit_rank_continuation_adaptive, 2 levels, per-block weight, backend {backend!r}',
                        lambda: tpf.fit_rank_continuation_adaptive(
                            sample_tr, train.data, sample_va, val.data, JET_ORDER, w_block, x0, max_levels=2,
                            max_newton=25, backend=backend, newton_kwargs={'chunk_size': None}))
        check_stats(rec, adaptive=True)
        check_recovery(best, rec, x0, zz_te, f_te, tol=0.10)

    def schedule(info):                       # the options T3Polynomial's docstrings and scripts pass to newton_cg
        if info['level'] == 0:
            return {'chunk_size': None, 'g0_reference': 'cone'}
        return {'chunk_size': None, 'g0_reference': 'cone', 'hessian': 'exact', 'cg_forcing_power': 1.0}
    for backend in BACKENDS:
        best, rec = run(f'options: padded_start, g0_reference=cone, then hessian=exact + cg_forcing_power=1, '
                        f'backend {backend!r}',
                        lambda: tpf.fit_rank_continuation_adaptive(
                            sample_tr, train.data, sample_va, val.data, JET_ORDER, w_block, x0, max_levels=2,
                            max_newton=10, backend=backend, padded_start=True, newton_kwargs=schedule,
                            verbose=False))
        check_stats(rec, adaptive=True, padded=True)
        check(all(r['g0_reference'] == 'override' and len(r['cone_movements']) > 0 for r in rec),
              f"g0_reference {[r['g0_reference'] for r in rec]}, cone_movements "
              f"{[len(r['cone_movements']) for r in rec]} passes")
        check([row['hessian'] for row in rec[1]['history']][0] == 'exact',
              f"level 1 hessian {rec[1]['history'][0]['hessian']!r}")

    if arguments.backend != 'ragged':
        return finish()

    print('\n--- display table: fit_rank_continuation(newton_verbose=True), one level, ragged (first lines)')
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        _, rec = tpf.fit_rank_continuation(sample_tr, train.data, sample_va, val.data, JET_ORDER, w_order, x0,
                                           levels=(2,), max_newton=2, newton_verbose=True, verbose=False)
    lines = buf.getvalue().splitlines()
    print('\n'.join('    | ' + s for s in lines[:14]))
    check(len(lines) > 3 and 'diagnostics' in rec[0] and len(rec[0]['diagnostics']) > 0,
          f"display printed {len(lines)} lines; record carries diagnostics ({len(rec[0].get('diagnostics', ()))} rows)")

    print('\n--- jet order 0: a direct _newton_fit at J = 0 (slot 0 of the data), ragged')
    data0 = [z[:1] for z in train.data]
    X, st = tpf._newton_fit(x0.resize(x0.shape, (2,) * (DEGREE + 1), (1,) + (2,) * DEGREE + (1,)), sample_tr, data0,
                            0, w_block[:, :1], 'ragged', max_newton=5)
    check(st['losses'][-1] < st['losses'][0] and st['history'][0]['g0_reference'] == 'zero',
          f"loss {st['losses'][0]:.3e} -> {st['losses'][-1]:.3e} in {st['newton_steps']} steps")

    print('\n--- a stochastic optimizer with a draw: mc_sgd, the default draw and one of our own')
    import t3toolbox.manifold as t3m
    import t3toolbox.optimizers as topt
    from t3toolbox.fitting import ProbeBatch, affine_jet, prepare_probe_derivative_data
    y, block, _ = prepare_probe_derivative_data((JET_ORDER,), train.data)
    batch = ProbeBatch((JET_ORDER,), affine_jet(*sample_tr), y, block_weight=block)
    X0 = x0.resize(x0.shape, (3,) * (DEGREE + 1), (1,) + (3,) * DEGREE + (1,))
    n = batch.n_measurements
    draw = lambda rng: (batch.take(rng.choice(n, 40, replace=False)), n / 40)
    runs = [topt.mc_sgd(t3m.MANIFOLD, batch, X0, np.random.default_rng(0), 40, max_iter=50, check_every=10, **kw)[1]['losses']
            for kw in ({}, dict(draw=draw))]
    check(runs[0] == runs[1] and runs[0][-1] < runs[0][0], f"loss {runs[0][0]:.3e} -> {runs[0][-1]:.3e}, the same with both")
    return finish()


def finish():
    print(f"\n{'ALL CHECKS PASSED' if not FAILURES else f'{len(FAILURES)} CHECK(S) FAILED'}")
    return 1 if FAILURES else 0


if __name__ == '__main__':
    sys.exit(main())
