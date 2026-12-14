"""Dry port of T3Polynomial: run its main fit through this branch's interface, changing neither repository.

T3Polynomial (read-only here) calls the 2026.5.0 interface: ``newton_cg(geometry, 'probe_derivatives', (ww, pp), data,
X0, order=J, weight=...)`` inside ``t3polynomial.fitting._newton_fit``, and ``X.probe_derivatives(ww, pp, J)`` to score
each level. This script replaces those two, in its own process only, by assignment:

1. ``t3polynomial.fitting._newton_fit``: the derivative data, validation data and weight converted to Taylor form,
   a ``LeastSquaresBatch`` at jet shape ``(J,)`` on the line ``affine_jet(ww, pp)``, and the new ``newton_cg``.
2. ``TuckerTensorTrain.probe_derivatives``: ``probe_taylor_to_derivatives((J,), X.probe(affine_jet(ww, pp), (J,)))``,
   so T3Polynomial's misfits keep their derivative form.

It then runs T3Polynomial's two continuation ladders on its toy problem on each backend and checks the result against
the criterion of its own recovery test. Usage (from the T3Toolbox root):

    PYTHONPATH=$PWD <env-python> dev/dry_port_t3polynomial/dry_port.py <path to the T3Polynomial clone>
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
    import t3toolbox.tucker_tensor_train as t3
    import t3toolbox.uniform_tucker_tensor_train as ut3
    import t3toolbox.optimizers as topt
    from t3toolbox.fitting import (LeastSquaresBatch, LeastSquaresOracle, affine_jet,
                                   prepare_probe_derivative_data, probe_taylor_to_derivatives)
    import t3polynomial.fitting as tpf

    def block_weight_of(weight, d):
        """T3Polynomial's weight, chosen for derivative residuals, as a block table (d, J+1): a (J+1,) weight is one
        number per slot, the same in every mode (2026.5.0's bare-vector rule, which its weighted_misfit copies); a
        (d, J+1) weight is one number per mode and slot; None is ones (prepare_probe_derivative_data's default)."""
        if weight is None:
            return None
        w = np.asarray(weight, dtype=float)
        if w.ndim == 1:
            return np.tile(w, (d, 1))
        if w.ndim == 2:
            return w
        raise ValueError(f'weight of shape {w.shape}: T3Polynomial passes (J+1,) or (degree+1, J+1)')

    def _newton_fit(X0, sample, data, jet_order, weight, backend, sharing=None, **kwargs):
        """t3polynomial.fitting._newton_fit, on this branch's newton_cg. Its own handling is kept as it is."""
        if 'g0norm_newton' in kwargs and kwargs['g0norm_newton'] is None:
            raise ValueError("g0norm_newton=None no longer selects the warm-start reference (T3Polynomial's guard)")
        if str(kwargs.get('g0_reference')).lower() == 'warm_start':
            warnings.warn(tpf.WARM_START_REFERENCE_WARNING, UserWarning, stacklevel=2)
        else:
            kwargs.setdefault('gtol_rel', 1e-3)
        kwargs.pop('chunk_size', None)                              # gone on this branch
        val_sample, val_data = kwargs.pop('val_sample', None), kwargs.pop('val_data', None)

        order = (jet_order,)
        y, block, val_y = prepare_probe_derivative_data(
            order, data, block_weight_of(weight, len(data)), validation=val_data)
        batch = LeastSquaresBatch('probe', order, affine_jet(*sample), y, block_weight=block)
        val_batch = (None if val_data is None else
                     LeastSquaresBatch('probe', order, affine_jet(*val_sample), val_y, block_weight=block))
        oracle = LeastSquaresOracle()
        if backend == 'ragged':
            return topt.newton_cg(tpf._geometry('ragged', sharing), oracle, batch, X0, val_batch=val_batch, **kwargs)

        ux0 = ut3.UniformTuckerTensorTrain.from_t3(X0)
        if kwargs.get('padded_from') is not None:
            kwargs = dict(kwargs, padded_from=ut3.UniformTuckerTensorTrain.from_t3(kwargs['padded_from'], N=ux0.N))
        if backend == 'uniform_jax':
            ux0 = ut3.UniformTuckerTensorTrain(tpf._as_jax(ux0.tucker_supercore),
                                               tpf._as_jax(ux0.tt_supercore), ux0.shape, ux0.masks)
            kwargs = dict(kwargs, use_jit=True)
        elif backend != 'uniform':
            raise ValueError(f"backend must be 'ragged', 'uniform', or 'uniform_jax'; got {backend!r}")
        batch = batch.pack(N=ux0.N)
        val_batch = None if val_batch is None else val_batch.pack(N=ux0.N)
        Xu, stats = topt.newton_cg(tpf._geometry(backend, sharing), oracle, batch, ux0, val_batch=val_batch, **kwargs)
        Xr = Xu.to_t3()
        if backend == 'uniform_jax':
            Xr = t3.TuckerTensorTrain(tuple(np.asarray(U) for U in Xr.data[0]),
                                      tuple(np.asarray(G) for G in Xr.data[1]))
        return Xr, stats

    def probe_derivatives(self, ww, pp, jet_order):
        """2026.5.0's X.probe_derivatives: the derivatives in s of the probes along ww + s pp, slots 0..J."""
        return probe_taylor_to_derivatives((jet_order,), self.probe(affine_jet(ww, pp), order=(jet_order,)))

    tpf._newton_fit = _newton_fit
    t3.TuckerTensorTrain.probe_derivatives = probe_derivatives


# ----------------------------------------------------------------------------------------------------------------------
# The checks
# ----------------------------------------------------------------------------------------------------------------------

N, M, DEGREE, JET_ORDER = 6, 3, 4, 3            # tests/test_fitting_recovery.py's toy problem
BACKENDS = ('ragged', 'uniform', 'uniform_jax')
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
            check(r.get('start_frame') == 'padded' and 'start_movements' in r,
                  f"level {r['level']}: start_frame {r.get('start_frame')!r}, "
                  f"start_movements {len(r.get('start_movements', ()))} passes")


def run(name, fn):
    print(f'\n--- {name}')
    t0 = time.perf_counter()
    out = fn()
    print(f'    ({time.perf_counter() - t0:.1f} s)')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('t3polynomial', help='path of the T3Polynomial clone')
    sys.path.insert(0, parser.parse_args().t3polynomial)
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
        check(all(r['g0_reference'] == 'cone' and len(r['cone_movements']) > 0 for r in rec),
              f"g0_reference {[r['g0_reference'] for r in rec]}, cone_movements "
              f"{[len(r['cone_movements']) for r in rec]} passes")
        check([row['hessian'] for row in rec[1]['history']][0] == 'exact',
              f"level 1 hessian {rec[1]['history'][0]['hessian']!r}")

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

    print(f"\n{'ALL CHECKS PASSED' if not FAILURES else f'{len(FAILURES)} CHECK(S) FAILED'}")
    return 1 if FAILURES else 0


if __name__ == '__main__':
    sys.exit(main())
