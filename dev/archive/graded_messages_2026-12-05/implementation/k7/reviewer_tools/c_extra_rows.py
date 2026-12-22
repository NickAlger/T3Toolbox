"""Candidate frontend rows NOT in the registry, run with the registry's own harness (clean vs junk)."""
import sys, traceback, numpy as np, dataclasses
sys.path.insert(0, sys.argv[1] + '/tests')
import test_junk_coverage as J, unittest
import t3toolbox.fitting as fitting, t3toolbox.uniform_manifold as um, t3toolbox.optimizers as fopt
from t3toolbox.backend.fitting import LeastSquaresOracle
F = 'finite'
def exact(e):
    return fitting.local_model(um.UNIFORM_MANIFOLD, LeastSquaresOracle(), e.fbatch, e.ux, hessian='exact')
def trial_exact(e):
    m, p = J._trial(e); return exact(e), dataclasses.replace(p, frame=exact(e).frame) if False else p
def junk_frame(e):
    m = J._model(e); fr = m.frame
    st = [J.dirty(np.array(a, copy=True), r, np.random.default_rng(9), e.cores) for a, r in zip(fr.data[:4], e.real['frame'])] if e.cores else [np.array(a, copy=True) for a in fr.data[:4]]
    return dataclasses.replace(fr, down_tucker_supercore=st[0], up_tt_supercore=st[1], left_tt_supercore=st[2], right_tt_supercore=st[3])
ROWS = {
 'LocalModel.hessian (GN, trial)': J.case(lambda e: (lambda m, p: m.hessian(p))(*J._trial(e)), 'tangent', cores=F),
 'LocalModel.gn_quadratic (trial)': J.case(lambda e: (lambda m, p: m.gn_quadratic(p))(*J._trial(e)), cores=F),
 'LocalModel.evaluate (trial)': J.case(lambda e: (lambda m, p: m.evaluate(p))(*J._trial(e)), cores=F),
 'LocalModel.hessian (exact, trial)': J.case(lambda e: (lambda p: exact(e).hessian(p))(J._trial(e)[1]), 'tangent', cores=F),
 'LocalModel.curvature_hessian (trial)': J.case(lambda e: (lambda p: exact(e).curvature_hessian(p))(J._trial(e)[1]), 'tangent', cores=F),
 'LocalModel.curvature_quadratic (trial)': J.case(lambda e: (lambda p: exact(e).curvature_quadratic(p))(J._trial(e)[1]), cores=F),
 'local_model(frame=user frame)': J.case(lambda e: fitting.local_model(um.UNIFORM_MANIFOLD, LeastSquaresOracle(), e.fbatch, e.ux, frame=junk_frame(e)).gradient, 'tangent', cores=F),
 'newton_cg(start_frame=user frame)': J.case(lambda e: fopt.newton_cg(um.UNIFORM_MANIFOLD, LeastSquaresOracle(), e.fbatch, e.ux, max_newton=2, start_frame=junk_frame(e))[0].data[:2], 'point', cores=F),
 'UNIFORM_MANIFOLD.project (tangent)': J.case(lambda e: um.UNIFORM_MANIFOLD.project(e.ut), 'tangent', cores=F),
 'UNIFORM_MANIFOLD.retract (tangent)': J.case(lambda e: um.UNIFORM_MANIFOLD.retract(e.ut).data[:2], 'point', cores=F),
 'UNIFORM_MANIFOLD.norm (tangent)': J.case(lambda e: um.UNIFORM_MANIFOLD.norm(e.ut), cores=F),
 'UNIFORM_MANIFOLD.inner (tangent)': J.case(lambda e: um.UNIFORM_MANIFOLD.inner(e.ut, e.ut), cores=F),
 'UNIFORM_COREWISE.retract (tangent)': J.case(lambda e: um.UNIFORM_COREWISE.retract(e.ut).data[:2], 'point', cores=F),
 'UNIFORM_MANIFOLD.frame (point)': J.case(lambda e: um.UNIFORM_MANIFOLD.frame(e.ux).data[:4], None, cores=F),
 'LeastSquaresBatch.take': J.case(lambda e: e.fbatch.take(np.array([0, 2, 4])).y, 'pv', cores=F),
 'LeastSquaresBatch.unpack': J.case(lambda e: e.fbatch.unpack().y, None, cores=F),
 'UT3Tangent.to_ut3': J.case(lambda e: e.ut.to_ut3().data[:2], None, cores=F),
 'UniformTuckerTensorTrain.norm': J.case(lambda e: e.ux.norm(), None, cores=F),
 'UniformTuckerTensorTrain.to_dense': J.case(lambda e: e.ux.to_dense(), None, cores=F),
 'mc_sgd COREWISE': J.case(lambda e: J._frontend_opt(e, fopt.mc_sgd, um.UNIFORM_COREWISE, rng=np.random.default_rng(1), batch_size=3, max_iter=2), 'point', cores=F),
 'adam MANIFOLD': J.case(lambda e: J._frontend_opt(e, fopt.adam, um.UNIFORM_MANIFOLD, rng=np.random.default_rng(1), batch_size=3, max_iter=2), 'point', cores=F),
}
t = unittest.TestCase()
for name, row in ROWS.items():
    try:
        J.run_case(t, name, row); print('HOLDS ', name)
    except Exception as x:
        print('FAILS ', name, '|', type(x).__name__, str(x).splitlines()[0][:150])
