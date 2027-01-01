"""A fit at raised ranks that never leaves its starting point: the negative gradient goes uphill once the step is retracted.

The old point has rank 1, so at ranks 2 its second singular values are zero, and the retraction cuts a part of first order off every step. Printed for some random starts: how the
loss changes along the negative gradient, over what the gradient predicts (-1 is as predicted, positive is uphill), and how Newton with the exact Hessian ends.

    PYTHONPATH=$PWD:$PWD/tests python dev/units/augmented_frames/stuck_start.py        (about 15 seconds)"""
import numpy as np

import test_rank_continuation as problem
import t3toolbox.fitting as fitting
import t3toolbox.optimizers as optimizers
import t3toolbox.uniform as ut3

M, n, r = ut3.MANIFOLD, (2,) * 4, (1, 2, 2, 2, 1)
a = problem.tensor(seed=0)
batch = problem.data(a, 1200, 'apply')
x, masks = problem.zero()
x, masks = optimizers.newton_cg(M, batch, (x.widened(n=4, r=4), masks.widened(n=4, r=4)), max_newton=30, gtol_rel=1e-8, hessian='exact')[0]       # the fit at ranks 1


def loss(y, y_masks):
    return float(fitting.local_model(M, batch, (y, y_masks)).backend.f)


for name, options in [('random, seed %d' % seed, dict(max_passes=0, seed=seed)) for seed in range(6)] + [('aligned', {})]:
    p, p_masks = start = fitting.augmented_start(M, batch, (x, masks), n, r, **options)[0]
    point = ut3.base_point_to_ut3(*start)
    model = fitting.local_model(M, batch, point, base_point=start)
    g = model.gradient[0] if isinstance(model.gradient, tuple) else model.gradient
    v = M.riesz(g, p_masks)
    size = float(M.norm(v, p_masks))
    ratios = [(loss(*M.retract(p, (-step / size) * v, p_masks)) - loss(*point)) / (step * size) for step in (1e-2, 1e-3, 1e-4)]
    _, stats = optimizers.newton_cg(M, batch, point, start_base_point=start, max_newton=30, gtol_rel=1e-6, hessian='exact')
    print('%-15s |g| %.3f   change over prediction, steps 1e-2, 1e-3, 1e-4: %s   Newton: %s after %d, loss %.1e' % (
        name, size, ' '.join('%+.2f' % q for q in ratios), stats['stop_reason'], len(stats['history']), stats['losses'][-1]))
