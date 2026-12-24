"""How heavy-tailed is the data of the test problems?  n_eff = (sum y^2)^2 / sum y^4, the number of samples that carry the sum of squares."""
import sys
import numpy as np
import t3toolbox.tucker_tensor_train as t3
d, N, true, W = 8, 128, 16, 200000
for decay in (0.0, 2.0):
    np.random.seed(0)
    target = t3.TuckerTensorTrain.randn((N,) * d, (true,) * d, (1,) + (true,) * (d - 1) + (1,))
    if decay:
        target = t3.TuckerTensorTrain(tuple(B * (1.0 + np.arange(N)) ** (-decay) for B in target.data[0]), target.data[1])
    rng = np.random.default_rng(1000)
    ww = [w / np.linalg.norm(w, axis=1, keepdims=True) for w in (rng.standard_normal((W, N)) for _ in range(d))]
    y = np.asarray(target.apply(ww)); y2 = np.sort(y ** 2)[::-1]
    print('decay %g: |T| %.2e  n_eff/W = %.4f  kurtosis %.1f  share of sum y^2 in the largest 0.1%% / 1%% / 10%% of samples: %.2f / %.2f / %.2f  max|y|/rms %.1f' % (
        decay, float(target.norm()), y2.sum() ** 2 / (y2 ** 2).sum() / W, (y ** 4).mean() / (y ** 2).mean() ** 2,
        y2[:W // 1000].sum() / y2.sum(), y2[:W // 100].sum() / y2.sum(), y2[:W // 10].sum() / y2.sum(), np.sqrt(y2[0] / y2.mean())))
