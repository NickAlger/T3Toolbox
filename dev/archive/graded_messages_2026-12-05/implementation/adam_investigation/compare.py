"""Compare two adam_steps.py outputs: python compare.py a.npz b.npz [--short]"""
import sys, numpy as np
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
for k in a.files:
    if k.startswith('loss_'):
        continue
    if '--short' in sys.argv and not k.endswith(('_1', '_2', '_4')):
        continue
    la, lb = float(a['loss_' + k]), float(b['loss_' + k])
    print('%-20s rel(X) %.2e   loss %.10e vs %.10e (rel %.1e)' % (
        k, np.linalg.norm(a[k] - b[k]) / np.linalg.norm(a[k]), la, lb, abs(la - lb) / la))
