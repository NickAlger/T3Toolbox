"""Frontend (validating dataclasses) vs the same mistakes on raw backend tuples.
Run: PYTHONPATH=/home/nick/repos/T3Toolbox /home/nick/miniconda3/envs/t3toolbox/bin/python dev/validator/experiments/exp_frontend.py"""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from harness import run, dump
import t3toolbox.tucker_tensor_train as T
import t3toolbox.frame_variations_format as F
import t3toolbox.manifold as M
np.random.seed(0)
x = T.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
w = [np.random.randn(3, n) for n in (4, 5, 6)]
run('frontend', 'x.probe(ww) baseline', lambda: x.probe(w), 'x')
run('frontend', 'construct TuckerTensorTrain from swapped (tt, tucker)', lambda: T.TuckerTensorTrain(x.tt_cores, x.tucker_cores), r'tucker|tt_cores|Inconsistent')
run('frontend', 'construct with tt_cores[1] leading rank 3 != 2', lambda: T.TuckerTensorTrain(x.tucker_cores, (x.tt_cores[0], np.ones((3, 3, 2)), x.tt_cores[2])), r'rank|tt_cores|Inconsistent')
run('frontend', 'construct with 2 tucker cores, 3 tt cores', lambda: T.TuckerTensorTrain(x.tucker_cores[:2], x.tt_cores), r'tucker_cores|tt_cores|Inconsistent')
run('frontend', 'x.probe with 2 input vectors', lambda: x.probe(w[:2]), r'\bww\b|vectors|input')
run('frontend', 'x.probe with ww[1] width 7', lambda: x.probe([w[0], np.random.randn(3, 7), w[2]]), r'\bww\b|ww\[1\]|vectors|input')
run('frontend', 'x + y with y of other mode sizes', lambda: x + T.TuckerTensorTrain.randn((4, 5, 7), (2, 3, 2), (1, 2, 2, 1)), r'shape|mode|\bx\b|\by\b|other')
run('frontend', 'x + y with d=2', lambda: x + T.TuckerTensorTrain.randn((4, 5), (2, 3), (1, 2, 1)), r'shape|mode|\bd\b|other')
xs3 = T.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=(3,))
xs2 = T.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,))
run('frontend', 'x(C=(3,)) + y(C=(2,))', lambda: xs3 + xs2, r'stack|other')
if __name__ == '__main__': dump()
