"""PROTOTYPE demo: the matcher in a user's own code and in a test, with no caller's name; the ruled names."""
import sys
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from shapespec import match_shapes, TuplePattern, ShapeMatch

T3 = TuplePattern(tucker_cores='len=d, elm_shape=C+(ni,Ni)', tt_cores='len=d, elm_shape=C+(ri,ni,r(i+1))')
tucker = [np.ones((2, 4)), np.ones((3, 5))]
tt = [np.ones((1, 2, 2)), np.ones((2, 3, 1))]
ww = [np.ones((7, 4)), np.ones((7, 5))]

s = match_shapes(x=((tucker, tt), T3), ww=(ww, 'len=d, elm_shape=W+(Ni,)'))        # in procedural code
print(type(s) is ShapeMatch, s.d, s.N_i, s.W)

z = [np.ones((7, 4)), np.ones((7, 5))]                                             # in a test: an output's shape
match_shapes('test_probe', z=(z, 'len=d, elm_shape=W+C+(Ni,)'), given={'d': s.d, 'W': s.W, 'C': (), 'N_i': s.N_i})
try:
    match_shapes(x=((tucker, tt), T3), ww=(ww[:1] + [np.ones((7, 6))], 'len=d, elm_shape=W+(Ni,)'))
except ValueError as e:
    print(e)
