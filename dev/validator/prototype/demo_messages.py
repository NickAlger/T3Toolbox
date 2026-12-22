"""PROTOTYPE demo: the refusals, as a user would read them."""
import sys
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from shapespec import match_shapes, Struct
from t3toolbox.backend.t3_constructors import t3_corewise_randn
from t3toolbox.backend.fv_conversions import t3_orthogonal_representations

T3 = Struct(tucker_cores='len=d, elm_shape=C+(ni,Ni)', tt_cores='len=d, elm_shape=C+(ri,ni,r(i+1))')
FRAME = Struct(D='len=d, elm_shape=C+(nDi,Ni)', U='len=d, elm_shape=C+(rLi,nUi,rR(i+1))',
               L='len=d, elm_shape=C+(rLi,nDi,rL(i+1))', R='len=d, elm_shape=C+(rRi,nDi,rR(i+1))')
VARIATIONS = Struct(V='len=d, elm_shape=K+C+(nUi,Ni)', H='len=d, elm_shape=K+C+(rLi,nDi,rR(i+1))')
WW = 'len=d, elm_shape=F_in_i+W+(Ni,)'

def show(label, f):
    try:
        f(); print('### %s\nok\n' % label)
    except (TypeError, ValueError) as e:
        print('### %s\n%s: %s\n' % (label, type(e).__name__, e))

np.random.seed(0)
x = t3_corewise_randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
ww = [np.random.randn(7, N) for N in (4, 5, 6)]
frame, variations = t3_orthogonal_representations(x)
probe = lambda x, ww: match_shapes('t3_probe', x=(x, T3), ww=(ww, WW), given={'len_F_in': 0})
show('a mode size', lambda: probe(x, ww[:2] + [np.zeros((7, 9))]))
show('a bond', lambda: probe((x[0], (x[1][0], x[1][1][:, :, :1], x[1][2])), ww))
show('the core tuples swapped', lambda: probe((x[1], x[0]), ww))
show('frame and variations exchanged', lambda: match_shapes('tv_to_dense', frame=(variations, FRAME), variations=(frame, VARIATIONS)))
show('the frame stores out of order (U and L)', lambda: match_shapes('tv_to_dense', frame=((frame[0], frame[2], frame[1], frame[3]), FRAME), variations=(variations, VARIATIONS)))
show('ww one short', lambda: probe(x, ww[:2]))
