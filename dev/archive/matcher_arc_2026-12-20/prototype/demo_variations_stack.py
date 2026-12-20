"""PROTOTYPE demo: a variations object alone does not know where its stack splits into K and C."""
import sys
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from shapespec import match_shapes, Struct

VARIATIONS = Struct(V='len=d, elm_shape=K+C+(nUi,Ni)', H='len=d, elm_shape=K+C+(rLi,nDi,rR(i+1))')
FRAME = Struct(D='len=d, elm_shape=C+(nDi,Ni)', U='len=d, elm_shape=C+(rLi,nUi,rR(i+1))',
               L='len=d, elm_shape=C+(rLi,nDi,rL(i+1))', R='len=d, elm_shape=C+(rRi,nDi,rR(i+1))')

def show(label, f):
    try:
        print('%-46s -> %r' % (label, f()))
    except (TypeError, ValueError) as e:
        print('%-46s -> %s: %s' % (label, type(e).__name__, str(e)[:230]))

N, nU, nD, r = (4, 5, 6), (2, 3, 2), (2, 2, 2), (1, 2, 2, 1)
def variations(*S):
    return ([np.ones(S + (nU[i], N[i])) for i in range(3)], [np.ones(S + (r[i], nD[i], r[i + 1])) for i in range(3)])
def frame(*C):
    return ([np.ones(C + (nD[i], N[i])) for i in range(3)], [np.ones(C + (r[i], nU[i], r[i + 1])) for i in range(3)],
            [np.ones(C + (r[i], nD[i], r[i + 1])) for i in range(3)], [np.ones(C + (r[i], nD[i], r[i + 1])) for i in range(3)])

print('--- alone: the same contract; the stack is checked as one block, the split is not read')
s = match_shapes('T3Variations', variations=(variations(7, 2), VARIATIONS))
show('alone, stack (7, 2)', lambda: s)
show('   ask for the whole stack', lambda: s['K+C'])
show('   ask for K', lambda: s.K)
bad = variations(7, 2); bad[1][1] = np.ones((7, 3, 2, 2, 2))
show('alone, one core with another stack', lambda: match_shapes('T3Variations', variations=(bad, VARIATIONS)))
show('alone, the split given', lambda: match_shapes('f', variations=(variations(7, 2), VARIATIONS), given={'len_C': 1}))
print('--- with a frame: the same contract, and now the split is determined')
show('paired with a frame of C = (2,)', lambda: match_shapes('T3Tangent', frame=(frame(2), FRAME), variations=(variations(7, 2), VARIATIONS)))
show('paired with a frame of C = (3,)', lambda: match_shapes('T3Tangent', frame=(frame(3), FRAME), variations=(variations(7, 2), VARIATIONS)))
