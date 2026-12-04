"""PROTOTYPE demo: the marks the census asked for."""
import sys
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from shapespec import match_shapes, Struct

def show(label, f):
    try:
        print('%-44s -> %r' % (label, f()))
    except (TypeError, ValueError) as e:
        print('%-44s -> %s: %s' % (label, type(e).__name__, e))

UT3 = Struct(tucker_supercore='shape=(d,)+C+(n,N)', tt_supercore='shape=(d,)+C+(r,n,r)')
tk, tt = np.ones((3, 2, 4, 6)), np.ones((3, 2, 5, 4, 5))
show('a uniform point', lambda: match_shapes('f', x=((tk, tt), UT3)))
show('rank masks, (d+1,)+C+(r,), HOST bool',
     lambda: match_shapes('f', x=((tk, tt), UT3), mask=(np.ones((4, 2, 5), bool), 'HOST bool, shape=(d+1,)+C+(r,)')))
show('... wrong leading axis', lambda: match_shapes('f', x=((tk, tt), UT3), mask=(np.ones((3, 2, 5), bool), 'HOST bool, shape=(d+1,)+C+(r,)')))
show('optional, None', lambda: match_shapes('f', x=((tk, tt), UT3), w=(None, 'shape=(d,)+C | None')))
show('optional, given', lambda: match_shapes('f', x=((tk, tt), UT3), w=(np.ones((3, 3)), 'shape=(d,)+C | None')))
show('not optional, None', lambda: match_shapes('f', x=((tk, tt), UT3), w=(None, 'shape=(d,)+C')))
show('anonymous group', lambda: match_shapes('f', packed=(np.ones((3, 7, 2, 6)), 'shape=(d,)+...+(N,)')))
show('broadcast: rcond to C+(1,)', lambda: match_shapes('f', A=(np.ones((2, 3, 5, 4)), 'C+(m,n)'), rcond=(np.ones((3, 1)), 'C+(1,), broadcast')))
show('broadcast: a scalar', lambda: match_shapes('f', A=(np.ones((2, 3, 5, 4)), 'C+(m,n)'), rcond=(1e-3, 'C+(1,), broadcast')))
show('broadcast: wrong', lambda: match_shapes('f', A=(np.ones((2, 3, 5, 4)), 'C+(m,n)'), rcond=(np.ones((2, 1)), 'C+(1,), broadcast')))
Z = {'probe': 'len=d, elm_shape=F+W+K+C+(Ni,)', 'apply': 'shape=F+W+K+C', 'entries': 'shape=W+K+C'}
for kind, r in (('probe', [np.ones((7, 4)), np.ones((7, 5))]), ('apply', np.ones((7,))), ('entries', np.ones((7,)))):
    show('of the type of z, %s' % kind, lambda: match_shapes('f', r=(r, Z[kind]), given={'F': (), 'K': (), 'C': ()}))

print('--- *C: a stack that numpy-broadcasts with the frame stack (tv_to_dense, tv_retract accept this today)')
FRAME_D = 'len=d, elm_shape=C+(nDi,Ni)'
LOOSE_V = 'len=d, elm_shape=*C+(nUi,Ni)'
D = lambda *C: [np.ones(C + (2, N)) for N in (4, 5)]
show('variations K+C = (4,3), frame C = (3,)', lambda: match_shapes('f', D=(D(3), FRAME_D), V=(D(4, 3), LOOSE_V)))
show('variations unstacked, frame C = (3,)', lambda: match_shapes('f', D=(D(3), FRAME_D), V=(D(), LOOSE_V)))
show('variations (1,), frame C = (3,)', lambda: match_shapes('f', D=(D(3), FRAME_D), V=(D(1), LOOSE_V)))
show('variations (2,), frame C = (3,)', lambda: match_shapes('f', D=(D(3), FRAME_D), V=(D(2), LOOSE_V)))
show('weights: len=d+1 against d', lambda: match_shapes('f', D=(D(3), FRAME_D), tt_w=([np.ones((3, 2))] * 2, 'len=d+1, elm_shape=C+(_,)')))

print('--- len=d alone: a sequence of non-arrays')
show('ranks, len=d+1', lambda: match_shapes('f', D=(D(3), FRAME_D), tt_ranks=((1, 2, 1), 'len=d+1')))
show('ranks, too short', lambda: match_shapes('f', D=(D(3), FRAME_D), tt_ranks=((1, 2), 'len=d+1')))
