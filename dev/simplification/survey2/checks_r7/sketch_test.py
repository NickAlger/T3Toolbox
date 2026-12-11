import numpy as np
exec(open('sketch_ut3svd.py').read())
import t3toolbox.backend.algebra.ut3_svd as usvd
import t3toolbox.backend.algebra.ut3_conversions as uc
import t3toolbox.backend.algebra.ut3_operations as uops
import t3toolbox.backend.algebra.t3_constructors as t3k
import t3toolbox.backend.algebra.t3_operations as t3o
import t3toolbox.backend.algebra.tt_operations as tto

def point(shape, tk_r, tt_r, tk_R, tt_R, n, r, seed):
    np.random.seed(seed)
    x = t3k.t3_corewise_randn(shape, tk_r, tt_r)
    B = t3o.tucker_change_core_shapes(x[0], shape, tk_R)
    G = tto.tt_change_core_shapes(x[1], tk_R, tt_R)
    return uc.t3_to_ut3((B, G), n=n, r=r)

def compare(label, data, **kw):
    a, ska, sta = usvd.ut3svd(data, **kw)
    b, skb, stb = ut3svd_sketch(data, **kw)
    same_masks = all(np.array_equal(p, q) for p, q in zip(a[3], b[3]))
    dense = np.max(np.abs(uc.ut3_to_dense(a) - uc.ut3_to_dense(b)))
    res = float(np.max(uo.ut3_orthogonality_residual(b, 'left')))
    spec = max(np.max(np.abs(ska * a[3][0] - skb * b[3][0])), np.max(np.abs(sta * a[3][1] - stb * b[3][1])))
    print('%-34s masks equal %s | dense diff %.1e | sketch left-orth residual %.1e | spectra diff %.1e'
          % (label, same_masks, dense, res, spec))

import t3toolbox.backend.algebra.ut3_orthogonalization as uo
deg = point((5, 6, 7, 4), (2, 3, 2, 2), (1, 2, 2, 2, 1), (3, 4, 3, 3), (1, 3, 3, 3, 1), 6, 5, 0)
compare('degenerate, no caps', deg)
compare('degenerate, caps 2/2', deg, max_tucker_ranks=2, max_tt_ranks=2)
full = point((5, 6, 7, 4), (3, 4, 3, 3), (2, 3, 3, 3, 2), (3, 4, 3, 3), (2, 3, 3, 3, 2), 5, 4, 1)   # tails 2
compare('full rank with tails, caps (3,2,..)', full, max_tucker_ranks=(3, 2, 3, 2), max_tt_ranks=(None, 2, 3, 2, None))
p1 = point((5, 6, 7), (2, 3, 2), (1, 2, 2, 1), (3, 4, 3), (1, 3, 3, 1), 5, 4, 2)
p2 = point((5, 6, 7), (3, 2, 3), (1, 3, 2, 1), (3, 2, 3), (1, 3, 2, 1), 5, 4, 3)
st = uops.ut3_stack((p1, p2))
compare('stack of two, varying ranks', st)
compare('stack, per-element caps', st, max_tucker_ranks=np.array([[2, 3], [2, 2], [3, 1]]))
y, _, _ = usvd.ut3svd(deg)
yr = uops.ut3_reverse(y)
compare('assume_orthogonal (reversed output)', yr, assume_orthogonal=True)
