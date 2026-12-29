"""The same check in the ragged layer: T3Frame.tangent_space_dimension against the span of the dense tensors of all unit coordinates."""
import numpy as np
import t3toolbox.tangent_vectors as tv
import t3toolbox.tucker_tensor_train as t3

def orthonormal(block, axis):
    """Random numbers made orthonormal over the other axes: the axis given indexes the orthonormal vectors."""
    M = np.moveaxis(block, axis, -1)
    Q, _ = np.linalg.qr(M.reshape(-1, M.shape[-1]))
    return np.moveaxis(Q.reshape(M.shape), -1, axis)

def frame(rng, shape, down, up, left, right):
    d = len(shape)
    D = tuple(orthonormal(rng.standard_normal((down[i], shape[i])).T, 1).T for i in range(d))
    U = tuple(orthonormal(rng.standard_normal((left[i], up[i], right[i + 1])), 1) for i in range(d))
    L = tuple(orthonormal(rng.standard_normal((left[i], down[i], left[i + 1])), 2) for i in range(d))
    R = tuple(orthonormal(rng.standard_normal((right[i], down[i], right[i + 1])), 0) for i in range(d))
    return tv.T3Frame(D, U, L, R)

def span(f):
    V_shapes = [(f.up_ranks[i], f.shape[i]) for i in range(f.d)]
    H_shapes = [(f.left_ranks[i], f.down_ranks[i], f.right_ranks[i + 1]) for i in range(f.d)]
    columns = []
    for which, shapes in enumerate((V_shapes, H_shapes)):
        for i, shape in enumerate(shapes):
            for index in np.ndindex(*shape):
                V, H = [np.zeros(s) for s in V_shapes], [np.zeros(s) for s in H_shapes]
                (V, H)[which][i][index] = 1.0
                x = tv.T3Tangent(f, (tuple(V), tuple(H))).to_t3()
                columns.append(np.asarray(x.to_dense(left_boundary='open', right_boundary='open')).ravel())
    s = np.linalg.svd(np.stack(columns, axis=1), compute_uv=False)
    return int(np.sum(s > 1e-9 * s[0]))

rng = np.random.default_rng(0)
for shape, down, up, left, right in (((3, 4), (2, 2), (1, 2), (1, 2, 1), (1, 1, 1)), ((4, 3), (2, 2), (2, 1), (1, 1, 1), (1, 2, 1)),
                                     ((4, 5, 6), (2, 3, 2), (2, 1, 2), (1, 2, 2, 1), (1, 2, 2, 1)), ((4, 4), (3, 1), (3, 1), (2, 2, 2), (2, 2, 3))):
    f = frame(rng, shape, down, up, left, right)
    print('shape', shape, 'down', down, 'up', up, 'left', left, 'right', right, '| ragged tangent_space_dimension:', f.tangent_space_dimension(), ' span:', span(f))
