"""The kernel of the map from coordinates at an orthonormal frame to tensors, against the gauge directions.

Gauge directions, by construction in the kernel:
  at an inner bond k, for a matrix A (rL_k x rR_k):       H_{k-1} += L_{k-1} A,   H_k -= A R_k
  at the Tucker edge of mode i, for a matrix B (nU_i x nD_i):   V_i += B D_i,   H_i -= U_i with B on its Tucker edge
The check: they are in the kernel, they are independent, and there are as many as the kernel has dimensions. So
  dim span = (number of coordinates) - sum_i nU_i nD_i - sum_{k=1}^{d-1} rL_k rR_k."""
import sys
import numpy as np
sys.path.insert(0, 'tests')
import t3toolbox.uniform as ut3
import _uniform_reference as ref
from dimension_experiment import any_frames


def blocks_of(frame, masks):
    D, U, L, R = ref.frame_blocks(frame, masks)
    return D, U, L, R


def tensor(D, U, L, R, V, H):
    T = 0.0
    for j in range(len(D)):
        T = T + ref.chain(D[:j] + [V[j]] + D[j + 1:], L[:j] + [U[j]] + R[j + 1:]) + ref.chain(D, L[:j] + [H[j]] + R[j + 1:])
    return T


def zero(D, U, L, R):
    d = len(D)
    return [np.zeros((U[i].shape[1], D[i].shape[1])) for i in range(d)], [np.zeros((L[i].shape[0], D[i].shape[0], R[i].shape[2])) for i in range(d)]


def gauge_directions(D, U, L, R):
    d = len(D)
    for k in range(1, d):
        for index in np.ndindex(L[k].shape[0], R[k - 1].shape[2]):          # rL_k x rR_k
            A = np.zeros((L[k].shape[0], R[k - 1].shape[2])); A[index] = 1.0
            V, H = zero(D, U, L, R)
            H[k - 1] += np.einsum('anb,bc->anc', L[k - 1], A)
            H[k] -= np.einsum('ab,bnc->anc', A, R[k])
            yield V, H
    for i in range(d):
        for index in np.ndindex(U[i].shape[1], D[i].shape[0]):               # nU_i x nD_i
            B = np.zeros((U[i].shape[1], D[i].shape[0])); B[index] = 1.0
            V, H = zero(D, U, L, R)
            V[i] += B @ D[i]
            H[i] -= np.einsum('amb,mn->anb', U[i], B)
            yield V, H


if __name__ == '__main__':
    rng = np.random.default_rng(1)
    ok = 0
    frames = any_frames(rng, None, True, 40) + any_frames(rng, (1, 1), True, 40)
    for frame, masks in frames:
        D, U, L, R = blocks_of(frame, masks)
        d = len(D)
        V0, H0 = zero(D, U, L, R)
        n_coordinates = sum(A.size for A in V0 + H0)
        columns = []
        for which, arrays in enumerate((V0, H0)):
            for i in range(d):
                for index in np.ndindex(*arrays[i].shape):
                    V, H = zero(D, U, L, R)
                    (V, H)[which][i][index] = 1.0
                    columns.append(tensor(D, U, L, R, V, H).ravel())
        s = np.linalg.svd(np.stack(columns, axis=1), compute_uv=False)
        dim_span = int(np.sum(s > 1e-9 * s[0]))
        gauge = list(gauge_directions(D, U, L, R))
        in_kernel = max(np.abs(tensor(D, U, L, R, V, H)).max() for V, H in gauge) < 1e-12 if gauge else True
        G = np.stack([np.concatenate([A.ravel() for A in V + H]) for V, H in gauge], axis=1) if gauge else np.zeros((n_coordinates, 0))
        independent = np.linalg.matrix_rank(G) == G.shape[1]
        formula = n_coordinates - sum(U[i].shape[1] * D[i].shape[0] for i in range(d)) - sum(L[k].shape[0] * R[k - 1].shape[2] for k in range(1, d))
        ok += in_kernel and independent and G.shape[1] == n_coordinates - dim_span and formula == dim_span
    print('%d orthonormal frames with ranks drawn freely: at %d the gauge directions are in the kernel, independent, and as many as its dimension' % (len(frames), ok))
