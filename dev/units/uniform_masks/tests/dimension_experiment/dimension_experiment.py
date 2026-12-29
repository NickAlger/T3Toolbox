"""The dimension of the span of the tangent vectors at a frame, against three counts.

For a frame, every unit coordinate (one real slot of V or of H set to 1) is turned into its dense tensor, with the boundary legs open, by the
reference module of the tests. The tensors are the columns of a matrix; its singular values fall off a cliff at the dimension of the span.

Counts compared, all from the real ranks and the mode sizes:
  library    ut3.tangent_space_dimension: the manifold dimension for (down, left ranks at bonds 0..d-1 and the right rank at d), reduced to minimal
  proposal   n = min(down, up), r = min(left, right) at every bond; reduced to minimal ranks; the manifold dimension of those
  own legs   the same, but the two boundary legs taken as they stand in the tensor: left[0] and right[d]
  count      sum_i nU_i (N_i - nD_i) + sum_{i<d-1} (rL_i nD_i - rL_{i+1}) rR_{i+1} + rL_{d-1} nD_{d-1} rR_d   (derived for orthonormal frames)
  reduced    the same count, after the four ranks are reduced to what the cores can fill: nD_i <= N_i, rL_{i+1} <= rL_i nD_i (left to right),
             rR_i <= nD_i rR_{i+1} (right to left), nU_i <= rL_i rR_{i+1}. At an orthonormal frame nothing is reduced.
"""
import sys
import numpy as np
sys.path.insert(0, 'tests')
import t3toolbox.uniform as ut3
import _uniform_reference as ref
from t3toolbox.backend.algebra import ranks as rk

CLIFF = 1e-9


def frame_with_ranks(rng, shape, down, up, left, right, orthonormal):
    """A frame with these real ranks, gaps in the masks and junk in the padding. Orthonormal, or of standard normal cores."""
    masks = ut3.UT3FrameMasks(*(ref.random_masks(rng, len(k), (), max(k) + 1, np.array(k)) for k in (down, up, left, right)))
    return ref.random_frame(rng, shape, N=max(shape) + 1, masks=masks, orthonormal=orthonormal)


def span(frame, masks):
    """(the dimension of the span, the smallest singular value kept, the largest one dropped), singular values relative to the largest."""
    real = ref.coordinate_real_slots(frame.shape, frame.N, masks)
    columns = []
    for which in (0, 1):
        for index in np.argwhere(real[which]):
            pair = [np.zeros(real[0].shape), np.zeros(real[1].shape)]
            pair[which][tuple(index)] = 1.0
            columns.append(ref.dense_tangent_element(ut3.UT3TangentSupercores(frame, tuple(pair)), masks, (), 'open', 'open').ravel())
    s = np.linalg.svd(np.stack(columns, axis=1), compute_uv=False)
    s = s / s[0]
    k = int(np.sum(s > CLIFF))
    return k, s[k - 1], (s[k] if k < len(s) else 0.0), len(columns)


def counts(frame, masks):
    shape, d = frame.shape, frame.d
    down, up, left, right = (np.asarray(k).tolist() for k in (masks.down_ranks, masks.up_ranks, masks.left_ranks, masks.right_ranks))
    def manifold(n, r):
        return int(rk.compute_manifold_dim(shape, *rk.compute_minimal_ranks(shape, tuple(n), tuple(r))))
    n, r = np.minimum(down, up).tolist(), np.minimum(left, right).tolist()
    own = [left[0]] + r[1:-1] + [right[-1]]
    def count(down, up, left, right):
        return (sum(up[i] * (shape[i] - down[i]) for i in range(d)) + sum((left[i] * down[i] - left[i + 1]) * right[i + 1] for i in range(d - 1))
                + left[d - 1] * down[d - 1] * right[d])
    nD = [min(down[i], shape[i]) for i in range(d)]
    rL, rR = list(left), list(right)
    for i in range(d):
        rL[i + 1] = min(rL[i + 1], rL[i] * nD[i])
    for i in reversed(range(d)):
        rR[i] = min(rR[i], nD[i] * rR[i + 1])
    nU = [min(up[i], rL[i] * rR[i + 1]) for i in range(d)]
    return dict(library=int(ut3.tangent_space_dimension(frame, masks)), proposal=manifold(n, r), own_legs=manifold(n, own), count=count(down, up, left, right),
                reduced=count(nD, nU, rL, rR)), (down, up, left, right)


def report(title, frames, show=4):
    print('\n== %s: %d frames' % (title, len(frames)))
    agree = dict(library=0, proposal=0, own_legs=0, count=0, reduced=0)
    kept, dropped, shown = 1.0, 0.0, 0
    for frame, masks in frames:
        true, smallest_kept, largest_dropped, n_coordinates = span(frame, masks)
        c, ranks = counts(frame, masks)
        kept, dropped = min(kept, smallest_kept), max(dropped, largest_dropped)
        for name in agree:
            agree[name] += c[name] == true
        if c['proposal'] != true and shown < show:
            shown += 1
            print('   shape %s down %s up %s left %s right %s: %d coordinates, span %d | library %d, proposal %d, own legs %d, count %d, reduced %d'
                  % (frame.shape, *ranks, n_coordinates, true, c['library'], c['proposal'], c['own_legs'], c['count'], c['reduced']))
    print('   agree with the span:  library %(library)d   proposal %(proposal)d   own legs %(own_legs)d   count %(count)d   reduced %(reduced)d' % agree,
          '  of %d;   cliff: smallest kept %.1e, largest dropped %.1e' % (len(frames), kept, dropped))


def frames_of_t3s(rng, legs, minimal, how_many):
    """The frame of a random T3, made by the library, at ranks that are minimal or not."""
    out = []
    while len(out) < how_many:
        d = int(rng.integers(2, 4))
        shape = tuple(int(N) for N in rng.integers(3, 6, d))
        n = rng.integers(1, 5, d)
        r = np.concatenate([[legs[0]], rng.integers(1, 5, d - 1), [legs[1]]])
        if minimal:
            n, r = (np.array(k) for k in rk.compute_minimal_ranks(shape, tuple(n), tuple(r)))
        x, x_masks = ref.random_t3(rng, shape, n=int(n.max()) + 1, r=int(r.max()) + 1, tucker_ranks=n, tt_ranks=r)
        p, masks = ut3.orthogonal_representations(x, x_masks)
        out.append((p.frame, masks))
    return out


def any_frames(rng, legs, orthonormal, how_many):
    """Frames with ranks drawn freely. Orthonormal ones: drawn until the ranks allow orthonormal cores. Others: standard normal cores, any ranks."""
    out = []
    while len(out) < how_many:
        d = int(rng.integers(2, 4))
        shape = tuple(int(N) for N in rng.integers(3, 6, d))
        down, up = rng.integers(1, 6, d), rng.integers(1, 6, d)
        left, right = rng.integers(1, 6, d + 1), rng.integers(1, 6, d + 1)
        if legs is not None:
            left[0], right[-1] = legs
        try:
            out.append(frame_with_ranks(rng, shape, down.tolist(), up.tolist(), left.tolist(), right.tolist(), orthonormal))
        except ValueError:
            pass
    return out


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    for name, legs in (('legs of size 1', (1, 1)), ('legs of sizes 2 and 3', (2, 3))):
        report('frames of T3s with minimal ranks, ' + name, frames_of_t3s(rng, legs, True, 30))
        report('frames of T3s with ranks that are not minimal, ' + name, frames_of_t3s(rng, legs, False, 30))
        report('orthonormal frames with ranks drawn freely, ' + name, any_frames(rng, legs, True, 40))
        report('frames of standard normal cores with ranks drawn freely (not orthonormal), ' + name, any_frames(rng, legs, False, 40))
    report('the three frames of the findings', [frame_with_ranks(rng, *case, True) for case in (
        ((3, 4), [2, 2], [1, 2], [1, 2, 1], [1, 1, 1]), ((4, 3), [2, 2], [2, 1], [1, 1, 1], [1, 2, 1]), ((4, 5, 6), [2, 3, 2], [2, 1, 2], [1, 2, 2, 1], [1, 2, 2, 1]))])
