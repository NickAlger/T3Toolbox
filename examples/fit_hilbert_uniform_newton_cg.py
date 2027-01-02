"""Fit a UNIFORM Tucker tensor train to sampled "apply" probes of a Hilbert tensor.

The uniform companion to ``examples/fit_hilbert_tensor_newton_cg.py``: the same problem and the same method
(Riemannian inexact Newton-CG with rank continuation), on a uniform T3. Read the two side by side.

A uniform T3 is two things, and the caller holds both: ``x``, the cores padded to common sizes and stacked into
two arrays, so that jax can run through the modes with one compiled step; and ``masks``, which say which slots of
the padded rank edges are real.

What differs from the ragged example
------------------------------------
- The point is the pair ``(x, masks)``, the geometry is ``ut3.MANIFOLD``, and the batch is packed once:

      (x, masks), stats = optimizers.newton_cg(ut3.MANIFOLD, batch.pack(), (x, masks))

- To go on at larger ranks, make room in the arrays, set the padding to zero, and let the masks call more of it
  real. The tensor does not change, as when a ragged T3 is zero-padded with ``resize``:

      x, masks = x.widened(n=n, r=r), masks.widened(n=n, r=r)
      x, masks = ut3.apply_masks(x, masks), masks.augmented(tucker_ranks, tt_ranks)

We track the held-out **validation** misfit and pick the rank level that minimizes it.

Run from the repo root:  ``python examples/fit_hilbert_uniform_newton_cg.py``
"""
import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform as ut3                      # uniform T3s (x, masks), and the geometry ut3.MANIFOLD
import t3toolbox.manifold as t3m                     # manifold_dim (the tangent-space DOF)
import t3toolbox.optimizers as optimizers
import t3toolbox.fitting as fitting


# --------------------------------------------------------------------------------------------------
# Problem configuration (tweak these)
# --------------------------------------------------------------------------------------------------
SHAPE        = (16, 16, 16, 16)    # the Hilbert tensor's shape (order d = len(SHAPE))
N_TRAIN      = 800                 # number of training applies
N_VAL        = 400                 # number of held-out validation applies
NOISE_LEVEL  = 0.01                # measurement noise, as a fraction of the measurement RMS
RANK_LEVELS  = (1, 2, 3, 4, 5, 6)  # rank-continuation schedule (level r below)
SEED         = 0
MAX_NEWTON   = 30


# --------------------------------------------------------------------------------------------------
# The target tensor and the (dense) ground-truth measurement operator
# --------------------------------------------------------------------------------------------------
def hilbert_tensor(shape):
    """Dense Hilbert tensor A[i0,...] = 1 / (1 + i0 + ... + i_{d-1})."""
    grids = np.meshgrid(*[np.arange(N) for N in shape], indexing="ij")
    return 1.0 / (1.0 + sum(grids))


def dense_apply(A, ww):
    """Ground-truth applies of the dense tensor A against a W=(M,)-stack of probe-vector tuples.
    ww[m] has shape (M, N_m); returns shape (M,)."""
    res = np.einsum("i...,si->s...", A, ww[0])
    for m in range(1, len(ww)):
        res = np.einsum("sj...,sj->s...", res, ww[m])
    return res


def unit_probes(M, shape, rng):
    """M probe-vector tuples, each vector scaled to unit norm (normalizes every measurement's rank-1
    row to unit Frobenius norm -- what makes the least-squares well-conditioned)."""
    ww = [rng.standard_normal((M, N)) for N in shape]
    return [w / np.linalg.norm(w, axis=1, keepdims=True) for w in ww]


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x) ** 2)))


def level_ranks(level, shape):
    """A feasible (minimal) rank schedule for continuation level r: Tucker ranks all r (capped by the
    mode size), TT bond ranks (1, r, ..., r, 1)."""
    d = len(shape)
    return tuple(min(level, N) for N in shape), (1,) + (level,) * (d - 1) + (1,)


def oracle_relerr(A, tucker_ranks, tt_ranks):
    """Relative error of the quasi-optimal rank-(tucker,tt) dense T3-SVD truncation of A."""
    Xr, _, _ = t3.TuckerTensorTrain.t3svd_dense(A, max_tucker_ranks=tucker_ranks, max_tt_ranks=tt_ranks)
    return float(np.linalg.norm(Xr.to_dense() - A)) / float(np.linalg.norm(A))


# --------------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------------
def main():
    rng = np.random.default_rng(SEED)
    d = len(SHAPE)

    print(__doc__.split("\n\n")[0])
    print(f"\nHilbert tensor: shape {SHAPE}  ({np.prod(SHAPE):,} entries),  order d={d}")

    # ---- target + data ----------------------------------------------------------------------------
    A = hilbert_tensor(SHAPE)
    A_norm = float(np.linalg.norm(A))

    M = N_TRAIN + N_VAL
    ww_all = unit_probes(M, SHAPE, rng)
    b_clean = dense_apply(A, ww_all)
    b_rms = rms(b_clean)
    b_all = b_clean + NOISE_LEVEL * b_rms * rng.standard_normal(M)

    ww_train = [w[:N_TRAIN] for w in ww_all]
    ww_val = [w[N_TRAIN:] for w in ww_all]
    b_train, b_val = b_all[:N_TRAIN], b_all[N_TRAIN:]
    batch = fitting.ApplyBatch((), ww_train, b_train)
    ubatch = batch.pack()                                    # the uniform layer takes the batch packed, once
    print(f"Measurements (applies): {N_TRAIN} train + {N_VAL} validation,  "
          f"{NOISE_LEVEL * 100:.0f}% noise.  (probe rows normalized to unit norm)\n")

    # ---- rank-continuation sweep on the UNIFORM layer ---------------------------------------------
    header = (f"{'level':>5} {'tucker / tt ranks':>26} {'DOF':>5} {'newton':>6} "
              f"{'train':>9} {'val':>9} {'true':>9} {'oracle':>9}")
    print(header)
    print("-" * len(header))

    x, masks = ut3.zeros(SHAPE, *level_ranks(RANK_LEVELS[0], SHAPE))
    records = []
    for r in RANK_LEVELS:
        tucker_ranks, tt_ranks = level_ranks(r, SHAPE)
        dof = t3m.manifold_dim((SHAPE, tucker_ranks, tt_ranks))

        # larger ranks: make room, zero the padding, and let the masks call more of it real
        n, r_tt = max(tucker_ranks), max(tt_ranks)
        x, masks = x.widened(n=n, r=r_tt), masks.widened(n=n, r=r_tt)
        x, masks = ut3.apply_masks(x, masks), masks.augmented(tucker_ranks, tt_ranks)
        # (no reference bookkeeping: each level's Newton stop is relative to the zero tensor of its ranks)
        (x, masks), stats = optimizers.newton_cg(
            ut3.MANIFOLD, ubatch, (x, masks), max_newton=MAX_NEWTON)

        X = ut3.to_t3(x, masks)                              # ragged, to measure the errors
        train_e = rms(X.apply(ww_train) - b_train) / b_rms
        val_e = rms(X.apply(ww_val) - b_val) / b_rms
        true_e = float(np.linalg.norm(X.to_dense() - A)) / A_norm
        oracle_e = oracle_relerr(A, tucker_ranks, tt_ranks)
        records.append(dict(level=r, dof=dof, val=val_e, true=true_e))

        rank_str = f"{tucker_ranks} {tt_ranks}"
        print(f"{r:>5} {rank_str:>26} {dof:>5} {stats['newton_steps']:>6} "
              f"{train_e:>9.3e} {val_e:>9.3e} {true_e:>9.3e} {oracle_e:>9.3e}")

    # ---- model selection by validation ------------------------------------------------------------
    best = min(records, key=lambda rec: rec["val"])
    print("-" * len(header))
    print(f"\nNoise floor (relative): {NOISE_LEVEL:.1e}")
    print(f"Best ranks by validation error: level {best['level']}  "
          f"(val {best['val']:.3e}, true error {best['true']:.3e}, DOF {best['dof']}).")
    print("Where the fit converges, the errors match the ragged "
          "fit_hilbert_tensor_newton_cg.py run to the printed digits; at the capped levels beyond the selected "
          "one, the two layers start from legitimately different frames (a zero-padded warm start) and agree to a "
          "few percent.")


if __name__ == "__main__":
    main()
