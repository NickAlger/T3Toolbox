# Design rationale: `t3svd` vs `rank_adjustment_sweep`

For someone about to change what `t3svd` returns, how `rank_adjustment_sweep` works, or how `t3m`
rounds, or who wonders why `t3svd` does not return minimal ranks. What these functions return and
how to minimize is the user page [`t3svd_minimal_ranks.md`](../t3svd_minimal_ranks.md); this page
is why they are built that way.

## The design

T3-SVD and rank minimization are two operations, and minimization is the caller's choice.

| Operation | What it does | Output gauge | Ranks |
|---|---|---|---|
| `t3svd` | orthogonalize, then one left-to-right truncating sweep (the implicit T3-SVD, Algorithm 10 of Alger et al. 2026, the T3 analogue of Oseledets' TT-SVD) | always left-orthogonal | the raw sweep ranks; under a hard cap, possibly non-minimal |
| `rank_adjustment_sweep(direction)` | one lossless sweep that re-SVDs each Tucker edge and TT bond with no cap | `'right_to_left'` → right-orthogonal, `'left_to_right'` → left-orthogonal | minimal if the input is orthogonal in the opposite direction; otherwise a partial reduction |
| `t3m` | rounds through `t3svd` | as `t3svd` | within the max ranks, not re-minimized |

So `t3svd` runs the minimum number of sweeps and has one predictable gauge, and a caller who wants
minimal ranks pays one more sweep: a `t3svd` result is left-orthogonal, so
`rank_adjustment_sweep('right_to_left')` minimizes it. Re-minimizing after every `t3m` round is
likewise left to the caller rather than built in as a hidden cost.

## Why `t3svd` does not minimize

Under truncation `t3svd` can return non-minimal ranks: a hard cap on one edge can leave a rank
elsewhere above its structural minimum (the orphan mechanism, in the user page). Re-tightening
inside `t3svd` would make the output gauge depend on whether that happened. The truncating sweep
ends left-orthogonal; the cheapest re-tightening pass runs the other way and ends right-orthogonal;
and a re-tighten that runs only when a cap orphaned a rank gives a gauge the caller cannot predict
without a numerical check, which costs about as much as re-orthogonalizing.

Reversing the mode order (cheap: rank-sized TT transposes) cannot realign the two paths. The
argument is a parity count:

- A sweep **flips** the gauge. From a given gauge only the flipping direction is well defined:
  left-to-right needs a right-orthogonal input and yields left-orthogonal, and right-to-left the
  reverse.
- A reverse flips the gauge **and** the mode order.
- The path with no orphan is one sweep (left-orthogonal); the path with one is two (truncate, then
  re-tighten: right-orthogonal). They differ by one sweep, so their gauge parity is opposite.
- Keeping the mode order needs an even number of reverses, which leaves the gauge parity unchanged.

So the only ways to a consistent gauge are to re-tighten always (an extra sweep even when nothing
was orphaned) or never inside `t3svd`. The library does the second.

## Why a directional sweep, not `minimize()`

One directional sweep reaches the minimal ranks only when the input is already orthogonal in the
opposite direction. A left-orthogonal input (a `t3svd` result) already meets the forward bounds,
so a `'right_to_left'` sweep adds the backward ones and the result is minimal. On a general input
one sweep is a partial reduction, so a method named `minimize_ranks()` would promise more than it
does. `rank_adjustment_sweep` says what it is, and `direction` also picks the output gauge. To get
minimal ranks from any input in a chosen gauge, compose both directions.

The single-pass sweep was preferred to a variant that orthogonalizes internally and always
minimizes, because the common case (minimizing a `t3svd` result) needs only one pass.

Two details of the gauge: `'left_to_right'` gives a fully left-orthogonal result (Tucker cores
included) only when the input's Tucker cores are already orthonormal, since the sweep preserves
Tucker orthonormality but never creates it; and a Tucker rank above its mode size (`n_i > N_i`) is
reduced by a Tucker down-SVD first, the one case the TT-side steps cannot see.

## The precondition, and the ragged/uniform asymmetry

The opposite-orthogonality precondition is not checked, in safe mode or out of it; the docstrings
tell the caller to verify with `is_left_orthogonal` / `is_right_orthogonal`. On the wrong
direction the two layers fail differently:

| Layer | Wrong direction gives | Why |
|---|---|---|
| ragged | under-minimized, lossless | it truncates each edge to `min(rows, cols)` with no cap, so it can only discard directions that are exactly zero |
| uniform | **lossy**: real content is discarded | static array shapes force it to commit to the minimal output shape up front and fit the supercore into it |

Uniform cannot match ragged here: its left-to-right scan needs a right-orthogonal start, so it can
either assume the precondition (cheap, lossy if violated) or orthogonalize internally (always
minimal, but no longer one directional pass). It assumes it. Both methods document and doctest
their failure mode.

## Smaller choices

- **`assume_orthogonal` is one bool**: "the input is already right-orthogonal", the form the
  left-to-right sweep needs. Accepting the other gauge would mean reversing internally and returning
  a different gauge; a caller with a left-orthogonal T3 reverses it (a reversed left-orthogonal T3 is
  right-orthogonal). Not checked.
- **Uniform `t3svd` takes no `rtol`/`atol`.** A tolerance makes the truncated shape depend on the
  data, which static shapes cannot express; uniform truncates by max rank only. Ragged keeps both.

## See also

- [`t3svd_minimal_ranks.md`](../t3svd_minimal_ranks.md): why ranks may be non-minimal, how to
  minimize, the matricization and TT background.
- [`t3svd_verification.md`](t3svd_verification.md): how the tests check a truncation.
- `backend/algebra/t3_svd.py` (`t3svd`, `t3_rank_adjustment_sweep`), `backend/algebra/ut3_svd.py`
  (`ut3svd`, `ut3_rank_adjustment_sweep`).
