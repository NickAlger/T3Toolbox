# Scout K: numerical checks of the redesign's mathematical claims

_2026-12-11. Plain numpy, ragged layer, no stack axes except where the engine is called (`W = 3`, `K = 2`). Sizes all
different: `N = (5, 6, 7, 8)`, Tucker ranks `(2, 3, 4, 3)`, internal TT ranks `(2, 5, 3)`, truncated to `d = 1, 2, 4`;
boundary legs `(1, 1)`, `(2, 3)`, `(3, 2)`, `(4, 4)` where stated. Scripts in `calc/` (`common.py` and one per claim);
the full printed output of each is `calc/out_<script>.md`. Run:
`cd calc; PYTHONPATH=/home/nick/repos/T3Toolbox /home/nick/miniconda3/envs/t3toolbox/bin/python c1_end_cores.py`.
"rel" is max-abs difference over max-abs value. The library was not changed._

Notation: `T_b` is the center on bond `b` (`b = 0..d`), with `T_0` (size `r0 x k0`) and `T_d` (`kd x rd`) the boundary
centers. "Genuine frame": today's frame with `L[d-1] := Q` from `Hc[d-1] = Q T_d` and `R[0] := Q'` from `Hc[0] = T_0 Q'`
(SVD split; QR with a positive diagonal gives the same numbers).

## Summary

| # | Claim | Verdict |
|---|---|---|
| 1 | Genuine end cores | **Holds.** Sign of `T_d` needs a rule. With a non-minimal open leg the end bond shrinks (`kd = min(rL(d-1) nD(d-1), rd)`). Degenerate points: well defined, freedom only in `L[d-1]`'s null completion, which nothing downstream sees. |
| 2 | One center per edge | **Holds**, for every boundary. Finding: today's `fv_center_factors` (hence `fv_lift_factors`, the sharing companion) is **wrong on an unsquashed frame**; the `T_b` reading is right there. |
| 3 | The block chain | **Holds** at every bond, for open legs too, and for `L = R = G`. |
| 4 | Engine on genuine end cores | **Holds with this condition**: unchanged are every dot chain, `Jp`, `JtJp`, `eta`, and probe `z`, `g` when `Vc` is given. Changed: the two outgoing bond entries (`mu[d]`, `nu[0]` and their tildes), every `L`/`D`-basis row, apply/entries `z` and `g`, probe `z` without `Vc`, every raw-direction output. Both ways of supplying the point reproduce `z` (and `g`) for all three kinds. |
| 5 | Boundary vectors | **Holds.** Sum: closing vector is `[a_x; a_y]`; product: `kron(a_x, a_y)`. The open sum is the direct sum of legs, not `x_open + y_open`. |
| 6 | Metric and boundary | **Holds.** Coordinate dot = open inner product at any leg size; not the closed one. Squashing needs re-orthogonalization and re-expression; contracting the vector alone gives a non-orthonormal frame and the wrong dot. Riesz map and `P` are right for the open tensor at any leg size. |
| 7 | Cut and join | **Holds for the stores, with two caveats**: a base point slice's tensor is `L_<a^T x R_>b^T`, and two such tensors do not contract back to the whole (the bond center would be counted twice); gauging is not local to a piece, so separately gauged pieces join into an ungauged whole. |

## 1. Genuine end cores (`c1_end_cores.py`)

**1a. Boundary 1.**

| d | max left-orth residual (all `d` L) | max right-orth residual (all `d` R) | `T_0` | `T_d` | `‖x‖` | rel `L-chain·T_d` vs x | rel closed L-chain vs `x/‖x‖` |
|---|---|---|---|---|---|---|---|
| 1 | 1.1e-16 | 1.1e-16 | 0.5528 | 0.5528 | 0.5528 | 1.7e-16 | 3.8e-16 |
| 2 | 2.6e-17 | 4.4e-16 | 4.538 | 4.538 | 4.538 | 4.2e-16 | 4.8e-16 |
| 4 | 1.3e-15 | 8.9e-16 | 325.3 | 325.3 | 325.3 | 1.0e-15 | 8.6e-16 |

`T_0 = T_d = ‖x‖` up to sign. numpy's SVD gave `T_d > 0` in 200 of 200 random points, but nothing guarantees the sign
of an SVD factor (jax's may differ): a rule "choose the sign that makes `T_d ≥ 0`" (QR with a nonnegative diagonal) is
needed for "the closed L chain is `x/‖x‖`" to hold exactly.

**1b. Open legs `(r0, rd)`**, every core orthogonalized as a 3-tensor toward the open leg (`today(..., squash_tails=False)`, then the extra step).

| d | (r0, rd) | left store | right store | `T_0` | `T_d` | orth residuals L / R | L-chain `T_d` vs `x_open` | `T_0` R-chain vs `x_open` | sv(`T_d`), sv(`T_0`) vs sv of x's boundary unfoldings |
|---|---|---|---|---|---|---|---|---|---|
| 1 | (2, 3) | (2,2,3) | (2,2,3) | 2x2 | 3x3 | 3e-16 / 4e-16 | 2.1e-16 | 4.1e-16 | 3.4e-16, 3.4e-16 |
| 2 | (4, 4) | (4,2,2) (2,3,4) | (4,2,2) (2,3,4) | 4x4 | 4x4 | 1e-15 / 9e-16 | 3.2e-15 | 1.6e-15 | 3.4e-16, 5.3e-16 |
| 4 | (2, 3) | (2,2,2) (2,3,5) (5,4,3) (3,3,3) | same | 2x2 | 3x3 | 9e-16 / 9e-16 | 2.0e-15 | 1.9e-15 | 1.1e-15, 1.2e-15 |

(All nine combinations in `out_c1`; all at roundoff.) Sizes: the left store's last bond is `kd = min(rL(d-1)·nD(d-1), rd)`
and the right store's first bond `k0 = min(r0, nD0·rR1)`; `T_d` is `kd x rd`, `T_0` is `r0 x k0`. Their singular values are
those of `x_open` unfolded at bond `d` (`(r0 N0 … N(d-1)) x rd`) and bond `0`.

**1c. Non-minimal open legs** (a leg wider than what it can reach):

| d | r | n | left store | right store | `T_0` | `T_d` | reconstruction (both) |
|---|---|---|---|---|---|---|---|
| 1 | (2, 9) | (3) | (2,3,**6**) | (2,3,9) | 2x2 | **6x9** | 1.8e-15, 5.9e-16 |
| 2 | (1, 2, 7) | (2, 3) | (1,2,2) (2,3,**6**) | (1,2,2) (2,3,7) | 1x1 | **6x7** | 1.2e-15, 1.0e-15 |
| 2 | (5, 2, 1) | (2, 3) | (5,2,2) (2,3,1) | (**4**,2,2) (2,3,1) | **5x4** | 1x1 | 7.0e-16, 1.0e-15 |

So at a boundary bond the `L` basis and the `R` basis can have different sizes (6 vs 9 at bond `d`; 5 vs 4 at bond 0),
exactly as at an internal bond of a non-minimal point today. `left_ranks` and `right_ranks` of length `d + 1` carry this.

**1d.** `L[d-1]` and `R[0]` enter no hole term: replacing both by random arrays changes the open tangent tensor by
exactly 0 (`d = 1, 2, 4`). They enter only the point (`x = L-chain·T_d`) and the two outgoing sweep entries (claim 4).

**1e. Degenerate points** (SVD and QR splits agree in every column):

| point | carrier | `T_d` sv | finite | orth L / R | reconstruction |
|---|---|---|---|---|---|
| rank-deficient (bond 2 of rank 1), boundary 1 | (4,4,1) | [89.7] | yes | 7e-16 / 9e-16 | 8.4e-16 |
| non-minimal ranks (1,6,9,1), boundary 1 | (6,4,1) | [264.6] | yes | 1e-15 / 4e-16 | 1.1e-15 |
| zero tensor, boundary 1 | (4,4,1) | [0] | yes | 0 / 0 | 0 (abs) |
| open (2,3), x of rank 1 at bond d | (4,4,3) | [153, 1e-14, 5e-15] | yes | 9e-16 / 4e-16 | 1.1e-15 |
| zero tensor, open (2,3) | (4,4,3) | [0, 0, 0] | yes | 0 / 0 | 0 (abs) |

Verdict on degenerate points: the step is always defined (an SVD or QR of a matrix exists); the freedom is the
orthonormal completion of `L[d-1]`'s columns outside the range of `Hc[d-1]` (at boundary 1: only at `x = 0`, where
`L[d-1]` is any unit core; with an open leg: whenever `T_d` is singular), and likewise for `R[0]`. Since the end cores
enter no hole term, and the completion columns meet zero rows of `T_d`, the point and every tangent are independent
of the choice (checked at `x = 0`: another unit `L[d-1]` changes the tangent by 0 and `x` by 0). Robust rule: the
thin SVD (or QR) with `T_d = s Vᵀ`, sign fixed so that `T_d`'s first nonzero entry per row is positive, and a
deterministic completion (as `fv_zero_point_frame` already does for internal cores). What does depend on the
completion: `mu[d]` and `nu[0]`, i.e. the closed L chain is `x/‖x‖` only when `x ≠ 0`.

## 2. One center per edge (`c2_bond_centers.py`)

`T_(b+1) = ⟨L_b, Hc_b⟩` (read from the left) and `T_b = ⟨Hc_b, R_b⟩` (from the right); `S_iᵀ = ⟨U_i, Hc_i⟩`.

| d | boundary | `T_b` left vs right | max over b: `x_open` vs `L_<b T_b R_≥b` | `Hc_i` vs `L_i T_(i+1)` | `Hc_i` vs `T_i R_i` | `Vc_i` vs `S_iᵀ D_i` | today's `fv_center_factors`: centers / `S_iᵀ` / bond factors | lift pinvs (eps>0): Tucker / bond |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 0 | 1.8e-16 | 0 | 0 | 0 | 0 / 0 / – | 0 / – |
| 2 | 1 | 2.3e-16 | 6.6e-16 | 2.9e-16 | 6.5e-16 | 3.0e-16 | 1.5e-16 / 1.5e-16 / 2.3e-16 | 3.2e-16 / 1.5e-16 |
| 4 | 1 | 5.1e-15 | 4.2e-15 | 5.6e-16 | 4.5e-15 | 1.6e-15 | 3.5e-15 / 3.7e-15 / 5.1e-15 | 1.2e-14 / 1.4e-14 |
| 4 | (2,3) squashed by today | 9.0e-16 | 7.5e-15 | 4.2e-16 | 5.5e-16 | 1.5e-15 | 1.4e-15 / 1.4e-15 / 1.6e-15 | 1.2e-15 / 1.4e-15 |
| 1 | (2,3) **open** | 0 | 6.7e-16 | 7.0e-16 | 2.2e-16 | 1.2e-16 | **1.05 / 0.44** / – | **0.99** / – |
| 2 | (2,3) **open** | 8.6e-16 | 1.9e-15 | 7.1e-16 | 8.0e-16 | 6.2e-16 | **0.90 / 0.50 / 0.27** | **0.99 / 0.27** |
| 4 | (2,3) **open** | 9.5e-16 | 1.4e-15 | 8.4e-16 | 8.4e-16 | 8.4e-16 | **1.19 / 0.82 / 0.63** | **0.96 / 0.91** |

`‖T_0‖_F = ‖T_d‖_F = ‖x‖` in every row (≤ 4e-15). Sharing companion (modes tied `(0,0)` at `d = 2`, `(0,1,0,1)` at
`d = 4`): its centers vs `L_i T_(i+1)`: 1.2e-16, 1.1e-15; its group spectrum vs the SVD of the stacked
`⟨U_i, L_i T_(i+1)⟩`: 6.4e-16, 4.1e-16.

Verdict: holds. Every site center is one contraction from either side, the `d + 1` bond centers reproduce the point
at every cut, and the lift factors and the sharing companion are functions of `(S_iᵀ, T_1..T_(d-1))`.
**Finding (today's code):** on a frame built with `squash_tails=False` and boundary legs above 1, today's
`fv_center_factors` returns wrong centers (rel 0.9 to 1.6, table 2c) and wrong bond factors, because its zipper starts
from the all-ones `rd x rd` matrix at bond `d` (its docstring assumes `[[1]]`). `fv_lift_factors` and
`fv_shared_frame_data` inherit this. Today no constructor makes such a frame by default (the sweep squashes), so it is
latent; the `T_b` reading removes it.

## 3. The block chain (`c3_block_chain.py`)

`C_i = [[L_i, S_i], [0, R_i]]`, `S_i = H_i ×₂ D_i + U_i ×₂ V_i`, as dense block 3-tensors (genuine frame).

| d | boundary | top-right of `C_0⋯C_(d-1)` vs open tangent | closed with ones vs `tv_to_dense` | max over `a ≤ b < c`: `P(a..b)·P(b+1..c)` vs `P(a..c)` | max over segments: top-right of `P(a..b)` vs the slice's hole sum |
|---|---|---|---|---|---|
| 1 | 1 | 0 | 0 | 0 | 0 |
| 1 | (2,3) open | 0 | 3.2e-16 | 0 | 0 |
| 2 | 1 | 1.4e-16 | 1.4e-16 | 0 | 1.4e-16 |
| 2 | (2,3) open | 1.5e-16 | 2.8e-16 | 0 | 1.5e-16 |
| 4 | 1 | 2.1e-16 | 1.9e-16 | 3.8e-16 | 3.5e-16 |
| 4 | (2,3) open | 2.7e-16 | 3.0e-16 | 3.7e-16 | 4.9e-16 |

**Sampled, against today's engine** (today's frame, probe kind; every bond `b = 0..d`, every sample and direction):
`[1, 0]·C_0⋯C_(b-1)` against `(mu[b], mu_R_dot[b])`, and `C_b⋯C_(d-1)·[0, 1]ᵀ` against `(nu_L_dot[b], nu[b])`:

| d | mu | mu_R_dot | nu | nu_L_dot (frame form) | apply `Jp` = `mu_R_dot[d]·1` |
|---|---|---|---|---|---|
| 1 | 1.4e-16 | 2.0e-15 | 1.4e-16 | 2.0e-15 | 2.0e-15 |
| 2 | 2.4e-16 | 3.6e-16 | 4.7e-16 | 2.8e-16 | 3.6e-16 |
| 4 | 6.9e-15 | 1.9e-15 | 1.2e-14 | 1.9e-15 | 6.8e-16 |

**`L = R = G`** (`C_i = [[G_i, Ġ_i ×B_i + G_i ×Ḃ_i], [0, G_i]]`): top-right vs the complex-step derivative of the
cores-to-tensor map (open legs) ≤ 2.0e-16; closed vs `tv_to_dense((B, G, G, G), (Ḃ, Ġ))` ≤ 2.9e-16; both diagonal
blocks equal `x` exactly; `d = 1, 2, 4`, boundary 1 and (2,3).

Verdict: holds. (Note: the block chain at bond `d` and `0` reads `L[d-1]` and `R[0]`; the engine match above uses
today's carriers there, because that is what the engine reads. With the genuine cores, see claim 4.)

## 4. Today's engine on genuine end cores (`c4_engine_end_cores.py`)

Every public variable of the probe (with and without `Vc`), apply and entries kinds, with `variations` and with raw
`core_directions`, on the genuine frame vs the same call on today's frame. "unchanged": rel ≤ 1e-12 at `d = 1, 2, 4`.
Bond variables have entries `0..d`. Full table: `calc/out_c4_engine_end_cores.md`.

| Variables | probe, `Vc` | probe, no `Vc` | apply | entries |
|---|---|---|---|---|
| `xi`, `eta`, `xi_U_dot`, `mu_R_dot`, `nu_L_dot`, `eta_D_dot` (frame forms), `Jp`, `Jp_norm_sq`, `JtJp_seed`, `JtJp` | unchanged | unchanged | unchanged | unchanged |
| `mu`, `mu_tilde` | entry `d` only | entry `d` (`mu_tilde`: all, through `z`) | `mu` entry `d` | entry `d` |
| `nu`, `nu_tilde` | entry `0` only | entry `0` (`nu_tilde` all) | `nu` entry `0`; `nu_tilde` all | entry `0` |
| `nu_L`, `eta_D`, `nu_L_tilde`, `eta_D_tilde` | all but `nu_L[d]` (= ones, as before) | changed | changed | – |
| `z`, `r`, `f`, `w_tilde` | **unchanged** | changed | changed | changed |
| `V_tilde`, `H_tilde`, `g` | **unchanged** | changed | changed | changed |
| raw directions: `mu_dot`, `nu_L_dot`, `eta_D_dot`, `Jp`, tilde-dots, `Kp` | changed | – | changed | – |

So the outputs that read the point through the carrier are: `z` (always for apply and entries, which close `mu[d]`;
for probe only on the route through `eta_D`, i.e. without `Vc`), everything downstream of `z` (`r`, `f`, `g`), every
row with an `L` or `D` basis, and everything along raw directions (the raw form is "at the base point `(D, L)`", which
with genuine `L` is `x/‖x‖`). Every frame-coordinate output (`Jp`, `JtJp`, the dot chains, `eta`) is unchanged, and so
is probe `z`/`g` with `Vc`. The outgoing entries `mu[d]`, `nu[0]` change but nothing on the `Vc` route reads them.

**Supplying the point.**

| d | `c = T_d·1` | `‖x‖` | (a) T3 call on `(D, L_0..L_(d-2), Hc[d-1])`: probe `z` / `nu` vs `nu_L` / `eta` vs `eta_D` / apply `z` / entries `z` | (a′) genuine frame with `z` held from (a): probe / apply / entries `g` | (b) genuine L chain closed by `c`: probe `z` / `nu_L` (bonds `0..d-1`) / `eta_D` / apply `z` / entries `z` |
|---|---|---|---|---|---|
| 1 | 2.669 | 2.669 | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 | 1.4e-16 / 1.5e-16 / 1.7e-16 / 1.5e-16 / 1.9e-16 |
| 2 | 10.15 | 10.15 | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 | 3.5e-16 / 4.2e-16 / 3.6e-16 / 1.4e-16 / 4.0e-16 |
| 4 | 860.2 | 860.2 | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 | 2.3e-16 / 4.7e-16 / 2.6e-16 / 3.1e-16 / 2.3e-16 |

Verdict: holds with the condition above. Both ways reproduce `z` for all three kinds. (a) is bitwise (it is the
same arithmetic as today). (b) is "the L chain with right boundary vector `c`": `nu_L` agrees at bonds `0..d-1`, and at
bond `d` its start is `c` where today's is `1` through the carrier; apply/entries `z = mu[d]·c`. With `z` supplied,
`g` follows exactly (a′). Not checked: the engine on a genuine frame with open legs.

## 5. Boundary vectors (`c5_boundary_vectors.py`)

| d | r | open shape | left closed with `a`, right open | ones vs `t3_to_dense` | open vs `t3_to_dense(squash_tails=False)` | closed with `(a, b)` vs open contracted | `(a, b)` contracted into the end cores, then `t3_to_dense` |
|---|---|---|---|---|---|---|---|
| 1 | (2, 3) | (2, 5, 3) | (5, 3) | 8.3e-17 | 0 | 3.7e-16 | 1.9e-16 |
| 2 | (2, 2, 3) | (2, 5, 6, 3) | (5, 6, 3) | 1.2e-16 | 1.3e-16 | 2.5e-16 | 3.7e-16 |
| 4 | (2, 2, 5, 3, 3) | (2, 5, 6, 7, 8, 3) | (5, 6, 7, 8, 3) | 2.4e-16 | 3.7e-16 | 3.6e-16 | 2.4e-16 |

Tangent (frame with open legs (2,3)): open tensor shape `(2, N…, 3)`; closed with ones vs `tv_to_dense` ≤ 3.5e-16;
closed with `(a, b)` vs the vectors contracted into `L[0], U[0], H[0]` and `R[d-1], U[d-1], H[d-1]` ≤ 4.7e-16.

| d | rx | ry | sum: open shape | `x+y` closed with ones | closed with `[a_x; a_y]`, `[b_x; b_y]` | product: open shape | `x*y` with ones | with `kron(a_x, a_y)`, `kron(b_x, b_y)` | open product vs Kronecker of open legs |
|---|---|---|---|---|---|---|---|---|---|
| 1 | (2, 3) | (3, 2) | (5, 5, 5) | 3.0e-16 | 1.5e-16 | (6, 5, 6) | 2.4e-15 | 3.9e-16 | 1.9e-16 |
| 2 | (2,2,3) | (3,3,2) | (5, 5, 6, 5) | 1.8e-16 | 1.1e-16 | (6, 5, 6, 6) | 2.2e-16 | 5.2e-16 | 2.1e-16 |
| 4 | (2,2,5,3,3) | (3,3,6,4,2) | (5, …, 5) | 9.6e-17 | 2.1e-16 | (6, …, 6) | 2.8e-16 | 3.8e-16 | 4.9e-16 |

Verdict: holds. Ones close a sum to the sum because `[1; 1]` is the ones vector of the summed leg, and a product
because `1 ⊗ 1 = 1`. Note for `None`: the open sum is the **direct sum** of the legs (size `rx + ry`, block-diagonal),
not `x_open + y_open` (which is undefined when the leg sizes differ); the open product is the Kronecker of the legs.

## 6. The metric and the boundary (`c6_metric_boundary.py`)

Frame from `today(..., squash_tails=False)` plus genuine end cores (every core orthonormal as a 3-tensor, legs open);
`u, v` gauged by the oblique projection.

| d | (r0, rd) | gauge residual | coord dot | open `⟨u, v⟩` | closed-with-ones `⟨u, v⟩` | rel vs open | rel vs closed |
|---|---|---|---|---|---|---|---|
| 1 | (1, 1) | 2e-16 | -3.738 | -3.738 | -3.738 | 2.4e-16 | 2.4e-16 |
| 1 | (4, 4) | 5e-16 | -5.292 | -5.292 | -37.99 | 5.0e-16 | **0.86** |
| 2 | (2, 3) | 2e-15 | -0.1666 | -0.1666 | -2.269 | 1.1e-14 | **0.93** |
| 4 | (2, 3) | 2e-15 | -0.6389 | -0.6389 | -41.52 | 1.0e-15 | **0.98** |
| 4 | (4, 4) | 3e-15 | 7.372 | 7.372 | -35.6 | 3.6e-15 | **1.2** |

Riesz / ambient projection (`Φ Π Φᵀ z` against the dense orthogonal projector onto the span of `Φ`, cut at
`1e-10·σ_max`), and the oblique projection `P`:

| d | (r0, rd) | # coords | dim T open | dim T closed | `ΦΠΦᵀ` open | `ΦΠΦᵀ` closed with ones | `P` keeps open tensor | `P` gauge residual |
|---|---|---|---|---|---|---|---|---|
| 1 | (2, 3) | 22 | 18 | 5 | 7.1e-16 | **0.73** | 2.0e-16 | 7.2e-16 |
| 2 | (4, 4) | 68 | 51 | 18 | 1.3e-15 | **0.71** | 1.7e-16 | 1.1e-15 |
| 4 | (2, 3) | 205 | 129 | 107 | 2.8e-15 | **0.87** | 2.4e-16 | 2.6e-15 |
| 4 | (1, 1) | 183 | 107 | 107 | 1.6e-15 | 2.7e-15 | 2.0e-16 | 2.1e-15 |

Squashing with closing vectors `(a, b)`: (i) properly: contract into the point's end cores, orthogonalize the new
boundary-1 T3 (a new frame), re-express the closed tangent there (`tv_project_dense_onto_tangent_space`);
(ii) naively: contract `(a, b)` into the frame's and coordinates' boundary legs and keep everything else.

| d | (r0, rd) | (i) closed tangent in the new tangent space | (i) coord dot vs closed `⟨u, v⟩` | open-frame coord dot vs closed | (ii) tensor kept | (ii) end-core orthonormality residual | (ii) coord dot vs closed |
|---|---|---|---|---|---|---|---|
| 1 | (2, 3) | 9.5e-17 | 2.1e-16 | 17.8 | 9.1e-17 | 0.98 | **1.5** |
| 2 | (4, 4) | 4.1e-16 | 0 | 0.61 | 2.3e-16 | 0.51 | **0.14** |
| 4 | (2, 3) | 1.6e-15 | 6.9e-16 | 8.5 | 3.4e-16 | 0.95 | **0.18** |
| 4 | (4, 4) | 1.8e-15 | 6.7e-15 | 28.5 | 3.4e-16 | 0.88 | **34.7** |

Verdict: holds. Orthonormal-as-3-tensors is the right notion for an open leg: the coordinate dot is the open inner
product, `Π` is the Riesz map and `ΦΠΦᵀ` the orthogonal projection of open tensors, and `P` keeps the open tensor and
gauges, at every leg size. Closed with ones (or any vector) the metric is wrong. Condition on the tool: squashing is a
change of frame. Contracting the vector into the end cores keeps the tensor (algebraic) but leaves end cores that are
not orthonormal, and the dot is then wrong; after re-orthogonalizing and re-expressing (here by projection, exact
because the closed tangent lies in the new tangent space) the dot is the closed inner product.

## 7. Cut and join (`c7_cut_join.py`)

Every segment `a..b` at `d = 2, 4`, boundary 1 and open (2,3); `d = 1` has no cut. Selected rows (all in `out_c7`):

| object | check | worst over all segments |
|---|---|---|
| T3 | slice is a T3 with open legs `(r_a, r_(b+1))`; `chain(0..b)·chain(b+1..d-1)` vs `x` | 1.9e-16 |
| frame slice | every core orthonormal as a 3-tensor | 1.8e-15 |
| base point slice | `y = L_a⋯L_b T_(b+1)` vs `T_a R_a⋯R_b` | 2.3e-15 |
| base point slice | `y` vs `L_<aᵀ x R_>bᵀ` (the piece of `x`) | 4.2e-15 |
| base point slice | every `Hc_i`, `Vc_i` of the slice, alone in its slot of the slice frame, gives `y` | 2.2e-15 |
| base point join | `y(a..a)·y(a+1..b)` vs `y(a..b)` | **0.9 to 1.0** |
| base point join | `y(a..a)·T_(a+1)⁺·y(a+1..b)` vs `y(a..b)` | 2.5e-15 |
| tangent slice | `L_<a · t(a..b) · R_>b` vs holes `a..b` of the whole | 4.0e-16 |
| tangent slice | slice of a gauged tangent is gauged for the slice frame | 1.7e-15 |
| tangent slice | slice coord dot vs open `⟨t, t⟩` of the slice | 4.8e-16 |
| tangent join | two pieces gauged separately (`P` on each), concatenated: tensor vs the ungauged original | 3.5e-16 |
| tangent join | same: gauge residual of the whole | **1.5 to 2.9** |
| tangent join | same: coord dot vs `‖t‖²` | **0.016 to 0.32** |

Verdict: holds for the stores, with conditions. Slices are valid data, and concatenation recovers the whole, for
every noun. A base point slice's open tensor is `y = L_<aᵀ x R_>bᵀ` (legs `rL_a`, `rR_(b+1)`), and every site center
of the slice is a center of `y`; its boundary centers `T_a = ⟨Hc_a, R_a⟩` and `T_(b+1) = ⟨L_b, Hc_b⟩` are computable
from the slice. But the tensors of two adjacent base-point slices do not contract to the whole: both contain the
bond center `T_m`, so joining tensors needs `T_m⁻¹` (or joins the stores, not the tensors). A tangent slice stands
for the holes `a..b`, its open legs being the left chain's leg at `a` and the right chain's at `b + 1`; its tensor
enters the whole as `L_<a · t · R_>b`, so the cut loses nothing while the stores are kept. What is lost at the cut is
the gauge at the slice's last site: inside the slice it is no condition, in the whole it is one. Gauging each piece
keeps the whole tensor (`P` is algebraic) but the concatenation is not gauged, so the coordinate dot of a join is not
the metric until the whole is gauged again.

## What the numbers say about `PRINCIPLES.md`

| Item | Says | The numbers |
|---|---|---|
| 1 | sizes of each basis at every one of the `d + 1` bonds | Right, and needed at the boundary too: with a non-minimal open leg the `L` and `R` bases at bond `d` (or `0`) differ in size (6 vs 9; 5 vs 4). The "boundary leg size" is not one number per end. |
| 2 | one more step of each sweep | Right; needs a sign rule for `T_0`, `T_d` and a completion rule at `x = 0` / singular `T_d`. |
| 3, 5 | block chain; `None` keeps a leg | Right at every leg size. |
| 4 | cutting is slicing, joining is concatenating, for the base point and the tangent | Right for stores; not for their tensors (base point: bond center counted twice) and not for gauge (a join of gauged pieces is not gauged). |
| 6 | metric functions need open or size-1 legs; `squash_tails` "contracts the vector into the end core" | The first part is right. The second is not enough: after contracting, the end cores are not orthonormal and the coordinate dot is wrong (rel 0.14 to 35). Squashing is a change of frame: contract, re-orthogonalize, re-express (re-gauge) the coordinates. The same applies to SPEC 3.1 `T3Frame.squash_tails` ("the end cores summed over their boundary leg"), which yields a non-orthonormal frame. |
| — | (today's code) | `fv_center_factors` / `fv_lift_factors` / `fv_shared_frame_data` are wrong on an unsquashed frame with legs above 1; the redesign's `T_b` is right there. |
