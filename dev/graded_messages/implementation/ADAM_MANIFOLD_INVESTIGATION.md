# Adam on the manifold geometries: why it no longer reproduces 2026.5.0

Investigator's report, 2026-12-02, on `graded-messages` at `a807835f` (the code as of `13439805`, K3). Read-only: the
only changes are this file and the scripts in `adam_investigation/`.

## The finding

**Not a genuine error (not hypothesis (d)).** In 2026.5.0 itself, adam on a manifold geometry is unstable under
rounding: perturbing the data by a relative 1e-14 changes the iterate by 3.5e-4 after two steps. The cause is a gauge
choice that rounding decides. After the first step the point comes out of the T3-SVD retraction with orthonormal cores,
so the SVDs in the frame sweep see exactly repeated singular values (all 1). Their singular vectors are then fixed only
up to a rotation, and rounding picks that rotation; here it was a swap of two rows. Gauge-invariant optimizers do not
notice. Adam does, for two reasons. It normalizes each coordinate separately. And it carries its moments from one frame
to the next without transport. The refactor changed rounding only: P12a changed the rounding of the gradient, and P16
scaled the minibatch gradient by `n/b`, which changes the relative size of `eps`. Both were well inside what the
batteries allow, and the release amplifies either one to about 3e-4. The 2026.5.0 warning and CHANGELOG already
disclaim exact adam-on-manifold iterates ("the iterates depend on the backend / representation (measured ~1e-2)").

## 1. The reproduction

Scripts in `dev/graded_messages/implementation/adam_investigation/`. They use the reviewer's problem
(`k4/reviewer_tools/r2_adam_check.py`): seed 7, shape (4,5,6), Tucker ranks (2,2,2), TT ranks (1,2,2,1), 40 apply
rows, `rng = default_rng(0)`, batch 16, the default `lr=1e-2`, cosine schedule, old call form. The trees were made with
`git archive <commit> t3toolbox | tar -x -C <scratch>/<commit>`. The commands are:

```
P=/home/nick/miniconda3/envs/t3toolbox/bin/python
PYTHONPATH=<scratch>/v2026.5.0 $P -B adam_steps.py s_rel.npz
PYTHONPATH=<scratch>/HEAD      $P -B adam_steps.py s_head.npz
$P -B compare.py s_rel.npz s_head.npz
```

The table gives the relative difference of the dense iterates (`‖X_rel − X_head‖/‖X_rel‖`) between 2026.5.0 and HEAD.
The loss columns give `½‖S(X) − y‖²` on the full 40 rows, computed by a dense einsum outside the library.

| steps | ragged MANIFOLD | uniform MANIFOLD | ragged COREWISE | uniform COREWISE | loss, ragged manifold (rel / head) |
|---|---|---|---|---|---|
| 1 | 3.95e-10 | 3.95e-10 | 1.32e-11 | 1.32e-11 | 1077.9416072 / 1077.9416076 |
| 2 | 2.78e-4 | 4.08e-4 | 1.80e-11 | 1.80e-11 | 1077.8420978 / 1078.0227673 |
| 3 | 4.49e-4 | 6.05e-4 | 2.11e-11 | 2.11e-11 | 1077.5690286 / 1077.8567540 |
| 4 | 5.30e-4 | 7.99e-4 | 2.31e-11 | 2.31e-11 | 1077.4315440 / 1077.5661326 |
| 6 | 7.92e-4 | 1.06e-3 | 2.61e-11 | 2.61e-11 | 1076.7712549 / 1077.1712111 |

- **Is the first step already different?** Yes, but only by 3.95e-10 on the manifold and 1.3e-11 on corewise. The
  jump comes at step 2.
- **Is it the same tensor in another gauge, or a different tensor?** A different tensor. These are comparisons of the
  dense tensors, which no gauge change can affect, and the losses differ too (relative 1.7e-4 at step 2, ragged).
  Both runs descend at the same rate, so the two paths are equally good.
- **The release disagrees with itself just as much.** In 2026.5.0, ragged versus uniform manifold adam differs by
  1.3e-11, 2.3e-4, 3.6e-4, 4.7e-4 and 7.7e-4 at steps 1, 2, 3, 4 and 6 (`s_rel.npz`, the ragged keys against the
  uniform ones). That is the same size as the release-versus-HEAD difference.

## 2. The bisection

`bash adam_investigation/bisect.sh <scratch>` runs `adam_steps.py` on 2026.5.0 and on all 35 code commits in
`v2026.5.0..HEAD -- t3toolbox`, comparing each with 2026.5.0 after steps 1 and 2:

| commits | ragged / uniform MANIFOLD, step 1 | the same, step 2 | ragged / uniform COREWISE, step 1 | step 2 |
|---|---|---|---|---|
| P1 `3fcfbe72` … P11 `e34f7ca7` (16 commits) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| **P12a `5905b733`** … P14b `959eb70b` (7 commits) | 2.3e-12 / 3.5e-12 | **2.4e-4 / 3.3e-4** | 0 / 0 | 1.7e-17 / 3.4e-17 |
| **P16 `eb4d5732`** … K3 `13439805` (12 commits) | 3.95e-10 / 3.95e-10 | 2.8e-4 / 4.1e-4 | 1.3e-11 / 1.3e-11 | 1.8e-11 / 1.8e-11 |

There are two change points. Both change rounding only:

- **P12a (`5905b733`, "the ragged backend sampling functions on the engine")** moved the apply transpose onto the
  engine, which has a different contraction order. I traced the two sides of this boundary with `trace_gauge.py` on
  `e34f7ca7` and `5905b733`. At step 1, from the identical point and the identical frame, the gradients agree as
  dense tangent tensors to 2.6e-16. Each coordinate block agrees to 2e-16 to 4e-16, except `H0` (see §3, item 1),
  which is pure rounding noise (norm 1.8e-15) and differs by 9 %. Adam divides that noise by `eps`, so its steps
  differ by 2.8e-9 and the points `x_1` by 2.3e-12. From step 2 on, the mechanism in §3 takes over. P12a's records do
  not mention optimizers, because it changed no optimizer code.
- **P16 (`eb4d5732`, "the fitting layer on the oracle")** moved the minibatch scale from the regularizer
  (`ρ·b/n`) to the misfit (`γ = n/b`, `backend/fitting.py:135` at HEAD). The same draw now gives a gradient exactly
  2.5 = 40/16 times larger: the coordinate ratio HEAD/release is 2.500000000000 in every block except the noise block
  `H0`. Adam is scale-invariant apart from `eps`, so the step changes only through `eps` (4.8e-7 as a dense tangent).
  This is the corewise 1.3e-11 and the manifold 3.95e-10 at step 1. P16 recorded it as ruled:
  `P16_DESIGN_REVIEW.md:131` ("Adam is reproduced up to its `eps`"), `P16_part2_HANDOVER.md:42` ("Adam differs only
  through its `eps` (matched to 1e-10)"), and `LOG.md:1244` ("Adam 9e-8 by its eps").

**Why the batteries missed it.** Every adam row in P16's side-by-side was corewise (`P16_part2_HANDOVER.md:294`,
`:295`, `:303`: `adam_flat_apply_corewise`, `adam_reg_probe_corewise`, `u_adam_apply_corewise`). The part-4a row was
also corewise (`P16_part4a_REVIEW_r1.md:35`). P16 also compared against `0acf7868`, the tree just before it, which
already carried P12a's change. No battery ran adam on a manifold geometry against 2026.5.0 until reviewer 2 of K4 did.

## 3. The mechanism

The evidence comes from `trace_gauge.py` (ragged MANIFOLD, eager numpy). It wraps the backend `_adam_step` and records
per step:

- the point;
- its frame (`t3_orthogonal_representations`, the function `geom.frame` calls);
- the gradient coordinates, recovered exactly from the moment update;
- the gradient and Adam's step as dense tangent tensors (`tv_to_dense`);
- the singular values the frame sweep sees.

`compare_gauge.py` compares two records. The cleanest experiment stays inside 2026.5.0: the same tree, with `y` against
`y + 1e-14·‖y‖·δ`:

```
PYTHONPATH=<scratch>/v2026.5.0 $P -B trace_gauge.py g_rel.npz
PYTHONPATH=<scratch>/v2026.5.0 $P -B trace_gauge.py g_rel_pert.npz perturb
$P -B compare_gauge.py g_rel.npz g_rel_pert.npz
```

| | step 1 (at `x_0`) | step 2 (at `x_1`) |
|---|---|---|
| point, dense | 0 | 4.8e-12 |
| gradient, dense tangent | 5.4e-15 | **7.8e-12** |
| frame cores D0 D1 D2 / U0 U1 U2 / L0 L1 L2 / R0 R1 R2 | all 0 | 4e-12 **1** 2e-13 / 5e-29 **2** 0 / 3e-18 **1 2** / **2 1** 0 |
| gradient coordinates V0 V1 V2 H0 H1 H2 | 3e-15 … (H0: 0.2) | **0.9 2 2** 0 **2 2** |
| Adam's step, dense tangent | 5.9e-9 | **1.3** |
| singular values of the point's Tucker cores | (2.11, 1.85), (2.97, 1.31), (2.32, 1.60) | **(1, 1), (1, 1), (1, 1)** |
| singular values of its TT cores' left unfoldings | (2.33, 0.35), (2.40, 0.68), 2.28 | **(1, 1), (1, 1)**, 71.09 |

The steps of the argument:

1. **The gradient coordinates at step 1.** At the random start `x_0` every spectrum is well separated, so the frame
   is a smooth function of the point and both runs share it. The gradient coordinates agree to rounding in every block
   but `H0`. For TT ranks (1,2,2,1) with Tucker rank 2, the first left frame core is square (r₀·n₀ = 2 = r₁). The
   gauge condition `L₀ᵀH₀ = 0` therefore forces `H₀ = 0` exactly, and the computed `H0` is rounding noise
   (‖·‖ = 1.8e-15). Adam's `m̂/(√v̂ + eps)` turns that noise into a step of size about `noise/eps · lr`, so Adam's step
   differs by 5.9e-9 and `x_1` by 4.8e-12. Corewise adam has no such block, which is one reason its difference stays
   at 1e-17.
2. **The retraction lands on orthonormal cores.** The retraction is the truncated T3-SVD (`backend/tv_operations.py:892`,
   identical at both commits). Its output's Tucker cores have orthonormal rows, and its TT cores are left-orthogonal
   except the last. At `x_1` (and `x_2`, `x_3`), every singular value the sweep's SVDs see is therefore 1. These are
   the down step `backend/t3_orthogonalization.py:157` and the left sweep `backend/tt_orthogonalization.py:52`, both
   unchanged since 2026.5.0 (`git diff v2026.5.0 HEAD` on the orthogonalization, SVD and retraction modules is empty).
3. **A repeated singular value leaves the singular vectors undetermined.** Any orthonormal basis of the span is a
   valid output, and LAPACK chooses one according to rounding. In the 1e-14 experiment, `D1` at `x_1` differs between
   the runs by `Q = [[0, 1], [1, 0]]` (‖QQᵀ − I‖ = 5e-16, ‖D_a − Q D_b‖ = 7e-14). The two frames are exactly
   gauge-equivalent but not equal, and seven of the twelve frame cores change at O(1). This is a valid frame either
   way: the frame is defined only up to this gauge.
4. **The invariant quantities do not move.** The dense gradient at `x_1` agrees to 7.8e-12. This is why `mc_sgd`
   (Cauchy step, linear in `g`), `gradient_descent` and `newton_cg` reproduce to about 1e-14 under the same
   perturbation (`perturb.py`: mc_sgd manifold 1.1e-14 at step 2), and why they reproduce 2026.5.0 to about 1e-10.
5. **Adam is not invariant, for two reasons.** First, its second moment is elementwise: `√v` of rotated coordinates is
   not the rotation of `√v`. So even a fresh Adam (t = 1) at a rotated frame takes a different tangent step, since
   `g/|g|` is a sign map in coordinates. Second, the moments are not transported. `m` and `v` from step 1 are
   coordinates in `x_0`'s frame, and step 2 adds them to `g₂`'s coordinates in `x_1`'s frame (`backend/optimizers.py`
   at HEAD: `adam`, `:1322`–`:1329`; `_adam_step`, `:823`–`:828`; identical arithmetic in 2026.5.0 at `:1122`–`:1129`
   and `:658`–`:663`). Which coordinate of the old moment meets which coordinate of the new gradient depends on the
   rotation rounding picked in step 3. Adam's step at `x_1` therefore differs at O(1) (1.3, relative, as a dense
   tangent). Its size is about `lr·√(#coords)` ≈ 0.06 against ‖x‖ ≈ 71, which is the 3e-4 to 8e-4 relative change of
   the iterate.

**Measured sensitivity** (`perturb.py`; `y` perturbed by a relative 1e-14; the iterate's relative change at steps
1 to 4):

| | 2026.5.0 | HEAD |
|---|---|---|
| adam, ragged MANIFOLD | 4.8e-12, **3.5e-4**, 5.1e-4, 6.4e-4 | 3.5e-12, 2.4e-4, 4.3e-4, 5.3e-4 |
| adam, uniform MANIFOLD | 6.8e-12, **3.9e-4**, 6.3e-4, 7.0e-4 | 1.3e-11, 1.2e-4, 2.0e-4, 2.4e-4 |
| adam, ragged COREWISE | 5e-17, 3e-17, 1e-16, 6e-17 | 1e-17, 1e-17, 8e-17, 1e-16 |
| mc_sgd, ragged MANIFOLD | 4e-15, 1.1e-14, 1.4e-14, 1.4e-14 | 4e-15, 9e-15, 1.4e-14, 1.6e-14 |

Adam on a manifold amplifies a 1e-14 perturbation of the data by a factor of about 1e10 by step 2, in the released
library as much as on HEAD. Any change at rounding level crosses into the 1e-4 regime.

**The four hypotheses:**

- (a) Confirmed, with the specific route above: a gauge picked by rounding at a degenerate spectrum, combined with
  elementwise moments that are not transported.
- (b) Ruled out: the step formula, `eps`, the bias corrections and the moment dtype are the same at both commits.
  Only the gradient's scale changed (P16, ×n/b), which changes `eps`'s relative weight, and that is a 1e-10 effect.
- (c) Ruled out: the draw consumes the same `rng.choice` (corewise agrees to 1e-11; the release-internal experiment
  uses one tree and one draw).
- (d) Ruled out: everything gauge-invariant agrees to rounding.

## 4. Judgement and recommendation

**HEAD's adam-on-manifold is a correct implementation of the same documented algorithm.** It follows a different
path that is equally valid. This is neither a regression nor a fix. 2026.5.0 promised no exact iterates here. Its
frontend warning (`t3toolbox/optimizers.py:419`–`:424` at v2026.5.0, unchanged in substance at HEAD `:401`–`:406`)
and its CHANGELOG (`[2026.2.0]`: "`adam` on a manifold geometry warns … its iterates depend on the backend /
representation (measured ~1e-2)") say that the iterates are representation-dependent and that COREWISE is the intended
geometry. `docs/fitting_and_optimization.md` §2.4 pairs `adam` with COREWISE. No released promise is broken. Nothing
in the library needs repair.

What I recommend:

1. **The library: nothing.**
2. **The K4 battery and any later "same fitted tensor as 2026.5.0" claim:** exclude adam on a manifold geometry from
   pins at 1e-10. These rows can be checked only for running and descending, or at the warning's own ~1e-2. A
   tighter check needs a comparison that is gauge-invariant by construction (one step from a shared frame and
   moments). Keep the adam rows on COREWISE, which reproduce 2026.5.0 to 2e-11. This falls in **K4's** scope
   (reviewer 2's item P-5), as a note in its battery description.
3. **The upgrade notes / CHANGELOG (P19, the documentation slice):** add one line, next to the existing P16 note on
   the minibatch scale moving to the misfit: "`adam` takes the same steps up to its `eps` (relative ~1e-10 on
   COREWISE); on a manifold geometry its iterates were never reproducible to rounding (see its warning), and they
   differ from 2026.5.0 at ~1e-3 after a few steps." This is optional but cheap, and it saves the next reviewer this
   investigation.
4. **Not recommended now, for the ledger if anyone wants it:** making the frame deterministic at a degenerate
   spectrum (for example, skipping the SVD of a core that is already orthonormal, or canonicalizing the rotation).
   It would make manifold adam reproducible across rounding, but not gauge-invariant: ragged, uniform and jax would
   still disagree, as the warning says. The principled fix is a Riemannian Adam with moment transport and a
   coordinate-free second moment, which is new design work, not a refactor item.

## 5. What I did not establish

- Uniform: I did not trace the frame gauge on the uniform layer. Its frame sweep uses the same SVDs through
  `pad_safe_svd`. Its 1e-14 sensitivity (3.9e-4 at step 2 in 2026.5.0) and its release-internal ragged-vs-uniform
  difference (2.3e-4) show the same behaviour.
- jax/float32 and `use_jit=True`: not run, since all runs were eager numpy float64 as instructed.
- Other problems: only the reviewer's single problem was measured. The `H0` noise block is specific to its ranks
  (a square first left frame core). The degenerate spectra after a retraction are general, because the T3-SVD always
  returns orthonormal cores. So the amplification should be generic, but I measured it only here.
- Exactly how LAPACK breaks the tie at a repeated singular value (which input bits decide it): not examined.
