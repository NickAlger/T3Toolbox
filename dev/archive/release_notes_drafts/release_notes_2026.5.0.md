Three headlines. **The store rename** (breaking): the frame stores `up` and `down` swap names, so that a store is
named for the side of its edge that its cores occupy, as `left` and `right` always were. Some names keep their
spelling and now mean the other store, so stale code need not raise. Every number is bit-identical; names, letters
and messages change. Upgrade notes: `docs/release_notes.md`, "Upgrading from 2026.4.0". **Phase timing for
`newton_cg`** (`timing=True`): each row's wall time split into phases (the local model's build, the gradient, CG,
the trials, the callback, the rest), with jax's compile wait beside each, at a cost within the run-to-run noise
(user guide: `docs/fitting_and_optimization.md` §4.13). **Starting with Gauss-Newton and switching to the exact
Hessian** (`hessian='switch'`): `newton_cg` switches for good once the exact model has predicted the objective
clearly better on consecutive steps (§4.14). Both additions are opt-in; no default changes.

**Measured** (the switch; A100, the uniform layer under `use_jit` in x64, `gtol_rel=1e-3` on the default `'zero'`
reference, at most 300 Newton steps a level, the Darcy rank-continuation ladder of the downstream T3Polynomial
project, 2026-11-14). On 10 points × 100 directions (six levels to rank 24) from the library's own start frame, the
switch took 223 Newton steps and 6,303 CG iterations in 177 s (net of compile and display), against 267 / 10,751 /
275 s for `hessian='exact'` and 1,625 / 24,682 / 427 s for Gauss-Newton with the line search (the default), which
stopped at the step cap on 4 of the 6 levels; in Gauss-Newton apply-equivalents at measured cost, 19,794 against
33,309 and 24,682. It switched on every level after 5–8 Gauss-Newton steps, its tracking took 3 % of its time, and
at the level the validation error selected its errors were no worse than Gauss-Newton's. The same pair on a laptop
CPU agreed: 219 against 277 Newton steps, 13,068 against 16,777 s. **It is not a uniform win:** restarted from the
aligned frame (`padded_from`), the exact Hessian took 231 Newton steps to the switch's 303, and at 20 points × 1000
directions (eleven levels, inner TT rank to 50) the two were even at both starts (switch / exact 287 / 291 Newton
from the library start, 308 / 288 from the aligned), with the same best test error.

### Changed — breaking

- **The frame stores `up` and `down` have swapped names: a name that kept its spelling now means the other store.**
  These are listed first because nothing catches them: they need not raise, and when one does the message does not
  name the width. Same spelling, other store:
  - `up_ranks` / `down_ranks` (`T3Frame`, `T3FrameWeights`, `UT3Frame`, `UT3Variations`, `UT3FrameWeights`);
  - `T3FrameWeights.up_weights` / `down_weights`, `UT3FrameWeights.up_weight_supercore` / `down_weight_supercore`,
    `UT3FrameMasks.up_mask` / `down_mask` and `UT3VariationsMasks.variations_up_mask` / `variations_down_mask`
    (dataclass fields, so also constructor and `dataclasses.replace` keywords);
  - the `up_ranks=` / `down_ranks=` keywords of `ranks.frame_has_minimal_ranks` and `ufv_masking.ufv_make_frame_masks`;
  - the width properties `nU` / `nD` (`UT3Frame`, `UT3Variations`, `UT3FrameWeights`) and the width keywords `nU=` /
    `nD=` (`UT3Frame.from_t3frame`, `UT3Variations.from_t3variations`, `UT3FrameWeights.from_t3frameweights`,
    `UT3Tangent.from_t3tangent`, `ufv_conversions.t3frame_to_ut3frame`, `t3variations_to_ut3variations`,
    `t3frameweights_to_ut3frameweights`, `ufv_masking.ufv_make_frame_masks`). `nD` is now the down store's width
    (the Tucker factors' rows) and `nU` the up store's (the TT-shaped cores' mode leg).

  At a minimal frame both stores have the same ranks, so stale code returns plausible numbers and is wrong only at
  slack. A stale width keyword pads the other store; it raises only when the swapped width is below that store's
  ranks, and then from inside numpy (`index can't contain negative values`). The new meaning: the **up** store is the
  TT-shaped cores above each Tucker edge (up-orthogonal, built by `up_orthogonalize_tt_cores`), the **down** store
  the orthonormal Tucker factors below it (down-orthogonal, `down_orthogonalize_tucker_cores`). In 2026.4.0 the two
  words named the direction the cores' edges point, which is the other way round and disagreed with those method
  names. Not aliased, as for `GaussNewtonModel` in 2026.3.0: a meaning swap cannot be aliased.
- **Renamed, so stale code raises** (`AttributeError` or `TypeError`): `T3Frame.up_tucker_cores` →
  `down_tucker_cores` and `T3Frame.down_tt_cores` → `up_tt_cores` (dataclass fields, so also constructor and
  `dataclasses.replace` keywords); `UT3Frame.up_tucker_supercore` → `down_tucker_supercore` and
  `UT3Frame.down_tt_supercore` → `up_tt_supercore`; the backend keywords `up_tucker_cores[_dot]=` →
  `down_tucker_cores[_dot]=` (`probing.compute_xi`, `compute_deta_tilde`, `compute_deta_tilde_tangent`;
  `sampling_derivatives.compute_deta_tilde_jets`, `compute_deta_tilde_tangent_jets`) and `down_tt_cores[_dot]=` →
  `up_tt_cores[_dot]=` (`probing.compute_eta`, `compute_sigma`, `compute_tau`, `compute_dxi_tilde`,
  `compute_dxi_tilde_tangent`; `sampling_derivatives.compute_sigma_jets`, `compute_tau_jets`, `compute_dxi_tilde_jets`,
  `compute_dxi_tilde_tangent_jets`).
- **`update` takes a tuple of single store letters in the new meaning** (`T3Tangent.align_padded`,
  `UT3Tangent.align_padded`, `padded_frames.tv_align_padded_frame`, `uniform_padded_frames.utv_align_padded_frame`):
  `'D'` down, `'U'` up, `'L'` left, `'R'` right, any order, default `('D', 'U', 'L', 'R')`; the two-colour passes are
  `('D', 'L')`, then `('U', 'R')`. Convert a 2026.4.0 string letter by letter (`'U'` → `'D'`, `'O'` → `'U'`, `'L'`
  and `'R'` kept) and split it: `'ULRO'` → `('D', 'U', 'L', 'R')`, `'UL'` → `('D', 'L')`, `'RO'` → `('U', 'R')`.
  Every `str` raises:

  ```
  ValueError: update must be a non-empty tuple of the store letters 'D', 'U', 'L', 'R' without repeats (D down, U up, L left, R right), e.g. ('D', 'L'); got 'ULRO'; that is the 2026.4.0 form, whose 'U' was the Tucker store (now 'D') and 'O' the TT-shaped store (now 'U'): swap each letter and pass a tuple, e.g. 'UL' -> ('D', 'L'), not ('U', 'L'), which now means up and left
  ```

  A tuple or list of the old letters, which 2026.4.0 also accepted, raises only if it holds `'O'`; otherwise it runs
  with the new meaning: `('U', 'L')` now updates the up and left stores.
- **Migrate in one pass.** Two `sed` passes undo each other. Swap every name at once, longest first, and only these
  (never a `*_orthogonalize_*` or `*_svd*` name, whose words are unchanged):

  ```python
  import re
  SWAP = {'up_tucker_cores': 'down_tucker_cores', 'down_tt_cores': 'up_tt_cores',
          'up_tucker_cores_dot': 'down_tucker_cores_dot', 'down_tt_cores_dot': 'up_tt_cores_dot',
          'up_tucker_supercore': 'down_tucker_supercore', 'down_tt_supercore': 'up_tt_supercore',
          'up_ranks': 'down_ranks', 'down_ranks': 'up_ranks',
          'up_weights': 'down_weights', 'down_weights': 'up_weights',
          'up_weight_supercore': 'down_weight_supercore', 'down_weight_supercore': 'up_weight_supercore',
          'up_mask': 'down_mask', 'down_mask': 'up_mask',
          'variations_up_mask': 'variations_down_mask', 'variations_down_mask': 'variations_up_mask',
          'nU': 'nD', 'nD': 'nU'}
  pattern = re.compile(r'\b(' + '|'.join(sorted(SWAP, key=len, reverse=True)) + r')\b')
  source = pattern.sub(lambda m: SWAP[m.group(1)], source)    # then review the nU/nD hits: they may be your own names
  ```

  `\b` treats `_` as a word character, so `up_mask` does not match inside `variations_up_mask`, nor `up_tucker_cores`
  inside `up_tucker_cores_dot` (hence its own entry). `rL` and `rR` are unchanged. The `update` strings need the hand
  edit above.
- **What does not change.** Positions: `T3Frame.data` and every rank, mask, weight and uniform tuple keep their order,
  which now reads `(down, up, left, right)`, so `up, down, left, right = frame.data` keeps working (rename the locals
  to read right), and so do positional width calls (`UT3Frame.from_t3frame(F, N, 7, 5)`). Saved files load
  unchanged (`save`/`load` key arrays by position). Every number is bit-identical, seeded `padded_seed` /
  `cone_seed` streams included. The orthogonalization and SVD method names (`down_orthogonalize_tucker_cores`,
  `up_orthogonalize_tt_cores`, `up_svd`, …), every optimizer keyword, and every other public name are unchanged.
- **Text only:** the reprs (`T3Frame(… down_ranks=…, up_ranks=…)`, `UT3Frame(… nD=…, nU=…)`) and every error message
  that names a store use the new words.

### Changed

- **Letters in the docs, docstrings and math notes.** Diagrams, equations and shape comments write the stores `D`,
  `U`, `L`, `R` with widths `nD`, `nU`, `rL`, `rR` (`docs/frame_variations.md`, "Four rank stores"); a T3's own cores
  `B`, `G` (the corewise frame is `(B, G, G, G)`: `B` substituted for `D`, `G` for `U`, `L`, `R`); a
  variation-shaped array `V` or `H` by its shape, whatever computed it (e.g. the transposes' outputs `V_tilde`,
  `H_tilde`); the jet shift `sh` / `shᵀ` (was `D` / `U`; the functions `_shift_down` / `_shift_up` keep their names);
  the derivative an upright `d` (`dΦ`); edge variables' travel directions with `-ward` (`upward`, `adjoint-upward`),
  so a bare up or down always names a store. All six math notes are converted, the T4S-notation ones included; each
  states the correspondence once: T4S writes U, O, P, Q for our D, U, L, R; its δU is our V (`tucker_variations`),
  its δG our H (`tt_variations`). Docs and changelog entries before 2026.5.0 wrote `U` for the Tucker factor and `O`
  for the TT-shaped core.

### Fixed

- **The verbose display names the `'cone'` reference.** A converged `newton_cg` row with `g0_reference='cone'` ended
  "converged (‖g‖ ≤ gtol·‖g₀‖)", naming no reference; it now ends "…, g₀ = cone (aligned zero tensor))", as the other
  references do.
- **Messages.** Eight runtime error messages no longer end with an internal review code, and the ones that named a
  "sample stack" or an "A-block" now say probe stack and old block, the words the docs use (`docs/glossary.md`).

### Added

- **Phase timing for `newton_cg`: `timing=True`** (keyword-only, after `cone_seed`; backend and frontend, which
  forwards it only when set). Each history row's `wall_time` window is split into phases: the local model's build
  (`frame`, `sweep`, `companion`, `residual`, `curvature`), `gradient`, row 0's `reference`, `cg`, `forms`, every
  trial's `trial_retraction` and `trial_objective`, the previous row's callback and a `remainder`; on a jax run each
  phase also carries jax's compile wait (from `jax.monitoring`; `None` on numpy and on jax 0.4.30, which cannot
  unregister a listener). The run's one-offs are recorded too: the setup, `padded_from`'s alignment, the seconds per
  pass of the alignment and of the `'cone'` reference, the last callback. It changes no number: `x` and every other
  `stats` field are bitwise the untimed run's, the `wall_time` clock readings aside. With `timing=False` (the
  default) nothing is read or synchronized and every output, the display included, is the untimed run's (clock
  readings aside). User guide: `docs/fitting_and_optimization.md` §4.13.
  - `NewtonInfo.timing`: a `NewtonTiming` per row (`window`, `seconds` and `compile_seconds` as `PhaseSeconds`,
    `trials`, `accepted_retraction`; row 0 adds the one-offs), `None` when off; not a history field. Both records are
    in `backend.optimizers`. (`PhaseSeconds.tracking` times the `hessian='switch'` tracking product, below.)
  - `stats['timing']`, a plain dict: `total`, `setup`, `alignment`, `alignment_passes`, `reference_passes`,
    `last_callback`, `phases`, `compile`, `cg_per_iteration`, `rows`; `total` is the sum of the setup, the alignment,
    the rows' windows and the last callback.
  - The display (`verbose=True`, `backend.optimizer_display.make_newton_display`): a `time` line under each timed
    row's header and a closing table after the run's last row.
  - The geometry members `aligned_padded_frame(..., timing=False)`, ragged and uniform: `timing=True` adds a third
    element, the seconds per pass (`None` under the uniform whole-loop jit). The optimizers pass `timing` only to a
    member whose signature names it, so a custom member without it keeps working.
  - `backend.common.tree_block_until_ready(tree)`: wait for every jax array in a pytree (a no-op without one).
  - **Cost.** Every phase waits for its results, which serializes a jax run. Measured on a laptop CPU (AMD Ryzen 7
    3700U; numpy 2.4, jax 0.10.2 in x64), timing on against off differed by −4 % to +2 % on numpy, eager jax and
    `use_jit`, ragged and uniform, at d = 3 and d = 6: within the run-to-run noise. On an A100 GPU the same cases and
    a downstream level differed by −1.4 % to +3.1 %, also within the noise.
- **Starting with Gauss-Newton and switching to the exact Hessian: `newton_cg(hessian='switch')`** (backend and
  frontend). The run starts with Gauss-Newton and switches to the exact Hessian for good once the exact model has
  predicted the objective clearly better: after each countable step (the full model step taken: an accepted
  trust-region trial, or an Armijo step with `α = 1`), one curvature product gives the exact model's miss
  `e_N = |Δf − m_N(s)|` beside Gauss-Newton's `e_GN = |Δf − m_GN(s)|`, and `switch_k` consecutive steps with
  `e_N < switch_tau·e_GN` switch, from the next point on (defaults: four times better, twice running). A miss, a
  rejected trust-region trial, a line-search backtrack, the `−g` fallback, a step forced by
  `on_line_search_failure='accept'`, or two errors at the objective's rounding level (`1000·ε·(‖ω⊙y‖·‖ω⊙r‖ + |f|)`,
  `ε` the residual dtype's) resets the count. The default step control is the trust region, whose radius carries
  across the switch; each call starts in Gauss-Newton. Before the switch the run is the Gauss-Newton run with the
  same step control, step for step; after it, the exact run resumed at that point. The rule comes from the
  maintainer's nicks-optimizers (https://github.com/NickAlger/nicks-optimizers). User guide:
  `docs/fitting_and_optimization.md` §4.14.
  - Four keyword-only options after `timing`, each `None` by default and a structural error without
    `hessian='switch'`: `switch_tau` (`0.25`; in `[0, 1)`; `0` tracks and never switches), `switch_k` (`2`; an int
    `≥ 0`; `0` is exact from iteration 0), `switch_cg_forcing_power` (`1.0`, the forcing power from the switch on;
    `cg_forcing_power` stays the Gauss-Newton phase's) and `switch_track` (`'countable'`, or `'all'`: the product on
    every Gauss-Newton-phase step, the non-countable ones reported but never counted). An option the run would not
    read raises too (`switch_tau` or `switch_track` with `switch_k=0`; `switch_k` or `switch_cg_forcing_power` with
    `switch_tau=0`).
  - The rows: `NewtonInfo.hessian` is now the row's model (`'gauss_newton'` or `'exact'`; the run's mode, as before,
    outside switch mode). Five new fields, `switch_e_gn`, `switch_pKp`, `switch_e_n`, `switch_count` and
    `switch_fired`, are `None` outside switch mode and in `stats['history']` only in switch mode. On a
    Gauss-Newton-phase row `lm` is the Gauss-Newton view of the point's exact-mode build, and the row equals the pure
    Gauss-Newton run's row apart from the `switch_*` fields and `wall_time`.
  - `stats`, in switch mode only: `hessian` (`'switch'`), `switch_track` and `switched_at` (the index of the first
    row whose model is exact; `None` if the switch never fired).
  - The display: each Gauss-Newton-phase step row's header ends with `sw <e_N/e_GN> ×<count>`, the switching row
    with `⇒ exact`. With `timing=True` the tracking product is the `tracking` phase (the `track` cell).
  - `least_squares_problem(hessian='switch')` sizes `chunk_size='auto'` as `'exact'`. `Problem.local_model` and the
    `fitting` `*_model` factories keep their two modes (a model has one Hessian).
  - Cost: each Gauss-Newton-phase point is built once, in exact mode (one misfit transpose, as in either pure mode,
    plus the curvature data), and each tracked step adds one curvature product; under `use_jit` CG compiles at most
    two programs per call, the Gauss-Newton one shared with a pure Gauss-Newton run. With `hessian` other than
    `'switch'` every run is bitwise unchanged.
  - Messages: the invalid-`hessian` messages of `newton_cg` and `least_squares_problem` list `'switch'`, and
    `newton_cg`'s `curvature_damping` with Gauss-Newton now reads "... only meaningful with hessian='exact' or
    'switch'".
