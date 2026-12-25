# Performance options: the plan

Agreed with the maintainer on 2026-12-24, after a design session and a battery of measurements on four A100s. **Read
this page first.** It says what is settled, what is being built and in what order, and where the evidence is. The
unit pages of U5, U6 and U10 (`dev/units/contractions/`, `benchmark/`, this folder's `README.md`) are older; where they
disagree with this page, this page is later.

The evidence, all in `design_session_2026-12/`:

| File | What |
|---|---|
| `findings.html` | what the GPU session found (findings B1 to B20), the maintainer's questions against the data, the design's second draft |
| `first_draft.html` | the first draft: what the code does today (section A), what an option is (section B) |
| `RESULTS_LOG.md` | every table of the session, in the order it arrived |
| `results.tar.gz` | the raw result lines (about 2,200 engine cases, 2,800 single-contraction cases, the whole-fit ledgers) |
| `harness/` | the measuring harness that produced them (`README.md`, `SPEC.md`), and `prototype_hooks.diff`, the four hooks it needs in a copy of the library |
| `scouts/` | four reports read from the code on 2026-12-23: the engine's execution, the contraction interpreters, the optimizer loop and its compilation, the history of the knobs |

## Where the work stands

Update this table when a slice lands. A slice is done when its tests pass and it is committed and pushed. The report of
the slices built on 2026-12-24, with the choices the maintainer might have made differently: `REPORT_2026-12-24.html`.

| # | Slice | State |
|---|---|---|
| 1a | The engine runs the leading sample axes in sequence (`chunk_ndim=`) | done 2026-12-24: `sampling_variables(chunk_ndim=)`, section "The samples in sequence" of `sampling_variables.py`; tests `tests/test_samples_in_sequence.py` |
| 1b | The plan record, from the optimizers to every engine call; chunking a batch | done 2026-12-24: `Plan` in `backend/optimization/fitting.py` (frontend `t3toolbox.fitting.Plan`), required by `fit_variables`; `batch.chunked(B)`; tests `tests/test_plan.py` |
| 2 | The order hook: which pair first, a rule per backend, the carried jet's new default | done 2026-12-24: `contract(first=)`, `jet_contract(first_pairs=)`, `sampling_variables(first_pairs=)`, `sampling_steps.THREE_OPERAND_STEPS`; tests `tests/test_sampling_first_pairs.py` |
| 3 | Three settings: loop or scan over jet orders; sites at once; what a model holds | done 2026-12-24: `sampling_variables(over_orders=, sites_at_once=)`; `Plan` has `first_pairs`, `over_orders`, `sites_at_once`, `hold`; `recomputed_names(model)`; tests `tests/test_sampling_settings.py`, `tests/test_plan.py` |
| 4a | Choosing values: a plan within a memory budget | done 2026-12-24: `plan_within(geometry, batch, x0, memory=)` returns the plan, the chunk size and the memory it predicts; tests `tests/test_plan_within.py`. Run on a GPU the same day: see "Run on real GPUs" below |
| 4b | Choosing values: a measured plan | done 2026-12-25: `measured_plan(geometry, batch, x0, memory=)` starts from `plan_within`'s answer, times the fit's Hessian product one setting at a time (the chunk at a quarter, half, double and four times; which pair first, unless `pairs=False`) and returns the plan, the chunk and the table; tests `tests/test_measured_plan.py`. Run on a GPU 2026-12-25 (`compile_ledger_2026-12-25/measured_plan_gpu.py`): the product became 1.06 to 1.68 times faster on eight large problems without the pairs, and 1.47 times from the pairs alone on a medium apply fit. The maintainer then made `pairs=True` the default and added the quarter size |
| 5 | Sharding | done 2026-12-24: `sampling_variables(mesh=)`, `Plan(mesh=)`; the start of a scan is marked by `common.vary_alike`; not on jax 0.4.30; tests `tests/test_samples_on_devices.py` (four virtual CPU devices; they pass on four real GPUs) |
| B | One compiled program: every jax call of the engine, and the parts of an optimizer's step under `use_jit` | done 2026-12-25: the setting `compiled` (engine call and `Plan`, default on; `0eba4be03`), the geometry's members and the model's functions as programs under `use_jit` (`17fa38ae8`, `aa579af3f`). One rank level of the small ladder on one CPU: 138 compiles became 14 on ragged, 280 became 14 on uniform; a second run compiles nothing. On four A100 (2026-12-25): 500 to 1,300 compiles a ladder became 56 to 70 |
| Docs | Ragged against uniform; the float32 warning and the two GPU settings | done 2026-12-24 (`docs/howdoi/gpu.md`, `ragged_uniform.md`, the warning in `t3toolbox/optimizers.py`) |

## State on 2026-12-25: the arc is closed

Everything the maintainer asked for is built, pushed, measured on GPUs twice, and CI is green on it. The closing
page for him: `REPORT_2026-12-25.html`. The sections below this one are the record of how it got here; the records
of the two GPU sessions are `gpu_validation_2026-12-24/` and `gpu_closing_2026-12-25/`.

**What the closing session on four A100 found** (`gpu_closing_2026-12-25/RESULTS.md`):

- Compiles of a rank ladder: 643 to 70 and 1,330 to 70 (small, ragged and uniform), 507 to 56 and 1,014 to 56
  (medium), 510 to 56 and 1,043 to 56 (large): 14 a level on both layouts. A first fit of the small and medium
  ladders took 22 to 35 s where the library of the day before took 48 to 99 s on the same machine; a steady fit 2.4
  to 4.6 s where it took 9.4 to 13.3 s. `Plan(compiled=False)` was slower in every ladder.
- Peak memory of one call, compiled over not: ragged 0.62 to 1.06 times except a Gauss-Newton product called on its
  own (1.1 to 2.5 times); uniform 0.48 to 0.68 times. So `compiled=True` stays the default on both layouts.
- A ragged fit with many modes and jets: at 64 modes the first run took 58.1 s compiled against 59.4 s not, a
  second run 1.35 s against 20.5 s.
- `measured_plan`: 1.68 times per product on a ragged exact product with jets at 60 GB (a chunk of 32,768 in place
  of 8,192, and the longer hold list), 1.06 to 1.23 in the other cases; the pairs gained 1.47 times on a medium
  apply fit in 190 s and nothing on a medium exact fit with jets in 20 minutes. By the maintainer's decision
  `pairs=True` is its default: "The measured_plan serves as a more in-depth tool that the power user may use to
  squeeze out maximum performance for specific situations; they can be expected to do their due diligence before
  using it. Let's make sure to explain that the pairs search is slow."
- `plan_within`: no chunk of one sample; the hold list kept at the larger budgets; the real peak 0.999 to 1.064
  times the prediction in 33 of 36 cases, the other three being the fault below.
- Four GPUs against one: 3.98 and 4.21 times per Hessian product, 3.8 and 4.0 times per warm fit.
- A fault, fixed the same day (`48cc846c7`): under `use_jit` a finished model's arrays stayed in memory until
  Python's collector ran (`partition_static` and `rebuild_static` were closures that call themselves). With the fix
  the three fits that had gone over a 16 GB budget peak at 1.01 to 1.02 times the prediction.

**His answers of 2026-12-25:** the sampling methods take `compiled=` (72 functions, `a101b5064`); the norm of a
tangent and the gauge residuals were fixed at extreme sizes (`5c8a59628`); one switch for the engine's calls and the
optimizer's programs is fine; a how-do-I page on plans (`docs/howdoi/plans.md`).

**Left for later, each known to him:**

- A different default pair for the two sweep steps of an apply product on jax (the 1.47 above); not changed.
- Norms still taken by squaring: `COREWISE.norm` of a corewise tangent, `corewise_norm` with `corewise_err` and
  `corewise_relerr`, `allclose` of frames and base points; `norm(use_orthogonalization=False)` by design.
- `tests/test_t3m.py::test_wide_legs` (unseeded; its bound of 2 fails for about one seed in eight) and
  `tests/test_augmented_frame.py::TestStepInvariances::test_float32` (intermittent).
- The relative misfit weight `1/|y|` is gone for probes with the sample-dependent weights.
- `measured_plan` finds the steps a product uses by replacing `contractions.jet_contract` for one tiny product (not
  thread-safe); the measured plan was not rerun on a GPU after the quarter-size candidate was added.
- Section 4.13 of the fitting docs lists old phase names and a compile table from before the compile work.
- From before: minibatch draws from a batch split over devices; the stale text list; traced masks and the padded
  rank ladder (a later arc; the maintainer is planning it in `dev/unbundled_masks_recon/`, his own folder).

## Next: decided by the maintainer on 2026-12-24, after the report

He read `REPORT_2026-12-24.html` and answered it. In his order of work:

1. **The measured plan (slice 4b): "Let's do this next."**
2. **One compiled program per engine call (slice B): "Let's do this too."**
3. **Run what was built on real GPUs.** He starts a runpod (the last one: four A100 80 GB, reached by ssh; ask him
   for the command). What to run there: `plan_within`'s account against real peaks; a sharded fit on four GPUs; the
   order rules on the exact Hessian product; whole-fit compile ledgers for slice B; then the measured plan itself.
   The harness of `design_session_2026-12/harness/` must first be ported: it sets prototype hooks and calls
   `fit_variables` without a plan; the library now has every setting as an argument.
4. **The default trust radius: a little larger: done 2026-12-24.** It is 1.1 times the Gauss-Newton Cauchy length, so
   that the first Gauss-Newton CG step is inside the region; `tests/test_plan.py` is back on the default. His words: "Make
   the default trust region radius a little larger, like R=1.1*R0."
5. **Why ragged reached 0.70 where uniform reached 0.97: answered 2026-12-24** (the section "The ledger question"
   below). Not a difference between the layers: a bug in the retraction, shared by both and fixed, and a test problem
   with too few effective samples.
6. **The name `chunk_ndim`** was chosen by the maintainer on 2026-12-24 and the rename is done (the dated report and
   findings pages still say `at_once`).
7. **Noted for later, not now:** minibatch draws from a batch split over devices (they gather silently under
   `use_jit`; per-device draws would change the stochastic optimizers); the stale or false text met on the way
   (`t3toolbox/optimizers.py` calls uniform "the speed path"; `docs/user_guide.rst` describes
   `optimizers.least_squares_problem`, which does not exist; the glossary says the identity regularizer is scaled by
   `batch/n` in minibatch steps and the code does not; adam's manifold warning points one frame too high; the
   `_parse_arguments` docstring says `fit_variables` calls it).

**Run on real GPUs, 2026-12-24** (item 3 above; four A100 80 GB; tables in `gpu_validation_2026-12-24/RESULTS.md`,
the page for the maintainer `REPORT_2026-12-24_evening.html`):

- The settings' own tests pass on a GPU, the split over devices on four real ones.
- `plan_within`'s account against the real peak, 39 fits: ragged 1.000 to 1.064 times the prediction (at most 0.4 GB
  more); uniform 1.02 to 1.57 times, because the optimizer held a numpy batch twice while moving it to the device.
- A fit split over four GPUs: 3.95 and 4.18 times faster per Hessian product, 3.1 to 3.2 times per warm Newton step,
  the same objectives to 1e-13. Awkward: every array is placed by hand; the number of chunks must be a multiple of
  the number of devices.
- Compiles: 500 to 1,300 a ladder. One program per engine call removed 9 to 11% of them. In one level (small ladder)
  the engine made 16 of 138 compiles on ragged; the retraction 58 and the frame at the new point 33 (uniform: 31,
  105 and 108 of 291).
- Which pair first on the exact product: with jets nothing beat the default by more than 7%; without jets (apply,
  ragged) two steps gained 24% together. Two pairs took XLA about 355 s to compile at 65,536 samples.
- The chunk: time is not monotone in it; `plan_within`'s limit of 4 GB of scratch stopped at 8,192 samples where
  32,768 was 1.6 times faster for an exact product with jets, most of it XLA's dot merger.
- Faults found and fixed the same day: a ragged fit with exactly six modes failed (`4b17aa2e5`); `plan_within`
  could return a chunk of one sample, raised an opaque error with a mesh, and the batch was held twice on the device
  (see the commit after `4b17aa2e5` that names them).
- **Put to the maintainer and answered the same evening.** The work that follows from his answers, in order:

  1. **T3-SVD in float32 at large norms** (`ut3svd` gives nan at about 1e25). His words: "Can we apply a simple
     scaling to fix this problem (in both the uniform and ragged layers), similar to how we dealt with the embeding of
     a tangent vector as a doubled ranks T3? If it is easy let's do it."
  2. **Weights that depend on the sample are removed.** His words: "It's a rather un-natural operation since the
     weights are properly understood as defining a certain kind of data space inner product, and the inner product
     shouldn't depend on the sample. ... we are seeing the downsides of putting an experimental feature which hasn't
     been fully thought out into the library. So I say just remove it. Other dimensions of weighting remain." And for
     entries: "Remove sample-dependent weights and go with the first option (chunked(B) asks for a sample count where
     needed)." What takes its place, which he asked about ("To what degree can the current functionality of
     per-sample weights be simulated without actually having the feature?"):
     - The measured value is homogeneous in the sample's vectors, jets included: degree d for an apply, degree d-1
       for each probed vector. So a weight `s >= 0` on a sample is that sample rescaled: for an apply, one vector
       times `s` (or each times `s^(1/d)`) and the data times `s`; for a probe with `d >= 2`, every vector times
       `s^(1/(d-1))` and the data times `s` (one weight per sample and mode works too). The objective, the gradient,
       both Hessian products and the block sums are then those of the weighted problem; only what keeps the sample
       axes (the residual, `Jp`) comes out multiplied by `s`. It belongs in `data_preparation`, beside the
       rescaling of modes, as a recipe.
     - Not simulated: entries (the sample is an index; only by writing an entry as an apply of unit vectors), the
       probe of a one-mode tensor (it does not depend on the sample), and a weight that varies inside one probed
       vector from sample to sample.
     - A zero weight is a zero sample. So `chunked(B)` pads an apply batch, and a probe batch with `d >= 2`, with
       zero vectors and zero data: they add exactly zero to every sum, and no weight is needed. For an entries
       batch and the probe of a one-mode tensor it asks for a number of samples that is a multiple of `B`: a stated
       limitation. (The alternative he did not take: an index one past the end read as the zero vector.)
  3. **Compiling: both places.** His words: "How about we do both? Compiling the bigger chunks of work in the
     optimization functions under use_jit is definitely something we should do. But jitting at the sampling engine
     seam under jax is useful for anyone using it, not just the fitters." So: every jax call of the engine is one
     compiled program (as a call in sequence and a call with a mesh already are), with no new setting, since
     `jax.disable_jit()` switches it off; and under `use_jit=True` the optimizers compile the retraction and the frame
     at the new point (and the smaller pieces around them) as one program each. Known cost: on uniform the masks are
     static, so a change of ranks at the same padded widths compiles a call again.
  4. **The measured plan**, as recommended: start from `plan_within`; time the fit's own Hessian product with the
     chunk at half, the same and double (where memory allows), jets by loop or scan, the sites at once (uniform),
     the longer hold list (where memory allows); return the fastest plan, the chunk and the table. Which pair first
     is searched only on request (some pairs take XLA minutes to compile, and a compile cannot be interrupted from
     inside the process). Built after item 2, since the padding changes the memory it reasons about.
  5. **Tests do not rely on the exact path of an optimization.** His words: "Optimization paths naturally can easily
     deviate from each other based on very small differences, even numerical rounding differences from computer to
     computer, and this is fine. The issue is the test relying on exact repetition of an optimization path." Two
     tests changed for it (`762951a63`): a cap of 40 steps on a fit that takes 36 here and more on CI, and two
     pinned step counts. Not looked at: `tests/test_t3m.py::test_wide_legs`, which draws unseeded tensors and asserts
     a truncated product's error is at most twice the T3-SVD's; over 300 seeds the ratio was above 2 in 35 (most
     3.54). Whether 2 is the right bound is his.

His other answers: `fit_variables` requiring the plan, `mesh` refused on jax 0.4.30, `plan_within` returning plain
data, and no separate reviewer: all "Ok". What `hold` means (D3 of the report) was explained to him with code on
2026-12-24: the engine's interface is unchanged (the caller names what it wants in `want` and hands values back as
`held=`); the choice of what a model keeps is in the fit layer (`Plan.hold`, and `fit_variables(later=)`, which
computes at the build what later queries read). An alternative was put to him (`fit_variables` returning exactly
what it is asked, the model's build naming what it keeps); his answer: "This design with later= is fine for
fit_variables. I see the value in it." So it stays as built.

**How to write about performance, his words:** "I want to be careful with phrases like 'Run time is never worse'.
Other agents without your context may interpret this too harshly and reject any microscopic increase in run time.
For example, if before it takes 1 second and after it takes 1.001 seconds, that is not a fail, that is noise. And
even if it takes a little bit more time and the cost is real, if the difference is small it is probably not worth
making an exception." So a note says what was measured and by how much, and a small cost is not a reason for a
special case.

### The ledger question

One whole-fit run of the design session (`design_session_2026-12/harness/fit_ledger.py`, results in
`results.tar.gz`: `ledger.jsonl`, `ledger_ragged.jsonl` and the other `ledger_*`), medium ladder:

- **The problem:** a random T3 target, `d = 8`, every mode size 128, Tucker ranks 16, TT ranks (1, 16, ..., 16, 1);
  apply kind without jets; 200,000 samples, each a unit-norm Gaussian vector per mode; data = the target's applies
  plus noise of 1e-3 of their rms; seed 0. **The same target and the same data in every run.**
- **The fit:** rank continuation over the levels 4, 8, 12, 16 (Tucker ranks all `r`, TT ranks (1, r, ..., r, 1)); the
  first level starts at the zero tensor, each later one at the previous solution padded with zeros
  (`X.resize`); `newton_cg(MANIFOLD, ..., max_newton=15, use_jit=True)`, Gauss-Newton, all other arguments default.
  Every level used all 15 steps.
- **The numbers are training errors** (rms of the residual over rms of the data, on the 200,000 samples fitted);
  there was no validation set.
- **Results, by level:** ragged 0.96, 0.90, 0.82, 0.70. Uniform 0.99, 0.98, 0.98, 0.97, and the same to two digits in
  four uniform variants (padded per level, padded alike, true float32, and numpy on the CPU without jit). The small
  ladder (`d = 6`, mode size 64, true rank 8, 20,000 samples, uniform only): 0.90, 0.80, 0.70, 0.57.
- **What that already says:** the four uniform runs agree with each other on the same data, so the gap is between the
  layers, not run-to-run noise; and it is there at the first level (0.96 against 0.99), which starts from zero with no
  earlier level's solution, so it is not only the padded warm start. Nothing here separates "a different but
  legitimate start frame at the zero tensor, in fits far from converged" from "a bug".
- **His hypotheses:** the tensor is not compressible at these ranks and 0.7 is overfitting; natural variation;
  differences in the warm start; a bug. His further points (2026-12-24): the target has no spectral decay; 15 Newton
  steps are few; his expectation is little at the lower ranks, then the noise level at the true rank, when the
  samples outnumber the manifold dimension and Newton converges; scale each mode by diag(1/i^2) for the normal
  regime; try no noise and tighter tolerances. "Here the goal is to make sure things are working as expected and we
  don't have a bug. We are not doing algorithm research."

**Answered 2026-12-24** (scripts and raw results: `layers_check_2026-12-24/`; runs on four A100):

1. **A bug, in both layers: the retraction lost accuracy in proportion to the norm of the tensor.** Relative error
   about `eps * |x|` (and `eps / |x|` for a small tensor): 4e-13 at norm 1, 2e-8 at 1e8, order 1 at 1e17. The
   target of the ledger (`TuckerTensorTrain.randn`, d = 8, mode size 128, ranks 16) has norm 3e17, so the trial
   points of those fits were rounding noise, differently in each layer and each backend: from one common start, the
   objective, gradient norm, slope and curvature along the first step agreed four ways (ragged and uniform, numpy
   and jax), and the accepted step length did not (1, 1/16, 1/2, 1/2). Cause: the T3 of doubled ranks that
   represents x + p held frame blocks (size 1) beside coordinate blocks (size |x|) in one core, and the truncation
   rounds at the size of the largest block. Fixed in the embedding (`tv_to_t3`, `utv_to_ut3`: the coordinates' size,
   a power of 2, is held in the last TT core; in the tied form the centers' size moves to the direction); tests
   `tests/backend/test_retraction_scale.py`. The maintainer chose the place: "implement the fix in the embedding
   itself".
2. **With the target scaled to norm 1 the layers agree**: identical after six steps from a common start, and to two
   or three digits at every level of the ladder (zero-padded warm starts still differ a little: a rank-deficient
   point has no preferred frame, `docs/fitting_and_optimization.md` section 4.11).
3. **The flat-spectrum problem had too few effective samples.** `(sum y^2)^2 / sum y^4`, the number of samples that
   carry the sum of squares, is 6% of the count there (kurtosis 17), so 200,000 samples act like 12,000, below the
   manifold dimension of 38,000: the training error falls (0.64 after 100 steps, without noise) and the validation
   error rises above 1. At d = 8, mode size 32, true rank 6 (manifold dimension 2,364), unit norm: with 12,500
   samples no recovery in 200 steps (train 0.44, validation 1.60); with 200,000 samples and noise 1e-3 the levels
   2, 4, 6 give train 0.96, 0.77, 9.9e-4 and validation 1.01, 0.84, 1.1e-4, converged at the true rank in 12 to 14
   steps, both layers identical; with 1,000,000 samples and no noise 3e-14 at the true rank. T3-SVD truncation of the
   target, for reference: 0.97, 0.81, 0. That is his expectation.
4. **With every mode scaled by diag(1/i^2)** (norm about 5e8 before scaling; full size, no noise): both layers alike,
   0.13, 0.037, 0.011 at ranks 4, 8, 12 (truncation: 0.18, 0.062, 0.022), and 1e-13 at the true rank in about 20
   steps.

**For any later test problem, his words:** "data scaling/equalizing/data space weighting. If the data is given as is
without preparation, a few outliers with big norms (differences in scale powered up to the 8th power) will dominate
the fit." So: scale a synthetic target to norm about 1, prefer a decaying spectrum, compute the effective sample
count before reading a fit that does not converge, and report a validation error beside the training error.

## What is settled

The maintainer's words are quoted. Everything else on this page is the orchestrating session's, and is his to change.

- **An option is a choice among programs that compute the same mathematical function.** Rounding-level differences
  are fine: "We don't care about bitwise equivalence for numerical operations, as long as the algorithm is computing
  the same mathematical function and is roughly equally numerically stable."
- **Its test:** every setting gives the same numbers as the plain call, to rounding, in numpy and under jax.
- **The batch stays plain data.** It does not record how its sample axes are run. His reasons: sampling is a common
  ad hoc operation whose interface must stay light; the backend uses basic data types; a general data structure is
  not coupled to one consumer, and information is supplied "at precisely the level where it is needed and no higher".
- **The shape says the chunks; the setting is one integer.** `chunk_ndim`: a chunk is the last `chunk_ndim` sample
  axes, contracted at once. The earlier sample axes are run in sequence. One value then fits a training batch
  `W = (A, B)`, a validation batch and a drawn minibatch `W = (b,)` alike.
- **The engine takes plain keywords; one frozen record lives in the optimization layer** and is unpacked where the
  batch is unpacked today (`fit_variables`). A test checks that no engine call of an optimizer drops it.
- **One level of chunking, no chunk size per operation** (his answer 2: agree). Measured: two levels used more
  scratch and were no faster (finding B8).
- **The default order rule** (his answer 1: agree): a rule per backend that prices the kinds of contraction (finding
  B3). Until it is validated with jets: smallest intermediate on both backends (slice 2 says why not a fixed pair
  on numpy). Fewest flops is not the default (findings B1, B4).
- **Ragged against uniform** (his answer 3): "Say it in the docs but leave it as is. I have no intention to modify the
  uniform data structure to add end cores as special cases."
- **TF32** (his answer 4: agree): a warning when a fit runs in float32 on a GPU with the default matmul precision,
  naming the setting, and a how-do-I page. The library does not flip the setting.
- **The padded rank ladder and masks as data are their own arc, later.** "For now, I would say we stick to making each
  single rank fit fast and note the padding ladder idea for later." It "still needs a lot of thought".
- **Compiling at the seam of the engine:** "If there are no issues and generally makes the code faster, I'd say let's
  do it." There is one issue (below, slice B), so it is built as a setting and its default decided from measurements.
- **The exact Hessian product is the main cost** of his jetted rank-continuation fits, more than the Gauss-Newton
  product: dearer per CG iteration, used where CG tolerances are tight, and warm starts skip the phase Gauss-Newton
  would handle. So: time the exact product where a fit uses it; the hold setting covers its direction-independent
  rows; the battery's gap is noted under "Not measured".
- **How the work is done:** independently, slice by slice, each built by an implementer agent, committed and pushed
  to `graded-messages` when its checks pass. Come back to the maintainer for a decision about the mathematics, a
  convention or a public name that is in doubt.

Not in this plan: the padded ladder; masks as data; any change to the uniform data structure; any change to the
optimization algorithms (when to switch to the exact Hessian, minibatching, stopping rules).

## The slices

### 1a. The engine runs the leading sample axes in sequence

**What it computes.** `sampling_variables(..., chunk_ndim=k)`. Write the sample group as `W = W_seq + W_once` with
`len(W_once) = k`. The call equals the combination, over the index `s` of `W_seq`, of the same call on the slice `s` of
the sample: a sum over samples is the sum of the slices' sums, and an output that keeps `W` is the stack of the
slices' outputs, in its documented layout. `None` (the default): every axis at once, today's call. `k >= len(W)`: the
same. `k = 0`: one sample at a time. The value never depends on `k`.

**Why it is right** (first draft, sections A and B): every reduction over samples in the engine is a plain sum of
per-sample terms, and nothing couples two samples.

**How.** A driver at the top of `sampling_variables`, which applies that identity literally: slice every argument
that carries `W` along `W_seq` (the sample, `y`, the full weight, held variables, the parts of an incoming message),
call the engine on the slice, combine. So every feature of the engine (open legs, messages, masks, kept `W` in the
blocks) works unchanged inside a slice.

| Output | Combined by |
|---|---|
| the sums (`f`, the norms) | addition |
| blocks summed over samples (`g`, `JtJp`, `Kp`, and their parts) | addition |
| anything that keeps `W` (values, chains, trunks, blocks with `sum_over_samples=False`, outgoing messages) | written into place, slice by slice |
| a held sum that is wanted, the sample's echo | returned as given |

- numpy: a Python loop. jax: a `lax.scan` whose body is one object per set of statics, with the arrays on the carry or
  indexed by the loop counter (`docs/contributor/scan_body_principles.md`). No transpose or reshape of a whole input:
  the first chunking of the library copied its operand that way (91 GB against 1.6 GB).
- Where `W` sits in each argument comes from the engine's own declared shapes. An axis of size 1 that broadcasts is not
  sliced.
- Measured on the prototype: the scan costs no time (B6), XLA's scratch is a fixed part plus a slope times the chunk
  (B9), and inside or outside the jet axes makes no difference to the scratch (first draft, A3).

**Tests.** The identity itself, against the plain call, over: `W` of one, two and three axes; `k` from 0 to
`len(W)`; jets; a stack of directions `K`; a stack of base points `C`; ragged and uniform; the three kinds; held
variables in and out; `sum_over_samples=False`; an open boundary leg; messages; a scan of length 1; numpy, eager jax
and under `jit` (`tests/test_dispatch.py`).

### 1b. The plan record, and chunking a batch

- A frozen record in the optimization layer with a default for every field; in this slice its one field is
  `chunk_ndim`. Fields are added by the later slices (`hold`, `first_pairs`, `over_orders`, `sites`).
- `fit_variables` takes it and unpacks it into the engine's keywords. Every one of its call sites passes it (18 on
  2026-12-23: seven in `LocalModel`, the build, the trial objective, the zero reference, the floor value, the
  augmented start's projection, the display). `LocalModel` holds it as a field. The optimizers take `plan=`.
- A test runs each optimizer with a marked plan and records what every engine call received.
- A helper that turns a batch with a flat sample stack into one with `W = (A, B)`: it pads with samples of weight
  zero and reshapes. A zero sample is not enough: it is not inert for entries, nor for probes at `d = 1`. The result
  is a plain batch. Per-sample outputs then have the padded shape; say so where they are documented.

### 2. The order hook

- `contract` takes the first pair of a three-operand contraction and always runs two pairwise contractions (never
  one multi-operand einsum: that was the 10 to 55 times slowdown on numpy in 2026-06).
- `jet_contract` passes it on; a product of jets carries, among jets tied in slots, the operand with the most axes
  (the one with a stack `K`): no difference with one direction, 3.7 times faster at most with a stack of 8 (B5).
- The engine takes a table from step string to first pair; a step not in it follows the backend's rule.
- The default rule: **smallest intermediate on both backends** (ties to fewer multiplications), approved by the
  maintainer on 2026-12-24 ("Smallest intermediate on both backends is good; approved"). He had first agreed to "the fixed pair with the best worst case" for numpy, which in the measurements was pair
  (1, 2); but a position means different things in different strings (in the `mu` step it is the core with the leaf,
  in the `nu` step the leaf with the carried chain, a product that sums nothing, the dear kind on numpy), so it is
  not a rule. Scored on the 135 single-contraction problems: smallest intermediate is 2.7x off at worst on the A100
  (mean 1.07) and 46x at worst on numpy (mean 1.31; over 2x in 11% of problems, the block readouts with jets); every
  rule by role that was tried is worse on numpy, and fewest flops is 1400x off there. A rule that prices the kinds of
  contraction per backend is the intended successor.
- Check on numpy that the new default is no slower than today's on whole operations before it lands (a regression
  check on the laptop, not a tuning).
- This closes U5's item 1 and the suite's expected failure
  (`tests/test_jet_contract.py`, `TestOrderInsideAStep`): remove the decorator and the `PART 2 (row 5.5)` notes, and
  update the pinned counts.
- The prototype is `design_session_2026-12/harness/prototype_hooks.diff` with `rules.py`.

### 3. Three settings

| Setting | Values | Evidence |
|---|---|---|
| products of jets | `'loop'`, `'scan'`; default by layout as today | B17: the loop is 5 to 35% faster where two full jets are multiplied, and its program grows with the order |
| per-site maps on the uniform layout | one site at a time (today), all at once | B16: 1.1 to 1.75 times faster for 1.3 to 2 times the scratch |
| what a model holds | any set of the engine's variables; default today's `xi, mu, nu, eta, r` | B10: the plain sweeps save 14 to 18% of a Gauss-Newton product. In exact mode three of eleven sweeps per product do not depend on the direction and are recomputed today |

### 4. Choosing values

- `plan_within(memory=)`: what is held is exact from the declared shapes; scratch is read from XLA's memory analysis
  of the compiled call at two chunk sizes (B9: it matched the real peak to within 7%); the chunk stops growing at a
  few GB of scratch (B7); the hold list is given up first.
- `measured_plan`: times the candidates on the machine: a ladder of chunks, each distinct step shape under its three
  orders, the Hessian product (the exact one where the fit uses it) under loop and scan and under both site forms.
  The harness is its core.

### 5. Sharding

The same driver with `shard_map` and a `psum` on the sums. Measured: 3.9 to 4.0 times the throughput on four GPUs
(B11). The rule: the library never changes which device a sample is on. What it needs:

- every per-sample step inside `shard_map`, the padding and un-padding included (padded samples sit at the end of each
  device's shard);
- the mesh as a field of the plan, since an array inside a trace does not carry its sharding;
- the sweeps' constant start values marked as varying over devices (jax's default check refuses them otherwise; the
  harness passed `check_vma=False`);
- a raise, naming it, when the inputs with sample axes are not sharded alike;
- minibatch draws by global index would gather: per-device draws are a change to the stochastic optimizers and are
  not planned.

### B. One compiled program per engine call

Run time: no slower in any case considered, and for small fits less (the per-operation dispatch goes). Compile time: about the same as today's many small programs (one call compiles in 2 to 3 s,
B20; a rank level has eight or nine distinct engine calls and compiles for 15 to 28 s today, B18). One realistic
loss: a program with the mask contents fixed in it recompiles when the ranks change at the same padded widths, where
today's small programs are reused (about 30 compiles per level in place of 300). So: build it as a setting once 1a's
stable body exists, measure whole fits with `harness/fit_ledger.py`, and decide the default from that. Masks as data
(the later arc) would make it a plain win.

### Docs

- Ragged against uniform, with the numbers of B15: a choice between run time (ragged, small `d`) and the number of
  compiles over a rank ladder.
- The float32 warning (above) and a how-do-I page for the two settings outside the library:
  `jax_default_matmul_precision='highest'` (B13, B14) and `XLA_FLAGS=--xla_gpu_dot_merger_threshold_mb=0` (B12).

## Rules of this work

- No architectural decision from a small timing on a CPU. The harness on a GPU machine is how a timing is taken.
- A new limitation or precondition needs an argument or the maintainer (`CLAUDE.md`). A setting that is refused in
  some case says so as a limitation.
- New names: search `docs/glossary.md` first. The record's name is the orchestrating session's choice and is
  flagged in its report.

## Found while building, to do next

- `ut3svd` in float32 returns nan at a norm of about 1e25 (seen 2026-12-24 while fixing the retraction; the ragged
  `t3svd` is fine to 1e30, and both are fine at 1e17). Probably something squares the entries. Not traced.

- With XLA's dot merger on, chunks of 256 and 1024 take twice the scratch of large ones with jets (finding B12).
  `plan_within` chooses `B` from those two sizes, so it may return half the chunk that fits: the safe side. (Its account is
  the compiler's figure at the chosen size.)

## To revisit after this arc

- **A weight on the samples: decided otherwise on 2026-12-24.** Weights that depend on the sample are removed and
  padding is by zero samples (see "Run on real GPUs", item 2): removed on 2026-12-24. The paragraph below is the question as
  it stood.
- (As it stood.) `batch.chunked(B)` pads with samples of weight zero, carried by the batch's full
  weight. The full weight is typed like the data `y` (the engine's entry check lets only its sample and stack axes be
  1, though the formula that applies it, `jets._metric`, broadcasts any axis), so on jax the padding's weight is as
  large as `y`; on numpy it is a broadcast view; a `B` that divides the sample count pads nothing. What padding needs
  is not a weight on the data space but a weight on the samples: the objective is a sum over samples, and padded
  samples count for zero in it; its shape is `W` and nothing else. Options put to the maintainer on 2026-12-24: a
  sample weight as its own argument and batch field, entering once as a measure, `f = ½ Σ_w ω_w <r_w, M r_w>`
  (recommended; the older notes list "a `sample_weight` factor" on the backlog); relaxing the full weight's declared
  type; leaving it. His answer: "Leave it for now. We can revisit it after this arc." Its convention (once, or
  squared like the two data weights) is his to settle then.

## Not measured, and noticed

- The order rules were measured on Gauss-Newton and gradient products; the exact product only for chunk size, layout
  and the carried jet. The price model was fitted at order 0 only.
- One GPU type; synthetic, well-conditioned problems; operations, not converged fits.
- In the whole-fit ledger, ragged reached a relative error of 0.70 where uniform reached 0.97. Answered on
  2026-12-24: see "The ledger question".
- With `hessian='switch'` (and probably any Gauss-Newton trust-region fit) the default trust radius was the length of
  the Gauss-Newton Cauchy step, which is also the length of the first CG step, so rounding decided whether that step
  counted as reaching the boundary and whether the radius doubled. Changing only `first_pairs` moved the third loss by
  8% in one test case (slice 3's implementer; its combined test set `tr_radius0` to stay off the tie). Answered
  on 2026-12-24 by the default of 1.1 times that length (item 4 of "Next").
- From the scouts, none acted on: `uniform_minimal` changed padded widths in one run although its docstring says they
  are kept; `_ZEROS` in `sampling_variables.py` is undefined in a dormant error path; the validation batch is not
  converted to jax under `use_jit`; a regularizer's strength is a compiled constant; the comment in `contractions.py`
  that every step is BLAS is false for two-operand contractions.
