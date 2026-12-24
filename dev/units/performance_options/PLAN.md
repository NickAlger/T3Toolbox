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

Update this table when a slice lands. A slice is done when its tests pass and it is committed and pushed.

| # | Slice | State |
|---|---|---|
| 1a | The engine runs the leading sample axes in sequence (`at_once=`) | done 2026-12-24: `sampling_variables(at_once=)`, section "The samples in sequence" of `sampling_variables.py`; tests `tests/test_samples_in_sequence.py` |
| 1b | The plan record, from the optimizers to every engine call; chunking a batch | done 2026-12-24: `Plan` in `backend/optimization/fitting.py` (frontend `t3toolbox.fitting.Plan`), required by `fit_variables`; `batch.chunked(B)`; tests `tests/test_plan.py` |
| 2 | The order hook: which pair first, a rule per backend, the carried jet's new default | done 2026-12-24: `contract(first=)`, `jet_contract(first_pairs=)`, `sampling_variables(first_pairs=)`, `sampling_steps.THREE_OPERAND_STEPS`; tests `tests/test_sampling_first_pairs.py` |
| 3 | Three settings: loop or scan over jet orders; sites at once; what a model holds | done 2026-12-24: `sampling_variables(over_orders=, sites_at_once=)`; `Plan` has `first_pairs`, `over_orders`, `sites_at_once`, `hold`; `recomputed_names(model)`; tests `tests/test_sampling_settings.py`, `tests/test_plan.py` |
| 4a | Choosing values: a plan within a memory budget | done 2026-12-24: `plan_within(geometry, batch, x0, memory=)` returns the plan, the chunk size and the memory it predicts; tests `tests/test_plan_within.py`. Not run on a GPU |
| 4b | Choosing values: a measured plan | not started; needs a GPU machine to judge it. The harness (`design_session_2026-12/harness/`) is its core and must first be ported to the library's own settings (it sets prototype hooks and calls `fit_variables` without a plan) |
| 5 | Sharding | done 2026-12-24: `sampling_variables(mesh=)`, `Plan(mesh=)`; the start of a scan is marked by `common.vary_alike`; not on jax 0.4.30; tests `tests/test_samples_on_devices.py` (four virtual CPU devices) |
| B | One compiled program per engine call, as a setting | after 1a; decide its default from the ledger |
| Docs | Ragged against uniform; the float32 warning and the two GPU settings | done 2026-12-24 (`docs/howdoi/gpu.md`, `ragged_uniform.md`, the warning in `t3toolbox/optimizers.py`) |

## What is settled

The maintainer's words are quoted. Everything else on this page is the orchestrating session's, and is his to change.

- **An option is a choice among programs that compute the same mathematical function.** Rounding-level differences
  are fine: "We don't care about bitwise equivalence for numerical operations, as long as the algorithm is computing
  the same mathematical function and is roughly equally numerically stable."
- **Its test:** every setting gives the same numbers as the plain call, to rounding, in numpy and under jax.
- **The batch stays plain data.** It does not record how its sample axes are run. His reasons: sampling is a common
  ad hoc operation whose interface must stay light; the backend uses basic data types; a general data structure is
  not coupled to one consumer, and information is supplied "at precisely the level where it is needed and no higher".
- **The shape says the chunks; the setting is one integer.** `at_once`: how many trailing sample axes are contracted
  at once. The earlier sample axes are run in sequence. One value then fits a training batch `W = (A, B)`, a validation
  batch and a drawn minibatch `W = (b,)` alike.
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

**What it computes.** `sampling_variables(..., at_once=k)`. Write the sample group as `W = W_seq + W_once` with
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
  `at_once`. Fields are added by the later slices (`hold`, `first_pairs`, `over_orders`, `sites`).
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
  (the one with a stack `K`): never worse, 3.7 times faster at most (B5).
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

Run time: never slower. Compile time: about the same as today's many small programs (one call compiles in 2 to 3 s,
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
- New names: search `docs/glossary.md` first. `at_once` and the record's name are the orchestrating session's
  choices and are flagged in its report.

## Found while building, to do next

- **`newton_cg` keeps the previous model alive while it builds the next** (through the last `NewtonInfo`), so what a
  model holds is in memory twice. `plan_within` counts it twice (`total = batch + 2 * held + working`). Releasing the
  old model before the build would halve it; then revisit that formula.
- **On jax the build makes one more copy of what it holds.** The sequence driver (`_run_in_sequence`) creates its
  zero-filled result arrays outside the compiled scan, so they and the scan's output exist together. Creating them
  inside one compiled program removes it; this is also the first step of slice B.
- **On jax 0.4.30, outside `jit`, the sequence driver's scan returns a copy of its unchanged arguments** (the batch and
  the held arrays); jax 0.10 passes them as constants. `plan_within` does not count it.
- `plan_within` measures at chunks of 256 and 1024, where XLA's dot merger doubles the scratch of jets (finding B12),
  so with the merger on it may return half the chunk that fits: the safe side. Compiling once more at the chosen
  chunk would remove it.

## To revisit after this arc

- **A weight on the samples.** `batch.chunked(B)` pads with samples of weight zero, carried by the batch's full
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
- In the whole-fit ledger, ragged reached a relative error of 0.70 where uniform reached 0.97 in the same 15 Newton
  steps at the top level. Not looked into.
- With `hessian='switch'` (and probably any Gauss-Newton trust-region fit) the default trust radius is the length of
  the Gauss-Newton Cauchy step, which is also the length of the first CG step, so rounding decides whether that step
  counts as reaching the boundary and whether the radius doubles. Changing only `first_pairs` moved the third loss by
  8% in one test case (slice 3's implementer; its combined test sets `tr_radius0` to stay off the tie). It predates
  this work and is an algorithm matter: the maintainer's.
- From the scouts, none acted on: `uniform_minimal` changed padded widths in one run although its docstring says they
  are kept; `_ZEROS` in `sampling_variables.py` is undefined in a dormant error path; the validation batch is not
  converted to jax under `use_jit`; a regularizer's strength is a compiled constant; the comment in `contractions.py`
  that every step is BLAS is false for two-operand contractions.
