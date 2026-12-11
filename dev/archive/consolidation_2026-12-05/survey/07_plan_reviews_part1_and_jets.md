# Survey 07: the plan reviews of Part 1 and of the generalized jet group

Surveyed 2026-12-05. Assigned: every file of `dev/graded_messages/reviews/part1_plan/` (14 files) and
`dev/graded_messages/reviews/jet_group_plan/` (7 files). All 21 were read in full. A few facts were checked briefly
against the code, `git log`, `PART1_PLAN.md` section 11, `TARGET_DECISIONS.md`, `README.md` and `dev/HANDOFF.md`;
those checks are marked "(checked)".

Vocabulary used below (the refactor's own terms):

- **Writer / reviewer / critic.** Two Claude agents per plan phase: the writer edits `PART1_PLAN.md`, the
  reviewer (called "critic" in the jet phase) reviews it in rounds `r1`, `r2`, ... until it writes `AGREE`. The
  "orchestrator" or "Claude" is the session that wrote the briefs and committed.
- **Findings** are numbered across rounds (Part 1: 1 to 44; jets: 1 to 20 in r1, then 1 to 4 in r2).
- **O-n** is an "open point" put to Nick in the plan's section 11; **N-n** is a row of the plan's table of names.
- **Rows** (`2.4`, `5.4`, `6.2`, ...) are rows of `dev/graded_messages/TARGET_DECISIONS.md`; **entries** (`116` to
  `122`) are entries of the decision log `REVIEW_DECISIONS.md`. Neither file is in my set.
- **Slices** `P0`, `P1`, ... are the plan's implementation steps. Their numbering changed three times inside these
  files (section 7, first doubt).
- **Engine**: the one function (module `backend/sampling_variables.py`) that computes every sampling variable from a
  declared dependency graph, replacing the old scattered kernels (`compute_mu`, `sampling_derivatives`, ...).
- **Kind**: `'probe'`, `'apply'` or `'entries'`, the three sampling operations. **`z`**: the sampled output;
  **`y`**: the data; **`r = z - y`**: the residual; the **seed** is the residual after weighting and the "turn".
- **Oracle**: an object describing a fitting problem without arrays (`LeastSquaresOracle(kind, order)`); **batch**:
  the data passed beside it (`LeastSquaresBatch(sample, y, weight)`); **`held`**: intermediate variables an oracle
  call keeps for the next call.
- **Ragged / uniform**: tuples of arrays of different shapes / the same padded into single arrays with masks.

---

## 1. Inventory

| Path | What it is | Dates | Status | Disposition |
| --- | --- | --- | --- | --- |
| `reviews/part1_plan/BRIEF.md` | Claude's brief to writer and reviewer for `PART1_PLAN.md`; lists what was "settled for Part 1" | 2026-11-16 | RECORD (its "settled" list partly reversed by later answers) | ARCHIVE |
| `reviews/part1_plan/REVIEW_r1.md` | Review of draft r1: NOT YET; findings 1 to 20 | 2026-11-16 | RECORD | ARCHIVE |
| `reviews/part1_plan/RESPONSE_r1.md` | Writer accepts all 20; adds O-19 to O-25 | 2026-11-16 | RECORD | ARCHIVE |
| `reviews/part1_plan/REVIEW_r2.md` | Review of r2: NOT YET; 18 resolved, findings 21 to 27 | 2026-11-16 | RECORD | ARCHIVE |
| `reviews/part1_plan/RESPONSE_r2.md` | Writer accepts 21 to 27; per-slice caller searches | 2026-11-16 | RECORD | ARCHIVE |
| `reviews/part1_plan/REVIEW_r3.md` | Review of r3: NOT YET; findings 28 to 32 | 2026-11-16 | RECORD | ARCHIVE |
| `reviews/part1_plan/RESPONSE_r3.md` | Writer accepts 28 to 32; adds O-26, O-27 | 2026-11-16 | RECORD | ARCHIVE |
| `reviews/part1_plan/REVIEW_r4.md` | Review of r4: AGREE; minor 33 to 35 | 2026-11-16 | RECORD | ARCHIVE |
| `reviews/part1_plan/RESPONSE_r4.md` | Fixes 33 to 35 (new name row N30) | 2026-11-16 | RECORD | ARCHIVE |
| `reviews/part1_plan/REVISION_N16.md` | Plan revised for Nick's argument-order rule N16; call inventory | 2026-11-16 | RECORD | ARCHIVE |
| `reviews/part1_plan/REVIEW_N16.md` | Review of the N16 revision: AGREE; minor 36 to 38 | 2026-11-16 | RECORD | ARCHIVE |
| `reviews/part1_plan/REVISION_ANSWERS.md` | Plan revised for answers O-1 to O-28; slices renumbered to P0 to P20 | 2026-11-16 | RECORD | ARCHIVE |
| `reviews/part1_plan/REVIEW_ANSWERS.md` | Review of that revision: AGREE; minor 39 to 44 | 2026-11-16 | RECORD | ARCHIVE |
| `reviews/part1_plan/REVISION_FINAL.md` | Final pass: O-29 to O-35 folded in; section 12 (process) | 2026-11-16 | RECORD | ARCHIVE |
| `reviews/jet_group_plan/BRIEF.md` | Claude's brief for the jet-group plan; entries 116 to 120 summarized | 2026-11-17 | RECORD | ARCHIVE |
| `reviews/jet_group_plan/ACCOUNT.md` | Writer's account: the jet design on one page, changes, 34 marked choices | 2026-11-17 (§9 after answers 16:21/16:26) | REFERENCE (§1 partly stale, see §7; some names changed later) | FOLD (§1, §4, §5 into the design document) |
| `reviews/jet_group_plan/REVIEW_r1.md` | Critic r1: NOT YET; 1 blocking, 7 should-fix, 12 minor; math checks | 2026-11-17 | RECORD | ARCHIVE |
| `reviews/jet_group_plan/RESPONSE_r1.md` | Writer accepts all 20; vocabulary change; O-44 to O-47 | 2026-11-17 | RECORD | ARCHIVE |
| `reviews/jet_group_plan/REVIEW_r2.md` | Critic r2: NOT YET on `pack_vectors`; 3 minor | 2026-11-17 | RECORD | ARCHIVE |
| `reviews/jet_group_plan/RESPONSE_r2.md` | Writer: `len_J=0` keyword; O-44 options b1 to b3 | 2026-11-17 | RECORD | ARCHIVE |
| `reviews/jet_group_plan/REVIEW_r3.md` | Critic r3: AGREED | 2026-11-17 | RECORD | ARCHIVE |

No scripts, logs or data in either folder. Scripts the reviews cite live outside the tree (`/tmp/critic/`,
`/tmp/jg/`, on the cloud machine) and are lost; their results are quoted in the reviews.

---

## 2. What was done

No library code changed during either plan phase: every Part 1 review states that the library, `tests/`, `docs/`
and `examples/` were unchanged since `4d38df7`; the jet phase ran against the tree as P4 left it (`5991725`).
Both phases ran in a cloud session (paths `/home/claude/t3toolbox`, `/home/claude/t3polynomial`).

### The Part 1 plan (2026-11-16, one day)

Commits (all `dev:` only; `git log`, checked):

| Commit | Step |
| --- | --- |
| `4d38df7f` | The brief. Nick's request, 16:45: a focused plan of what and how, little history (part1 `BRIEF.md` lines 8 to 10) |
| `7df35fec` | Review r1: NOT YET (4 blocking, 11 should fix, 5 minor) |
| `78b14dd5` | Draft r2 + response r1; "two facts corrected in the section on the two parts" of `TARGET_DECISIONS.md` (the chunking default and the 5.3 "as today"; review r2 lines 22 to 24) |
| `aa7e58b9` / `f6910c8b` | Review r2 NOT YET (findings 21 to 27) / draft r3 + response r2 |
| `a9c31b2a` / `bbea6379` | Review r3 NOT YET (28 to 32) / draft r4 + response r3 |
| `2a773dda` / `fe4be4d9` | Review r4 AGREE (33 to 35) / final draft, awaiting Nick |
| `c875224e` / `9f09fb69` | Revision for Nick's N16 decision (18:13, 18:18) / reviewer agrees (36 to 38 fixed) |
| `de10ad50` / `05746ed2` | Revision for his answers to O-1 to O-28 (log entry 108) / reviewer agrees (39 to 44) |
| `9d070e18` | Final pass: O-29 to O-35 answered and added names approved at 20:59; plan 1,891 lines, 21 slices P0 to P20 |
| (none) | Nick approved the plan at 21:16 (`dev/HANDOFF.md` line 175, checked) |

Counts the plan rested on, all confirmed by the reviewer in r1 (part1 `REVIEW_r1.md` lines 17 to 30): the six
sampling modules held 166 public names (30 change, 7 stay, 129 go; later 131 go after the jets); `backend/fitting.py`
20 names; `backend/uniform_fitting.py` 12 (9 go); 51 frontend sampling methods (24 go); 41 contraction strings in
`term_stacks_check.py`; 22 step functions; 6 frontend model factories; 8 T3Polynomial scripts calling
`least_squares_problem`. Later inventories: 91 frontend transpose calls (`REVISION_N16.md` lines 73 to 88); 12
library calls of `dense_probe` plus seven local helpers of that name (`REVISION_ANSWERS.md` lines 159 to 168).

The slice list as it stood at the end (`REVISION_ANSWERS.md` lines 11 to 18): P0 to P15 as before; P16 the switch,
first part (library and tests, with a translation of the old optimizer call form); P17 the switch, second part
(examples and pages; translation deleted); P18 the dry port; P19 documentation; P20 the deletion of the old kernels
"on the tests alone". (Later, outside these files: P20 was moved to the front of the packing arc as K0, per
`dev/HANDOFF.md` line 48, checked.)

### The jet-group plan (2026-11-17, one day; reviewed by Nick to 2026-11-19)

| Commit | Step |
| --- | --- |
| `488fc423` | One jet group of any number of axes, decided in principle (entry 116); the brief |
| `2d7e220b` | "The public interface is generalized from the start" (entry 117) |
| `bb10196e` | Entries is of order 0 only; the jet letter is `J` (entry 120) |
| `06df7b28` | Brief brought in line with the decisions of 14:44 |
| `a69e497f` / `50e2b625` | Writer's draft (slices P4a to P4d) / critic r1 NOT YET |
| `4f5b2b7e` / `e1e23542` | Revision / critic r2 NOT YET on one finding |
| `60c354e4` / `4d762821` | Revision / critic r3 AGREED |
| (log 121, 122) | Nick answers O-36 to O-47 at 16:21, O-45 and the names at 16:26 |
| `48a1af48` | Plan with P4a to P4d and the answers; paused 16:30 for his review of the whole (`README.md` lines 94 to 99, checked) |
| (2026-11-19) | His review: N42 (`error_table`) confirmed (`PART1_PLAN.md` §11.4, checked); `TARGET_DECISIONS.md` rows amended "2026-11-19 (the generalized jets)" as the account's §7 asked (row 5.4, O-10's answer, "Carried to Part 2" item 4; checked) |

What the plan added (P4a to P4d, between P4 and P5): P4a `jet_contract` over one jet group `J`, `GroupLengths(J, W,
K, C)`, the 41 strings merged to 29, its tests rebuilt; P4b the input jets and dense functions (`affine_jet`,
`index_to_one_hot`, `dense_probe(T, ww, order=())`, `dense_apply(T, ww, order=())`, `dense_entries(T, index)`);
P4c the reference module `sampling_definitions` in several variables (its 37 functions); P4d `jets` and
`data_preparation` in the jet shape (9 of 11 functions of `jets` changed, its 2 copied `pp` validators deleted; 3 of
7 of `data_preparation` changed). P4a to P4d and the later slices are now built (survey brief); the code has
`affine_jet` and `index_to_one_hot` in `backend/jets.py`, exported from `t3toolbox`, the two `PART 2` markers in
`backend/contractions.py`, `error_table` in `t3toolbox/optimizers.py` and `backend/optimizer_display.py`, and the
wrong-against-right `order` doctest in `TuckerTensorTrain.probe` (all checked).

---

## 3. The design as it stands

### 3.1 Jets (from `jet_group_plan/ACCOUNT.md` §1, with the answers of §9 applied)

**What a jet is.** A jet in `m` variables is a polynomial in `s_1 ... s_m` cut off at `s_j^(n_j + 1)` in each
direction: a **box** truncation (a maximum order per variable), not total degree. Its array carries `m` leading
**jet axes**; the entry at multi-index `(k_1, ..., k_m)` is the coefficient of `s_1^k_1 ... s_m^k_m`. Coefficients
are Taylor coefficients, never derivatives (rows 2.1, 2.2; the account's O-39 was withdrawn because those rows
decide it). Converting to derivatives multiplies slot `k` by `k_1! ... k_m!`.

**Why the box.** The library's dual jets rest on one fact: pairing a jet with a dual jet is the top ("corner")
coefficient of their product, and the "turn" that makes a dual jet is a flip along the jet axes (row 2.4). On a box
the corner `s_1^n_1 ... s_m^n_m` is a nondegenerate pairing; total degree has no such single corner (the critic's
check: at `m = 2, n = 2` its top part has dimension 3; `REVIEW_r1.md` lines 273 to 280). Data given by total degree
go into the box with weight zero.

**Jet shape and jet sizes** (vocabulary N40). The **jet shape** is the tuple of maximum orders,
`order = (n_1, ..., n_m)`; `order = ()` (`m = 0`) means no jets (the old order 0). The **jet sizes** of an array are
the sizes of its jet axes; a full jet has `F = (n_1 + 1, ..., n_m + 1)`. In shape comments `F` is the full sizes,
`J` the jet axes in general, `J_in_i` an input's (N39; the code now writes `F_in_i`, see §7). `m = len(order)` says
how an array's leading axes are read; the number of jet axes is never inferred from an array (row 6.2).

**What an array's jet sizes mean.** Coefficients beyond them are zero. A jet axis of size 1 is a variable the
array does not depend on. Every slot of a jet axis is a coefficient: there is no "don't-care" slot on a jet axis on
either layout (O-45).

**`order` is a tuple only.** `order=(3,)`, `order=()`; an integer raises (O-36). It is always an argument, never
inferred from the input. Default: `()` on the sampling functions and methods; **no default** on
`LeastSquaresOracle` (O-44 option (b)); every kind passes it there, `LeastSquaresOracle('entries', order=())`
(O-46). The trap that remains: input jets passed to a method without `order` are read as one more sample axis, and
the call passes; the docstrings show it as a wrong-against-right example (checked in `TuckerTensorTrain.probe`).

**The jet group `J`.** One reserved letter in `jet_contract` strings for all jet axes: a group of `m` axes, each
operand with its own sizes along them. It replaced two groups: `T` (the order axis of a full jet, `order + 1`
slots) and `A` (the axis of an affine variable, two slots). `J` is not a new group but their merger (row 5.4 as
amended 2026-11-19). The record of axis counts every call passes is `GroupLengths(J, W, K, C)`, `J = m`.

**`jet_contract(subscripts, *operands, lens, order, over_orders)`.** One behaviour: the truncated product. Each
operand is a polynomial in `s` (an operand whose term has no `J` is a constant); the product is contracted as
`contract` would contract it with `J` deleted; then
- if the output term has `J`: the coefficients on the box `F(order)`, so the output's jet sizes are exactly `F`;
- if not: the corner coefficient at `order`. This is a **readout**: the pairing with a dual jet stored flipped.

`order` here is the output's jet shape, passed at every call with no default; it is a call argument and not a field
of `GroupLengths` because it differs between calls of one computation (a leaf against a sweep variable). At `m = 0`
the call is exactly one `contract` call. At `m >= 1` it raises on a string with `J` in the output and no jet
operand, and on a readout with no jet operand. The **caller** owns the truncation: `jet_contract` treats every
operand as an exact polynomial and cannot tell a truncated full jet from an exact line; the engine never asks for a
box larger than a truncated operand's (the declared jet sizes below).

**Algorithm in Part 1.** The operands' static jet sizes choose the roles: the "carrier" (the operand with most slots,
first among ties), the "pair" and "partners"; a partner larger than the box is sliced to it first. A product loops
over the partner's multi-indices, adding the carrier (sliced to the box above `r`) at offset `r`; a readout folds
the pair along all jet axes and loops. `over_orders='scan'` gives a real `lax.scan` (from
`get_backend(True, use_jax)`) only at `m = 1` and only over a partner as large as the box; at `m >= 2` both forms
loop and the compiled program grows with the order (O-38: a loss accepted until Part 2). At `m = 1` the
contraction counts equal P1's: a ride 1, a product with a two-slot partner 2, two full jets `order + 1`; the `V`
strings with an input now make 1 call where P1 made 2. At order 1 ties change which operand carries (the four `H`
strings with a leaf pair `(mu, xi)` and scan `nu`; in the four `nu` strings with a leaf the leaf carries).

**The 29 strings** (from 41; `ACCOUNT.md` §4): `xi` 5, `z` 3, `mu` 4, `nu` 4, `eta` 4, `V` 5, `H` 4. Of the 16
strings with `A`, 12 merged and 4 stayed (in `xi` and `V` the input has no `C` and the seed has). 12 product strings
(two jet operands, `J` out), down from 20.

**Inputs are jets.** `ww[i]` has shape `J_in_i + W + (N_i,)`, with jet sizes of its own; `pp` left every signature.
A line `w + s p` is an input jet of two slots; a curve has more; several directions give several variables. The
helper `affine_jet(ww, *directions)` builds `w + s_1 p_1 + ... + s_m p_m`, and returns the form it is given (a tuple
for a tuple or list; a packed `(d,) + (2,) * m + W + (N,)` for a packed array). An input may have more slots than
the box (they are clipped) or fewer.

**Everything of the type of `z`** (data, residual, the weight's blocks, block sums) has the full jet sizes `F`
where the one order axis used to be. Weight shapes: `(d,) + F` (probe), `F` (apply), `()` (entries). The dual jet
weighs, then flips every jet axis.

**The entries kind has no jets** (entry 120). Its functions take an index and no `order` or `pp`; its data are `W`,
its weight `()`. `index_to_one_hot(index, shape)` returns a tuple of one-hot vectors in the default float dtype, no
`dtype` argument (O-41); what `entries_derivatives` used to compute is apply at
`affine_jet(index_to_one_hot(index, shape), pp)`. The dual-jet and derivative-data functions accept `'entries'` at
`()` and return the data unchanged (O-47). The engine raises on an entries call with an order.

**Declared jet sizes of the engine's variables** (plan §2.3): `F` for every variable except four: the input `w[i]`
(its own), the leaves `xi[i]`, `xi_dot[i]`, `xi_U_dot[i]` (the input's, clipped to `F` axis by axis). The seed and
every tilde (adjoint) variable are full. `r_block_sumsq` and `y_block_sumsq` have the weight's shape; the blocks,
`f` and `Jp_norm_sq` have no jet axes.

**The uniform layout.** Modes with unequal input jet sizes are packed by writing zero coefficients; those zeros are
data, so the jet axes have no mask and no checker (O-45; one sentence for `docs/uniform_equivalence_contract.md`).
The packer takes the number of leading jet axes that may differ (`len_J=0` in the plan, N41; now `len_P` in
`backend/packing.py`), pads only those, and still raises on a `W` mismatch.

**Smaller rules.** `rescale_direction` takes one length or one per jet variable (O-40); `rescale_coordinates`
scales every slot of every input jet. `affine_jet` and `index_to_one_hot` live in `backend/jets.py` and are reachable
from `t3toolbox.fitting` and from top-level `t3toolbox` (O-37). The ambient transposes have no jets, and none are
planned (O-43). The `newton_cg` display for `m >= 2` has one column per multi-index in row-major order, and
`error_table=True` (on frontend `newton_cg`, `make_newton_display`, `format_newton_iter`) turns the table off while
keeping the rest (O-42, N42). Old calls translate as: an old derivative kind at order `n` gives `(n,)`, `(0,)`
included (the old kinds carried a length-1 order axis at order 0); an old plain kind gives `()`.

**Reference module and tests.** `backend/sampling_definitions.py` stays independent of the code it checks: it builds
its own input jets, reads `order` privately, and calls only the dense functions (its independence test,
`tests/test_sampling_definitions.py` `independence_violations`, is unchanged). It evaluates on a grid of roots of
unity with `M_j = d (a_j - 1) + n_j + 1` nodes per variable (exact; one node fewer is not; critic checked). The dense
functions work one mode at a time by explicit loops, never through `jet_contract`. `jet_contract`'s tests use
explicit multi-index loops and `numpy.polynomial` at `m = 1`. "The jet matrix" includes one `m = 2` case: order
`(1, 2)`, modes of jet sizes `(3, 2)`, `(1, 1)`, `(2, 3)` (clipping on one axis, a discrete mode, a curve along
`s_2`).

**Part 2 markers.** `PART 2 (row 5.5)`: an expected-failure test on the contraction order inside one step (16 of 20
product cases at orders of 2 and above pair the carried jet with the core first, which is costly; 20 of 20 at order
1; pinned at order 4). `PART 2 (row 5.4, jets in several variables)` (N38): the scan over several jet axes.

### 3.2 Part 1 conventions settled in the Part 1 exchange (the latest statement)

- **Argument order of the merged sampling functions (N16, Nick, 2026-11-16 18:13 and 18:18).** The object first;
  then the sample; then what is applied (`residual`, then `core_directions`); then `order` (was `pp=None, order=0`,
  now `order=()`); then `sum_over_samples=True`. One name for one thing: `residual` replaces `ztildes` and `c`, `ww`
  replaces `apply`'s `vecs`, `sum_over_samples` replaces `sum_over_probes`. Examples: `t3_probe(x, ww)`,
  `tv_probe(frame, variations, ww)`, `tv_probe_transpose(frame, ww, residual)`,
  `t3_probe_corewise_transpose(x, ww, residual)`, `t3_probe_corewise_hessian(x, ww, residual, core_directions)`.
  Frontend instance methods take `self` as the object; the `T3Tangent` transposes stay static with the frame first
  (`REVIEW_N16.md` lines 34 to 52). This superseded the writer's r4 rule "keep today's kind, order and names".
- **Ambient transposes**: N16's order and names, the sum off by default (O-28).
- **Corewise Hessian**: its `residual` is a vector of the type of `z`, with no weight, turned inside; it is defined
  through `phi(x) = <c, z(x)>` and tested against automatic differentiation (O-22).
- **Two tiers of checking.** The backend never imports `safety` and has no safe mode; it offers checkers
  (`check_sample`, `check_data`, `check_weight`, `check_batch`, frame residuals). The engine checks only what it
  needs to run (unknown names, missing arguments, held shapes, operand ranks in `jet_contract`). The frontend
  enforces: it calls `check_batch` when the oracle has it (an optional protocol member, O-29) and, in safe mode,
  checks a frame the caller supplied (`start_frame`, `fitting.local_model(frame=)`), `L` against `R` through `D`,
  once (O-5, O-6, O-18). `dual_jet_to_jet`: the backend divides with no check; the frontend raises on a zero weight
  in safe mode (O-20).
- **Oracle and batch.** `newton_cg(geom, oracle, batch, x0, regularizer=None, ...)`; `regularizer` right after the
  positional arguments in all four optimizers (N30). The oracle's one operation (`query`) takes the batch, `want` and
  `held` and returns values and `held`. `held` may be any object jax can carry in a compiled program (O-30);
  `HeldVariables` is the least-squares record, dictionary-like, frozen, in `backend/sampling_variables.py` (O-8).
- **Minibatch scale**: it multiplies only `f`, `g`, `JtJp`, `Jp_norm_sq`, `Kp` and `f_resolution` (O-21).
- **Geometry**: the backend protocol's `frame(x)` returns `(frame, centers)`; frontend geometries are unchanged;
  `COREWISE` passes the point's cores `(B, G)` where a frame `(D, U, L, R)` would go (O-4). The geometry has no
  consistency member (O-31).
- **Uniform**: the engine takes the uniform `.data`, masks once on entry and re-masks on exit; the twins are thin
  wrappers (O-3). `core_directions` and `Kp` take the **frame's** `D` and `L` masks (a past bug class, CLAUDE.md).
  Sites are mapped one at a time through `xmap` at every order (O-19).
- **Frame construction** keeps `squash_tails=True`; the engine squashes nothing.
- **Records**: `stats['history']`/`diagnostics` keep full arrays for training and validation at every iteration
  (row 8.4); an oracle without `f_resolution` gets the floor `eps |f|`. Timing laps: `frame`, `oracle`, `companion`,
  `gradient`, `curvature` (O-17).
- **Coordinate scales**: one per coordinate, `scales` `len=d, elm_shape=(Ni,)` (O-35); `ut3_unscale_coordinates`
  and `UniformTuckerTensorTrain.unscale_coordinates` (O-34).
- **Process** (plan §12, set by Nick at 20:51): sign-off first; per slice an implementer and a reviewer iterate to
  sign-off; Claude looks it over and commits; "major" issues (a departure from a decided row, a public name or the
  slice order) go to Nick; "minor issues are Claude's to decide and record" (`REVISION_FINAL.md` lines 35 to 41).

---

## 4. Decisions

### 4.1 Part 1 plan exchange

| Source | Decision | Who | How firm | Purpose / limit | In force? |
| --- | --- | --- | --- | --- | --- |
| part1 `BRIEF.md` lines 68 to 87 | "Settled for Part 1" (2026-11-16): oracle without arrays, batch an argument, no `Problem`; derivative data prepared outside; one literal string per term site; corewise passes `(B, G)`; Part 1 not released alone; dry port part of "done" | unclear (the brief cites `TARGET_DECISIONS.md`) | firm as stated | — | Yes, except the two rows below |
| part1 `BRIEF.md` line 77 | Frame consistency checked in safe mode at `LocalModel` build and in the engine when centers are given | unclear | not recorded | — | No: replaced by O-5/O-6 (engine has no safe mode) |
| part1 `BRIEF.md` lines 82 to 85 | Old kernels deleted as the **last** step, behind a gate including the consumer benchmark (new vs old, chunking off, CPU and GPU pod) | unclear | firm as stated | — | No: O-1/O-2 dropped the benchmark gate; later the deletion moved to the front of the packing arc (K0). **REVISIT**: overruled twice; Part 1 now has no performance comparison at all until Part 2 |
| `RESPONSE_r1.md` #2; `REVISION_ANSWERS.md` | The switch is split: P16 library + tests with a temporary translation of the old optimizer call form; P17 examples + pages, translation deleted (O-24) | Nick, agreeing to a recommendation | firm | keep the suite green; translation reads old positional args by the old signature (#43) | Yes (P16 built; P17 next) |
| `RESPONSE_r1.md` #3 | Port the `shard_map` property (W sharded, zero all-gathers, equal to unsharded; `g` and `Kp`, orders 0 and 3, both layouts) to the engine before the old class goes | agent (reviewer) | firm | "must not break what holds today" | Yes |
| `RESPONSE_r1.md` #7 | `core_directions` and `Kp` use the frame's `D`, `L` masks; full `_CONFIGS` stack matrix; TT-slack test; mask-removal mutation check | agent (reviewer), from a recorded bug | firm | — | Yes |
| `RESPONSE_r1.md` #16 | P4's residual routed through `t3_operations`/`t3_orthogonalization` (a cycle via `t3_linalg` otherwise); formula `max(1, ||right||)` kept | agent | firm | acyclic backend graph | Yes (P4 built) |
| `RESPONSE_r1.md` #15; O-25 | The bridge compares only with code never rerouted; it is a temporary test file deleted in the last slice | agent proposal; Nick answered O-25 | firm | — | Done: no bridge test and no `sampling_derivatives` left in the tree (checked) |
| `REVISION_N16.md` | N16 argument-order rule (§3.2) | Nick (decision of 18:13/18:18; his words are in `TARGET_DECISIONS.md`, not here) | firm | one rule for every sampling function | Yes |
| `RESPONSE_r4.md` #33 | N30: `regularizer=None` right after the positional args of all four optimizers (before `draw` in `mc_sgd`, `adam`) | agent (by analogy with 8.3), approved with the names | firm | — | Yes |
| `REVIEW_ANSWERS.md` table | Answers O-1 to O-28 (§3.2 gives the substance of each) | Nick, agreeing to recommendations in the main (his words in `TARGET_DECISIONS.md`) | firm | — | Yes |
| `REVISION_FINAL.md` | Answers O-29 to O-35; added names approved 20:59 | Nick, agreeing to recommendations | firm | — | Yes |
| `REVISION_ANSWERS.md` §1 | O-19: uniform sites one at a time through `xmap` at every order | Nick | firm for Part 1 | "to be revisited in Part 2" (plan §11.1) | Yes; costs time at order 0 on uniform (§5) |
| `REVISION_FINAL.md` §12 | Process: minor issues "Claude's to decide and record"; major ones to Nick | Nick (set 20:51 per the plan) | firm | — | Yes. This is the channel through which orchestrator decisions accumulate; worth noting for the consolidation |

### 4.2 Jet-group exchange

"A" = `ACCOUNT.md` §5 choice number; D/W/O are the account's own marks (decision / writer's choice / open).

| Source | Decision | Who | How firm | Purpose / limit | In force? |
| --- | --- | --- | --- | --- | --- |
| jet `BRIEF.md` §"What was decided"; entry 116 | One jet group of any number of axes; box truncation; jet sizes mean zeros beyond; output jet shape explicit, no default | Nick, agreeing to Claude's analysis ("the maintainer's words and the analysis he accepted") | firm | box keeps the dual-jet pairing; fast multi-variable algorithms are Part 2 | Yes |
| jet `BRIEF.md` lines 87 to 90; entry 117 | Generalize the public interface from the start: "I would like to generalize it from the start ... This release is already mega-breaking, so this is the time to do it." (2026-11-17, 13:58) | Nick, his own words | firm | avoid downstream code assuming one variable | Yes |
| jet `BRIEF.md` lines 105 to 115; entries 118 to 120 | One `ww` plus `order`, a helper builds the input jet; inputs any number of slots, `order` never inferred; entries of order 0 only; letter `J` | Nick (14:20 to 14:44) | firm ("binding on the plan") | — | Yes |
| A3 | Output jet shape is an argument of each call, not a `GroupLengths` field | agent (W) | adopted in row 5.4 (2026-11-19) | it differs between calls of one computation | Yes |
| A4, A5; `RESPONSE_r1.md` #11 | One behaviour (truncated product, or corner if no `J` out); raise on `J`-out or readout with no jet operand at `m >= 1` | agent (W) | not recorded beyond the plan | — | Yes |
| A8, A9 | Roles (carrier, pair) chosen from static jet sizes, first among ties; loop over partner multi-indices, not "along each axis in turn" as the brief suggested | agent (W) | not recorded | simpler, no costlier | Yes; changes roles at order 1 vs P1 |
| O-38 (A10) | `m >= 2`: both `over_orders` forms loop; the compiled program grows with the order until Part 2 | Nick, confirming a loss the critic named | firm | row 2.9's "program does not grow with the order", asked for by Nick for higher-order users, is given up at `m >= 2` | Yes (Part 2 item) |
| O-36 (A11) | `order` is a tuple only; an integer raises: "Agree. Order is a tuple only." | Nick, his own words (2026-11-17) | firm | avoids `0` meaning `()` while `n` means `(n,)` | Yes |
| O-44 | No default `order` on `LeastSquaresOracle`; `()` stays default on sampling functions/methods: "Go with recommendation (b)" | Nick, agreeing to a recommendation | firm | the trap is documented, not caught | Yes. **REVISIT**: keeps a known silent-wrong-result path on the methods (input jets without `order` read as a sample axis; at order 1 a fit through the methods would pass every check); not on the howdoi "silent wrong answers" list |
| O-46 | `order` required for every kind; `()` for entries; no sentinel: "accept order=() for entries" | Nick, his own words | firm | — | Yes. Mild tension with entry 120 ("an oracle of the entries kind has no jet shape"), resolved by reading `()` as "no jets" |
| O-45 (A15) | Every slot along a jet axis is data; no mask, no checker; one sentence in the uniform equivalence contract: "Agree with proposal. Every slot along a jet axis is data." | Nick, his own words (16:26) | firm | garbage-padding tests exclude jet axes; hand-packers must write zeros | Yes |
| O-47 (A21) | Dual-jet and derivative-data functions accept `'entries'` at `()` as a no-op | Nick, agreeing | firm | — | Yes |
| O-37 (A20) | Helpers exported from top-level `t3toolbox` as well as `t3toolbox.fitting` | Nick, agreeing | firm | — | Yes (checked) |
| O-40, O-41 | `rescale_direction` one length or one per variable; one-hot in default float dtype | Nick, agreeing | firm | — | Yes |
| O-42; N42 | Display: one column per multi-index, row-major, no total-degree columns; his addition `error_table=True` | Nick, his own addition (16:21), confirmed 2026-11-19 | firm | — | Yes (checked) |
| O-43 | "The ambient transposes stay without jets. However, there is no plan to add jetting to ambient transposes in the future." | Nick, his own words | firm | not a deferred item | Yes |
| `RESPONSE_r1.md` top; N40 | Vocabulary: "jet shape" = tuple of maximum orders; "jet sizes" = an array's axis sizes (the draft had said "jet order" / "jet shape") | orchestrator (Claude), "the session's ruling"; name approved by Nick 16:26 | firm | record's usage kept | Yes |
| A20; `RESPONSE_r1.md` #7 | `affine_jet` returns the form it is given (tuple or packed), unlike entry 115's tuple rule | agent (W) | not recorded | it has no `kind`; lets twins mirror | Yes |
| `RESPONSE_r2.md` #1; N41 | Packer gets `len_J=0`: pads only leading jet axes, `W` mismatch still raises | agent, forced by critic r2 | name approved 16:26 | "structural problems always error" | Behaviour yes; name now `len_P` (§7) |
| A16 | Input slots are Taylor coefficients (O-39 withdrawn) | follows rows 2.1, 2.2 (critic r1 #8) | firm | — | Yes |
| A22 | The two `pp` validators copied into `jets` in P3 are deleted in P4d | agent (W), following entry 118 | not recorded | — | Yes |
| A25 to A27 | Reference module grid; dense functions by explicit loops; test reference by multi-index loops | agent (W) | not recorded | independence of the reference | Yes |
| A33 | Old derivative kind at order `n` → `(n,)`, `(0,)` included; plain kind → `()` | follows row 2.7 (critic r1 #4 caught the error) | firm | — | Yes |
| A34 | Four slices P4a to P4d, in that order | agent (W) | Nick reviewed the plan | dependency order | Done |

---

## 5. Open items

Nothing in either exchange is left unanswered as a question: every O-point was answered (plan §11.2 says "None").
What remains is owed work and deferrals that these files carry.

**Part 2 (performance):**

1. **Contraction order inside one step (row 5.5).** `numpy`'s default pairing contracts the carried jet with the core
   first in 16 of the 20 product cases at orders 2 and above, and in all 20 at order 1. An expected-failure test pins
   the counts at order 4 (`tests/test_jet_contract.py`, "AN EXPECTED FAILURE, kept as a marker for PART 2"); marker
   `PART 2 (row 5.5)` in `backend/contractions.py`. Source: `ACCOUNT.md` §3, A29; `REVIEW_r2.md` (jets) #9.
2. **Jets in several variables, fast.** At `m >= 2` both forms loop, so the compiled program grows with the order
   (O-38); fast algorithms belong inside `jet_contract` (the seam). Not verified whether a nested scan over several jet
   axes fits the scan-body rules (`ACCOUNT.md` §3 "Not verified"; `REVIEW_r1.md` (jets) "What I could not verify").
   Marker `PART 2 (row 5.4, jets in several variables)`; `TARGET_DECISIONS.md` "Carried to Part 2" item 4.
3. **Total-degree data** are a Part 2 seam (plan §1, per `ACCOUNT.md` §2); Part 1 puts them in the box with weight
   zero. Unscheduled beyond "seam".
4. **Uniform sites one at a time (O-19).** Part 1 maps every site through `xmap` (`jax.lax.map`) at every order. Today's
   plain kernels did all sites at once on uniform, so order 0 on uniform is slower; vectorizing the jetted maps
   instead would multiply jetted intermediates by `d` in memory (part1 `REVIEW_r1.md` #9). "To be revisited in Part 2".
5. **Chunking removed.** Part 1 drops `chunk_size` and `docs/chunking.md`; chunked scans over samples are Part 2.
   Note for the consumer: the library default was `chunk_size='auto'`, so T3Polynomial's uniform fits **did** chunk
   (part1 `REVIEW_r1.md` #8); it will see the memory change.
6. **No benchmark in Part 1** (O-1, O-2). Part 2 compares against the released 2026.5.0. The plan's "What Part 1 gives
   up until Part 2" lists memory, time at order 0 on uniform, and the absence of a benchmark.
7. **Part 2 scope as briefed** (part1 `BRIEF.md` lines 61 to 66): the plan object, chunked scans, the choice of sites
   scanned or vectorized, contraction order, the loop form over the orders, what is held and compiled by default,
   trial policies b and c, sizing, sharding, several MC-SGD steps in one program. Seams Part 1 must leave additive:
   the plan argument, the sites (5.3), the benchmark, the form over the orders ("the engine sets it, Part 2's plan
   later"). Authoritative list: `TARGET_DECISIONS.md` "The two parts" (other agents).

**P17 (switch, second part):**

8. The seven examples and the page doctests that call the optimizers in the old form move to the new form; the
   translation and `_canonical_weight` are deleted; a search for the old form must find none
   (`REVISION_ANSWERS.md` lines 128 to 129, 196 to 206: `_topt.py` with a custom draw, `fit_hilbert_regularized.py`,
   `fit_hilbert_uniform_newton_cg.py`, `fit_hilbert_uniform_probe_derivatives_newton_cg.py`,
   `fit_per_mode_weight_probes.py`, `fit_probe_display.py`, `fit_shared_factors_jetted_probes.py`; pages
   `fitting_and_optimization.md` (one with a custom `draw`), `sharing.md` (2), `getting_started.rst` (2)). Examples
   use `affine_jet` (`ACCOUNT.md` §2). The current plan overview adds an external-optimizer recipe (outside my set).

**P18 (dry port):**

9. A script in `dev/graded_messages/` that runs T3Polynomial's main fit through the new interface, without changing
   T3Polynomial. It must replace two things at run time: `_newton_fit` (`t3polynomial/fitting.py` lines 225, 236) and
   the scoring calls `X.probe_derivatives(ww, pp, J)` in `fit_rank_continuation` and `_adaptive` (lines 384, 385,
   597, 598), the latter as `taylor_to_derivatives('probe', (J,), X.probe(affine_jet(ww, pp), order=(J,)))`. It must
   keep the `stats` keys the consumer reads (`newton_steps`, `newton_accepted`, `stop_reason`, `history`,
   `diagnostics`); `stats['timing']` changed (O-17). The weight is `(J+1,)` or `(degree+1, J+1)`; the expression
   must handle `None`. Use `(J,)` for every `J`, `0` included. Sources: part1 `REVIEW_r1.md` #1, `RESPONSE_r1.md` #1,
   jet `REVIEW_r1.md` #16. The consumer's scripts (`d05`, `d06`, `d09`, `d11`, `e01`, `g05`, `n01`, `o01`, `s00b`,
   `s05`, `x02`, `x06`, `x07`; `least_squares_problem` in `d07`, `d08`, `d11`, `g06*`, `h01`, `g01`) are not part
   of the dry port.

**P19 (documentation), as these exchanges added to it** (the full list is plan §8; status unknown, P19 not built):

10. Pages naming old kernels or the old fitting API (part1 `REVIEW_r1.md` #13): `docs/reading_signatures.md` and
    `docs/contributor/signature_style.md` (exemplar `compute_mu`; also `CLAUDE.md` names `backend/probing.py` as the
    signature-style reference module), `uniform_polymorphism.md` (loop table), `uniform_internals.md` ("the kinds
    re-mask"), `padded_frame_internals.md` and `sharing_internals.md` (`Problem.local_model`,
    `least_squares_problem`), `ambient_derivative_transpose_note.md`, `fitting_internals.md:97`
    (`_ScaledRegularizer`); the call-form tables of `docs/entries_apply_probe.md` and `docs/transposes.md` in N16's
    order; `docs/numerical_contracts.md` rewritten for "checkers, not guarantees".
11. `docs/paper_to_code.md` (O-15, O-33): takes the notation paragraph of `CLAUDE.md` and the probing map of
    `docs/entries_apply_probe.md` §8; `CLAUDE.md` keeps a pointer; `docs/symmetric_probe_derivatives.tex` archived to
    `dev/archive/` (`dev/paper_scope.md` names it).
12. Diagrams of the variables' dependency structure, generated from the declared graph, committed, tested against a
    fresh run (O-23); each diagram shows its arrows (row 9.5).
13. Jet pages: `grouped_contractions.md` gets a table of the letters with `J` and the box-versus-total-degree note;
    `deferred_and_rejected.md` gets three records in place of the "future feature: jets in several variables" entry;
    `uniform_equivalence_contract.md` gets the O-45 sentence (jet-axis slots are data, never don't-care);
    `fitting_and_optimization.md` and `batching_and_stacking.md` updated; `error_table` documented; release notes:
    how to upgrade a jet call (integer `order` to tuple, `(ww, pp)` to `affine_jet`) and the removal of entries
    derivatives (`ACCOUNT.md` §2 "Section 8").
14. `CLAUDE.md` gets the paper-to-code pointer and a safe-mode paragraph (the backend has no safe mode)
    (`REVISION_ANSWERS.md` "8.").
15. The bad-scaling example computes the two estimates inline; they are not shipped (O-14).

**Checks a later writer may want (probably resolved; listed because I cannot confirm every one):**

16. The amendments `ACCOUNT.md` §7 asks of `TARGET_DECISIONS.md` and `SAMPLE_VARIABLES.md` (terminology, the note
    "Groups in contraction strings" marked superseded in place, O-10's "five fields", rows 2.1 to 2.9, 3.4, 5.4, 6.2,
    6.6, the N16 note, O-27/O-28, "Carried to Part 2"). I confirmed row 5.4, O-10 and "Carried to Part 2" item 4
    (amended 2026-11-19) and "corner coefficient" in `SAMPLE_VARIABLES.md`; the rest not checked one by one.
17. The 2026-11-16 writer's note that `TARGET_DECISIONS.md` still had stale lines (the 5.3 row "all sites at once",
    small item 2 "the engine checks centers", small item 3 "the benchmark gate") was answered by the reviewer as
    "already corrected" (`REVIEW_ANSWERS.md` lines 125 to 126). Resolved, per the reviewer.

---

## 6. Story material

- **Speed.** The Part 1 plan went from Nick's request (16:45) to his approval (21:16) in one day, 2026-11-16: four
  review rounds to AGREE, then two confirmation rounds after his N16 decision and his answers; 44 findings in all
  (r1: 20, of which 4 blocking; r2: 7; r3: 5; r4: 3; N16: 3; answers: 6). Open points grew from 18 (draft r1) to 35.
  The jet plan took one day, 2026-11-17 (13:58 decision to 16:30 pause), three critic rounds (20 findings, then 4,
  then AGREED), open points O-36 to O-47 (O-39 withdrawn before it was put) answered within about an hour; Nick then paused two days to review the
  whole plan. Agents: one writer and one reviewer per phase ("writer and critic Opus agents", jet `BRIEF.md` line 34).
- **What the critics caught that mattered.**
  - Part 1: the dry port could not work (T3Polynomial scores levels with `X.probe_derivatives` outside
    `_newton_fit`); the suite would go red between two slices (frontend still built the old backend model); the only
    end-to-end sharding test (zero all-gathers under `shard_map`) would have been deleted silently; a false claim that
    T3Polynomial ran with chunking off (it chunked by default), which `TARGET_DECISIONS.md` also repeated and was
    corrected; an import cycle in P4; the tangent transposes silently turned from static into instance methods (the
    reviewer admits missing this in r2); five examples that would break CI at the deletion; an annotation evaluated at
    import (`-> bopt.Problem`) that would break `uniform_fitting`.
  - Jets: a forgotten `order` gives a silently wrong fit at order 1 that passes `check_batch` (became O-44); the jet
    padding on the uniform layout is unmasked data, contrary to the garbage-padding contract (O-45); the reference
    module's own independence test forbade the plan's change; old derivative kinds at order 0 map to `(0,)`, not
    `()`; a `pack_vectors` extension that would have turned a structural error into silent wrong data; the account's
    claim about readouts was false at order 1.
- **A recurring pattern: silent decisions.** Most findings of substance were "the plan decides X without saying so"
  (part1 #4, #9, #12, #13, #28; jets #1, #2). The briefs' rule "a plan that silently decides an open design question
  is wrong" was what the critics enforced.
- **A human-like slip.** In r3 the writer's own search had found the five examples; "I left them out when I wrote
  section 10's list. It was not a blind spot of the search" (`RESPONSE_r3.md` line 34).
- **Quotations of the maintainer** (verbatim, as recorded in these files):
  - 2026-11-16 16:45: "a focused implementation plan document for part 1, which includes not just what we want to
    do, but also how we will do it. The plan will including more details about what will be done, and less details
    about the historical path we took to get to decisions and dead ends we tried."
  - 2026-11-17 (time not given; jet `BRIEF.md` lines 33 to 35): "I would like to do this as a new slice (or multiple slices) at the pause, inbetween P4
    and P5. We would do a plan phase with writer and critic Opus agents to create the new slices and update the plan
    document before implementing."
  - 2026-11-17 13:58: "I would like to generalize it from the start. I am concerned that if we do not do it right in
    the first place, downstream code and future features may start to assume the current structure, and we will have
    to break them later if we generalize. This release is already mega-breaking, so this is the time to do it."
  - 2026-11-17 (O-36, O-44, O-45, O-46, O-43): "Agree. Order is a tuple only." / "Go with recommendation (b)" /
    "Agree with proposal. Every slot along a jet axis is data." / "accept order=() for entries" / "The ambient
    transposes stay without jets. However, there is no plan to add jetting to ambient transposes in the future."
    (quoted in `PART1_PLAN.md` §11.1.)
- **Reversals.** The deletion of the old kernels was "the last step, behind a benchmark gate" (brief, 2026-11-16),
  then "on the tests alone" (O-1/O-2, same evening), then moved to the front of the packing arc (K0). `A` was kept
  "after deliberation" early on 2026-11-17 (02:31) and merged into `J` the same afternoon.

---

## 7. Doubts

- **Three slice numberings.** Draft r1 numbered P0 to P19 with the switch at P14 and the deletion of
  `sampling_derivatives` at P18; response r1 split P5 and moved the geometry change to its own slice (P0 to P19,
  deletion P19); `REVISION_ANSWERS.md` split the switch (P16, P17) and renumbered to P0 to P20 (dry port P18, docs P19,
  deletion P20). The jet slices P4a to P4d were inserted later. Then P20 became K0. A finding's slice number must be
  read in its round's numbering.
- **`ACCOUNT.md` §1 is partly stale.** It still says "Whether `order` has a default is open (O-44), and whether a bare
  integer is accepted for it (O-36)" and describes `len_J` as proposed; §5 and §9 record the answers. A reader of §1
  alone gets the wrong state.
- **Names changed after approval.** N41's `len_J` (approved 16:26) is `len_P` in today's `backend/packing.py`
  (`pack_vectors`); `pack_if_ragged` is not found in the code; shape comments say `F_in_i` where N39 has `J_in_i`.
  Presumably changed in the packing arc (K); not determined from my files.
- **Ambient transposes.** O-28 says "N16's order and names", but `TuckerTensorTrain.probe_ambient_transpose(ww, c,
  sum_over_samples=False)` keeps `c` where N16 renamed `c` to `residual`. Possibly intended (`c` is an element of
  the output space with no metric, not a residual); not determined.
- **`M_j` formula.** `ACCOUNT.md` A25 gives `M_j = d (a_j - 1) + n_j + 1` without defining `a_j` (from the critic's
  check, it is the inputs' slots along axis `j` after clipping to the box).
- **Section 9 of the dry port** once said `J` may replace `(J,)` where `J >= 1` (`RESPONSE_r1.md` (jets) #4); O-36
  later made integers raise. The plan's §9 now says "An integer is not ..." (checked line 2599), so it was updated.
- **Paths.** Both briefs cite `/home/claude/t3toolbox` and `/home/claude/t3polynomial` (the cloud machine); on this
  machine the repository is `/home/nick/repos/T3Toolbox`.
- **The process rule "minor issues are Claude's to decide and record"** (plan §12) is Nick's, but its line between
  minor and major (a decided row, a public name, the slice order) leaves interface details below the level of a
  public name to the orchestrator. Relevant to the maintainer's concern about decisions made by Claude; not a
  contradiction in itself.
