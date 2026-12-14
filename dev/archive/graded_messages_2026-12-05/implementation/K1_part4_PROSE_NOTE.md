# K1 part 4: the prose round (the sixth implementer)

2026-12-01, on `k1-wip` (`HEAD` `e4845f98`, part 3 built in the working tree and under review). No file under
`t3toolbox/`, `tests/`, `docs/` or `examples/` was changed. Not reviewed.

## What I wrote

`k1/prose_edits.md` §8 (new; status line at the top of the file): every text part 4 changes, before and after, against
the working tree, in eleven subsections: the batch (class docstring, fields, constructor, `data_metric`, `check`,
`take`) and the oracle (class docstring, `query`'s call of the engine, the private helper `_y_metric_y_terms` that
replaces `_arrays_of` and the three `_y_*` functions, whose docstring is its definition); `uniform_fitting` (module
docstring, comment, `pack_batch`, `pack_data` deleted); `ut3_operations._pack_data_space` deleted; `jets` (`check_weight`
deleted and every text naming it, `_check_of_type_of_z` on the full weight, `data_metric`'s two false sentences, the
"one weight" paragraph reduced, `_metric`'s callers); `backend/optimizers.py` (the resolution in the metric's norm,
finding r1-8; the protocol unchanged, with the reason); the display; the translation (`_old_fit`, `_old_draw`, the
frontend `newton_cg`); `t3toolbox/fitting.py`; the two pages; the deletions table; and §8.11: (a) how each recorded
cause of the red turns green, (b) the test files part 4 touches, (c) what the texts commit the build to.

Evidence: `k1/part4_check_math.py` (dense loops; 41 checks, 0 failed, with the scratch prototype
`scratchpad/implementer6/proto_fitting.py` as its argument): the two sums over `z`'s shape with `y`'s `C` of 1 and the
full weight's `W` and `C` of 1 (the block sums are `|C|` times too small without the broadcast), packed with `inf` and
`nan` in the padding of both masked by selection (finite, equal); `take` (the drawn metric, unbiasedness by exact
enumeration, the `W`-of-1 full weight kept, the block weight passed through); the old `omega` as a block weight,
bitwise against today's one-weight path (metric, derivative data, the oracle's two sums on the ragged layer, and the
translation's own batch today). `scratchpad/implementer6/check_section8.py`: every Before block of §8 occurs verbatim in
its file at the lines named; every After line within 120 columns (two today's lines of 121, kept).

## What I corrected in the predecessors' drafts

- **§1.2** (the batch's class docstring): the draft dropped the probe forms of `y` and "never by the oracle's
  ``query``", both still true; "layers" is "layouts"; the full weight's bullet lacked its exact axes. **§1.4**
  (`check`): the full weight's one pattern across the modes, the block weight's `TypeError`, "no `K`" were missing.
  **§1.5** (`take`): `y` is gathered, not broadcast. **§1.7 and §7's oracle item**: "its sentence on `f_resolution`
  stays as is" is wrong: the sentence says a `y` shared by the samples counts once per sample, and the block sums'
  paragraph says such a `y` gives `y_block_sumsq` exactly; both false since part 2. Rewritten in §8.1.9.
- **§4** (`pack_batch` and the module docstring) quoted a module docstring that is not today's and re-wrapped lines
  that need not change; it lacked the full weight in the example and the modes' refusal. Superseded by §8.2.
- **§7's part-4 item on `jets`** did not list `data_metric`'s doctest that calls `check_weight` (it would fail),
  the module's first line, the data-metric bullet, `__all__`'s comment, `_metric`'s callers or
  `_check_of_type_of_z`. Added (§8.4).

## What in the note's §4.6 to §4.11 does not fit the code as it is

1. **§4.6:** the field `block_weight: typ.Optional[NDArray]`: an entries block weight may be a Python number (the
   metrics and the engine take one since part 3), so `typ.Optional[typ.Union[NDArray, float]]`, as the engine's.
2. **§4.8:** the helper as specified broadcasts `y` and the full weight to `z`'s shape with no check. When `query` is
   asked for `y_block_sumsq` alone the engine is not called (`backend/fitting.py:553-559`, `if engine_want:`), so a
   `y` with a size-1 `W` (refused everywhere else since part 2) would be counted once per sample, silently: this is
   exactly `test_block_sums.TestSharedData`'s "shared by the samples" case, green today for that reason (part 2's
   handover). Also the note's packed path assumes a packed `y`; under D1 a ragged `y` reaches the oracle on a uniform
   frame too (the engine packs it). Decision P4-3 below.
3. **§2.2 part 5's pages:** `docs/fitting_and_optimization.md:426-436` and `docs/numerical_contracts.md:92-95` build
   `LeastSquaresBatch(..., weight=...)`. The field goes in part 4, so their rewrite is part 4's, not part 5's (§8.9).
4. **§6.1's part-4 row** misses test files that construct a batch with `weight=` or call `check_weight` / `pack_data`:
   `test_transposes_typed.py`, `test_type_laws.py`, `test_sampling_typed.py`, `test_data_preparation.py`,
   `test_data_metric.py` (`TestBatchMethod`), `test_jets.py` (the `check_weight` rows and two pins), and
   `test_jax_absent.py`'s `check_weight` line (an `ast` scan; §8.11 (b) lists every file).
5. **§4.7, §4.9, §4.10** fit, with one precision: the batch's `check` gets the block shape's `d` from `len(shape)` and
   reuses `jets._read_block_weight` (part 3's private helper), as it already reuses `jets._check_of_type_of_z`.

## The orchestrator's rulings (2026-12-01), folded into §8

- Point 1 confirmed: `run_gate.sh` will run each page on its own; the pages' red record is retaken page by page;
  `docs/numerical_contracts.md:98` is in §8.11 (a) item 6, red since part 2, turned green by part 4.
- P4-1 accepted: the six re-exports and the two pages' doctests in part 4; part 5 removes the four old names.
- P4-3 accepted, not optional: the helper's docstring says that it checks, what, and that on a uniform frame it packs
  a ragged `y` first, as the engine does until a later slice.
- P4-4 to P4-8 accepted; for P4-6, `ω = block_weight * full_weight` is said once, in the backend `LocalModel`'s
  docstring where `M = gamma * omega**2` is stated (`backend/optimizers.py:307`, §8.5.2).

## Decisions (mine, each with its reason)

- **P4-1, for the orchestrator: the six re-exports of D4 arrive in part 4**, not part 5 (`probe_data_metric`,
  `apply_data_metric`, `entries_data_metric`, `derivative_block_weight_to_taylor`, `prepare_probe_derivative_data`,
  `prepare_apply_derivative_data`; additive; part 5 only removes the four old names). Reason: the two pages must be
  rewritten in part 4 (item 3 above) and reach the library through `t3toolbox.fitting`; with the re-exports in part 4
  they are written once in their final form. The alternative (the pages import from `t3toolbox.backend.jets` in part
  4, part 5 changes the import) writes two page lines twice. It changes the note's split of the parts (D4/D8), so
  yours to rule; §8.8 and §8.9 are written for the recommendation, and say what changes otherwise.
- **P4-2: the pages' doctests are part 4's** (forced, item 3).
- **P4-3: the oracle's helper checks `y` and the full weight by the engine's rule before broadcasting** (a
  `ValueError`; `y` of `z`'s shape but `C` of 1, the full weight but `W` and `C` of 1; ragged against `N_i`, packed
  against `N`), **and on a uniform frame packs a ragged `y` or full weight first** (`pack_if_ragged`, as the engine
  does until K5). Reason: the plan's rule that no checker is looser than the engine applies to a computation that
  reads `y` without the engine; the check is static and costs nothing under `jit`. Consequence: `TestSharedData`'s
  "shared by the samples" case becomes a refusal at the oracle too (note §6.2 already makes it a refusal test).
- **P4-4: `_check_of_type_of_z`'s `exact: bool` becomes `size_one: typ.Tuple[str, ...]`** (the stacks whose axes may
  be 1). Its `False` branch was `check_weight`'s rule, which goes; an index of which axes may be 1 is data, not a
  switch (G3), and it says the full weight's rule directly.
- **P4-5: the translation unpacks an old probe dataset given as one array** (`ut3_operations.unpack_vectors(data,
  shape)`, before `_shared_by_the_stack`), for the plain and the derivative probe kinds. 2026.5.0's uniform path took
  packed data ("ragged or packed", `v2026.5.0:t3toolbox/fitting.py:603-604`), and `prepare_probe_derivative_data`
  takes the ragged form only (plan §3.3). The numbers do not change (the engine or `pack_batch` packs it again).
- **P4-6: `ω` stays in the library's texts, read as `block_weight * full_weight`** (the glossary's `M = γ diag(ω²)`),
  true after part 4; only the objective's resolution is written in the metric's norm, `eps (|y|_M |r|_M + |f|)`, in
  `backend/optimizers.py` (finding r1-8: the `ω` form omits the scale, which `M` carries), at its four places there.
  The frontend's same expression (`t3toolbox/optimizers.py:626`) and the glossary are P19's notation pass.
- **P4-7: the batch's fields in two comment groups split where the keyword-only fields start** (the blank line is the
  constructor's `*`), the four weights-and-scale fields with the wider column.
- **P4-8: no refusal of a packed member whose width differs from `N` in `pack_batch`** (considered: a given `N` with a
  packed sample and a ragged `y` gives two widths). Not in the note; the engine refuses a `y` whose edge is not the
  frame's `N`, and K4's frontend compares `N`. Left as it is.

## For the orchestrator

1. **The pages step of the gate stops at the first page that fails.** `python -m doctest a.md b.md ...` returns at
   the first file with a failure (CPython's `doctest._test`: `if failures: return 1` inside the loop over the files).
   So `k1/part2_outside_suite.txt` ("47 files, 1 with failures") is wrong: the pages after
   `docs/fitting_and_optimization.md` in alphabetical order were not run. **`docs/numerical_contracts.md` is red on
   the working tree** (checked: its `:98` fails on the engine's refusal of the `k!` table placed with an edge of 1),
   unrecorded since part 2. The same command is CI's, so a red page also hides the pages after it there. For the red
   records of this slice (and the gate generally): run each page on its own. I did not run the other pages (the
   classifier refused the loop as a test run, which this round excludes); a grep finds no other page doctest with a
   weighted batch or a derivative kind. Part 3's reviewer, who is running the pages now, meets the same masking.
2. **P4-1** (above): the re-exports into part 4.
3. **P4-3** adds a check to the oracle that the note does not have (a structural `ValueError` where today there is a
   silent count); I recommend it.
4. The note's §2.2 "Part 4 ... Red at its end: none expected" still holds, given §8.11 (a); its "Part 5 ... Pages with
   doctests that pass weights" moves to part 4 (§8.9), and §5's part-5 texts change accordingly (the module list of
   `t3toolbox/fitting.py` loses only its one-weight tails if P4-1 is ruled so).
5. Nothing left running.

## The builder's reading, and the rulings on it (the seventh implementer, 2026-12-01)

The builder read §8 as its first reader (`K1_part4_BUILD_PLAN.md` §1); the orchestrator ruled on each point, and §8 is
revised to match (its status paragraph names the subsections; unchanged lines byte for byte).

- **The oracle's helper checks the block weight too (accepted, not optional).** P4-3's reason holds for it in full: a
  query of `y_block_sumsq` alone never reaches the engine, and `_metric` left-aligns whatever it is given (a `(d,)` table
  at `order = (2,)` was applied per mode, silently, ragged and packed, on the prose round's prototype). The helper
  reads it with `jets._read_block_weight`, `d` the frame's. One rule, enforced wherever the object is read without the
  engine. §8.1.8's docstring, §8.11 (b) (a refusal test), (c) (a mutation).
- **A private rule core, `jets._check_against_z` (accepted).** `_check_of_type_of_z` reads `W` and each `N_i` off the
  sample, so it could not check, on a uniform frame, a ragged `y` beside a packed sample (legal under D1) against its
  `N_i`; and the prototype packed a ragged `y` before checking it against `N`, so a mode wider than its `N_i` but within
  `N` passed (G1). `_check_of_type_of_z` keeps §8.4.5's signature and text and becomes the reader of `z`'s shapes off the
  sample; the core takes the expected shapes (one, read whole; or `d`, one per probe mode) and holds the count, the rule
  and the modes' one pattern; the helper passes shapes read off the frame and checks before it packs. Its docstring is
  the definition of the rule (a size of 1 only on a stack axis). §8.4.5, §8.1.8, §8.11 (c).
- **The engine's own checkers** (`sampling_variables._check_y`, `_check_full_weight`, over `_data_space_arrays`) are a
  second statement of the same rule: the same axes may be 1, the same pattern across the modes, the same count, with
  the engine's messages and its shapes read off the setting. The core could serve them with no new module dependency
  (the engine already imports `_lowest_precision_dtype` from `jets`): `_data_space_arrays` would read the expected
  shapes and the two checkers call the core. The cost is the engine's messages, which tests match
  (`test_engine_data_space.TestTheCheck` and others), and a part-2 file reopened. **Not done** (the orchestrator's to
  decide); my recommendation is K5, where the engine's checks of the forms are rewritten anyway (shapes read off the
  supercores), so the file is edited once. The dense reference keeps its own reading by design.
- **Minor points (accepted):** the reductions find the `C` group from the end of each term (form-free; on the ragged
  layer the axes today's code sums, so bitwise); the terms are computed once when both sums are wanted (§8.1.9's "once
  each" corrected); the six re-exports in the module docstring's order, each old name at the end of its group; build
  by text where §8's line numbers moved with part 3's fixes.
- **§8.11 (b) completed:** `tests/backend/test_zero_reference.py` (one harness keyword); `test_jets.TestFrontendReach`
  with the six re-exports (its count, twelve, becomes eighteen); `test_least_squares_oracle.py`'s own one-weight
  oracles (`:96-113`) on two weights; the test-local helpers that take a block table renamed `block_weight=` (listed).
- **The evidence (ruled):** the battery's rounding tags, which never match its keys, fixed first, and the handover
  lists the keys compared bitwise and to rounding by class and count; the rows added (the batch's `data_metric`, `take`
  and `pack_batch` with a full weight, the harness's fit patterns through the backend `newton_cg`, the old form for
  apply and entries derivatives and for a uniform start with packed probe data); the slow tier run in part 4; the 14
  examples' printed output on `282b46a9` against part 4, an optimizer path that differs compared on what the run
  promises (the loss, the iteration count, the stop reason), with what differed and why.

Checked after the edit: `scratchpad/implementer6/check_section8.py` on §8 (every Before found; the same two 121-column
lines, today's, kept); no new line over 120 columns.
