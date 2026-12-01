# K1 part 5: build notes (the tenth implementer, first reading)

2026-12-01, on `k1-wip` at `ff31188e`, tree clean but for the dev records. Read as the builder of
`k1/prose_edits.md` §9 and `K1_part5_PLAN.md`. Nothing under `t3toolbox/`, `tests/`, `docs/`, `examples/` changed; no
test suite run. Scratch: `scratchpad/implementer10/`.

Methods traced: `TuckerTensorTrain.probe` → `probing.t3_probe` → `sampling_variables` → the steps → `jets._metric`;
`probe_corewise_transpose` → `probing.t3_probe_corewise_transpose` (the §9.5 exemplar; its header read against the
page); `__add__` → `t3_linalg.t3_add`. For part 5: `jets.py` (module docstring, `__all__`, the private helpers,
`_metric`, the three metrics, `data_metric`, `blocks_to_weight`, the derivative functions), `t3toolbox/fitting.py`
(the re-exports), the batch's `data_metric`, and the seven test files of the plan's §2.

## 1. §9 and the plan, read as a builder

**Can be built as written:** §9.1 to §9.5. `check9.py` on §9 today: 21 fences, 0 problems (every Before verbatim,
every After line ≤ 120); `subs.py` prints its 22 lines cleanly. Cutting the seven spans of §9.1.7 in a scratch parse
(`scratchpad/implementer10/cut_check.py`) leaves no unused import and no orphaned private helper but `_taylor_weight`,
which §9.1.5 folds. The scan (`part5_sites.py .`, 13 s) reproduces the record: 233 sites, exit 1.

**P5-2: I agree, bitwise.** `_taylor_weight(table, ...)` on the copy is `asarray` (a no-op), the `not order` branch
(dead: the caller only calls it with jets), the rank check (dead: both callers check `lead + m` first), the factors in
`_lowest_precision_dtype(copy)` = the copy's dtype (on jax the copy is already capped at jax's float, so the cap adds
nothing), and a reshape whose trailing `(1,) * (ndim - lead - m)` is empty. Checked, not argued:
`scratchpad/implementer10/p52_fold_check.py` runs the folded body against the library's on 286 cases (orders `()` to
`(2, 0, 1)`, lead 0/1, float16/32/64, int, Python and numpy scalars; numpy, jax x64 off and on): values, dtype, shape
and array type identical. To be kept as `k1/part5_fold_check.txt`. **What test would notice a difference:**
`TestTheDerivativeBlockWeight.test_the_block_weight_times_the_factorials` (values; a factor on the mode axis fails by
shape, since `d = 3` against `F = (4,)` and `(3, 2)`), the re-based `test_the_dtype_is_kept...` (float32) and part 3's
`test_the_block_weight_returned_is_a_new_floating_array_also_with_no_jets` (int, copy). Note: the `lead` reshape is
**cosmetic** under numpy's right-aligned broadcasting (the table's trailing axes are `F`), so the plan's mutant
"multiplying `lead` axes too" must put the factors on the leading axes (`F + (1,) * lead`), not drop the reshape,
which is an equivalent mutant.

**Findings on the plan (none blocks; each is a change I propose to make in the build):**

1. **Step 1 cannot leave the suite green as written.** `TestFrontendReach`'s re-base asserts
   `assertFalse(hasattr(fitting, name))` for the four names, which holds only after step 2. Move that edit (and the
   "Fourteen") into step 2, beside the re-exports it pins. Everything else of step 1 runs green with the old
   functions present.
2. **One re-based assertion is not independent.** `test_no_weight_returns_the_factorials` checks the prepared data
   against `derivatives_to_taylor`; both go through `jets._scale_slots`. It was so before, and the value is pinned
   elsewhere, but the plan's rule is "no helper that calls the function under test". Proposed: the data against
   `y / factorials(order)` written out (the test's own `factorials`, a loop), keeping the `derivatives_to_taylor`
   line as a consistency check. Likewise, minor: `test_sampling_typed`'s re-based "the misfit on derivatives equals
   the Taylor one through the kind's metric" puts the library metric on both sides (a law, acceptable; a hand
   `sum(b**2 * r**2)` costs one line and makes it independent). Every other re-based oracle is independent:
   `metric_loop` / `two_weight_loop` (index loops), `_old_block_weighting` (written out), factorials by loop, the
   homogeneity laws, written-out dtype expectations, `oracle.py`'s `np.repeat` sums. None uses an old function.
3. **A property lost with `TestStructure`.** `test_a_weight_never_grows_r` (an `r` with a stack axis of 1 against a
   weight of 4 there: broadcasting would grow `r`) has no row in `test_the_refusals`, whose "another size" rows are
   3 against 4 (a mutant that lets `r`'s size-1 axis broadcast survives them). Proposed: two rows (apply; probe, named
   by its mode). The other five deleted `TestStructure` tests are covered as the plan says.
4. **The scan's reason text for `signature_style.md`** says "becomes apply_data_metric's"; §9.5 chose
   `t3_probe_corewise_transpose`. Cosmetic: fix the `RULES` text.
5. **`test_jets.test_every_public_function_has_a_doctest`** loses 4 subtests (it iterates `jets.__all__`): one more
   line for the tally's account. No test asserts the four are gone from `jets` itself; the frontend's absence is
   pinned by `TestFrontendReach`. I would add the four to `test_the_validators_of_pp_are_gone`'s pattern (two lines)
   only if the orchestrator wants it (decision 13 ruled against frozen export lists for K0's deletion).

**The re-base witnessed against the old functions (P5-3), and how it is recorded.** Every re-based value test can
be run once against the old function's value on its own inputs, while the old functions exist (after step 1, before
step 2): `TestValues` (3), `TestPrecision`, `TestTheBlockWeighting`, `test_no_weight_returns_the_factorials`,
`test_the_dtype_is_kept...`, `test_type_laws` (4), `test_sampling_typed` (2), the numpy rows of
`test_jit_the_three_data_metrics`. Not witnessable: `test_every_argument_is_required` (signatures only) and the
`test_jax_absent` script (a reach test, in a subprocess). The mechanism: a pytest plugin in `k1/`
(`part5_witness.py`, loaded with `-p`), which wraps the module attributes `jets.{probe,apply,entries}_data_metric`,
`prepare_{probe,apply}_derivative_data` and `derivative_block_weight_to_taylor` (the tests and the batch call them as
attributes), and on every numpy call also computes the old function on the same inputs (the block weight placed by a
reshape, the product with the full weight where both are given; `prepare_derivative_data` with the placed block;
`derivative_weight_to_taylor_weight` on the placed table), classifies bitwise / rounding (both weights only) / old
refused, and writes per test node the counts to `k1/part5_rebase_witness.txt`. Calls on jax arrays or tracers are
skipped; a new call that raises is not witnessed. The two reshape placements of `test_block_sums.weight_forms` and
`TestCheckers` ("by the test") are compared with `blocks_to_weight` once, in the same record. Expected: everything
bitwise but the "both" rows, nothing refused by the old function.

**The `signature_style.md` example (§9.5), read as a newcomer.** The new exemplar shows every feature the page
describes for a sampling signature: the role first with a colon (`the point:`, `input jets:`, the returns), the
algebraic type in Unicode before `len` and the shape (`P_in_i⊗V_i`, `P*⊗V_i`, `X*`), a group present only sometimes
(`[K]`, `[W]`), one return element per line, three aligned columns, and the wrap of an over-long contract. It is the
module the page's header already names as the reference (`probing.py`), and, unlike `data_metric`'s, its lines fit
in 120 columns. Every sentence still holds, with two small seams: (a) the page says the point's comment is
`# the point: X, (B, G), ...` while the exemplar writes `(tucker_cores, tt_cores)` (the library uses both); proposed:
`(B, G)` → `(tucker_cores, tt_cores)` in the page, or leave it, the orchestrator's choice; (b) "A function of any kind
... lists the kinds' shapes after a colon" now has no instance in the exemplar; it keeps its inline example, and the
form still exists (`sampling_steps.f_step`'s `r`), so it holds. The new sentence "a weight is not an element of `Y`
or `Y*`" is right (`M` is diagonal and the weights are its diagonal), and it matches the metrics' headers (no type on
`block_weight`, `full_weight`; a role on `minibatch_scale`).

**What the scan cannot see, looked for by hand.** `git grep` of the four names and the three helpers over
everything but `dev/` and `jets.py`: every hit is a scan site (the six substitution lines that also name the batch's
method were filtered out of my grep and are in the scan). Names built at run time: only new names
(`getattr(jets, label + '_data_metric')`, `'prepare_%s_derivative_data' % label`); `getattr(fitting, name)` reads
string tables the scan lists. No `docs/api_reference.rst`, `conf.py`, release-notes or CHANGELOG entry names them;
autoapi drops their pages with `__all__`, and no `:py:func:` outside the deleted text points to them. The dev tools:
`battery.py` and `r9_record.py` call `blocks_to_weight` / `data_metric` / `prepare_derivative_data` only in their
`old` / `part0` / `part3` forms, so their `new` records run on the part-5 tree.

## 2. The `typ.Any`s K1 wrote (the orchestrator's addition, decision 77)

From `k1/any_table.py` plus the annotation at `282b46a9` of each row (`scratchpad/implementer10/any_origin.py`).
**Tightened in the build** (annotations only; comment columns kept: `NDArray` and `typ.Any` are the same width, as are
`typ.Optional[NDArray]` and `typ.Optional[typ.Any]`, and `typ.Tuple[int, ...]` fits the existing columns; the one
signature that must be re-laid out is `_prepare_derivative_data`, by the house's grouped form):

| signature (`backend/jets.py` unless named) | parameter | becomes |
|---|---|---|
| `_taylor_block_weight` | `block_weight` | `typ.Union[NDArray, float]` (§9.1.5) |
| `_read_jet_axes` | `array` | `NDArray` |
| `_read_full_weight` | `r_X`, `full_X` | `NDArray`, `NDArray` |
| `_probe_pairs` | `order`; return's triple | `typ.Tuple[int, ...]`; `typ.Tuple[NDArray, typ.Optional[NDArray], typ.Optional[NDArray]]` |
| `_apply_pair` | `order`, `r` | `typ.Tuple[int, ...]`, `NDArray` |
| `_turned_back` | `dual_X`, `block_X`, `full_X` | `NDArray`, `typ.Optional[NDArray]`, `typ.Optional[NDArray]` |
| `_prepare_derivative_data` | `order` | `typ.Tuple[int, ...]` |
| `_prepare_derivative_data` | `y`, `validation`, return | `typ.Union[typ.Sequence[NDArray], NDArray]` (probe a sequence, apply one array; the packed form is refused, so this is two kinds, not two forms), `typ.Optional[...]` of it, and the return expanded one element per line |
| `sampling_steps._modes` | return's third element | `typ.Optional[NDArray]` (one mode's full-weight array, or the packed one) |

`NDArray` is `Union[np.ndarray, jnp.ndarray]`, so these hold on both layers and under jit (a tracer is a
`jnp.ndarray`). `order` is annotated with what a caller passes; `contractions._read_order` (pre-K1, not touched)
stays the one reader of an arbitrary object. Count: 16 rows go, 83 → 67 (70 if the orchestrator prefers to leave
the three `_prepare_derivative_data` unions to the audit: a judgement call, since a kind-switched union is not the
`TypeVar`).

**Left, each with its class** (the handover's table): *two forms* (a tuple of `d` arrays on the ragged layer, one
array on the uniform one; K2's `RaggedOrPacked` where the form is returned, the open union alias where it is only
held): the batch's `__init__` `sample`, `y`, `full_weight` and its new field `full_weight`; `probe_data_metric` `r`,
`full_weight`, return; `_probe_pairs` `r`, `full_weight`; `_check_data_space`, `_check_against_z`,
`_data_space_arrays`, `_check_y`, `_check_full_weight` `value`; the engine's and `computed_names`' `full_weight`;
the steps' new `full_weight` parameters (7). *Duck-typed by design:* `_require_draw` `batch`. *Predates K1* (not
touched): the rest (`sample`, `y` of the batch's fields; `data_metric` `r`; `_take_data_space`; `check_data`;
`_check_of_type_of_z`; the steps' `value`/`r`/`Jp`/`z`; the engine's `sample`, `y`, return; `flat_draw`, `geom`,
`oracle`, `batch`, `regularizer`, `frame`, `val_batch`, `start_frame`). **None of the rows the orchestrator named
resists tightening.** This supersedes the plan's §5 row "the jet shape as given: none needed".

## 3. The end-of-K1 evidence, in the order I will run it

During the build: the P5-2 record; after step 1, the targeted run of the touched files with the witness plugin
(above). After the build, fail-fast first, then the long runs detached, one heavy run at a time:

1. **Scans** (seconds): `part5_sites.py` exit 0 (three KEEPs), `part4_sites.py` and `k0_inventory.py --check` exit 0,
   `k1_sites.py --sites` (no call of a removed name in `t3toolbox/`, `tests/`, `examples/`), `signatures.py`,
   `any_table.py` → `k1/any_table_part5.txt`, `kept_text_check.py`.
2. **Battery** (minutes): `old` from a `git archive 282b46a9`, `part4` from a `git archive ff31188e`, `new` on the
   tree; `--compare OLD NEW --expect new` → `k1/battery_old_vs_new.txt` (part 4's classes: 7,968 bitwise, 1,620
   rounding, the one expected change); `--compare PART4 NEW --expect part0` → `k1/battery_part4_vs_part5.txt`, every
   key bitwise. Then `r9_record.py` on `282b46a9` and on the tree, `--compare` → `k1/r9_old_vs_part5.txt`. A
   difference here stops the evidence before the long runs.
3. **The `-v` suite**, `-n 2`, detached (~34 min) → `k1/part5_suite_v.log.gz`; MemAvailable sampled.
4. **The rest of the gate**, `run_gate.sh --detach -n 2 -l <scratch> doctest-modules doctest-quickstart doctest-pages
   examples sphinx` (~23 min; pages one by one); the 14 examples' printed numbers against `282b46a9`'s by
   `r9_examples_compare.py` → `k1/part5_examples_compare.txt`; Sphinx's output deleted after reading.
5. **The slow tier**, serially, detached (~24 min) → `k1/part5_slow.log.gz`.
6. **Light work while 3 to 5 run** (`ast` and `git` only): the tallies, the audits, the floor's compile checks.
   - *Tally.* Part 5 against part 4 (`tally.py ... --part=5`) → `k1/tally_part4_vs_part5.txt`. **Blind spot 2 (a
     composed renames table) closed by a chain, not a hand-composed table:** a small `k1/tally_chain.py` walks the
     kept logs in order (`k0/k0_suite_v.log.gz` with the sharding file's rerun, `part0` … `part3`, `part3_fixed`,
     `part4`, `part5`), applies each part's own `RENAMED_BY_PART` table at its step, and gives every node of K0's log
     its fate with the part where it changed (kept, renamed to X, deleted, new), so a rename of a renamed node is
     followed by construction; its renames are then printed as the `--part=k1` table for the one-shot
     `tally.py k0 part5 --part=k1` summary → `k1/tally_k0_vs_k1.txt`. Each deletion and rename is checked against the
     part's handover.
   - *Audits.* `diff_audit.py 282b46a9 --part 0` (b) and `--part 5` (a, c), reasons merged into
     `k1/full_weight_reasons_k1.tsv` by a copy of `part4_reasons.py`. **Blind spot 1 (keywords only) closed in the
     tool:** the walker binds positional arguments of the weight-taking functions (the three metrics, the four
     converters, the two `prepare_*`, the batch) to their parameter names, read with `inspect.signature` from the
     library, so a positional full weight gets a reason line like a keyword one; and a callee map pairs the old
     callee with the new (`data_metric` → the kind's metric, `prepare_derivative_data` → `prepare_{kind}_...`,
     `derivative_weight_to_taylor_weight` → `derivative_block_weight_to_taylor`), without which part 5's re-bases
     would all read as unpaired. The planted file `audit_c_planted.py` gets a positional wrong conversion.
   - *Floor, compile:* `py_compile` on `tttt` and `ast.parse(feature_version=(3, 9))` for every `.py` K1 changed.
7. **Floor, runs** (after 5): the K1-changed test files on `tttt`, one file at a time, serially, detached, with a
   time limit; each failure classified (numpy 1.22 or no optax: confirmed on the 3.11 twin) → `k1/part5_floor.txt`.
8. **Mutations** (after 5): `k1/part5_mutations.py` in a scratch copy, `python -B` → `k1/part5_mutations.txt`: the
   plan's five, plus `_taylor_block_weight` with the factors left-aligned and cast to float64, and `_read_full_weight`
   letting `r`'s size-1 axis broadcast (finding 3).

Then `K1_part5_HANDOVER.md` with K1's summary. About 2.5 hours of wall time for 3 to 8.

## 4. Risks, as someone who did not watch K1 being made

- **Step order and the red between steps:** finding 1; and the jax-absent script, which imports `t3toolbox.fitting`,
  must lose its old lines before step 2 (the plan has it in step 1: right).
- **Line layout:** §9.1.6 re-fills four lines; everything else is one-line substitutions. The carry-over's rule (never
  re-flow beyond the stated lines; no script re-wraps lines it did not create) applies to the `typ.Any` edits too,
  where a type is longer than the one it replaces (only `_prepare_derivative_data`'s header is re-laid out).
- **The test modules' docstrings** (§9.6: `test_data_metric.py`'s is "written in full with the build") are new prose
  the reviewer has not seen; I will write them before the targeted run and list them in the handover for review.
- **Hidden consumers** of the deleted names outside this repository: none in the library, its examples or pages;
  the upgrade note is P19's (plan §4). T3Polynomial is not run before P18.
- **The witness is only as good as its translation old ↔ new;** a translation error shows as "old refused" or as a
  non-bitwise single-weight row, both listed, so it cannot pass silently.
- **Memory:** the suite at `-n 2` and the slow tier never overlap; the battery and `r9_record` run before the suite,
  never beside it.

## 5. The orchestrator's rulings (2026-12-01, on these notes; the build waits for the go and the reviewer's findings)

1. **Step order:** `TestFrontendReach`'s absence assertion and its "Fourteen" move to step 2. Accepted.
2. **Both non-independent re-bases are fixed:** `test_no_weight_returns_the_factorials` checks the prepared data
   against factorials written out by a loop (not `derivatives_to_taylor`: both go through `_scale_slots`);
   `test_sampling_typed`'s misfit gets one side by an index loop, not the library's metric on both sides.
3. **"A weight never grows `r`":** two rows in `test_the_refusals` (apply; probe, named by its mode). Accepted.
4. The scan's stale reason text for `signature_style.md` is corrected.
5. The 4 fewer subtests of `test_every_public_function_has_a_doctest` are accounted for in the tally.
6. **The witness** (`k1/part5_witness.py`, run once after step 1 with the old functions present; record
   `k1/part5_rebase_witness.txt`): accepted. The handover gives each re-based test's class (bitwise; rounding, both
   weights; old refused, with the reason) and lists the tests it cannot cover (the signature-only test, the
   jax-absent subprocess).
7. **`signature_style.md`:** the page's sentence follows the library's example: `(B, G)` becomes
   `(tucker_cores, tt_cores)`; the library's signature is not changed. The "a function of any kind" rule keeps its
   inline example; nothing added.
8. **All 16 `typ.Any`s of §2 are tightened, the three `_prepare_derivative_data` unions included** (a sequence for
   probe, one array for apply: two kinds, not two forms). 83 → 67. `_prepare_derivative_data`'s header takes the
   grouped layout, its comment columns aligned within each group. Annotations only.
9. **The two blind spots** closed as in §3 (`tally_chain.py`; `diff_audit.py` binding positional arguments by
   `inspect` with the old→new callee map): accepted, **each tool tested on a planted case before it is relied on**.
10. **Mutations:** the `_taylor_block_weight` mutant moves the factors onto the leading axes (dropping the `lead`
    reshape is equivalent under right-aligned broadcasting).
11. **From the reviewer's reading of K1 as one change:** `_y_metric_y_terms`' docstring (`backend/fitting.py:384`)
    loses "; a later slice ends it": the sentence states the present fact only, "(``pack_if_ragged``, as the engine
    does), then both are masked ..." (one line, shorter, nothing re-filled). No library text refers to a part or a
    slice (a grep of `t3toolbox/` for "later slice" finds only this line).
