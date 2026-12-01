SIGN OFF

# K2 build review, round 1

Second reviewer of K2 (Claude), 2026-12-01, on the working tree of `graded-messages`. The code's base is `6229d101`. I
read `K2_HANDOVER.md`, `K2_DESIGN_REVIEW_r3.md`, `K2_DESIGN_RESPONSE_r2.md`, decisions 88 to 93, the full diff of the
six modules and the five test files, `tests/test_packing.py`, and the builder's records. Plan of the review:
`k2/REVIEWER2_PLAN.md`. Tools: `k2/reviewer_tools/r2_*.py`. Scratch: `scratchpad/k2_reviewer2/`.

**Verdict: SIGN OFF.** I found no blocking or should-fix problem. Findings 1 and 2 are minor; findings 3 and 4 are
nits. Every claim in the handover that I checked holds.

## 1. What I ran, and the numbers

| check | result |
|---|---|
| **suite `-v` at `-n 2`** (started 16:04:51, after the last change to any file at 16:02:27; log `k2/reviewer_tools/r2_suite_v.log.gz`) | **1,939 passed, 5 skipped, 1 xfailed, 91,159 subtests, 0 failed** (34:29). `k1/tally.py` against `k1/part5_suite_v.log.gz`: 1,904 → 1,945 nodes, 43 differ. These are `test_packing.py`'s 40 nodes, `test_dispatch::test_packing_runs_under_jit`, and one subtest more in each of `test_no_backend_module_imports_safety` and `test_no_backend_module_calls_a_checker`. Against the builder's own log: **0 nodes differ**. My run is the only one that includes the `test_packing.py` row edited after the builder's suite |
| **Sphinx `-W --keep-going`** (`run_gate.sh sphinx`) | PASS, 0 warning or error lines (863 s). The HTML was read (§4), then deleted |
| `packing.py` against the signed-off draft (`diff`) | **The only difference is the core's docstring.** It is prose §2.4: `jets`' text with its first paragraph and last sentences replaced (checked with a second diff against `jets.py@6229d101`) |
| the core moved (`r2_core_verbatim.py`) | **body identical byte for byte (2,656 bytes)**. The header differs only in `value`'s annotation, now `typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number]` with its comment wrapped (decision 92). `jets` no longer defines the core. `jets` and `fitting` each call `packing._check_against_z` once |
| **my message witness** (`r2_message_witness.py`) | **1,159 outcomes, 0 differ** from `6229d101` |
| `r2_edges.py` (my loops, refusals, non-forms, numbers) | 2,188 checks, 0 failed, current environment and floor. My prepared F2 failures are gone (§3) |
| `r2_usage.py` (K3, K4, backend-user walks) | PASS (§5) |
| `r2_raggedorpacked.py` | PASS. Lists give tuples. Mixed forms give a `TypeError`. A list member of a direction is a `TypeError` (R2-2). The five signatures resolve to `RaggedOrPacked` |
| my predecessor's tools, current environment | `k2_packers_dense.py` 4,916 checks and `--jax` 4,616, `k2_under_jit.py`, `k2_rule_table.py --full-checker` (376), `k2_old_vs_new.py` (145 rows), `k2_import_graph.py` (packing → common, contractions; only `_read_order`; acyclic; 30 edges as before): all PASS. `r10_rule_table.py` 1,308 PASS |
| the public surface (`k2_surface.py`, the build against `6229d101`) | Added: `packing`'s 13, `frame_stack_shape`, `RaggedOrPacked`. Annotations changed on `xcat`, `xappend`, `xprepend`, `affine_jet` (also through `t3toolbox` and `t3toolbox.fitting`) and `probe_data_metric`. `ut3_operations.pack_vectors` and `unpack_vectors` re-homed, with renamed parameters. Nothing removed |
| **my mutants** (`r2_mutants.py`, 16, each in a scratch copy, `python -B`) | **16 of 16 killed by `tests/test_packing.py`** (the `affine_jet` mutant also with `test_sampling_definitions.py`). `r2_edges.py` also kills 11 of them. List: numbers refused; member test dropped; any `Sequence` read as ragged; d = 0 not refused; a negative size unpacked; a view returned at d = 1; padding of ones; index dtype unchecked; index members broadcast; an apply or entries packed sample passing; the full weight exact on `W`; the count read off `y`; `frame_stack_shape`'s uniform slice; `xcat` keeping an empty side; `affine_jet` returning `ww` at m = 0; the core's rank check dropped |
| **floor** (`tttt`: Python 3.9.19, numpy 1.22.4, jax 0.4.30) | `test_packing`, `test_import_graph`, `test_jets`, `TestInputJets`, `test_jax_absent` and the new dispatch test: **96 passed**. Doctests of `packing`, `common`, `jets`, `sampling_variables`: **38 passed**. `r2_edges.py` 2,188 checks, `k2_packers_dense.py --jax` and `k2_under_jit.py`: PASS |

The gate's remaining steps (module doctests, quickstart, pages, examples) I took from the builder's
`k2/records/gate_results.tsv`, after checking their times: they ended at 16:01, after the last change to the library
(15:01). The only later edit is the one row of `test_packing.py`, which my suite run covers.

## 2. The six existing modules against `k2/prose_edits.md`

This is my own kept-text check, not the builder's. I took every added line of `git diff -U0 6229d101` in the six
modules and searched for it, with whitespace normalized, in `prose_edits.md`.

- **`common.py`:** all 21 added lines are found.
- **The other five modules:** the lines not found are exactly what prose describes in its bullets rather than in
  fences.
  - `jets`: the six roles and two doctest imports (written `→` in prose); the `import packing` line; the core call,
    re-wrapped; `affine_jet`'s sentence, re-filled across lines.
  - `fitting`: the import, the role, the comment, the call, and `frame_stack_shape` at `_stack_of_frame`'s call site.
  - `sampling_variables`: `frame_stack_shape`'s body, which is `_stack_of_frame`'s (D13).
  - `uniform_fitting`: the two roles, and the declared split of line 7.
  - `ut3_operations`: the repointed role of `pack_if_ragged` (F1).
- **Removed lines:** each is a definition or text that the design removes (`_check_against_z`, `_stack_of_frame`, the
  two packers, the replaced headers).
- **The test files:** only the planned edits, the extended name list of the tier test, the new dispatch test and the
  `jax`-absent lines.

Nothing outside the design was touched.

## 3. Round 3's list and my prepared findings

- **F1** (relative role): `pack_if_ragged`'s built page links to `../packing/pack_vectors.html` and to
  `unpack_vectors`. The source has 12 roles naming a moved function: 7 absolute, all naming `packing`; 5 relative, all
  inside `packing.py`. The builder's count is the same. No role, code or text added by K2 names
  `ut3_operations.pack_vectors` or `unpack_vectors`. The remaining code references are the callers of today that the
  handover lists for K5 (`ut3_sampling:79`, `:190`; `utv_sampling:53`; `optimizers:222`, `:243`; and the tests).
- **F2** (a bad sample): a sample of numbers is now a `ValueError` and an object with a false `.shape` a `TypeError`.
  The message is the sample checker's own, followed by what to do. Example:

  > sample[0] has shape (): too few axes for the jet shape, which has 0 jet axes, before the sample axes W and the
  > mode axis; the data are checked against a good sample: check it first, with check_vectors

  This reads clearly alone. Tested in `TestCheckData.test_a_bad_sample_raises_in_its_checker_words` for probe, apply
  and entries, through both kinds of checker.
- **F3:** an uneven nested-list index now gives "pack_index: index[0] is neither an integer array nor ... of one shape".
- **F4:** `np.str_` is a `TypeError` ("got a str_"), and a test pins it.
- **F5:** the unpackers refuse zero modes.
- **R2-1:** the library's own `z` at `W = ()` (a `numpy.float64` from `entries` and from `apply`) passes its checker.
  Numbers pass as full weights. A number where `W = (7,)` is a `ValueError`.
- **The two round-3 mutants** (member test dropped; numbers refused): both killed by
  `TestCheckData.test_the_library_z_at_one_sample_passes_its_checker` and the member rows.

## 4. The docs as built

- **`common`'s page:** lists `RaggedOrPacked` under "Attributes" with its first sentence ("A per-site object in either
  of its two forms, ragged or packed, the same form in and out."). There is no "Type :" line.
- **Signatures using it** (`xcat`, `affine_jet`, `probe_data_metric`): the verbatim signature shows `x: RaggedOrPacked`
  and the like. The "Parameters" and "Return type" fields show `RaggedOrPacked` and link to the attribute
  (`../common/index.html#t3toolbox.backend.common.RaggedOrPacked`). `affine_jet`'s parameter fields carry their prose
  (B8).
- **`packing`'s page, read as a user would:** the module docstring states the forms, what packing does not keep, the
  workflow (check, pack, sample) with its example, and the rule of errors. `frame_shape` and `frame_stack_shape` link
  to `sampling_variables`' pages. Every function has its own page with an example.
- **The re-export:** `ut3_operations`' page has no entry for the two moved names. Its module docstring says they are
  `packing`'s, re-exported, and the `packing` link resolves. That is as the design says: autoapi documents a function
  once, in its own module.

## 5. The module in use (`r2_usage.py` on the build)

- **K3:** the batch's `check`, rebuilt from the new checkers, gives today's verdict and exception type on all 172 of
  reviewer 10's cases. The ragged frontend's two lines work as written (check then probe; `check_index` then entries on
  `pack_index(idx)`, equal to `dense[idx]`).
- **K4:** a model of `PackedVectors` on `pack_vectors` and `unpack_vectors` reproduces the ragged probe through the
  twin. The custom-loss walk of plan §4.1 runs. `PackedVectors.pack` must read the widths itself: K4 should read them
  after `pack_vectors` returns, so that the member test has run first. This is K4's to know, not K2's to fix.
- **A backend user holding a frame:** `frame_shape` and `frame_stack_shape` give the checkers' arguments on all four
  forms of the frame, for `C` = `()`, `(2,)` and `(2, 3)`, as Python ints. A uniform frame wider than its largest mode
  needs its `N` read by hand (`frame[0].shape[-1]`). Given the default `N` instead, the engine refuses with a clear
  message. The handover records this as the orchestrator's note.

Nothing here is K2's to fix now.

## 6. `tests/test_packing.py` read as tests

**Each oracle is independent:**
- the packers against `packed_by_loops` (slot by slot into zeros);
- `pack_index` against `np.stack` and `np.array`;
- the unpackers against explicit slicing of a packed array built by loops (never against `pack_vectors` alone);
- the checkers against the old tables, each row written out with its exception type and its words;
- the rule against verdicts written by hand, asked of both the checkers and the engine on a ragged frame only (the
  uniform engine packs with the function under test);
- `frame_stack_shape` against the frontend objects' `stack_shape`.

No checker is tested against the core it calls. `subTest` labels are builtins.

**The row edited after the suite run** (`TestCheckData.test_each_wrong_y_raises`, first row): its regex now matches
only `_check_data`'s count message ("(the sample's); got 2"), not the core's. That is the right repair: the mutant
"count read off `y`" is killed by it in my run as well.

**The 11-row table** (`TestTheRuleAgreesWithTheEngine`) pins what a rule table should pin:
- for each named change of `z`'s shape, the verdict for `y` and for the full weight, with the condition under which
  the change applies;
- over the six settings × `C`, giving 172 cases, the count asserted;
- the shapes derived and the verdicts written in the test.

It is reviewer 10's table in substance. One difference: its "a K axis" is of size 2 for both objects, where reviewer
10 used 1 for the full weight. I checked whether that leaves a gap with a mutant that drops the core's rank check: it
is killed. So the size does not matter here.

## 7. The handover's lists

- **Left to K3, K4, K5 by name (§6):** I agree with the list. It matches the design's §4 table and round 3's list,
  including the core's acceptance of a mode-leading array ending in K3, the block weight's two statements in K5, and
  `sampling_variables.py:1075`'s reading of `C`.
- **The `typ.Any`s (§5):** four removed (`probe_data_metric`'s three; the core's `value`), confirmed by `git diff`.
  Eight are left, all on `packing`'s private readers. Each reads any object by design, and the handover gives that
  reason for each. The public signatures K2 wrote carry none. Finding 1 is about two public annotations that are
  narrower than what the functions take, not a `typ.Any`.
- **P19's list (§7):** the two moved names, their renamed parameters and their stricter refusals are right. On `xcat`,
  see finding 2.

## 8. Findings

### 1. Minor. The four apply and entries checkers annotate `y` and `full_weight` as `NDArray`; they take numbers too

**Place.** `t3toolbox/backend/packing.py:682` (`check_apply_data.y`), `:713` (`check_entries_data.y`), `:770`
(`check_apply_full_weight.full_weight`), `:790` (`check_entries_full_weight.full_weight`).

**Evidence.** R2-1 made numbers legal there: the library's own `z` at `W = ()` is a `numpy.float64`, and the
docstrings say "a number is a 0-d array". The private `_check_data.value` is annotated
`typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number]`. The rendered `check_apply_data` page shows `y (NDArray)`,
so a reader of the signature would think a number is refused. The house rule is to annotate what Python can express
(`CLAUDE.md`, "Signature shape comments").

**What would resolve it.** `typ.Union[NDArray, numbers.Number]` on the four. The comment column stays: the widest type
in that group is `typ.Sequence[NDArray]`, which is longer. If the orchestrator prefers, leave it for the audit after
K7, recorded there.

### 2. Minor (P19's text). `xcat` returning a list was never documented behaviour in 2026.5.0

**Place.** `K2_HANDOVER.md` §7: "`common.xcat` was in 2026.5.0 too: with an empty side it now returns a tuple of the
other side's arrays, where it returned that side as given (a list for a list)".

**Evidence.** At `v2026.5.0`, `xcat`'s return was annotated `typ.Union[NDArray, typ.Tuple]`, and its parameter comment
said "sequence (concat as tuples)". Returning the list as given contradicted its own signature.

**What would resolve it.** Keep the line if P19 wants every observable change, but word it as a fix: "now always
returns a tuple for sequences, as annotated". It is not a change to documented behaviour.

### 3. Nit. `_check_data`'s comment on `sample` and its handler's rebinding of `what`

**Place.** `packing.py:588`, `# a good ragged sample: the input jets, or the index`. Since F2, `_check_data` checks the
sample itself, so it is "as given", as `_require_ragged_sample` already says.

The `except` branch at `:603-607` assigns to `what`, which is a parameter (the object's name in messages), before
re-raising. It is harmless, since the branch always raises, but a reader may stop on it. Another local name would do.

### 4. Nit. `pack_index` and `unpack_index` of an empty sample stack

No test row has an index whose sample stack is empty (`W = (0,)`). I checked it by hand: `pack_index` gives `(3, 0)`
int64, `unpack_index` gives back three `(0,)` arrays, and `check_index` and `check_entries_data` pass. No change is
needed. I note it so that K7's hostile fixtures cover it.

## 9. Nothing left running

The suite, Sphinx, mutants and floor runs have ended. The Sphinx HTML and doctrees are deleted. The scratch copies of
the mutants are deleted by the runner. Kept in `scratchpad/k2_reviewer2/`: the JSON records (`surf_*.json`,
`wit_*.json`), the logs, and the `base/` and `proto/` trees, which may be deleted.
