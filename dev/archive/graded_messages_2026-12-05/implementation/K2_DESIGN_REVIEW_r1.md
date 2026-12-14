NOT YET

# K2 design review, round 1

Reviewer (Claude), 2026-12-01, on `graded-messages` at `6229d101`. Read: `K2_DESIGN_NOTE.md` whole; `k2/packing_draft.py`
whole (as the module it will be); `k2/prose_edits.md` whole; `k2/proto_code_diff.txt`; `k2/proto_edit.py`;
`k2/signatures_draft.txt`; `k2/sites_6229d101.md` and the classing code of `k2/k2_sites.py` (§E). My pre-notes
(`k2/REVIEWER_PRENOTES.md`) were written before the note; §1 below goes through them point by point.

**Summary.** The design is sound and the draft module is good code: every tool I wrote before seeing it passes on it
(§2), including the refusals today's packers get wrong, every function traced under `jit`, and the floor
environment. The note's move of the rule core is better than what I proposed, and I withdraw my position (§3). What
keeps this at NOT YET is three should-fix findings, all small: the case for the maintainer overcounts what the union
alias is for (finding 1); the checkers accept non-array members with a `.shape` attribute, the trap the plan names
(finding 2); and `check_probe_data`'s docstring claims to check `z`, `r` and `c` "by the same rule", where it is looser
than the engine for them (finding 3). No blocking finding.

**The prototype, rebuilt.** I rebuilt it from `git archive 6229d101`, with `k2/packing_draft.py` as `backend/packing.py`
and `k2/proto_edit.py` (its first substitution dropped: the draft already holds the text it would write). The diff of
the five existing modules is **identical** to `k2/proto_code_diff.txt`. Scratch:
`scratchpad/k2_reviewer/proto/`, deleted at the end. Nothing is left running.

---

## 1. My pre-notes, point by point

| pre-note | in the note |
|---|---|
| **R1 the data checkers' contract** (one checker for three rules) | handled: `y`'s checkers plus three full-weight checkers (§3). The docstring still overclaims for `z`/`r`/`c`: finding 3 |
| **R2 the packers' edge cases** (silent drops, truncation and wraps in `unpack_vectors`; numpy's messages; `d = 0`; list and 0-d members) | handled, every row (D6, D7); measured in §2 |
| **R3 the move has no slice** | handled: the definitions move in K2, `ut3_operations` re-exports until K5 (§4). Finding 6 for what the re-export does to the docs and to the released names |
| **R4 the exception type of a wrong container** | handled the way I proposed (D1); 8 rows of the old tables change type, as the note says. It is a layer-wide rule: finding 9 |
| **R5 shapes read through a container** (`np.shape` of a tuple under `jit`; `.shape` attributes; `np.asarray` of a tracer) | handled for containers (`form_of` reads the type only; index dtypes via `.dtype`): `k2_under_jit.py` passes. **Missed for members:** an object with a `.shape` attribute passes the checkers: finding 2 |
| **R6 one wording for form refusals** (a raising helper) | handled differently: each function writes its own refusal. Within K2 the wordings agree. Whether K3 and K5 get a shared helper is theirs. I accept this, since no caller outside the module exists yet |
| **R7 the interim third statement of the rule** | handled differently, and better: the core moves now (§3) |
| Q1 full-weight checkers | handled as I recommended (three; none for `K`; none for the block weight) |
| Q2 where the core lives | the note's move; I agree after reading it (§3) |
| Q3 `RaggedOrPacked`: lists, mixed forms, rendering, the napoleon trap | handled: `xcat` and `affine_jet` return tuples (D11; I scanned the callers, §4.2); the docstring avoids the colon (it renders cleanly in my toy build, §4.1); mixed forms: finding 8 |
| Q4 the union alias | written for the maintainer (§5.4); the count needs correcting, and the caution on the entries index is missing: finding 1 |
| plan: `check_probe_data`'s three objects | handled (finding 3 for the residue) |
| plan: the `xcat` claim | handled (§0 item 2) |
| plan: "a `PackedVectors` raise" before K4 | handled (an object with a `shape` attribute stands in; `TestFormOf`) |
| plan: Sphinx "not in the local environment" | handled; the trial ran locally |
| plan: the tier test and the import pin | handled (§6.2) |
| plan: the eight texts | handled: the six in `jets` name `packing`; the translation's two positional calls work through the re-export |
| plan: `api_reference.rst`'s prose list | left to P19 (K0's decision 14): fine |
| `frame_stack_shape` without slicing on uniform | handled (D13, the old body) |

## 2. My tools against the draft (the rebuilt prototype)

| tool | result |
|---|---|
| `k2_packers_dense.py` (my index loops: values bitwise, padding exactly `+0`, `unpack(pack(v))`, canonical from junk 1e3 / inf / nan; 21 refusal rows; `form_of` on 19 containers, two of them traced) | **4,916 checks, PASS**; also PASS on the floor environment `tttt` (Python 3.9, numpy 1.22, jax 0.4.30) |
| `k2_under_jit.py` (every public function traced, arguments tracers; eager on jax returns jax) | **PASS** (12 of 12), current and floor |
| `k2_rule_table.py --full-checker 'check_{kind}_full_weight'` (reviewer 10's cases through `check_*_data` and `check_*_full_weight`, plus form rows expecting `TypeError`) | **376 verdicts, PASS**: the six checkers are a sixth place that agrees |
| `k2_old_vs_new.py` (`TestCheckers`' tables, old checkers against new, exception type included) | **PASS**: 131 rows the same; 8 change type to `TypeError` (the listed container rows); 3 reversed by design; 3 n/a |
| `k1/reviewer_tools/r10_rule_table.py` (five places, the moved core under the old checkers) | **1,308 verdicts, PASS** |
| `k2_import_graph.py` | `packing` imports `{common, contractions}` and takes only `_read_order`; importers `jets`, `fitting`, `ut3_operations`; acyclic; the 30 edges from non-uniform to uniform modules unchanged |
| `k2_surface.py --diff` | exactly the new names (`packing`'s 13, `frame_stack_shape`, `RaggedOrPacked`); `ut3_operations`' two re-homed, with first parameters renamed (`unpacked_vectors` → `vectors`, `packed_vectors` → `packed`, `unpacking_shape` → `mode_sizes`). The five annotations are not in the prototype (prose only) |
| `packing_draft.py` doctests on the floor | pass |
| targeted run on the prototype (`test_jets`, `test_import_graph`, `test_data_metric`, `test_least_squares_oracle`, `test_oracle_data_space`, `test_sampling_uniform`, `TestInputJets`, plus `test_frontend_sampling` and `backend/test_uniform_fitting`, which call the packers through `ut3_operations`) | **2 failed, 142 passed, 4,220 subtests**: the two failures are the planned edits (the `jets` import pin; `affine_jet`'s `assertIs`) |

**Keyword callers of the renamed parameters:** none in `t3toolbox/`, `tests/`, `docs/`, `examples/` (grep for
`unpacking_shape=`, `packed_vectors=`, `unpacked_vectors=`), and none in `T3Polynomial` or the research repo.

## 3. Where the rule core lives: the note's move, and why I withdraw my position

I had proposed a private core in `packing` for the new checkers, with `jets`, `fitting` and the engine left alone in
K2. That would have meant three statements of the rule for one slice, guarded by the extended table. The note moves
`jets._check_against_z` into `packing` verbatim, and repoints its two callers (`jets._check_of_type_of_z`,
`fitting._check_data_space`). Checked against the prototype:

- **No message changes.** The body is byte-for-byte the same; `test_jets` passes (its message regexes included), and
  `k2_old_vs_new.py` gives the old checkers the same verdicts.
- **One pinned import changes:** `jets` → `{common, contractions, packing}` (`tests/test_import_graph.py:169`), a
  planned and stated edit. The plan's §3.1 foresaw `jets` importing `packing`.
- **The engine sees nothing.** It neither imports `packing` nor calls the core; reviewer 10's table gives the same
  1,308 verdicts.

So the move leaves the rule in **two** places from K2 (the core, the engine), where mine left **three** until K3. It
does so at no measurable risk, and the old and new checkers cannot drift, since they share one body. **Recommendation:
the note's O2, as written.** Two additions, finding 7: schedule the end of the core's mode-leading-array branch, and
keep the block weight's two statements on the K5 list.

## 4. Findings

### 1. Should fix (for the maintainer's text). §5.4 overcounts what the union alias is for, and omits one caution

**Place.** `K2_DESIGN_NOTE.md` §5.4 ("35 would take the alias"; "it survives K5 on the batch, the engine and its
steps"); `k2/k2_sites.py`'s classing (`STEPS` → "the union alias").

**Evidence.** The 35 add up (`k1/any_table.py` on `6229d101`: 67; §E: 15 + 9 + 6 + 2 + 1 + 1 + 1), but 15 of them are
the steps': `_modes(value, full_weight)`, `_with_K(full_weight) -> return`, `_weighted_sum(value, full_weight)`,
`Jp_norm_sq_step(Jp, full_weight)`, `w_tilde_step(r, full_weight) -> return`, `r_step(z, y) -> return`,
`f_step(r, full_weight)`, `r_block_sumsq_step(r, full_weight)`.

- In each, the per-mode arguments **co-vary within a call**: probe both ragged or both packed, apply both one array.
  The returned object is in the same form.
- That is the `TypeVar`'s meaning, used two or three times in each signature, so no single-use lint applies. They
  take `RaggedOrPacked`, not the union.
- The engine is different: it is kind-generic, and an apply `y` is one array beside a ragged sample, so its
  arguments do not co-vary. The union is right there.

So the alias's lasting residents are the batch's 6, the engine's 9 and a few privates: about 20, not 35. Also missing:
the ragged entries index accepts Python ints and lists as members (ruling 4), which `Sequence[NDArray]` does not
cover. The batch's `sample` would carry that alias.

**What would resolve it.** Correct the count and the "and its steps" claim; add the steps to the `RaggedOrPacked`
column; add one sentence on the index. The maintainer then decides on an accurate case.

### 2. Should fix. The checkers accept members that are not arrays (the `.shape` trap the plan names)

**Place.** `packing_draft.py`: `_require_input_jets` (`:399-415`), `_check_data` (`:533-542`), the core
(`np.shape(array)`).

**Evidence** (on the prototype). Members are objects `Shaped(array, shape)`, whose `shape` attribute is not their
array's:

- `check_apply_data(Shaped(np.zeros(3), shape=(7,)), ww, ())` → ACCEPT;
- `check_probe_data([Shaped(.., (7, N_i)) ...], ww, ())` → ACCEPT;
- `check_vectors([Shaped(.., (7, N_i)) ...], (), shape)` → ACCEPT.

`np.shape` reads an object's own `.shape` (the critic's E5). The packers refuse the same objects only by accident:
`asarray` makes them 0-d, and the axis count fails. `PackedVectors` avoids the attribute by its field name, but these
checkers are what the ragged frontend relays from K3 on, and "an object with a `.shape` that is not an array" was on my
list of refusals owed.

**What would resolve it.** In the checkers, every member of `ww` and of a probe object, and an apply or entries `y`,
must be an array (`is_ndarray`). Anything else is a `TypeError` under D1's rule; index members stay exempt (ruling 4).
Add one test row per checker, and the mutant that drops it.

### 3. Should fix. `check_probe_data` says it checks `z`, `r` and `c` "by the same rule"; for them it is looser than the engine

**Place.** `packing_draft.py:562-564`: "By the same rule it checks any other probe object of the type of `z` with no
stack of directions (`z`, a residual `r`, a `c`), whose `C` axes are never 1." Also the note's §3 reason for "no
checker for `K`".

**Evidence.** The rule lets `C` be 1. Those objects are exact there, and the engine checks a held `c`/`Jp` exactly
(`_check_form`). Measured at `6229d101` with the same core: a `c` with a `C` of 1 passes `check_data`, and
`probe_corewise_transpose` refuses it ("the held Jp[0] has shape (7, 1, 4); expected (7, 2, 4)").

**What would resolve it.** State plainly what these checkers are and are not:

- they are `y`'s checkers;
- for `z`, `r` and `c` they check everything except that the `C` axes are exact;
- no checker is exact for those objects, and the engine checks them on entry.

One sentence. The note's §3 reason ("outputs ... a user does not prepare them ragged") is not quite right either: a
custom loss computes `c` itself (plan §4.1). The conclusion (no checker) still stands, because the engine checks `c`
on every call; say that instead.

### 4. Minor. D2 is not applied uniformly: two readers prefix the function name, one names the wrong parameter

`check_vectors(ww, [1], shape)` says "check_vectors: order is the jet shape, ..." (`_read_order`'s message, with the
name passed in). `check_vectors(ww, (), np.array(shape))` says "check_vectors: **mode_sizes** is a sequence of
integers", though the parameter is `shape`. The same goes for `check_index`. Either pass the caller's parameter name
and no prefix, or say why `order` keeps `_read_order`'s library-wide wording. Separately, `_read_sizes` refuses a numpy
array as `shape`, which `jets.check_sample` accepted; refusing is defensible, but say so.

### 5. Minor. One object under two names inside the module

The mode sizes are `shape` in `check_vectors` and `check_index`, and `mode_sizes` in `unpack_vectors`. The probe and
apply sample is `ww` in `check_vectors`, and `sample` in `check_{probe,apply}_*`. Consider `ww` there too (it is always
the input jets), and either name for the sizes, but one. Not blocking; it touches O3, below.

### 6. Minor. The re-export: the docs, and the released names

- **Docs.** autoapi does not document an imported name, even one listed in `__all__` (the repo's `autoapi_options`
  have no `imported-members`). A `:py:func:` role to `t3toolbox.backend.ut3_operations.pack_vectors` then resolves to
  nothing, **silently**: no warning under `-W`. Checked in a toy build with the repo's templates. The prose repoints
  the five roles that exist (`jets.py:22`, `:581`, `:763`, `:1340`; `uniform_fitting.py:68`). The build's evidence
  should include a grep showing none left. The note's Sphinx trial used a stub `packing` without the re-export, so the
  gate's `-W` run is the first with both.
- **New code.** From K2 on, no new code or text should name the old path; a line in the handover for K3 to K5.
- **Released names.** `ut3_operations.pack_vectors` and `unpack_vectors` were public in 2026.5.0, with these parameter
  names (`git show v2026.5.0:t3toolbox/backend/ut3_operations.py`). The parameter renames, the stricter refusals that
  reach them through the re-export (`[]` now raises; a size list of the wrong length now raises), and K5's deletion are
  changes to a released API. They belong on P19's upgrade-note list, recorded in K2's handover as K1 recorded
  `flat_draw`.

### 7. Minor. Two items for §4's schedule

- The moved core still accepts a probe object as "one array whose first axis is the mode" (`packing_draft.py:727-733`).
  That contradicts the module's own definition (the container is the form). The new checkers pre-empt it, but the
  batch's `check` and the oracle still reach it. Its end belongs in K3's row, when the ragged layer stops accepting a
  mode-leading array, and the oracle's uniform path passes a packed object whole.
- The block weight's two statements (`jets._read_block_weight`, the engine's `_check_block_weight`) should stay on K5's
  list, as the table says.

### 8. Minor, for the orchestrator. `affine_jet`'s mixed-form refusal is a `ValueError`

`RaggedOrPacked`'s docstring says "mixed forms are a structural error". `xcat` raises a `TypeError` for mixed forms,
`affine_jet` a `ValueError` (measured). The note leaves `affine_jet` to ruling 53 (K3 or K7). Since K2 annotates
`affine_jet` and sets D1's rule (a wrong container is a `TypeError`), changing it here is one line and one test row. My
lean: in K2. Either way, it should be listed.

### 9. For the orchestrator. D1 is a rule for the layer, not only for the module

D1 makes `TypeError` for a wrong container and `ValueError` for a wrong count, shape, size or dtype the module's rule.
The note presents it as its own decision. Ruling 53 left "one rule for the exception type of a wrong container across
the layer" open for K3 or K7. K3 will move the frontend's ~30 checker calls onto these functions, so D1 decides it for
the layer in practice. I agree with the rule (it matches K1's metrics, `_read_block_weight` and the plan's §4.1); it
needs the orchestrator's ruling, by `K_BRIEF.md` §3 ("anything that needs a new principle").

### 10. Nits

- `stack_shape=2` raises Python's "'int' object is not iterable" (as the old checkers do).
- `_index_member`'s parameters `i` and `name` are unused.
- `check_vectors`' docstring links to the private `contractions._read_order`, a link that renders as nothing.
- The core's docstring is "(moved verbatim ...)" in the draft; prose §2.4 replaces it. Check this in the build.

## 5. The questions the orchestrator asked

- **The checkers' contracts.** `y`: `check_*_data`, right. The full weight: `check_*_full_weight`, right (each `W` and
  `C` axis 1 or full, one pattern across the modes: the table's rows pass). A held `c` or `Jp`: no checker, the engine's
  own exact check. The design says so for `K`-carrying objects, but overclaims for `z`/`r`/`c` without `K` (finding 3).
- **"The data checkers require a ragged sample" (D9).** Right for probe: the widths are read off the sample, and a
  packed one would give `N` for every mode. For apply and entries, only `W` is read, which survives packing. Requiring
  the ragged form there is the module's one rule (checkers take the ragged form), not a necessity. I agree, and the
  docstrings should say it in those words.
- **`RaggedOrPacked`.** The definition is right. The docstring renders cleanly and states the contract in words (toy
  build with the repo's templates: no "Type :" line, no warning). D11 is safe: the only `xcat` callers
  (`t3_orthogonalization.py:394-421`) always pass a tuple on one side, so the result was already a tuple. The only
  zero-direction `affine_jet` callers in the tree are `tests/test_sampling_definitions.py:2175` (the planned edit) and
  `tests/test_engine_data_space.py:91`, which wraps the result in `list(...)`. **O5:** keep `Tuple`; the docstring says
  lists are accepted and a tuple is returned, and no type checker runs on the library.
- **The union alias (O6, the maintainer's).** §5.4 is fair in form, and its argument for a name holds: fields and
  kind-generic holders cannot take the `TypeVar`. The counts and the steps claim need correcting (finding 1).
  - **On the name:** `RaggedOrPackedUnion` is acceptable, and honest to a writer, who is the one who must choose
    between the two. A reader of a signature need not grasp the difference (both say ragged or packed), so a close name
    costs little.
  - Of the others: `EitherForm` loses "arrays, per site", the maintainer's criterion. `HeldRaggedOrPacked` names a role.
  - **My order:** `RaggedOrPackedUnion`, then `RaggedOrPackedEither`.
  - He should also see that the alias is annotation only and can land at any time, so deferring it to the audit costs
    nothing.
- **O3, `ww` / `y` / `full_weight`.** Agree. `check_vectors` checks only the input jets, which the library calls `ww`,
  and its messages say `ww[i]`. Once the full weight has its own checkers, the data checkers are `y`'s. `full_weight`
  is the right name in the full-weight checkers (not `y`). See finding 5 for `sample` and `shape`.
- **O4, the re-export until K5.** One definition, two names, for three slices: acceptable, since the callers through
  `ut3_operations` are the ones K5 rewrites or deletes. Repointing the 37 code references now would make K2 the
  non-additive slice the plan did not want. The renamed parameter breaks no keyword caller (§2). Finding 6 for the docs
  and the released names.
- **The tests (§6).**
  - Each oracle is independent of the function under test: index loops; the old tables as written-out rows; the engine
    on a ragged frame, a separate statement until K5. The old checkers are not used as an oracle, which matters, since
    they now share the core.
  - Add: the member-type rows (finding 2), and a row pinning that `check_probe_data` passes a `z` with a `C` of 1
    (finding 3: the stated limit).
  - §6.3's mutations are the right ones; add "the member-type check dropped".
- **The evidence (§7).** Complete. I would add the grep of finding 6 and the P19 list.
- **D1 to D13.**
  - D1 is for the orchestrator (finding 9).
  - O3's signatures are the orchestrator's, as the note says.
  - The rest are the implementer's, and I agree with each: D2 (finding 4 for its uniformity), D3 to D8, D9 (above),
    D10, D11, D12, D13.
  - D10's copy of `_require_input_jets` is a second statement of the sample rule for one slice. That cuts against the
    reasoning of O2, but it is justified, since sharing would change `check_sample`'s exception types. `k2_old_vs_new.py`
    shows the copy agrees with the old function on all 131 same-type rows.

## 6. What round 2 needs

Findings 1 to 3 resolved, in the note and the draft. Then I rerun `k2_packers_dense.py`, `k2_rule_table.py`,
`k2_old_vs_new.py` and `k2_under_jit.py` on the revised draft (a few minutes), plus the member-type rows. Findings 4
to 10 can be answered in the response, without a third round.

Tools: `k2/reviewer_tools/` (`k2_packers_dense.py`, `k2_under_jit.py`, `k2_rule_table.py`, `k2_old_vs_new.py`,
`k2_surface.py`, `k2_import_graph.py`, `today_packers.py`). The prototype and the toy Sphinx build are in
`scratchpad/k2_reviewer/`.
