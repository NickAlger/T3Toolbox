# Survey 15: the packing investigation (2026-11-23/24)

Assigned: `dev/graded_messages/PACKING_INVESTIGATION.md` (read in full), `dev/graded_messages/PACKING_REFACTOR.md` (read in
full), `dev/graded_messages/packing_audit/` (`K_MEASUREMENTS.md`: head and each section's head and totals, rest scanned;
scripts and `critic_experiments/`: inventory, docstring heads only). Below, `INV` = `PACKING_INVESTIGATION.md`, `REF` =
`PACKING_REFACTOR.md`; `§` numbers are theirs. Pointers outside my set (mainly `PACKING_PLAN_NOTES.md`, abbreviated
`NOTES`, and `PACKING_PLAN.md`, abbreviated `PLAN`) were opened only to say whether something here was later changed;
other agents cover them.

**Vocabulary used throughout** (the refactor's private terms, defined once here; §3.1 gives the full definitions):
*ragged layer* = tuples of per-mode / per-site arrays of different shapes; *uniform layer* = the same objects padded into
one array per role, with boolean masks marking the real entries; *per-mode object* = anything with one array per tensor
mode (the sample vectors `ww`, the probe outputs, the data `y`, the weight, residuals); *packed* = a per-mode object as
one padded array; *the engine* = `backend/sampling_variables.sampling_variables`, the one kernel all sampling goes
through on the branch; *twins* = the uniform backend functions `ut3_*` / `utv_*` mirroring the ragged `t3_*` / `tv_*`;
*kind* = `probe` / `apply` / `entries`; *held variables* = intermediate sweep variables a caller passes back into a later
engine call; *the mirror* (or "packedness mirror") = the July 2026 behaviour in which a uniform function given ragged
vectors unpacked its outputs back to ragged.

## 1. Inventory

| Path | What it is | Dates | Status | Disposition |
|---|---|---|---|---|
| `dev/graded_messages/PACKING_INVESTIGATION.md` (1,944 lines) | Working record of the scouting session: evidence, measurements, arguments, rulings as made | 2026-11-23 to 24 | RECORD (its banner: superseded as the statement of decisions by `PACKING_REFACTOR.md`) | FOLD: the *purposes* of the layer rule, G1, G2, G3 and the three kinds of public function (§9, §9.6, §9.8, §10.7 to §10.9) are stated only here; then ARCHIVE |
| `dev/graded_messages/PACKING_REFACTOR.md` (198 lines) | The session's decisions consolidated: principles, public surface, docs to change, open items | 2026-11-24 | SUPERSEDED by `PACKING_PLAN_NOTES.md` + `PACKING_PLAN.md` (the notes amend it, "where the two disagree, this file wins"), then built in K0 to K7 | FOLD (its §1 principles as amended, its §5 open items, its §3 doc list), then ARCHIVE |
| `dev/graded_messages/packing_audit/K_MEASUREMENTS.md` (2,518 lines) | Machine-made static counts M1 to M8 for the packing plan | 2026-11-24 (at HEAD `3375d213`) | DATA (input to `PACKING_PLAN.md`; not a decision record) | ARCHIVE |
| `dev/graded_messages/packing_audit/*.py` (7 scripts) | pytest plugins and analysers: forms audit, strict-forms recorder, ragged-sequences recorder, junk-in prototype | 2026-11-23/24 | TOOL. `junk_in_plugin.py` + `junk_in_analyze.py` are named as the tool for the backlog audit of the rest of the uniform library (`PLAN` §10); its meta-test role was built separately as `tests/test_junk_coverage.py` (K7, `37415450`). The other five are spent | KEEP `junk_in_plugin.py` / `junk_in_analyze.py` findable (named by a backlog item); ARCHIVE the rest |
| `dev/graded_messages/packing_audit/critic_experiments/` (14 `.py`) | The plan critic's experiments E1 to E8 plus helper snippets (sample unmasked, program size vs `d`, non-finite padding, selection vs multiply, ...) | 2026-11-24/25 (committed `1eda7fc8`) | TOOL (evidence for `PLAN`'s reviews; `e2c_compiled.py` was the model for K5's program-size tool, `implementation/k5/REVIEWER_PRENOTES.md:14`) | ARCHIVE |
| `dev/graded_messages/packing_audit/__pycache__/` (6 `.pyc`) | Bytecode caches | 2026-11-24 | TOOL debris | ARCHIVE or delete |

Scripts referenced by `INV` but outside the repo (in a session scratchpad under `/tmp`, presumably lost):
`packing_examples.py` (§4), `width_check.py` / `width_check2.py` (F1), the §10.6 AST scan, `oracle_check.py` (§10.10).

## 2. What was done

The session was a **scouting session**: "This session works out **what** to do, not how" (Nick, 2026-11-24; `INV`
head). Nothing in the library was built, except one doctest (below). No slice, no review rounds in my set.

1. **2026-11-23, start** (`INV` head): Nick and Claude, branch `graded-messages` at `43314164` (M arc complete, P17 next).
   The question (§1): the uniform sampling functions accepted per-mode vectors packed *or* ragged, packing inside and
   unpacking probe outputs back when the input was ragged (the mirror). Is it correct, is it the right design, and if
   automatic packing stays, what principle makes it predictable?
2. **History reconstructed** (§3 table): 2026-06-15 `409352b3` (uniform slice 4: ragged in only); 2026-06-21
   `36c56d71` "packing-strict" decision ("Sampling is strict; packing lives at the boundary ... no silent auto-pack"),
   **never implemented**; 2026-07-06 `1c2c111a` slice U3.5, the "packedness-mirror pivot", "design change, agreed with
   Nick" (`is_packed`, `pack_if_ragged` added); 2026-07-12 `f19ccc09` July handoff "don't 'normalize' it to a flag", and
   the June strict wording promoted into `docs/contributor/uniform_polymorphism.md:44-47` *after* the pivot (F5);
   2026-11-10 `99006763` glossary scouting flags the contradiction (unresolved); 2026-11-17 slice P3's ruling on the
   tuple-vs-array misread in the jets helpers; 2026-11-19 to 21 `PART1_PLAN.md`, P11, P12b, P13 carry the mirror forward.
3. **Audit of the primary paths** (§6, 2026-11-23): `sampling_audit_plugin.py` wrapped every public sampling function
   and converter; 29 test files, 794 tests, 58,043 subtests, 218 functions; packed "shadow" re-calls compared with the
   ragged results (~10 minutes at `-n 2`). Result: all-packed uniform calls return packed and never convert inside;
   ragged calls return ragged and never convert. Limits: only inputs the tests build; fitting layer not audited (F3).
4. **Findings F1 to F7** (§7; listed in §5 below where still open). The one bug: **F1**, a wrong-width ragged vector is
   silently zero-padded by the backend uniform functions and the engine (the frontend checks; the ragged layer raises).
5. **Claude's seam analysis** (§8, 2026-11-24): options (a) no automatic packing, (b) mirror in every function (today),
   (c) frontend only, (d) absorb at the lowest level holding the object. Recommended (d) with rules R1 to R4. Key
   observation: (a) and (d) check at the same site and differ by one line, "raise or convert".
6. **Blast radius of (a)** (§9, `strict_forms_plugin.py`; full suite 1,979 passed with 4 recorder-caused failures, 325
   module doctests, 10 doc pages, 2 uniform examples): refusing ragged on uniform breaks 135 tests, 13 module doctests,
   `sharing.md`, both uniform examples; refusing packed on ragged breaks nothing measured. Downsides D1 to D9 (§9.4).
7. **Nick's eagle's-eye view** (§9.6), **his packer/checker proposal** (§9.7), **his question on junk padding for data**
   (§9.8, which produced G2), **Claude's preliminary plan** (§10.1 to §10.4), **Nick's split of the data packers** (§10.5),
   **the G3 inventory** (§10.6: an AST scan of every public function, 108 hits: 13 with `kind` only, 52 with a
   `typ.Any`/`Union` return only, 43 with both), **the C' and C cases one at a time** (§10.7, §10.8), **O1 to O6 ruled**
   (§10.9), **the fitting-layer audit** (§10.10).
8. **Measurements inside §10.9:** `ragged_sequences_plugin.py` (O2): 275 test units affected (265 tests, 4 doctests, 2
   pages, 4 examples), 262 of them through `jets.blocks_to_weight`; the entries index separately 135 tests, 9 doctests,
   1 page. `junk_in_plugin.py` (O6, guard 4 prototype; 560 tests): 56 functions, 3,089 checks, 3,084 bitwise equal; the 5
   others are `utv_precompute_*_frame_sweep(_jets)` storing the packed sample as given (no wrong number). Fitting audit:
   4 `unpack_vectors` calls in one uniform oracle query, 0 in the ragged twin.
9. **The one library change:** a doctest in `jets.data_metric` (`t3toolbox/backend/jets.py`) showing a packed weight
   with a mode axis of 1 broadcasting over the modes (a wrong result, no error) and the checker catching it on the ragged
   form. **Made outside the review process; Nick allowed it once**, for him to verify (§10.8 C7). Passes on both numpy
   generations. (It is no longer in `jets.py`: the text `wrong = right[:1]` is gone, presumably with the K1 weights
   redesign that removed the limit it showed.)
10. **Commit `3375d213`** (2026-11-24 14:46 -0600): both documents, the seven `packing_audit/` scripts, the doctest,
    pointers in `CLAUDE.md` (Current state) and `dev/HANDOFF.md` ("RESUME HERE 2026-11-24"). Neither document was edited
    afterwards (`git log`).
11. **Later material in my set** (the planning session, commit `1eda7fc8`): `K_MEASUREMENTS.md`, made by "one bounded
    Sonnet agent" (`NOTES` §5) at HEAD `3375d213`: M1 what deleting the old kernels touches (`sampling_derivatives`
    whole: 3,534 lines, 154 top-level names, 57 public; 74 names from the other sampling modules; 33 in
    `backend/fitting.py`, 17 in `uniform_fitting.py`); M2 the weight's sites (`weight=` 206 times in 29 test files;
    `LeastSquaresBatch(` 76 calls in 18 files); M3 packing/checking call sites; M4 container-type reads (93: 47
    `isinstance(tuple,list)`, 36 `is_ndarray`, 8 `is_packed`, 2 `isinstance(tuple)`); M5 per-mode Python loops; M6 the
    uniform frontend's per-mode surface; M7 the entries index read as one array; M8 sizes (library 15,776 + 40,866
    lines; 1,982 test functions in 70 files; 4,813 `>>>` lines). Its one note: the plan text was written before P16
    and some names it lists no longer exist (`K_MEASUREMENTS.md:14`, `:55-63`). `critic_experiments/` are the plan
    critic's E1 to E8.
12. **What followed (pointers only):** `PACKING_PLAN.md` (K0 to K7, signed off 2026-11-25, `1eda7fc8`); built K0
    `282b46a9` (old kernels deleted) through K7 `37415450` (2026-12-05, the junk guards: `tests/test_junk_coverage.py`,
    hostile fixtures by default). In today's code: `backend/packing.py` exists; `is_packed`, `pack_if_ragged`,
    `_pack_data_space` are gone; one constrained `TypeVar` `common.RaggedOrPacked` (24 uses) instead of the
    `PerSite` / `DataSpace` pair; `aligned_padded_frame`'s four-element return is built (`backend/optimizers.py:1068-1095`).
    The upstream-of-sampling rulings are **not** built (`ranks.py` still has `use_jax`; `tt_left_orthogonalize` still
    has `return_variation_cores`), as scheduled (§5 below).

## 3. The design as it stands (from my documents; later amendments flagged)

### 3.1 Definitions

- **Packed** (`REF` §1 "The forms"; `INV` §10.1 item 6, §9.6 item 1): a per-mode object as **one array**, the mode axis
  **leading, with exactly `d`** (never broadcast over the modes); every other axis one size for all modes (for
  data-space objects, by the broadcast rule); the last axis (the **edge**) of size `N` (the padded mode width, `N >=
  max N_i`), or 1 for a data-space object constant along it. (The "edge 1" case was removed later by the weights
  redesign, `NOTES` 3d: `y` and the full weight have exactly `z`'s shape.)
- **Ragged** (`REF` §1; `INV` O2 ruling, §10.9): a **sequence (tuple or list) of `d` arrays**, each with its own mode's
  shape. **A single array is refused, the entries index included.** On the ragged layer the entries index is `d`
  integer arrays of shape `W` (numpy's own multi-index convention). Earlier in the same session the ragged form also
  allowed "one array read along its first axis" (Nick's view §9.6, Claude's §10.1); removed by the O2 ruling.
- **Padding** (`REF` §1; `INV` §10.1 item 6): on a per-mode object **only the edge has padding** (entries `N_i .. N-1`
  of mode `i`). A jet axis brought to the largest size across modes is filled with zero *coefficients* (data, not
  padding); joining data-space axes across modes is broadcasting, not padding. On uniform cores, padding is the
  unmasked rank and width slots (the masks define it).
- **Junk** (`INV` §9.8, §2 G2): whatever is in the padding of an input: **"anything finite"**. "Junk is allowed"
  means a packed object is an equivalence class with the padding quotiented out. (Limit found later, outside my set:
  the critic's E4, `critic_experiments/e4_nonfinite_padding.py`, showed multiplicative masking tolerates only finite
  junk; the plan moved to masking by selection and K7 tests use non-finite junk where a mask is held.)
- **Canonical** (`INV` §9.8, §10.9 O5): the representative of the class with **exactly zero padding**. With zero padding,
  packing is an isometric embedding of the ragged space into the array space (the array's own inner product is right).
- **Mask-holder** (`INV` §10.9 O6): a function that receives an object's full `.data` with its masks inside (the
  engine, the twins, `ut3_orthogonal_representations`). **Raw-array primitive**: a function taking bare cores or
  arrays without masks (`tt_reverse`, `tt_squash_tails`, `xcat`, ...).
- **Data-space objects** (M arc term, used here): objects "of the type of `z`" (the sampling output): `y`, the
  weight, residuals `r`, `c`, `Jp`. For probe they are per-mode; for apply (`F+W+C`) and entries (`W+C`) they have no
  mode axis, so their packed and ragged forms are the same array (§10.5).
- **Switch vs index** (`INV` §10.7 principle 4): an argument choosing between different operations or output types
  is a *switch*; one selecting a member of a family of like terms (same operation, same output type) is an *index*,
  which is data.

### 3.2 The layer rule

- **Statement** (`REF` §1, from `INV` §10.1 item 1): "Each layer takes and returns its own form. No sampling function
  converts between the forms, mirrors its input's form, or infers a form from an object's type; a wrong form raises,
  naming the helper that converts it." Functions without an object (`data_metric`, the jets converters, `affine_jet`)
  keep their input's form; mixed forms raise (`REF` §1).
- **Who**: Nick's "eagle's-eye view" (§9.6, 2026-11-24): "Every sampling function and subfunction takes inputs in its
  layer's form: uniform takes packed; ragged takes a sequence of `d` arrays, or an array that is blindly unpacked. Then
  the whole of sampling is internally consistent. The only possible failure is a user preparing inputs wrongly outside
  sampling, and preparing them by the stated rules is the user's responsibility." (The doc's rendering of his view, not
  marked as a quotation.) Claude named it "the layer rule" in §10.1. Before it, Claude had recommended the opposite,
  option (d), absorbing conversion at the engine (§8.4); Nick leaned to (a) (§9).
- **Purpose** (Nick's two reasons, §9): (1) the likely mixed use is a user packing and unpacking in a loop in uniform
  optimization code, "almost certainly suboptimal"; forcing an explicit pack brings it to their attention ("a list
  comprehension deep in a subfunction is easily hidden, a direct call to a packing function is not"); (2) "The
  absorbing rule is a whole framework built to support something we do not want users to do." Plus his requirement
  (§2): "whatever is decided needs a well-thought-out principle behind it that makes the behaviour predictable", and the
  ground rules (§9.6): the arc is "a deliberate breaking change toward a clean mathematical design, aiming at simplicity,
  performance and user control over computational trade-offs"; reason from first principles, not from fitting the code.
  Claude's added arguments (§10.3): one two-line rule, no inference from object types (P3's ruling carried to its end),
  no hidden conversions (removes the one hidden per-step pack, `optimizers._frontend_draw`), less code (52 mirror lines).
- **Limits stated**: functions with no object have no layer, so "the form out is the form in" (§9.6, D7; §10.1 item 5);
  a uniform user who wants ragged results calls an unpacker; the uniform layer "stops being a drop-in" (D6), accepted
  as "the design: one opts into a representation by preparing inputs in it" (§9.6).
- **Later**: restated by Nick in `NOTES` 1c as one definition and two principles, because the `REF` sentence ("no
  sampling function ... mirrors its input's form") contradicted "functions without an object keep their input's
  form": *definition*, the container is the form; *no mixing*; *no guessing* ("if there is ambiguity, we force the user
  to specify what they want rather than guessing"). That supersedes slice P3's "the type is decided by `kind`".

### 3.3 G1: where mode sizes are checked

- **Original statement** (`INV` §2, "Agreed (Nick, 2026-11-24)"): "Automatic packing raises if the unpacked vectors do
  not match the uniform object's real shape. Ragged vectors whose widths differ from the masked shape ... are almost
  certainly a bug in the caller's code, not a request to be padded." Who wrote it is not recorded; it was labelled P1
  until renamed G1 the same day (to avoid colliding with slice names P0 to P20).
- **Motivating problem**: F1 (§7): `ut3_probe`, the engine, `ut3_apply` and the older derivative kernels silently
  zero-padded a width-3 vector for `N_0 = 4`, "a wrong answer"; the frontend and the ragged layer raised.
- **Final statement** (`REF` §1): "Data whose widths differ from the target's shape is a user's bug, never a request to
  pad. Packing erases the widths, so the check runs on the ragged form, by the checkers, before packing: opt-in on the
  uniform layer (O4)."
- **Why it changed**: once automatic packing was abolished, the only place widths exist is the ragged form; packing
  "erases what G1 checks" (§9.7 point 1, Claude). A packed array can be checked only structurally (`d`, `N`, broadcast
  rule, stack `C`); a zero-padding check would catch data wider than `N_i` but never narrower (a missing real entry
  looks like a zero pad), and reads data, so cannot run under jit.
- **Limit accepted (O4, Nick agreed)**: on the uniform layer the width check is opt-in; workflow "check the ragged data
  against the target, then pack, then sample", documented on the packers, uniform pages, uniform examples.
- **Later (outside my set)**: `NOTES` 3c, the frontend `PackedVectors` carries its widths, so G1 is automatic again in
  the frontend ("supersedes O4's opt-in for frontend users"); the backend checkers take plain arguments (3a).

### 3.4 G2: "liberal in, canonical out" (the padding contract)

- **The motivating question (Nick, §9.8)**: for cores the uniform rule was already "padding is junk ... an operation
  makes no promise about what it writes there (a uniform `t3svd` putting 9's in the padding would be fine)". Should the
  same rule apply to the data passed to sampling (inputs junk, **outputs no promise**)?
- **Claude's answer (§9.8), which became G2**: "yes for inputs; keep a guarantee for outputs." The phrase "**The rule
  this gives: liberal in, canonical out**" is Claude's. Nick agreed (§2: "agreed, Nick, 2026-11-24; §9.8"). So the
  formulation is the assistant's; the maintainer's own proposal was looser on outputs.
- **Original scope, exact words** (`INV` §2 G2): "On the uniform layer, the padding of every input (cores and data
  alike) is junk: anything finite, and every operation neutralizes it (masks on entry by default). The padding of
  **every output of a sampling operation** is exactly zero. **Core-producing operations outside sampling (`t3svd`,
  orthogonalization) keep 'no promise', as now.**"
- **Purpose, inputs** (§9.8): already the engine's behaviour (it masks every input on entry; P12b's tests put garbage
  in every padded slot); one rule for everything uniform; the packer then needs no shape and "pack as asked" is total.
- **Purpose, outputs** (§9.8), five reasons: (1) sampling outputs (`z`, `r`, `Jp`, the transposes' blocks) are
  consumed by users and generic code (numpy reductions, the CG state, optax) that use the array's own inner product,
  right only for the zero-padded representative; cores, by contrast, are consumed only by library operations that mask,
  so "cores never need a canonical representative"; (2) it happened once: 2026.3.0 re-masked every uniform transpose
  because the adjoint sweep wrote up to ~3e12 into the padding; (3) junk is not stable under iteration (`inf * 0 =
  nan`); (4) it is cheap (0.08 to 1.1 % eager, 0 under jit); (5) it makes an unmasked engine mode safe in chains,
  since everything a chain feeds back (held variables, `Jp`, a residual) is already clean.
- **Refinements the same day** (`REF` §1 G2 bullets):
  - "liberal in" is the contract of the functions that **hold the masks** (C2, §10.8: "a promise only an operation that
    receives an object with its masks can keep");
  - a raw-array primitive states **zero padding in** as its precondition, and keeps zero padding where it can;
  - **every packer returns a canonical object** (O5: the data packer refuses mixed edges rather than put a constant on
    the padding);
  - on every padded contraction the engine zeroes the **core** side; data-space objects no core touches (`y`, the
    weight, a held `r` or `Jp`) are masked themselves (O1 item 4: Nick's "one consistent choice, not an
    optimization"; the consequence for the sample is Claude's reading);
  - "**every public function returns zero padding whenever its stated preconditions hold.** No exceptions." (O6.)
- **How the scope widened**: the last bullet came from the O6 ruling (§10.9). Claude recommended "no public
  **sampling** function is exempt from canonical output". Nick raised two concerns, erosion and mask threading
  (quoted in §6), then proposed the private-core pattern; Claude then wrote "one statement holds for the whole public
  surface"; Nick: "agreed". That dropped the original exemption for core-producing operations outside sampling without
  saying so. `REF` §1 carries both the §2 origin and "No exceptions"; `NOTES` 1a (next day) found the two statements
  and narrowed the reach to "sampling and what is downstream of it", the rest of the uniform library to a backlog audit.
- **What the documents never addressed**: an object a function merely **carries through** (returns unchanged). Two
  such cases appear and were both treated as needing canonical output without a stated reason beyond "every output":
  the engine's `'w'` echo ("returned as given"; §10.2 and F6: "masked like every other output (canonical out; today it
  returns the input with its padding)") and the `utv_precompute_*_frame_sweep(_jets)` sweep record that "stores the
  packed sample as given" (§10.9, counted as a G2 violation although "no number is wrong"). The purpose given for G2's
  output half (computed results consumed by generic code; chains of library outputs fed back in) does not obviously
  cover a carried-through input. This is the seam where the maintainer later found G2 applied too literally (the
  orchestrator's note; the frame case itself is not in my documents).

### 3.5 G3: one mathematical operation per function, one return type

- **Origin**: Nick proposed splitting `pack_data(kind, ...)` into `pack_probe_data` / `pack_apply_data` /
  `pack_entries_data` "so that each signature states its input and output types" (§10.5). Claude asked whether this
  was a one-off or a principle and laid out (A) one-off, (B) a principle for every helper a user calls with
  kind-specific data, (C) no split anywhere; Claude's view: "(B) is the consistent end state, but it is a separate,
  larger decision. (A) is safe to do now." Nick chose (B) (§2: "agreed, Nick, 2026-11-24; §10.5 position (B)").
- **Statement** (`INV` §2): "Functions that perform different mathematical operations have different names; they are
  not bundled behind a `kind` argument. A function has a single return type, not `typ.Any`. The engine and the oracle
  were deliberate relaxations (generic machinery); since then the style has been creeping into the library, and G3
  rolls it back elsewhere." (Whose observation "creeping" is, is not recorded.)
- **Purpose**: signatures that state their types; removing read-by-structure ambiguity (the P3 misread of 2026-11-17,
  where a packed probe array was silently read as the apply type; the structural ambiguity of `ut3_to_t3`'s return).
- **The readings that emerged case by case** (Nick, §10.6: "Go through the examples one at a time and let the
  principles emerge from them, rather than prescribing rules ahead of time"; `REF` §1 G3 bullets):
  1. split **along the types, not the kind labels** (probe and apply share the sample's type: one packer, one checker);
  2. a **switch** is split; an **index** is data (§10.7 3b; Nick: "The index is data, not a switch between operations");
  3. **the same operation over two representations is parametric**: one function, a constrained `TypeVar` shared by
     the co-varying parameters and the return; mixed representations a structural error (§10.7 example 2);
  4. **parametric needs parallel outputs**: a branch with an extra input (masks) or an incomplete output (bare
     supercores) is a different function (§10.7 example 3);
  5. **a recursive container type is one type** (a tree alias, depth `len(C)` in the contract; §10.7 example 1, Nick
     overruling Claude's split);
  6. **a diagnostic may take its layer's natural form** (C5, Nick: "It's a diagnostic.");
  7. dead or unsafe branches found on the way go (§10.7 item 5).
- **Limits / exemptions**: generic machinery is sanctioned: the engine and `computed_names`, the oracle's `query`, the
  batch, `pack_batch`, the geometry protocol (`precompute`), `LocalModel.jacobian`, `optimizers.padded_start`,
  `uniform_minimal` (§10.6 group B); the dense reference definitions in `sampling_definitions` are exempt (A').
- **Later (outside my set)**: `NOTES` 1b replaced "split along the types" by "**split when the computation depends on
  the kind** (where the mode or jet axes sit), not when only its types do", because `data_metric`'s types differ by kind
  as the converters' do yet it stays one function (an inconsistency inside `REF`: §1 says split along types, §2.6 keeps
  `data_metric` whole). `NOTES` 2: the engine is exempt from G3 "and from nothing else".

### 3.6 The three kinds of public function and where masks go (O6 ruling, §10.9)

1. **Mask-holders** (full `.data`, masks inside): liberal in, canonical out; need no mask argument.
2. **Zero-padding-preserving polymorphic primitives** (group C): mask-free; zero padding in, zero padding out.
3. **Junk-creating operations** (factorizations whose result is kept): shared logic in a **private polymorphic core**;
   two public functions of one type each, ragged (no masks) and uniform (masks required, canonical out).

Masks go deep only inside private cores and uniform-specific functions, "where the mathematics needs them" (S1b: an SVD
completion direction in padded slots erases a real direction; no mask after the fact repairs it). "The sandwich"
(Claude, §10.9): for multilinear sampling, mask once on entry, run mask-free polymorphic steps, mask once on exit.
Origin: Nick's mask-threading concern and his private-core proposal (quoted in §6); Claude formulated the three kinds.

### 3.7 Guards against erosion of junk-in (recorded at Nick's request, §10.9 O6)

1. junk-in lives in few places (the engine's entry, the mask-holders); 2. relying on zero padding is legal only when
stated (a raw primitive's precondition, or the engine's unmasked mode); 3. test fixtures put garbage in the padding by
default, with an opt-out for tests of canonical output; 4. a coverage meta-test requires a junk-in case for every
public uniform function (exemptions with a reason). Rejected: a test mode in which library outputs carry junk. Lesson
from the prototype's false positive: "a check must read a form by kind, never by shape." (Built in K7 as
`tests/test_junk_coverage.py`, enumerating the sampling surface per `NOTES` 1a.)

### 3.8 The engine's masking (F4, O1)

The engine masks every input on entry and every output on exit. Nick (F4): repeated masking along chains of held
variables costs when samples are few; proposed "an option to the engine which allows the user to turn off the
automatic masking". Ruled (O1): one keyword, default masks; off = canonical inputs as a precondition, checked in safe
mode (so it saves cost only in unsafe mode or under jit); output masking always on; zero the cores (Nick). Cost by
count: masking the stores is about `1/W` of the sweep per call. Name and timing left open; `NOTES` 2 moved the option
to Part 2 (possibly part of a Plan object).

### 3.9 The public surface as decided here (mostly superseded in planning)

`REF` §2 (packers/unpackers in `ut3_conversions`, a full per-kind set with identity packers for apply/entries; checkers
taking a target, as frontend methods; the engine keyword; the twins single-typed; `prepare_batch` refusing ragged on a
uniform point; `ut3_unscale_coordinates` packed; group A split into ~35 functions; group C `TypeVar`s `PerSite` /
`DataSpace`; removal list in §2.9). Superseded within one day by `NOTES` 3a to 3d and 5: `backend/packing.py`; no
identity packers; one `unpack_vectors`; checkers on plain arguments; frontend `PackedVectors` with no `check_*`
methods; the weights redesigned (`block_weight`, `full_weight`, `blocks_to_weight` removed, the mixed-edge refusal and
data-packing rule gone); kind-first names. The removals of `REF` §2.9 hold (checked: gone from the code).

## 4. Decisions

Who: N = "Nick, his own words"; N-agr = "Nick, agreeing to a recommendation"; C = orchestrator (Claude). All dated
2026-11-24 unless said. "In force?" reflects my set plus the pointers in §3; "amended" means by `NOTES` / `PLAN`.

| Source | Decision | Who | Firm | Purpose and limit | In force? |
|---|---|---|---|---|---|
| `INV` §1 | Scope: every sampling function and everything directly downstream (fitting layer, data prep, data metric, display); not e.g. `t3svd` | N | firm | sets the reach of the session | yes; G2's reach later aligned to it (`NOTES` 1a) |
| `INV` §2 | Requirement: a well-thought-out principle making behaviour predictable | N | firm | — | yes |
| `INV` head, §11 | Scouting only: "what to do, not how"; sequencing and slices deferred (O8) | N | firm | — | done (PLAN) |
| `INV` §2 | **G1** as first stated: automatic packing raises on a width mismatch | N-agr (author unrecorded) | firm ("Agreed") | F1's silent zero-pad; reworded once automatic packing went (§3.3) | reworded; see O4 row |
| `INV` §9 | Nick leans to (a), no automatic packing, possibly with a one-array exception on ragged | N | tentative ("not decided") | reasons quoted in §3.2 | became the layer rule |
| `INV` §9.6 | **Ground rules**: M arc decisions not binding; arc is a deliberate breaking change; reason from first principles; Part 1 structure, Part 2 performance | N | firm | licenses revising M | yes |
| `INV` §9.6, §10.1 | **The layer rule**: each layer takes and returns its own form; no conversion, no mirror, no inference from type | N (view), named by C | firm (in `REF` §1) | §3.2. **REVISIT**: reverses the July "mirror ... agreed with Nick" and its handoff "don't 'normalize' it"; its `REF` wording conflicted with "functions without an object keep their form" (fixed in `NOTES` 1c) | yes, as restated in `NOTES` 1c |
| `INV` §9.7 | Packing does no checking; separate checkers, frontend methods of the classes; packer a standalone function | N (proposal), C agreed with 4 points | firm-ish (adopted) | a T3 may not exist while data are prepared; passing a shape is "overkill". Limit (C): packing erases widths, so G1 becomes opt-in | amended: checkers on plain args, frontend `PackedVectors` (`NOTES` 3a, 3c) |
| `INV` §9.8, §2 | **G2** "liberal in, canonical out" (original scope: sampling outputs; core-producing ops outside sampling "no promise") | N-agr (Nick's question; C's formulation) | firm ("agreed") | §3.4. **REVISIT**: later widened to "every public function, no exceptions" (O6), narrowed by `NOTES` 1a, and applied to carried-through objects (`'w'` echo, the sweep record) with no stated purpose; maintainer later found it applied too literally | yes, reach per `NOTES` 1a |
| `INV` §10.5 | Split `pack_data` by kind (`pack_probe_data`, ...) | N | firm | each signature states its types | amended: no identity packers (`NOTES` 3b) |
| `INV` §10.5, §2 | **G3** = position (B): one operation per function, one return type; `kind` only in generic machinery | N choosing C's option (C had advised A now, B later) | firm ("agreed") | §3.5. **REVISIT**: "split along the types" conflicted with keeping `data_metric` whole; criterion replaced (`NOTES` 1b) | yes, criterion per `NOTES` 1b |
| `INV` §10.6 | Group A (15 `kind`-switched helpers) split along the types (~35 functions) | N | firm | — | criterion amended (`NOTES` 1b); built in K6 (`e2dbba9b`, "kind-first and ragged only") |
| `INV` §10.6 | A': the 37 `sampling_definitions` reference functions keep `kind` (exception granted) | N | firm | they mirror the engine's table | yes |
| `INV` §10.6 | B: generic machinery (engine, oracle, batch, `pack_batch`, geometry protocol, ...) intentional and sanctioned | N | firm | the sanctioned relaxation | yes (`NOTES` 2: engine exempt from G3 only) |
| `INV` §10.6 | C: parametric polymorphism with a constrained `TypeVar`, "ideal if it works"; the rest case by case | N | firm on idea; `TypeVar` conditional | runtime verified; docs build unverified | yes (`RaggedOrPacked` in code) |
| `INV` §10.7 ex.1 | `ut3_to_t3` and 4 siblings: one function, a recursive tree type (one alias per leaf) | N, **overruling C** (C recommended splitting) | firm | "a recursive container type is one type"; depth in the contract | yes; to backlog after Part 2 (`NOTES` 3f) |
| `INV` §10.7 ex.2 | `ranks`: shared `Ranks` `TypeVar`; mixed forms a clear structural error; remove `use_jax` from 3 functions (+ `compute_raw_sweep_ranks`); ranks host numpy | N-agr ("agreed on all four"; "a random dinosaur that survived the meteor") | firm | `use_jax` contradicts the host-mask rule | yes; backlog after Part 2 |
| `INV` §10.7 ex.3a | `t3_orthogonal_representations` ragged only; pad-safe sweep becomes `ufv_conversions.ut3_orthogonal_representations`'s body; unmasked uniform path deleted | N-agr | firm | the unmasked path is unsafe (S1b) and dead | yes; backlog after Part 2 |
| `INV` §10.7 ex.3b | `fv_to_t3` ragged only; its `index` is data | N-agr ("The index is data, not a switch"; "cleaning up old messes I had forgotten about") | firm | uniform branch returned maskless supercores | yes; backlog after Part 2 |
| `INV` §10.8 C1 | `xcat`/`xappend`/`xprepend`: `TypeVar`; empty-sequence branches return tuples | N-agr | firm | — | in K sub-arc scope (`NOTES` 3f) |
| `INV` §10.8 C2 | `tt_reverse`, `tt_squash_tails`: parametric, zero-padding precondition stated. **Principle: G2 applies to mask-holders** | N-agr | firm | raw primitives cannot neutralize junk | yes; annotations to backlog after Part 2 |
| `INV` §10.8 C3 | `tt_left/right_orthogonalize` always return both cores and variation cores, **frontend and backend**; pad-safe sweep its own uniform function, "a move, not a rewrite", bitwise-checked | N (frontend part was left to him; caution: "making this sweep work with the padding was very tricky") | firm | the flag was a switch; the frontend annotation is wrong today when set | yes; backlog after Part 2 |
| `INV` §10.8 C4 | `t3_absorb_tucker_into_tt`: mixed forms a structural error (one silently malformed case); precondition stated | N-agr | firm | — | yes; backlog after Part 2 |
| `INV` §10.8 C5 | `aligned_padded_frame` always returns 4 elements, `seconds=None` unless `timing`; movements stay layer-natural | N-agr (first); N on second ("It's a diagnostic.", C had leaned (c)) | firm | a diagnostic may keep its layer's form | yes; built |
| `INV` §10.8 C6 | `affine_jet`: annotation only | N-agr | firm | exemplar of "no object keeps its form" | yes |
| `INV` §10.8 C7 | `data_metric` one kind-free function; its mode-axis broadcast limit left to the checkers (option i); a doctest showing misuse | N-agr; doctest at N's request | firm | the limit is a looser check, not a wrong number | amended: not "annotations only" (`NOTES` 1d); the limit itself removed by the weights redesign (3d) |
| `INV` §10.8 C7 | **Process rule**: the doctest allowed outside the process once; every other change goes through proposal, critic, implementation, review, gates; drafts in `dev/` | N | firm | — | yes (CLAUDE.md, memory) |
| `INV` §10.9 O1 | One engine keyword to skip input masking; default masks; useful only with safe mode off; output masking stays on | N-agr | firm | cost ≈ `1/W` of the sweep per call | moved to Part 2 (`NOTES` 2) |
| `INV` §10.9 O1.4 | Zero the **cores** on padded contractions: "One consistent choice, not an optimization ... The user who wants to maximize performance will turn off the masking ... and do the zeroing themselves" | N | firm | — | yes (as "masks by selection" in PLAN) |
| `INV` §10.9 O1.4 | Consequence: the engine need not mask the sample; data-space objects no core touches are masked themselves | C ("Claude's reading") | not recorded | **REVISIT** (d): C's reading of an engine change; tested by critic E1 | per PLAN (outside set) |
| `INV` §10.9 O1.5 | Timing of the option: "Not a question for now. We are still deciding what to do, not when to do it." | N | firm | — | superseded: Part 2 |
| `INV` §10.9 O2 | Ragged layer: every per-mode input is a sequence; a single array refused, **the entries index included** ("This is a real risk."; "Entries is not exempt because of the same axis-order coincidence ambiguity.") | N, **overruling C** (C recommended keeping the one-array form and exempting the index) | firm | the axis-order coincidence (`(W,d,n)` with `W = d` misread silently) | yes (confirmed `NOTES` 4, lists accepted) |
| `INV` §10.9 O2 | `blocks_to_weight` returns the weight in `y`'s form | C (consequence recorded for the plan) | not recorded | removes 262 of 275 broken units | superseded: `blocks_to_weight` removed (`NOTES` 3d) |
| `INV` §10.9 O3 | Packers in `ut3_conversions`; full per-kind set incl. identities; `pack_data`'s `order` goes; frontend packers module-level, unpackers instance methods; `TypeVar`s `PerSite` / `DataSpace` | N-agr ("agreed on all five") | firm | — | **REVISIT** (c): most reversed next day (`backend/packing.py`, no identities, `PackedVectors`, one `RaggedOrPacked`) |
| `INV` §10.9 O3 add. | Checkers (ragged form only, split by type, take a target, frontend methods of the object checked against), home `ut3_conversions` | N (his words: "include the checkers, ... as backend functions and frontend methods of the object being checked against") | firm | G1 can only be checked on the ragged form | **REVISIT** (c): reversed by `NOTES` 3a/3c (plain args; no frontend `check_*`) |
| `INV` §10.9 O4 | Width check opt-in on uniform; "check, then pack, then sample" documented | N-agr | firm | by construction under the layer rule | superseded for the frontend (`NOTES` 3c) |
| `INV` §10.9 O5 | The data packer refuses mixed edges; **every packer returns a canonical object** (added to G2) | N-agr | firm | keeps the unmasked mode's precondition met by library output | mixed-edge refusal removed with the weights redesign (`NOTES` 3d); "packers canonical" presumably stands |
| `INV` §10.9 O6 | No public function exempt from zero padding under its stated preconditions; the three kinds of public function; masks deep only in private cores and uniform-specific functions; the four guards | N-agr, after N's concerns and N's private-core proposal | firm ("agreed") | §3.4, §3.6, §3.7. **REVISIT** (a): widened G2 beyond its §2 scope without saying so | narrowed by `NOTES` 1a; guards built K7 |
| `INV` §10.9 O6 | Rejected: a test mode in which library outputs carry junk | C (recorded with the guards) | not recorded | contradicts canonical-out | yes |
| `INV` §10.10 F3.1, F3.2 | Put to Nick, not ruled here | — | — | see §5 | ruled later (`NOTES` 3e, 1c) |
| `INV` §5 | (Cited, made 2026-11-17 in P3) "the type is decided by `kind`, never by the type of the object" | N | firm then | — | superseded (`NOTES` 1c) |
| `REF` §2.5, §2.6 | `prepare_batch` takes the batch in `x`'s layer; `_frontend_draw` goes; `ut3_unscale_coordinates` packed; `data_block_norms` precondition + one reduction | C (consolidation of rulings) | not recorded | — | presumably built in K4/K5 (not checked here) |

## 5. Open items

Status column: "later" = resolved in a document outside my set (pointer given); verify there.

| # | Item | Source | Schedule / status |
|---|---|---|---|
| 1 | **F3.1**: the oracle's two local sums (`y_block_sumsq`, `<y, M y>` of `f_resolution`) unpack a packed `y` and weight per mode (`_y_times_metric_y` → `_arrays_of` → `unpack_vectors`; 4 unpacks per uniform query, inside the optimizer loop on a trust-region rejection or tracked row). Recommendation: compute on the packed product masked by the shape's prefix mask | `REF` §2.5, §5; `INV` §10.10 | later: accepted, `NOTES` 3e (`_arrays_of`'s unpacking goes) |
| 2 | **F3.2**: the batch reads its layer off its sample's container (`_w_axes`, `_W`, `n_measurements`, `take`, `_take_data_space`); needs a ragged-index branch after O2. Question: accept "the container is the layer" or make the layer explicit | `REF` §2.5, §5; `INV` §10.10 | later: accepted, `NOTES` 1c |
| 3 | **F2, the per-mode Python loops, case by case** (Nick: "looping over slices unnecessarily is highly suspect"): `sampling_steps._modes` and users `_weighted_sum`, `w_tilde_step`, the block sums (restacked for probe); the entries one-hot builder on uniform (`sampling_steps.py:862-863`); `jets._arrays`, `_mode_weights` and loops at `jets.py:448, 529, 732, 1159, 1533`; `affine_jet` (`:1275-1279`); `fitting._arrays_of`; `data_preparation.py:195, 718`; the dense definitions in `sampling_definitions` (to confirm they are test oracles only). Line numbers as of 2026-11-24 | `REF` §5; `INV` §7 F2, §11 item 2 | later: rule set in `NOTES` 3e (no Python loop over packed slices in library code; dense reference exempt; a program-size gate); built K4/K6 presumably. Not yet verified that the per-site steps meet the program-size gate (`NOTES` 3e) |
| 4 | Names and signatures of the group A split (~35 functions) and of the checkers | `REF` §5; `INV` §11 item 3 | later: kind-first names (`NOTES` 5), checkers (`NOTES` 3a), table in PLAN |
| 5 | The `TypeVar` names, and **the docs build with a constrained `TypeVar`** (verified at runtime only; `sphinx_autodoc_typehints` not in the local env). Also unverified: how autodoc renders the recursive `T3Tree` alias (may print the expanded `Union[..., ForwardRef('T3Tree')]`) | `REF` §5; `INV` §10.6, §10.7 ex.1 | `RaggedOrPacked` is in the code (CI presumably builds it; not checked here). The `T3Tree` rendering remains unverified: backlog after Part 2 with `ut3_to_t3` |
| 6 | The engine keyword's name (skip input masking) | `REF` §2.3, §5; `INV` O1 | **Part 2** (`NOTES` 2: may become part of a Plan object, "Not certain, let's deal with it when we get there") |
| 7 | **The out-of-process `jets.py` doctest, for Nick to verify** | `REF` §5; `INV` §10.8 C7, §11 | unknown: no verification recorded; the doctest's text no longer exists in `jets.py` (the limit it showed was removed by the weights redesign). Probably moot; confirm with Nick |
| 8 | Sequencing (O8) | `REF` §5 | done: PLAN, K0 to K7 |
| 9 | **Upstream of sampling, all ruled and deferred** (rulings standing, only the timing moved): C3 `tt_left/right_orthogonalize` always return both (frontend `left/right_orthogonalize_tt_cores` too; the frontend's annotation is wrong today when the flag is set), and the pad-safe sweep's move into its own uniform function over a private sweep core, **a move, not a rewrite, checked bitwise** (pinned by `TestPadSafeFrame`, `TestPadSafeSvd`, `TestPadSafePinnedCompletion`, pad-safe cases in `test_dispatch.py` and `backend/test_uniform_fitting.py`; reasoning `docs/pad_safe_svd.tex`; Nick's caution "very tricky") | `INV` §10.8 C3 | **after Part 2 backlog (a possible Part 3)**, `PLAN` §10, `NOTES` 3f |
| 10 | 3a: `t3_orthogonal_representations` ragged only; the pad-safe sweep becomes the body of `ufv_conversions.ut3_orthogonal_representations` (which builds the per-step masks moved from `fv_conversions.py:197-215`); the unmasked uniform path (no caller, unsafe per S1b) deleted | `INV` §10.7 ex.3a | after Part 2 backlog |
| 11 | 3b: `fv_to_t3` ragged only (a uniform twin only if needed, returning complete `.data` with masks) | `INV` §10.7 ex.3b | after Part 2 backlog |
| 12 | Masks required on `down_orthogonalize_tucker_supercores`, `up_orthogonalize_tt_supercores`; `content` required on `ut3svd_supercores` (its plain path returns up to 1.0 in the output's padding; "exported-but-uncalled") | `REF` §2.8; `INV` §10.9 stack B | after Part 2 backlog |
| 13 | `ranks`: shared `Ranks` `TypeVar`; mixed tuple/array inputs a clear structural error in `compute_minimal_ranks` and `compute_orthogonal_representation_ranks` (today they fail inside numpy); remove `use_jax` from those two and `compute_raw_sweep_ranks` (still present in `ranks.py:64, 532, 621`) | `INV` §10.7 ex.2 | after Part 2 backlog |
| 14 | C2/C4 annotations and stated zero-padding preconditions: `tt_reverse`, `tt_squash_tails`, `t3_absorb_tucker_into_tt`; C4 also makes mixed forms a structural error (a ragged-Tucker, uniform-TT call with no padding needed silently returns a malformed ragged object) | `INV` §10.8 C2, C4 | after Part 2 backlog. Note: C4's silent malformed result is a live bug until then |
| 15 | `ut3_to_t3`, `ut3weights_to_t3weights`, `ut3frame_to_t3frame`, `ut3variations_to_t3variations`, `ut3frameweights_to_t3frameweights`: one recursive tree type each (`T3Tree` etc., 3.9-compatible forward reference, depth `len(C)` in the contract) | `INV` §10.7 ex.1; `REF` §2.8 | after Part 2 backlog |
| 16 | **Audit of the rest of the uniform library for G2** (canonical padding): `ut3_linalg`, `ut3_svd`, uniform `+` and `*`, `resize`, the uniform retractions, the weights, with `packing_audit/junk_in_plugin.py`, and any fixes found | `NOTES` 1a; `PLAN` §10 (pointer; the investigation measured only 56 sampling functions) | after Part 2 backlog |
| 17 | The engine option to skip input masking (F4/O1), with its safe-mode precondition check | `INV` §7 F4, §10.9 O1 | **Part 2** |
| 18 | Which side of each padded contraction to neutralize, by regime (Claude's O1.4 proposal) | `INV` §10.9 O1.4 | settled by Nick (zero the cores); performance variants left to users / Part 2 |
| 19 | The uniform layer's one-site-at-a-time `xmap` (row 5.3 of `TARGET_DECISIONS.md`, "must be revisited in Part 2") | `INV` §9.6 "On Part 2" (pointer) | Part 2 (`NOTES` 3e: O-19) |
| 20 | **F5, the docs contradiction**: `docs/contributor/uniform_polymorphism.md:44-47` (June "strict ... never a silent auto-pack") vs `docs/uniform_equivalence_contract.md` §"The vector I/O boundary" (the mirror) and `ut3_operations.is_packed`'s docstring. Flagged 2026-11-10, glossary item 29 | `INV` §7 F5; `REF` §3 | **P19** (PLAN §9) |
| 21 | The doc changes of `REF` §3: the equivalence contract's vector-I/O section (contract becomes `unpack(op_uniform(pack(v))) == op_ragged(v)`); glossary "packed vectors"; `naming_conventions.md` (packers are layer conversions, not fitting infrastructure, `:220`); `DATA_METRIC_PLAN.md` §2 rule; `testing_strategy.md` (hostile fixtures, meta-test); ~23 backend docstring lines promising the one-array form (`jets` 13, `sampling_variables` 4, `sampling_definitions` 3, `fitting` 2, `sampling_steps` 1); the "mirrors" wording in docstrings (ut3_sampling 7, utv_sampling 6, uniform_tucker_tensor_train 3, ut3_operations 3, backend/fitting 3, sampling_steps 2, uniform_manifold 1); the uniform examples (explicit packing with the check; "only two changes" becomes three); an upgrade note (breaking) | `REF` §3; `INV` §9.2, §10.9 O2 | **P19** (narrative), doctests in the slice that broke them; `testing_strategy.md` done in K7 per its commit message |
| 22 | **F6** small items: the engine docstring says a wanted `w` "is returned as given" (on uniform a ragged `w` came back packed; plan: mask the echo); frontend methods annotated `Sequence[NDArray]` but accepting packed; `is_packed` treats a generator or object array as packed | `INV` §7 F6 | "follow from the rulings" (§11); `is_packed` gone; the `'w'` echo's treatment should be rechecked against the G2 "carried-through" question (§7) |
| 23 | **F7**: the jets converters return a third form for a packed probe array (a tuple of `N`-wide slices); rule: keep the input's form | `INV` §7 F7, §10.2 | in K6 scope per `NOTES` 3e ("packed in, packed out"); status per K surveys |
| 24 | **F1**: wrong-width ragged vectors silently zero-padded on the uniform backend | `INV` §7 F1 | resolved by design (no automatic packing; checkers; `PackedVectors` carries widths); built in K arc presumably |
| 25 | F3.6 smaller: `fitting._frontend_frame` repeats `frame_form`'s layer test by hand (`t3toolbox/fitting.py:507`); `check_coordinate_scales` takes the ragged form only | `INV` §10.10 F3.6 | unscheduled; status unknown |
| 26 | O6's known junk-padding public functions: the bare `utv_*_transpose_from_sweep` seam halves; the five `utv_precompute_*_frame_sweep(_jets)`; uncovered `utv_{probe,apply,entries}_derivatives` | `INV` §10.4 O6, §10.9 | deleted with the old kernels (K0, `282b46a9`) per `NOTES` 3f |
| 27 | Error messages must name the form found, the form needed and the fixing call (D9) | `INV` §9.4 D9 | built in K slices presumably (K7 commit mentions refusals naming `.unpack()`) |
| 28 | `sample_weight` factor (shape `W`) | pointer: `NOTES` 3d, PLAN out-of-scope | after Part 2 backlog (when "a structured case earns it") |

## 6. Story material

- **Duration and cast**: about two days (2026-11-23 to the commit at 14:46 on 2026-11-24), Nick and Claude directly;
  no agents in the investigation itself. Tools were pytest plugins written on the spot (four audits, each over the full
  suite). The planning that followed used one Sonnet agent for `K_MEASUREMENTS.md` and an Opus critic for E1 to E8.
- **A decision that flipped three times**: June 2026 "packing-strict" (never implemented) → July "packedness mirror,
  agreed with Nick", with a handoff warning not to normalize it → November, strict again (the layer rule). The docs held
  both for five months (F5).
- **Claude recommended the opposite of what was ruled, three times**: absorbing conversion (d) vs Nick's no automatic
  packing (a); split `ut3_to_t3` vs Nick's recursive type; keep the one-array ragged form and exempt the entries index
  vs Nick's "This is a real risk." In each case Claude then documented the ruling's consequences.
- **The audit tripped on the hazard it was assessing**: the junk-in prototype misread an apply residual as packed per
  mode because its shape coincided (`order+1 = d`, last axis `= N`), the same axis-order coincidence Nick ruled against
  in O2. Lesson recorded: "a check must read a form by kind, never by shape."
- **Old code surfaced**: `use_jax` in the rank functions, traced from 2026-04-30 to the June host-mask refactor ("the
  meteor") and worked around in the August review; Nick: "a random dinosaur that survived the meteor"; and on the dead
  unsafe orthogonalization path, "This is cleaning up old messes I had forgotten about."
- **Nick's two concerns that shaped G2's final form** (§10.9 O6, verbatim):
  - erosion: "Over time, new code may start taking for granted that the padded regions are zero, because in all of
    their examples the arrays are fed in from library functions which make this guarantee. Then, slowly and without
    realizing it, the code no longer supports junk-in."
  - mask threading: "It may force awkward code architecture, where masks are required to be passed to functions to do
    the output zeroing, and this forces us to split functions that could be otherwise polymorphic. ... I'm not sure if
    this is actually a problem; perhaps masks should be required in such situations."
  - and his resolution: "The value of the polymorphism is to allow complicated shared logic to be written once and
    used for both types. Perhaps we can still support this by breaking the operational core into a non-public
    subfunction which is called from two functions: one uniform with masks, and another nonuniform without."
- Other verbatim lines: "looping over slices unnecessarily is highly suspect" (F2); "It's a diagnostic." (C5); "We are
  still deciding what to do, not when to do it." (O1); "Entries is not exempt because of the same axis-order
  coincidence ambiguity." (O2).
- **The accretion problem, named by the document itself** (§11): "The document grew by accretion: §10.2's prototypes are
  partly superseded by §10.5 to §10.9"; hence `REF`. And `REF` itself was amended within a day by `NOTES`.

## 7. Doubts

1. **G2's reach contradicts itself inside my set.** `INV` §2 keeps "no promise" for core-producing operations outside
   sampling; `REF` §1 G2 ends "every public function ... No exceptions" (from O6, where Claude's restatement "one
   statement holds for the whole public surface" was agreed). Resolved by `NOTES` 1a (outside my set).
2. **G2 and carried-through objects.** Neither document distinguishes a computed output from an input returned
   unchanged; the two such cases (the `'w'` echo, the sweep record storing the sample) were treated as G2 violations
   without a reason tied to G2's stated purpose. This is likely the root of the later over-application; a design
   document should state G2's purpose (generic consumers' inner product; chains of library outputs) and decide
   pass-through explicitly.
3. **"Junk = anything finite"** was the investigation's definition; the plan's critic (E4) showed the multiplicative
   mask breaks on non-finite junk, and K7's tests use non-finite junk where a mask is held. The definition here is stale.
4. **G3's criterion** ("split along the types") conflicts with `REF` §2.6 keeping `data_metric` one function; fixed by
   `NOTES` 1b.
5. **The layer rule's wording** in `REF` ("no sampling function ... mirrors its input's form") conflicts with "functions
   without an object keep their input's form"; fixed by `NOTES` 1c.
6. **Nick's own view reversed the same day**: §9.6 includes "or an array that is blindly unpacked"; his O2 ruling
   removes it. `INV` §10.1 item 6 was edited in place to the ruling, while §9.6, §10.2's prototypes and §10.9 O2's
   options still describe the one-array form; `REF` has the final rule.
7. **Many O3 / O3-addendum / O4 / O5 rulings ("agreed on all five") were reversed within a day** in planning (home,
   identity packers, frontend functions vs methods, checkers' targets, opt-in G1, mixed-edge refusal). They read as
   tentative agreements recorded as firm; a reader of `REF` alone would get the wrong surface.
8. **`REF` §2.7 says the `TypeVar` names `PerSite` / `DataSpace` are "final in the plan"**; the code has one
   `RaggedOrPacked`. Not stale in `REF`'s own terms, but `REF` misleads now.
9. **O1 item 4's engine consequence** (stop masking the sample) is labelled "Claude's reading" of Nick's ruling, not his
   words. Whether the plan kept it is outside my set (critic E1 tested it; PLAN says "masks by selection").
10. **G1's author is not recorded**; its wording reads as Claude's, listed under "Agreed (Nick)".
11. **The out-of-process doctest**: no record that Nick verified it; it has since disappeared from `jets.py`.
12. **Evidence not reproducible from the repo**: several scripts cited by `INV` (§4, F1, §10.6's AST scan, §10.10's
    `oracle_check.py`) lived in a session scratchpad under `/tmp`.
13. **Line numbers** throughout `INV`/`REF` refer to `43314164` / `3375d213`; many have moved (K0 deleted
    `sampling_derivatives` and the old kinds).
