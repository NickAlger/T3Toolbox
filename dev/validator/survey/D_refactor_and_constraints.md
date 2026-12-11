# Survey D: the refactor in flight, its decisions that bear on validation, and the engineering constraints

Written by Claude (a survey agent of the validator-planning session) on 2026-12-03, 13:57 CT. Read-only on the
library; the one script is `dev/validator/experiments/d_contract_overhead.py`.

**State read:** branch `k4-wip` at `bfd1a5c2`, **plus K4 part R uncommitted in the working tree** (20 files, under
review by the arc's sixth K4 reviewer while this was written; a suite run of that review was on the machine). Every
`file:line` below is in that working tree. Lines in `sampling_variables.py`, `packing.py`, `fitting.py`,
`uniform_tucker_tensor_train.py` and `tucker_tensor_train.py` will move when part R is squashed, and again in K5.

Abbreviations: **KAD n** = entry n of `dev/archive/graded_messages_2026-12-05/implementation/K_ARC_DECISIONS.md`; **PP** =
`dev/archive/graded_messages_2026-12-05/PACKING_PLAN.md`; **PR** = `dev/archive/graded_messages_2026-12-05/PACKING_REFACTOR.md`; **PPN** =
`PACKING_PLAN_NOTES.md`; **TD** = `dev/archive/graded_messages_2026-12-05/TARGET_DECISIONS.md`; **KOH** =
`implementation/K_ORCHESTRATOR_HANDOFF.md`.

---

## Part 1. The refactor

### 1a. What it is, what is done, what remains

**The graded-messages refactor** (branch `graded-messages`, draft PR #26, not on `main`, not released) rewrites the
whole sampling layer of the library (probe, apply, entries, their transposes and Hessians, and everything downstream:
the fitting layer, data preparation, the optimizers' use of the oracle, the display, both frontends) around one
engine, `backend/sampling_variables.py`, which computes named "sampling variables" by recurrences over the sites
(`sampling_steps.py`, each step one `jet_contract` call). It is deliberately breaking (the maintainer: design from
first principles, never preserve behaviour as a crutch). Part 1 is *what is computed*; Part 2 (later) is *how it is
executed* (plans, performance options, contraction orders, the per-site `xmap` of O-19).

**Done:** Part 1's slices P0 to P16; the data-metric sub-arc M0 to M5; and of the **packing sub-arc** (K0 to K7,
inserted before P17 to settle how ragged and packed per-mode objects cross the ragged/uniform seam):

| slice | content | state |
|---|---|---|
| K0 | delete the old kernels, kinds and bridge (was P20) | done, `282b46a9` |
| K1 | `block_weight`/`full_weight`; `y` exact; metric split by kind; kind and order into the batch | done, `6229d101` |
| K2 | `backend/packing.py` (form reader, packers, checkers); `frame_stack_shape` public; `RaggedOrPacked` | done, `8771fe33` |
| K3 | the ragged layer takes sequences only (sample, data, entries index as a tuple) | done, `13439805` |
| K4 | the frontend: `PackedVectors`, uniform methods, frontend `LeastSquaresBatch`, `prepare_batch`, refusals | parts A, T committed on `k4-wip`; **part R in the working tree, in review**; then squash onto `graded-messages`, CI on both legs |

**Remaining, in order** (KOH §0, §1; PP §7, §9):

| slice | content | files it will touch (from PP §5 to §7 and the K4 note's leftovers) |
|---|---|---|
| **K5** | the uniform backend takes packed only; masking by selection (G2); data-space steps and shape reads as single array ops; the program-size gate | `backend/sampling_variables.py` (uniform path; the duplicated `y`/weight rule ends in one place, KAD 64, 78), `ut3_sampling.py`, `utv_sampling.py`, `sampling_steps.py` (`_modes`, `_weighted_sum`, `w_tilde_step`, block sums, `w_one_hot_step`), `ut3_operations.py` (`is_packed`, `pack_if_ragged` deleted), `uniform_fitting.py` (`pack_sample`), `data_preparation.py` (`ut3_unscale_coordinates`), `backend/fitting.py` (oracle sums), maybe `packing.py` (a padded-width reader, K4 note O6; raw-backend refusals naming `.unpack()`, KAD 134); many uniform tests; a new gate test |
| **K6** | the remaining `kind`-switched helpers split, ragged only; `aligned_padded_frame` always four elements | `backend/jets.py` (`derivatives_to_taylor`, `taylor_to_derivatives`), `backend/data_preparation.py` (`data_block_norms`, `rescale_direction`, `rescale_coordinates`, and `check_coordinate_scales`' exception type, K4 note O7), `t3toolbox/fitting.py` (`rescale_coordinates`), `backend/geometry.py`, `backend/optimizers.py`, `t3toolbox/optimizers.py`; the dead copy in `sampling_steps.py:795-829` (KAD 95 b) |
| **K7** | the guards: hostile (junk-padded) fixtures by default; a junk-in coverage meta-test | `tests/` only (helpers, a meta-test) |
| `from_t3` | raise for a width below a rank | `uniform_tucker_tensor_train.py` |
| **P17** | examples and page doctests move to the new call form; the 2026.5.0 translation deleted; `point_value_and_gradient` (new public, both tiers) | `examples/*`, `docs/*.md` doctests, `README.md`, `t3toolbox/optimizers.py`, `t3toolbox/fitting.py`, `backend/fitting.py` |
| P18 | the dry port of T3Polynomial | outside the library |
| **P19** | documentation | all of `docs/` incl. **`docs/reading_signatures.md` and `docs/contributor/signature_style.md` (new exemplar)**, `naming_conventions.md`, glossary, `testing_strategy.md`, `uniform_equivalence_contract.md`, `api_reference.rst`; `CLAUDE.md`; the upgrade notes (`PART1_PLAN.md:1889`, `:2498`) |
| after K7 | **the `typ.Any` audit** of the sampling layer and downstream, with the maintainer (`sampling_definitions` exempt); the discussion of the K arc's decision log | (reviews signatures; may change annotations) |
| later | Part 2 (execution plans; the option to skip the engine's input masking, PPN §2); a possible Part 3 backlog (PP §10: G2 audit of the rest of the uniform library; upstream G3 cleanups of `tt_*_orthogonalize`, `ranks`, `ut3_to_t3` tree types, `fv_to_t3`; `sample_weight`; vmap repair of the old pytree classes, KAD 129) | engine internals; upstream modules |

**In flux right now:** the 13 library/doc files of part R (`backend/optimizers.py`, `backend/packing.py`,
`backend/probing.py`, `backend/sampling_variables.py`, `fitting.py`, `optimizers.py`, `tucker_tensor_train.py`,
`uniform_manifold.py`, `uniform_tucker_tensor_train.py`, four `docs/*.md`) and 7 test files; plus parts A and T's 27
files on `k4-wip` not yet on `graded-messages`.

**For sequencing a validator rollout:** every remaining slice through P19 edits the sampling layer, its signatures,
its refusal tables and their pinned messages, and P19 rewrites the two pages that define the signature-comment
convention. The `typ.Any` audit after K7 is the maintainer's own planned pass over exactly the signatures a validator
would annotate. Upstream modules (frames, orthogonalization, T3-SVD, ranks) are untouched by the K arc but are
earmarked for Part 3 G3 cleanups. Nothing may be edited in `t3toolbox/`, `tests/`, `docs/` outside the process
(memory "no direct library edits"; the K orchestrator now stages files by name because this session writes in `dev/`,
KAD 138). Prototypes belong in `dev/validator/`.

### 1b. Decisions a validator plan must respect, or would have to reopen

**A. Forms and containers**

- **A1. "The container is the form."** "For a per-mode object the container is the form: a tuple or a list of `d`
  arrays is ragged; one array is packed. Nothing else is read from the container." (PP §1.1, lines 55-56; maintainer
  2026-11-24.) **No mixing** (a function with a T3 object requires its layer's form and raises naming the converter;
  one without requires one form for all per-mode arguments and returns it) and **no guessing** ("what the container
  cannot determine ... is said by the function's name or by an explicit argument, never inferred", PP §1.1 l. 60-61).
  This supersedes P3's ruling "the type is decided by `kind`" (PP l. 87-90).
- **A2. `form_of` and the one private reader `_form`.** `packing.form_of(value) -> typ.Literal['ragged','packed']`,
  TypeError otherwise (`packing.py:124-148`); `_form` returns `'ragged' | 'packed' | None` and "the callers raise their
  own messages" (`packing.py:151-160`; KAD 88 a: so a user never reads the message of a function they did not call).
  PPN §3b: the one reader exists "so every refusal has one wording and a test can pin it". A 0-d array is packed;
  a generator, scalar, `None`, `PackedVectors` are neither (PP §7 K2).
- **A3. "A check reads a form by kind, never by shape"** (PR §1, l. 63-64, the lesson of the junk-in prototype).
  Shape cannot tell a stack axis from a jet axis or from `W` vs `K`; the library's documented blind spots: an axis
  moved between `W` and `K` on every operand (PPN §2), a forgotten jet shape (`check_vectors` "What a shape cannot
  say", `packing.py:535-539`). The fix is always an explicit argument (`order`, `len_W=`), never inference.
- **A4. The layer is fixed per function.** Each ragged sampling function (`t3_*`, `tv_*`) and each uniform twin
  checks its object's layer through one private reader naming its twin (`sampling_variables._require_layout`,
  `:1837-1854`; KAD 97). The frontend recognises nothing of the backend's batch (it refuses it, PP §4.3) and the
  backend recognises the frontend's `PackedVectors` only by its type's name (`packing.py:184-192`; KAD 134).

**B. Types and annotations**

- **B1. `RaggedOrPacked`, the one named type.** Declared once, `backend/common.py:80`:
  `RaggedOrPacked = typ.TypeVar('RaggedOrPacked', typ.Tuple[NDArray, ...], NDArray)`, with a docstring literal
  (`:81-86`, first sentence colon-free because napoleon reads a colon as `Type : ...`, K2 note §5.3), exported in
  `common.__all__` (`:24`). Name ruled by the maintainer 2026-12-01 ("Changed my mind. Go with RaggedOrPacked"; his
  criterion: "the user of the function needs to be able to look at the type and understand immediately that it is a
  sequential collection of arrays per site ..."; KAD maintainer's instructions, l. 433-450; PP §3.3 l. 426-432).
  Semantics: shared by the co-varying parameters and the return, "the same form in and out; mixed forms are a
  structural error" (G3 parametric rule, PR §1 l. 31-33). The constraint stays `Tuple` although a list is accepted
  at run time (KAD 85 e). A `TypeVar` used once, or on a dataclass field, says nothing, so it is not used there (K2
  note §5.4). It is **not checked at run time** by anything; each function enforces its own mixed-form refusal.
  Three real signatures:
  - `backend/common.py:371-374`: `def xcat(x: RaggedOrPacked, y: RaggedOrPacked) -> RaggedOrPacked:` (also `xappend`
    `:392-395`, `xprepend` `:415-418`);
  - `backend/jets.py:917-926`: `probe_data_metric(order: typ.Tuple[int, ...], r: RaggedOrPacked, block_weight:
    typ.Optional[NDArray], full_weight: typ.Optional[RaggedOrPacked], minibatch_scale:
    typ.Optional[typ.Union[float, NDArray]]) -> RaggedOrPacked`;
  - `backend/jets.py:1484-1488`: `affine_jet(ww: RaggedOrPacked, *directions: RaggedOrPacked) -> RaggedOrPacked`.
- **B2. No alias for a plain union; the exact type written out.** The maintainer, 2026-12-01: "For the union, we can
  spell out the exact type in the function signature. The reader will not need to go searching for the definition"
  (KAD 92; K_BRIEF §5 l. 122-125; memory "spell out types in signatures"). Claude's reading, unchallenged: each site
  writes the type exactly true of its object. Examples: `typ.Union[typ.Sequence[NDArray], NDArray]` for an object
  held in either form; the ragged entries index
  `typ.Sequence[typ.Union[NDArray, numbers.Integral, typ.Sequence]]` (KAD 103 b), kept long by the maintainer: "Long
  is fine" (KAD 109); checkers that take a number say `typ.Union[NDArray, numbers.Number]` (KAD 94). See the engine's
  `sample` (`sampling_variables.py:1889-1895`) and the batch's fields (`backend/fitting.py:147-163`).
- **B3. Scope rule for annotations:** "a slice writes the union on the signatures it writes or changes ... No slice
  edits a signature only to change its annotation" (KAD 92). A validator rollout that rewrites annotations wholesale
  would be a new kind of change, outside that rule.
- **B4. `typ.Any` is a counted debt, and an audit is promised.** The maintainer, 2026-11-25: "at the end of the arc
  ... I would like to do an audit of typ.Any's in the sampling layer and downstream operations, and assess why they
  are there and see if we can make them strict on a case-by-case basis. Sometimes typ.Any may be unavoidable, but
  often it signals a sub-optimal design" (KAD l. 152-163); `sampling_definitions` exempt (l. 164-165). Counts: 492
  in the library at K0 (l. 159-163); 532 at `c0172056`, 305 without the dense reference, 242 of them new in the
  refactor (l. 227-242). Each handover lists the `Any`s it leaves with reasons (K_BRIEF §5 l. 118-128; KAD 77, 79:
  K1 part 5 tightened 16 of 83). Remaining reasons recorded: an object in two forms; duck-typed by design (a user's
  batch, `typ.Union[LeastSquaresBatch, object]` "a `typ.Any` in all but name", K4 note §7.3); a pytree of the
  caller's; predates the slice.
- **B5. Small departures toward precise types are the implementer's** (KAD 34, 43: `block_weight` annotated
  `Optional[Union[NDArray, float]]`, not `Any`).
- **B6. Sphinx renders a constrained `TypeVar` clean under `-W`** (trial and CI, K2 note §5.3; the plan's fallback of
  "a `Union` alias with the contract in the comment", PP §7 K2, was not needed).

**C. Errors and messages**

- **C1. The exception rule of the sampling layer** (KAD 85 c, settling KAD 53 and 78): "a wrong container is a
  `TypeError`; a wrong count, shape, size or dtype a `ValueError`" (also `packing.py:57-59`; PP §4.1 l. 472-474).
  Consequences already built: an `IndexError` leaking from a reader is a bug (KAD 88 b, 91, 100); numbers and numpy
  numeric scalars are accepted as 0-d arrays, an object whose `.shape` is not its array's is a `TypeError` (KAD 89;
  the critic's trap E5); `_uniform_index`'s out-of-range is an `IndexError` on numpy only (`sampling_variables.py:1630`).
- **C2. The shape of a refusal**, from the K3/K4 tables (`k4/prose_edits.md` §0): prefix `<who>: ` naming the function
  or method the user called; the parameter of the function that raises (KAD 97); what it is; "; got <given>" from
  `packing._given` (`one array (packed)`, `a tuple (ragged)`, `a dict`); the fix, named as a call
  (`tuple(index)`, `unpack_vectors(packed, mode_sizes)`, `.unpack()`, `PackedVectors.pack(ww, N=6)`), and only where
  true (KAD 107, 110 b: state the true count or none). A frontend method re-raises a backend refusal with its own
  prefix, same type, `from e` (K4 note D4). **Tests match the words before the first `;`** (`k4/prose_edits.md:21`).
- **C3. The order of checks is specified and tested:** the container before the kind (KAD 133); the count before
  the members (KAD 100); structural checks before packing (KAD 43); a packed batch checked at entry, before any work
  (KAD 131 c); the sizes of `PackedVectors` read first, then the array (prose P4,P5,P1...); `form` before `shape` in
  `check_vectors` (`packing.py:569-571`).
- **C4. Every refusal's exact words are a reviewed design artifact,** written in a table before the code (KAD 97:
  "The exact wording of every refusal is part of the design (a table in the prose file)"; K4's §0 has 40 rows, part
  R's review checked 295 refusal rows, KAD 137). 374 `assertRaisesRegex`/`match=` sites in `tests/` today (static
  count), several of them table-driven over hundreds of rows (`tests/test_ragged_sequences.py`: 905 subtests, KAD 110).
  A validator that generated messages would change pinned words wholesale.

**D. Where checks belong**

- **D1. The two tiers** (TD:318-327, the maintainer 2026-11-16 20:04): "The backend is explicitly looser with
  checking requirements. We make no checking guarantees about backend functions (some functions have them, others
  don't, that's fine). However, we must provide the *tools* to the backend user to do checks themselves ... There is
  no safe mode in the backend. If the user passes a bad input to a backend function, that is on them." He withdrew
  Claude's proposal "that the engine make every structural check so that both users get the same errors". Pinned by
  a test: no backend module imports `t3toolbox.safety`, directly or transitively (`tests/test_import_graph.py:142-157`).
- **D2. "Checkers are checkers, not guarantees: no backend function calls them but
  `LeastSquaresBatch.check`, itself a checker"** (`packing.py:60-62`; each checker's docstring). **Why:** D1, and G1
  (PP §1.2 l. 92-107; PR §1): the widths `N_i` "are the one thing packing destroys that cannot be told apart from
  valid data afterwards (a missing entry looks like a zero pad)", so they can only be checked on the ragged form,
  before packing ("check, pack, sample"); a backend function holding packed data cannot check them. The frontend gets
  the check automatically by carrying the widths (`PackedVectors.mode_sizes`, compared at every uniform method,
  `uniform_tucker_tensor_train.py:330-361`), and so has no public `check_*` methods (PP §4.2; PPN §3c). The ragged
  frontend calls `packing.check_vectors`/`check_index` on every call ("the razor's exception",
  `tucker_tensor_train.py:61-62`, calls at `:3597`, `:3693`, `:3800`, ...). **What the engine checks on every call
  instead** is "what survives packing ... `d`, `N` against the frame's, the sample stack `W`, the stacks `K` and `C`,
  and the shapes of `y` and the weights" (PP §1.2 l. 104-107) plus what it needs to run (D3). Detail in Part 2.
- **D3. O-18: "the engine checks what it needs to run, and nothing more"** (TD:331-340; PART1_PLAN O-18), read by the
  maintainer to include agreement of a stack group across the operands that carry it (LOG.md:928, after P11). The
  stack check is still flagged "A removable check, pending O-18: delete this function, its one call and its test
  class" (`sampling_variables.py:1146-1147`). A validator that adds engine checks beyond that line reopens O-18.
- **D4. One rule, one reader, one place.** "The rule of `y` and the weights is enforced wherever the object is read
  without the engine, by the same reader" (KAD 62); the duplicate statements should end in one place (KAD 64; the
  rule core moved verbatim into `packing._check_against_z`, KAD 85 b; the engine's `_check_y`/`_check_full_weight` and
  `_check_block_weight`/`jets._read_block_weight` remain duplicates for K5, KAD 78). One reader of index members for
  every function that takes an index (`packing._require_index_members`, KAD 96); one reader of the jet shape
  (`contractions._read_order`); of kind and order (`backend/fitting._read_kind_and_order`, K4 note D7).
- **D5. The dense reference must not share the checker.** "An oracle that shared the checker would agree with
  whatever it checks" (KAD 99); pinned by `tests/test_sampling_definitions.py:1492-1504`: `sampling_definitions` may
  use only five names of `common` (`NDArray`, `jax_available`, `get_backend`, `tree_contains_jax`, `tree_to_jax`)
  and the three dense functions. A validator in `common` would be forbidden to it by this test.
- **D6. The razor** (CLAUDE.md): nontrivial, easy-to-get-wrong logic goes in the backend; "logic inseparable from the
  frontend ... the `.validate()` contracts ... stays in the frontend". The backend cannot import the frontend.
- **D7. Structural always, numerical in safe mode** (CLAUDE.md "House philosophy"; `safety.py:8-13`): "consistency /
  well-formedness checks (shapes, ranks, `check_fv_pair`) -- always run, in both modes ... *not* governed by this
  module."

**E. Cost, jit, vmap**

- **E1. Shapes are static, so structural checks run under `jax.jit`, once, at trace time,** and this is relied on:
  `packing.py:61-62` ("Shapes are static, so they also run under `jax.jit`"); `_require_packed` "two static tuples,
  so the check runs under `jax.jit`" (`uniform_tucker_tensor_train.py:342`); `_check_stacks` "about `5d` comparisons
  of short integer tuples per call, at trace time only under `jit`" (`sampling_variables.py:1145-1146`);
  `_require_index_members` "reads shapes and dtypes only, so it runs under `jax.jit`" (`packing.py:405-406`);
  `_uniform_index` reads the dtype only (`sampling_variables.py:1615-1617`). `GroupLengths` is a hashable static that
  keys memoized scan bodies (`contractions.py:506-536`).
- **E2. Validation runs whenever jax rebuilds a pytree,** and must pass jax's abstract values
  (`jax.eval_shape`, `ShapeDtypeStruct`): `PackedVectors.validate` reads the array "by its structure"
  (`hasattr` of `shape`, `ndim`, `dtype`, `uniform_tucker_tensor_train.py:140-141`; KAD 118 e, K4 note D16). Note
  `common.is_ndarray` is False for a `ShapeDtypeStruct` (measured). Placeholder rebuilds skip validation by a **narrow**
  rule (only a bare `object()` or jax's `PytreeLeaf`), `common._rebuilt` (`common.py:577-593`; KAD 127, 131 a).
- **E3. vmap: nice-to-have.** "Vmap is nice-to-have if it works, but not worth bending over backwards to support"
  (KAD 128); the old pytree classes are not repaired for jax 0.4.30 (KAD 129, backlog). The uniform layer does not
  vmap by construction (`docs/batching_and_stacking.md:364-373`); `PackedVectors` over the mode axis "is not
  supported, and not always refused" (`uniform_tucker_tensor_train.py:85-88`).
- **E4. No Python loop over the `d` slices of a packed array in library code, including shape reads** (PP §1.6
  l. 162-169, ruled); K5's program-size gate measures it (PP §6). A validator must read a packed object's shape whole.
- **E5. Traps already met:** any `np.asarray` of a traced value fails under jit (KAD 104: a traced tuple index broke
  three readers); value checks (an index's range) are skipped for jax (`sampling_variables.py:1620`, `:1625`); masks
  must be concrete (`require_concrete_masks`, `:1566`).

**F. Process and texts**

- **F1. "Public docstrings and the table of every refusal (exception and exact message) are written in full and
  reviewed before the code"** (KOH §0 l. 45-46; KAD 28 for K1, 97, 102 for K3; K4's `k4/prose_edits.md`). Lists of
  sites are scans, not hand lists (KAD 68). A library change is built as step scripts that assert each replacement
  once (KOH §0 l. 47-50).
- **F2. Comments are content:** signature columns and ASCII diagrams are part of the contract; a scripted edit of
  comments is reviewed (memory; K_BRIEF §5 l. 116-117; PP §8); prose is not re-flowed incidentally (KAD 33); no
  library text names a slice, a part or a design row (KAD 103 f).

**G. G3: one mathematical operation per function, one return type** (PR §1 l. 26-38; PP §1.4 l. 128-142):
switches are split, indices are data; "a function is split when its computation, or the structural check of its
arguments, depends on the kind" (the second half added because a kind-free function "turns a wrong argument into a
silent misread on a coincidence of sizes"); same operation over two forms is parametric with a constrained `TypeVar`;
the engine and `computed_names` the only exemptions (PP §1.5), the oracle, the batch, `pack_batch` and the geometry
protocol sanctioned generic pieces. Bearing: a validator's own API falls under G3 (no mode or switch argument
choosing what it checks or returns), and a contract that must branch on `kind` is a sign the function should be split.

### 1c. The process for any library addition

The maintainer's rule (2026-11-24; memory "no direct library edits"): additions go through **proposal, critic,
implementation, review, gates**; prototypes and drafts go in `dev/`. As run in the K arc (K_BRIEF §1, §4; KOH §3):
an orchestrator (logging every decision for the maintainer) runs an implementer and a reviewer; **plan phase**:
design note, reviewed in numbered rounds until `SIGN OFF`, then approved (pause for the maintainer on a new public
name, a departure from a ruling, a change of scope, a new principle); **build phase**: public texts and the refusal
table first, step scripts proven on a scratch copy, tests converted first where call forms change, then review by
the reviewer's own experiments, mutants and value witnesses; **gates**: `run_gate.sh` at `-n 2` (suite, module
doctests, quickstart, every page, examples, Sphinx `-W`), the slow tier where optimizer paths change, the
py3.9/numpy-1.x/jax-0.4.30 floor, both CI legs. One heavy run at a time (13 GB).

---

## Part 2. How the sampling layer validates today

### 2.1 The engine, on every call (`sampling_variables.sampling_variables`, `:1885`; checks at `:2088-2139`)

| # | helper (file:line) | checks | exception, words |
|---|---|---|---|
| 1 | `_closure_facts` `:1641-1686` (shared with `computed_names`, so the two cannot diverge) | kind in `_KINDS`; `order` by `contractions._read_order`; entries has `order == ()`; `want` not a `str`; `held` a `HeldVariables`; `frame_form`; a corewise point refuses `variations`; unknown names (with "is zero for the apply kind" reasons); a wanted name's missing argument from the closure | ValueError / TypeError, prefix `sampling_variables: ` |
| 2 | `frame_form` `:1802-1834` | the layout from `type(frame[0])`, the call type from the count (2/4 ragged, 4/6 uniform) | ValueError |
| 3 | ragged only: `_require_ragged_engine_sample` `:1857-1882`; probe `y`/full weight container `:2095-2098`; held per-mode container `:2099-2103`; entries members `packing._require_index_members` `:2104-2105` | container (one array refused, naming `tuple(index)` or `unpack_vectors`, or `.unpack()` for a `PackedVectors`); entries count `d`; members integer, not bool, one `W` exactly | TypeError (container), ValueError |
| 3' | uniform only: entries index `ndim`/`d` `:2106-2109`; `_families` `:1557-1567` (`require_concrete_masks`); `_uniform_index` `:1611-1634` | `d`; masks concrete; index dtype integer, not bool; range (numpy only) | ValueError, IndexError |
| 4 | `_read_setting` `:1078-1119` -> `_read_K` `:1048-1075` | every direction `V`, `H`, `D_dot`, `L_dot` has the prefix `K + C` and its core rank; a held `Jp`'s `K` agrees | ValueError naming the operand |
| 5 | `_check_stacks` `:1122-1202` | `C` exact (tuple equality, "not broadcast compatibility") on every core of every store and `Vc`; directions count `d` and trailing core sizes equal the stores'; each `w[i]` rank `m + len(W) + 1` and `W` exact; ragged `N_i` equal `D[i]`'s; uniform masks' `C`, packed sample's `d` and `N` | ValueError |
| 6 | `_check_y` `:1232-1258`, `_check_full_weight` `:1261-1288` via `_data_space_arrays` `:1205-1229` | probe count `d`; apply/entries one array (TypeError); shape = `z`'s exactly, size 1 allowed only on `C` (`y`) or `W` and `C` (full weight); one pattern of size-1 axes across modes (names `np.broadcast_to`) | ValueError |
| 7 | `_check_block_weight` `:1291-1309` | not a tuple/list; exactly the block shape `(d,)+F` / `F` / `()` | TypeError / ValueError |
| 8 | `_check_held` `:1414-1418` -> `_check_form` `:1373-1394` against `_expected` `:1351-1363` | every held variable's form and shapes against the shape table | ValueError (TypeError for an indexed variable given as one array on ragged) |
| 9 | every `jet_contract` call (15 for `z`, 57 for `f, g`, measured) `contractions.py:857-874` | `lens` a `GroupLengths`; `over_orders`; `order` read, `len(order) == lens.P`; operand count; **each operand's ndim exactly** that of its term under `lens`; jet sizes >= 1 | TypeError / ValueError naming the operand and term |

Then dtype is chosen over the counted inputs, inputs are cast once and (uniform) masked once, and the rows run.

**What the engine deliberately does not check** (its docstring `:1918-1931`): "the jet sizes of the sample beyond their
count, nor the widths of a packed sample (the checkers of `packing` do, on the ragged form), nor anything
numerical: four inconsistent stores give a wrong answer, with no error." Not checked either: the padding (G2, liberal
in), values of held variables ("shapes checked, values trusted", `:1910`), a jax index's range.

### 2.2 The other checking surfaces

- **Typed faces** (`t3_probe`, `ut3_probe`, ...): `_require_layout` naming the twin (A4), then one engine call.
- **Packers/unpackers** (`packing.py:204-480`): their input's own form and agreement across modes, `N >= max(N_i)`,
  integer `N`, `len_P`; never a target's widths.
- **The checkers** (`packing.py:524-867`): `check_vectors`, `check_index`, `check_{probe,apply,entries}_data`,
  `check_{probe,apply,entries}_full_weight`, on the ragged form, against plain arguments (`shape`, `order`,
  `stack_shape`), the data against an already-checked sample ("check it first"); one rule core `_check_against_z`
  (`:870-936`) shared with the batch's `check` and the oracle's own sums. No public checker for a block weight (PP
  §12.3: the engine, the metrics and `check` check its exact shape), nor for `z`, `r`, `c`.
- **`LeastSquaresBatch`** (`backend/fitting.py:95-181`): construction checks only the static fields (kind, order,
  via `_read_kind_and_order` `:71-92`), so they are safe when jax rebuilds it; `.check(shape, stack_shape)`
  (`:228-283`) composes the packing checkers plus the block weight; "A checker: the oracle's `query` does not call
  it; the frontend does, where a batch enters" (`:242-243`).
- **Metrics** (`jets.probe_data_metric` etc.): their own structural checks; the block weight exact; mixed forms a
  TypeError.
- **`data_preparation`**: "`check_coordinate_scales` checks the form of the scales; the functions that take them do
  not" (`data_preparation.py:23-24`); its wrong-container `ValueError` is a known exception to C1, for K6 (K4 note O7).
- **The frontend**: dataclass `validate()` in `__post_init__` (`TuckerTensorTrain.validate`,
  `tucker_tensor_train.py:891-946`: counts, ranks agree, stack shapes agree; ValueError); `PackedVectors`
  (`uniform_tucker_tensor_train.py:123-160`); uniform methods `_require_packed` / `_require_index_array` /
  `_require_no_edge` (`:330-400`); the frontend batch validates its members at construction; `prepare_batch` checks
  type, kind, order, mode sizes and `N` at entry.

### 2.3 `contract`, `jet_contract`, `GroupLengths`: what is verified and what is not

`contractions.contract(subscripts, *operands, **len_G)` (`:368-435`):

- **Verified:** the string's syntax (`_parse_grouped_subscripts` `:145-174`: explicit `->`, no `...`, ascii terms,
  no repeated symbol in a term, every output symbol in some input); the number of terms equals the number of
  operands (`:333-335`); the `len_<G>` keyword names (`TypeError`) and integer values; **the ranks**:
  `_solve_group_lengths` (`:207-320`) solves one exact linear equation per term (sum of the term's group lengths
  = operand ndim minus its single letters) plus one per supplied `len_G`, by exact RREF over `Fraction`; inconsistent
  or non-integer or negative solutions raise ("check the operand order against the terms"); groups that always travel
  together (`_co_travel_runs` `:177-204`) need only their total.
- **When `len_W=` (etc.) is needed:** when the ndims cannot pin a split that the output observes, e.g.
  `contract('WCo,WCa->Cao', ...)` (`:412-418`): `W` and `C` travel together in the inputs but the output separates
  them. "Decided from the subscripts alone, so a call site either always needs it or never does" (`:342-346`).
- **Not verified:** sizes. "Mismatched sizes for the same group axis raise, except that a size-1 axis broadcasts
  (standard einsum semantics on both backends)" (`:385-387`): size checking is einsum's own, with silent broadcasting
  of 1s, which is why the engine's `_check_stacks` exists ("a size-1 axis ... would broadcast in a contraction and
  give a wrong answer with no error", `sampling_variables.py:1133-1137`). Nor dtype, nor container (operands need
  `.ndim`).
- **Caching:** `_expanded_subscripts` is `lru_cache`d on `(subscripts, ndims, sorted lens)` (`:323-365`); the numpy
  pairwise path on the grouped string (`:87-105`). Per call after the first: a key build, one dict lookup,
  `tree_contains_jax`, `get_backend`, the einsum.

`jet_contract(subscripts, *operands, lens, order, over_orders)` (`:740-977`) takes the **whole** `GroupLengths`
record so that "every group of the string is pinned by it, so an operand with a stray or a missing axis raises
rather than being read as a longer stack" (`:784-786`): an exact per-operand rank check (`:870-874`), plus jet sizes
>= 1. Still no size check of the group axes.

`GroupLengths(P, W, K, C)` (`:506-536`): a frozen dataclass of nonnegative Python ints, validated in `__post_init__`,
hashable, a jax static. Built once per engine call from the setting (`sampling_variables.py:2176-2177`).

### 2.4 What the engine already holds in structured form (reuse rather than re-derive)

- **`_Setting`** (`sampling_variables.py:1027-1040`): `d`, `order`, `box` (`F`), `F_in` (per-mode jet sizes), `W`,
  `C`, `sizes` (`rL`, `rR` len `d+1`; `nD`, `nU`, `N` len `d`), `K`, `with_K`, `kind`, `keep_W`, `masks`. Read once
  per call from the frame, the sample and the order.
- **The shape table** `_SHAPES` (`:781-824`) and `_KIND_SHAPES` (`:825`): per variable, (index `site|bond|mode|one`,
  jets `F|leaf|none`, size key); `_shape`/`_expected` (`:1318-1363`) turn it into the exact shapes of every variable,
  ragged or uniform. This is already a declarative shape-contract table, used to check held variables.
- **`GroupLengths`** (the axis counts of `P`, `W`, `K`, `C`), and the grouped strings at every `jet_contract` call
  site, literal by house rule (`implementation/LOG.md:836-838`, P10: "literals at call sites are the house rule"; a test scans them).
- **Form readers:** `packing._form`/`form_of`, `frame_form`, `frame_shape` (`:1689-1710`), `frame_stack_shape`
  (`:1713-1735`); `_given` for messages.
- **Mask specs:** `_UNIFORM_MASKS`, `_SIZE_MASKS` (`:1537-1553`): which family masks each axis of each input.
- **The frontend:** `PackedVectors.mode_sizes`, `UniformTuckerTensorTrain.shape`/`N`, the batch's `kind`/`order`.

---

## Part 3. Engineering constraints on a validator

### 3a. jax tracing

- **jit:** shapes are Python ints on tracers (measured: a `DynamicJaxprTracer` passes `is_ndarray`, its shape is a
  tuple of `int`), so a shape check runs once, at trace, and costs nothing per compiled call. The library relies on
  this (E1). Value checks cannot branch on tracers; any `np.asarray`/`bool()` of a traced value raises (E5).
- **vmap:** the library never calls `jax.vmap` itself (only comments and docs mention it); users may. Inside, a
  function sees per-example arrays with the mapped axis hidden (measured: a `(5,3,4)` input arrives as a
  `BatchTracer` of shape `(3,4)`). So contracts written with variable-length groups (`C` "zero or more axes") survive
  a vmap over `C`; a contract with fixed rank does not. Pytree classes are rebuilt from placeholders on jax 0.4.30's
  every vmap, which a validating constructor must tolerate (E2). Ruling: vmap is nice-to-have (E3).
- **scan/map:** `xscan`/`xmap` (`common.py:324-347`) are a Python loop over tuples (ragged), a Python loop over the
  leading axis (uniform numpy, `numpy_scan` `:188-217`), or `jax.lax.scan` (uniform jax; `jax_map` is a scan with a
  cached adapter, `:297-321`). Bodies are per-site: the engine's step functions are "written for ONE site's arrays ...
  no loop over the sites, no mask, no slicing of a bond" (`sampling_steps.py:5-13`); other bodies are private
  `_..._step` functions (`tt_operations.py:191`, `ut3_svd.py:404`, `padded_frames.py:647-695`, ...). Inside a body the
  site axis `d` is gone, and a body runs `d` times per sweep eagerly but traces once under `lax.scan`. Bodies must be
  module-level and closure-free (`docs/contributor/scan_body_principles.md`; `backend/optimizers.py:1337-1349`:
  `lax.while_loop` caches on body identity, so a closed-over changing value goes stale silently). A validator call
  inside a body must not close over per-call values.
- **`safety.checks_active` under tracing** (`safety.py:207-216`): True iff safe mode **and** not tracing;
  `is_tracing` (`:195-204`) = any argument is a tracer, or the jit probe (`_inside_jax_trace`, `:170-192`: one eager
  jax add on a committed array, a tracer iff jit-tracing). Why: numerical checks need `bool(...)` of a computed value,
  impossible on a tracer ("you cannot branch on a tracer, and jit is for performance, which is unsafe by
  definition", `:34-36`). Shape checks need no such gate: they run under any trace.

### 3b. The safety mode

API (`safety.py:72-87`): `SafetyTolerances`, `safe(...)`/`unsafe()` context managers, `set_default_safety`,
`current_safety`, `effective_rtol(*inputs)` (`None` in unsafe), `comparison_rtol`, `is_tracing`, `checks_active`,
`require(condition, message)` (ValueError), `frames_equal`, `frames_equal_or_skip`. It gates **numerical
preconditions only** (same frame, orthogonal frame, gauged variations, tied factors), at frontend check sites.
A structural validator **should not be gated by it**, for three reasons: the house rule (D7: structural always
errors, both modes; `safety.py:8-9`); the import pin (no backend module may import `safety`, D1); and cost: the gate
is dearer than the check (3c: `checks_active` ~27 us per call, a hand-written structural check of three operands
~1 us). If an off switch for structural checks were ever wanted, it would be a new principle (the masking-skip option
of Part 2 is the nearest precedent, and it is numerical).

### 3c. Hot paths and the measured yardstick

`dev/validator/experiments/d_contract_overhead.py` (output: `d_contract_overhead_output.txt` beside it), eager numpy
2.4.6, jax 0.10.2 installed, tiny arrays, min over repeats, two runs (another session's test run held the machine at load 5 to 7: read ratios, not absolutes):

| call | us/call (run 1 / run 2) |
|---|---|
| `np.einsum('ab,bc->ac')` | 3.5 / 3.2 |
| `np.einsum` of the expanded `C` string | 4.3 / 4.1 |
| `contract('Cab,Cbc->Cac')` | 11.3 / 10.8 (about 7 us over its einsum) |
| `np.einsum`, 3 operands, pairwise path | 47.3 / 47.9 |
| `contract('Cab,Cbc,WCa->WCc')` | 62.9 / 62.8 (about 15 us over its einsum) |
| `jet_contract`, `order=()` | 25.0 / 26.3 (about 14 us over `contract`) |
| hand-written structural check, 3 operands, exact tuples | 0.7 / 0.6 |
| the same, groups solved from the shapes | 1.1 / 0.9 |
| `safety.checks_active(3 operands)` | 30.8 / 26.5 (`_inside_jax_trace` alone 27.2) |
| `packing.check_vectors(ww, (), shape)`, `d = 3` | 8.8 / 8.7 |
| one engine call, probe `z`, `d = 3` | 1,577 / 1,453 (15 `jet_contract` calls) |
| one engine call, probe `f, g` | 5,520 (57 `jet_contract` calls) |
| frontend `x.probe(ww)` | 1,440 |

Under cProfile, the engine's structural checks (`_closure_facts` 3.4%, `_read_setting` 2.3%, `_check_stacks` 1.6%)
are about 7% of an engine call; `jet_contract` + `contract` + `einsum` dominate.

Where per-call overhead matters, eager only (under `use_jit=True` all of it is trace-time): the inner CG loop
(`backend/optimizers.py:1359-1395`, one `lm.hvp(d)` per iteration -> an oracle query -> an engine call with dozens of
`jet_contract` calls); each engine call's `jet_contract`/`contract` calls; eager scan bodies (`d` per sweep); per-mode
Python loops on the ragged layer. **Yardstick:** a ~1 us check at a public entry is under 0.1% of an engine call; the
same check inside `contract` would add about 10 to 15% to `contract`'s own overhead, 57 times per gradient query;
inside an eager step body, `d` times per sweep. A design that parses its contract strings per call would cost like
`contract`'s uncached path; `contract`'s `lru_cache` keyed on `(string, ndims, lens)` is the precedent to copy.

### 3d. The three surfaces, and the razor

1. **Frontend classes and methods** (OO): frozen dataclasses validate structure in `__post_init__`, always, and on
   every jax rebuild (`_rebuilt` for placeholders, new classes only). Methods check what only they can (container,
   mode sizes) and leave the rest to the engine ("No check twice, none missing", K4 note §3.2). Messages name the
   method; backend refusals are re-raised with the method's prefix (C2).
2. **Backend public functions on raw `.data`**: no checking guarantees (D1); some check (the engine on every call;
   packers; metrics; typed faces' layer check); the checkers exist as tools for backend users (D2).
3. **Internal helpers**: one private reader per rule (`_form`, `_require_index_members`, `_check_against_z`,
   `_read_order`, `_read_kind_and_order`, `_read_block_weight`), whose callers own the message; per-site step
   functions with no checks beyond `jet_contract`'s rank check.

**What the razor implies:** the validator's *machinery* (parsing a contract string, solving groups, comparing
shapes, building a message) is nontrivial and needed by backend users on raw data, so it is backend; the *calls*
that validate a frontend class stay in the frontend (D6). Placement is pinned by `tests/test_import_graph.py`: the
backend graph is acyclic (`:116-119`); `backend/optimizers.py` imports exactly `common`, `regularization`, `corewise`
(`:125-127`); `jets`, `packing`, `data_preparation` have exact import sets (`:167-176`); padded-frame modules have
allow-lists (`:129-140`). So a new module is an edit of those pins; `backend/common.py` is in every set. The backend
may not import the frontend (so a frontend type is recognised by name, A4) nor `safety` (D1). The dense reference may
not use it at all (D5).

### 3e. Versions and dependencies

`pyproject.toml`: `requires-python = ">=3.9"` (classifiers 3.9 to 3.13); **the only runtime dependency is
`numpy>=1.22`**; jax is an optional extra (`jax>=0.4.30`), and numpy-only is "a fully supported configuration"
(`common.py:67-74`; `tests/test_jax_absent.py`; `jax_or_warn`). CI (`.github/workflows/tests.yaml:2-4`, `:30-38`):
py3.9 + `numpy<2` + `jax==0.4.30` (the floor leg), and py3.11 + `numpy>=2` + latest jax; the examples job adds optax
and scipy, which are not library dependencies. Locally: `t3toolbox` env py3.11.15 / numpy 2.4.6 / jax 0.10.2;
`tttt` py3.9.19 / numpy 1.22.4 / jax 0.4.30. Neither has `jaxtyping`, `beartype` or `typeguard` installed. Python
3.9 rules out, without `typing_extensions` (not a dependency), `X | Y` in evaluated annotations, `ParamSpec`,
`TypeVarTuple`/variadic generics, and `dataclass(kw_only=True)` (PP §2.4). So a third-party checker would be the
library's first dependency beyond numpy, would have to support numpy-only installs and the 3.9 floor, and would be
the maintainer's call; an in-house, dependency-free validator fits every existing constraint. numpy-version traps
exist for message tests (an uneven nested list reads differently below numpy 1.24, KAD 113-114).

### 3f. The documentation pipeline

The API reference is `sphinx-autoapi` (`docs/conf.py:21-66`). Because autoapi regenerates signatures from the AST
(comments lost), the templates call the house filter **`verbatim_signature`** (`docs/conf.py:71-123`), which copies
each function's source lines from the `def` line to the line before the first body statement, "comments, alignment
and all", into a literal block. `docs/reading_signatures.md:1-8`: "The comment is not decoration -- it is the type
annotation the language cannot express. The API reference renders each function's verbatim source signature
(comments included) for exactly this reason." Consequences for moving contracts into code:

- a `validate(...)` call in the body (after the docstring) is **not rendered**; only the signature block is;
- a contract placed **in an annotation** would render verbatim in that block, and also through
  `autodoc_typehints = 'description'` (`conf.py:36`) in the parameter fields;
- decorators are not part of the rendered block (it starts at `node.lineno`, the `def` line);
- Sphinx is not nitpicky, so a broken cross-reference renders silently under `-W` (KAD 105, 136); napoleon misreads a
  colon in the first line of an attribute docstring (K2 note §5.3); a constrained `TypeVar` builds clean (B6);
- every docstring example is a CI doctest on both numpy generations; doctests of refusals use
  `+IGNORE_EXCEPTION_DETAIL`, so they pin the exception **type** but not the words; the words are pinned by tests (C2).

### 3g. Test infrastructure that a rollout meets

Refusal words pinned by 374 regex assertion sites and table-driven tests (C4); scan tests of every grouped-string
literal with count floors (`tests/test_contractions_interpreter.py:551`, `test_contractions_sharding.py:102`, `:136`,
lowered in K0, KAD 8, 18; a call-site floor `> 90` flagged for K5); the import-graph pins (3d); the reference's
independence guard (D5); a coverage meta-test of junk-in for every public uniform sampling function, coming in K7.

---

## Part 4. The constraints that most shape a validator

1. **Timing.** Every remaining slice (K5, K6, K7, `from_t3`, P17, P19) rewrites sampling-layer signatures, checks and
   pinned messages, P19 rewrites the signature-convention pages, and the `typ.Any` audit after K7 is the maintainer's
   own pass over the same signatures. A library rollout fits after the K arc and alongside or after that audit;
   prototyping in `dev/validator/` fits now.
2. **Structural, always, cheap, static.** Not gated by `safety` (house rule, an import pin, and the gate costs ~27 us
   against ~1 us for the check). Read only `.shape`/`.ndim`/`.dtype`, accept tracers and `ShapeDtypeStruct`, never
   convert values; then it runs under jit at trace time for free.
3. **Placement.** Machinery in the backend (`common.py` avoids every import pin; a new module edits them); never in
   `sampling_definitions`; frontend `validate()` calls stay frontend; no import of the frontend or `safety`.
4. **Do not reopen the tier rulings by accident.** "No checking guarantees" for backend functions (TD:318-327) and
   O-18 ("the engine checks what it needs to run, and nothing more") stand; a `validate(...)` at the top of many
   backend functions is a change of policy for the maintainer to rule on, not a mechanical addition.
5. **Respect the decided vocabulary and errors:** the container is the form (`_form`/`form_of`), forms read by kind
   never by shape, `RaggedOrPacked` the one named type, unions written out, the TypeError/ValueError rule, messages
   that name the caller, the parameter and the fix, the specified order of checks, and one reader per rule. Generated
   messages would change hundreds of pinned words: a migration cost and a decision.
6. **Group-variable contracts, not fixed ranks.** The signature grammar (`F+W+[K]+C+(Ni,)`, `len=d, elm_shape=...`)
   and `contract`'s grouped strings already express "zero or more axes"; that is what survives `vmap` and per-site
   scan bodies, and what `GroupLengths`/`_Setting` already solve. What shapes cannot decide (`W` vs `K`, a forgotten
   `order`) must stay explicit arguments (no guessing). Sizes, not only ranks, are the gap `contract` leaves (size-1
   broadcasting), and the one `_check_stacks` fills by hand.
7. **Hot paths:** a per-call cost at public entries is negligible; inside `contract`/`jet_contract` or eager scan
   bodies it is multiplied by tens per query and by `d` per sweep. Cache parses on `(string, ndims)` as `contract`
   does.
8. **Docs:** a contract moved from a comment into a body call disappears from the rendered reference; one moved into
   an annotation renders twice (signature block and parameter field).
