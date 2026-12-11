# Survey 16: the packing plan (slices K0 to K7)

Surveyed 2026-12-05. Assigned: `dev/graded_messages/PACKING_PLAN.md`, `PACKING_PLAN_NOTES.md`,
`reviews/packing_plan/` (8 files), `implementation/K_BRIEF.md`. All read in full. Paths below are relative to
`dev/graded_messages/` unless they start with `dev/`, `docs/` or `t3toolbox/`. "Plan" = `PACKING_PLAN.md`
(revision 5); "notes" = `PACKING_PLAN_NOTES.md`; "r1" to "r4" = the critic's `REVIEW_r1.md` to `REVIEW_r4.md`.

Beyond my set I checked only `git log` and a few names in the code, to state what was built. Where I quote
`K_ARC_DECISIONS.md` (another agent's document), I say so.

---

## 1. Inventory

| Path | What it is | Dates | Status | Disposition |
|---|---|---|---|---|
| `PACKING_PLAN.md` | Specification of the packing sub-arc K0 to K7, revision 5, with its decision lists (§11 to §14) | 2026-11-24 to 25; post-sign-off additions 2026-12-01 and 2026-12-03 | REFERENCE for the design (but the status line "Nothing here is built" is stale, and some build-time decisions changed details: §7 below). LIVE for §9 and §10 (the remaining work) | FOLD (design into the design document; §9 and §10 into the plan of remaining work) |
| `PACKING_PLAN_NOTES.md` | The planning session's rulings in order; §7 to §9 hold the maintainer's review in his words | 2026-11-24 to 25 | RECORD. §1 to §5 are partly superseded by §6 to §9 and by the plan | FOLD (his quotations go into the decisions record), then ARCHIVE |
| `reviews/packing_plan/REVIEW_r1.md` | Critic round 1 on draft r1: NOT YET, 3 blocking, 10 should-fix, 11 minor, 4 challenges, experiments E1 to E6 | 2026-11-24 | RECORD | ARCHIVE |
| `reviews/packing_plan/RESPONSE_r1.md` | The writer's answer to round 1, item by item | 2026-11-24 | RECORD | ARCHIVE |
| `reviews/packing_plan/REVIEW_r2.md` | Critic round 2 on revision 2: SIGN OFF if N1 is taken; N1 to N10; E7 | 2026-11-24 | RECORD | ARCHIVE |
| `reviews/packing_plan/RESPONSE_r2.md` | The writer's answer to round 2 | 2026-11-25 | RECORD | ARCHIVE |
| `reviews/packing_plan/REVIEW_r3.md` | Critic round 3 on revision 4 (after the maintainer's rulings): NOT YET, seams S1 to S6, M1 to M6, E8 | 2026-11-25 | RECORD | ARCHIVE |
| `reviews/packing_plan/RESPONSE_r3.md` | The writer's answer to round 3 | 2026-11-25 | RECORD | ARCHIVE |
| `reviews/packing_plan/REVIEW_r4.md` | Critic round 4, on the diff to revision 5: SIGN OFF, with three notes for the builders | 2026-11-25 | RECORD | ARCHIVE |
| `reviews/packing_plan/DIFF_rev4_to_rev5.txt` | Text diff of the plan, revision 4 to 5 (183 lines) | 2026-11-25 | DATA | ARCHIVE |
| `implementation/K_BRIEF.md` | The brief for the K arc's orchestrator, implementers and reviewers: process, rules, traps | 2026-11-25; edited to 2026-12-04 | REFERENCE (the arc is done, but its process and its rules on `typ.Any`, unions, the machine and the docs gate presumably carry over to the remaining slices) | FOLD (process rules and traps into a process document) |

The critic's experiment scripts (E1 to E8) were in a `/tmp` scratch folder, not in the repository (r1 §1, r3 §1).
`K_BRIEF.md` §3 points to `packing_audit/critic_experiments/` as model experiments; that folder is outside my set.

---

## 2. What was done

**The planning (2026-11-24 to 25).** Source: notes, plan header, the review files, `git log`.

- **2026-11-23/24, before my set:** the packing investigation (`PACKING_INVESTIGATION.md`) and its consolidated
  decisions (`PACKING_REFACTOR.md`).
- **2026-11-24, the planning session** (notes §1 to §5). The maintainer and Claude turned `PACKING_REFACTOR.md` into
  rulings. These include the weights redesign (notes §3d), `PackedVectors` (§3c), `backend/packing.py` (§3b) and a
  first slice table (§3f). The process (notes §3f, end; §5): Claude writes the plan; one Opus critic at extra-high
  effort reviews it; then the maintainer and Claude review it together. Budget accepted: two or three critic rounds,
  about 1 to 2M tokens, plus one Sonnet agent for the measurements (`packing_audit/K_MEASUREMENTS.md`).
- **Draft r1, then round 1 (2026-11-24, NOT YET).** Measured at commit `3375d213`. The critic ran E1 to E6 and found
  three blocking problems:
  1. **The slice order.** With the backend slice before the frontend slice, every uniform frontend sampling method
     would turn red, because the frontend never packed: the twins did.
  2. **The packed batch had no type.** A `PackedVectors` placed inside the backend batch broke it: E5 got
     `n_measurements` 5 for a true 10, because numpy read the wrapper's `.shape`.
  3. **The kind-free `data_metric` could not check a block weight.** E3b: a per-slot vector at `d = J+1`, which is
     T3Polynomial's case, would be silently misread as a per-mode weight.

  Should-fix findings included: E4 (`inf` in the padding, as `1/abs(y)` writes on packed data, gives `f = nan`); the
  division helpers giving `0/0` on packed data (E3a); the `.shape` name collision; the typed faces not fixing their
  layer (E6); K0's gate and its orphan scan (the `_BATCH_FIELDS` miss); the program-size gate's measure (E2c).
  Challenges C1 to C4: split the metric; let `W` be 1 on the full weight; make the probe helpers ragged only; mask
  data by selection. The response accepted everything except C2, which went to the maintainer, and finding 19's
  "drop `entries_data_block_norms`". This gave revision 2.
- **Round 2 (2026-11-24, SIGN OFF on condition).** N1: the public metric still broadcast a mode axis of 1, which
  notes §3d had removed. N2 to N10 were minor. E7: selection against product masking showed equal values, signed
  zeros only, and removed E4's `nan`. Answered in revision 3 (`RESPONSE_r2.md`, 2026-11-25).
- **The maintainer's review (2026-11-25, notes §7).** He ruled on the seven items of the plan's §13 and on two batch
  questions (B1, B2), and accepted §12. Revision 4 carried the rulings.
- **Round 3 (2026-11-25, NOT YET).** The rulings were sound; their seams S1 to S6 were unspecified:
  1. consumers outside `backend/fitting.py` of what left the oracle; the display would lose its table labels
     silently (E8b);
  2. a validation or drawn batch of a different kind or order;
  3. the public metric breaking the "size 1 only on stack axes" principle;
  4. per-mode size-1 patterns that cannot be packed (E8a);
  5. the seam between two batch classes with one name;
  6. the oracle's construction checks.

  Revision 5 specified all six (`RESPONSE_r3.md`, `DIFF_rev4_to_rev5.txt`).
- **Round 4 (2026-11-25, SIGN OFF)** on the diff, with three notes for the builders (§5 item 26). All three are
  absorbed into revision 5's final text: plan §2.2 line 224, §3.1 lines 359 to 361, §4.3 lines 514 and 559, K4 lines
  808 to 811, and §5's row at line 608.
- **The maintainer's sign-off (2026-11-25, notes §9):** "The decisions in 14 look fine, including the naming collision
  with LeastSquaresBatch. I sign off on the design." The plan was committed as `1eda7fc8` (2026-11-25). A dated note
  went into `TARGET_DECISIONS.md` ("The packing sub-arc: the rulings of 2026-11-24 and 2026-11-25").
- **Review history in short:** four rounds over five revisions in about two days. What mattered: the slice order
  (K4 frontend before K5 backend); the batch design (it ended in design F); the metric split; masking by selection;
  `mode_sizes`; the "modes agree" rule; and the `Oracle` protocol's changed contracts.

**The build (2026-11-25 to 2026-12-05).** From `git log`; the slice records are other agents' documents.

| Slice | Library commit | Date | Commit subject |
|---|---|---|---|
| K0 | `282b46a9` | 2026-11-25 | the old sampling kernels deleted |
| K1 | `6229d101` | 2026-12-01 | the two weights |
| K2 | `8771fe33` | 2026-12-01 | `backend/packing.py` |
| K3 | `13439805` | 2026-12-02 | the ragged layer takes sequences only |
| K4 | `614676f9` | 2026-12-03 | the frontend takes one form per layer; `PackedVectors` |
| K5 | `9bf45937` | 2026-12-04 | the uniform backend takes packed only |
| K6 | `e2dbba9b` | 2026-12-04 | the remaining helpers, kind-first and ragged only |
| K7 | `37415450` | 2026-12-05 | the guards against junk in the padding; the local model's same-frame guard reads the real slots |

- **The end of the arc:** K7's CI was green on both legs (`3f5c8783`; `K_ARC_DECISIONS.md` 188: "The packing sub-arc,
  slices K0 to K7, is complete"; the arc paused at the maintainer's word).
- **The K arc's start:** `5848e687` (2026-11-25), which wrote the agents' brief, the decision log and the log entry.
- **Edits to the plan after sign-off:**
  - `6229d101` (2026-12-01): the `RaggedOrPacked` rename note, §3.3;
  - `f7520d38` (committed 2026-12-04, content dated 2026-12-03): §9's seed-route slice, the move of the `typ.Any`
    audit, and P19's signature pages.
- **Edits to `K_BRIEF.md`:**
  - `6229d101`;
  - `1b68ae36` (2026-12-01, no union alias);
  - `f7520d38` (the `typ.Any` audit moved);
  - `f5066f60` (2026-12-04, the other sessions in the working tree);
  - `48c47887`.
- **Test counts:** my documents give only the reference before the arc: M5's gate, "suite 1,979 passed, every doc
  step green, Sphinx with no warning" (`K_BRIEF.md` §5).

---

## 3. The design as it stands

This is the plan's revision 5, with the maintainer's later renames. Where the built code is known to differ, §7
says so.

### 3.1 Vocabulary

- **Layers.** *Ragged*: tuples of differently shaped arrays. *Uniform*: one padded "supercore" array plus boolean
  masks.
- **Form.** For a per-mode object, the container is the form:
  - a tuple or list of `d` arrays is **ragged**;
  - one array with the mode axis leading is **packed**.
- **Per-mode object.** Anything with one entry per mode `i = 0..d-1`:
  - the probe and apply **sample** (input jets `ww`);
  - the **entries index**;
  - the probe kind's objects "of the type of `z`": `z`, `y`, `full_weight`, `r`, `Jp`, `c`;
  - the scales of `unscale_coordinates`.

  Apply and entries data have no mode axis: one array, the same on both layers, with no forms. The directions
  (`variations`, `core_directions`), the centers `Vc` and the held variables are *per-site* objects in the frame's
  own layer.
- **Mode sizes and widths.**
  - `N_i` is the real size of mode `i`.
  - `N >= max(N_i)` is the packed width.
  - The **edge** is the last axis (size `N_i`), the only one that is padded.
  - **Padding** is the slots beyond `N_i`.
- **Jet axes.** `F = tuple(n+1 for n in order)` are the output jet slots. `F_in` are the input jet sizes, which may
  differ by mode in a sample. `order` is the jet shape.
- **Stacks**, in frame-inner order `W + K + C`:
  - `W`: the samples;
  - `K`: the tangent stack;
  - `C`: the base points.
- **Kind.** `probe`, `apply` or `entries`, the three sampling operations.
- **Types of the data space.** Data `y` and `c` are of type `Y`. Residuals `r` and `Jp` are of type `Y*`. The metric
  maps `M: Y* -> Y`.
- **Block.** One per mode and jet slot (probe), per jet slot (apply), or one (entries). The measurement space is a
  direct sum of blocks.
- **The engine.** `sampling_variables`, the one function behind all sampling. A **typed face** is a public sampling
  function that is one engine call with `kind`, the call type, the layer and `want` fixed. A **twin** is the uniform
  counterpart of a ragged function (`ut3_*`, `utv_*`). A **held variable** is a value passed in that replaces its own
  computation in the engine.
- **The mirror.** The old behaviour in which a function returned its input's form. It has been removed.
- **Junk:** anything in the padding. **Canonical:** zero padding.
- **G1, G2, G3:** the investigation's library-wide principles (widths; "liberal in, canonical out"; one operation per
  function). They are stated below.

### 3.2 The principles (plan §1)

- **The definition and two principles** (plan §1.1; the maintainer, 2026-11-24):
  - The container is the form, and nothing else is read from it.
  - **No mixing.** A function with a T3 object (point, frame, tangent) requires its object's layer's form and raises
    on the other, naming the converter. A function without an object requires all its per-mode arguments in one
    form and returns that form.
  - **No guessing.** What the container cannot say (the kind; where the jet axes sit) is said by the function's name
    or an explicit argument.
  - This supersedes P3's ruling "the type is decided by `kind`, never by the type of the object".
- **The forms table** (plan §1.1):
  - ragged `ww` has `len=d`, `elm_shape=F_in_i+W+(Ni,)`; packed is `(d,)+F_in+W+(N,)`, jet axes zero-filled to the
    largest `F_in_i`, the edge zero-padded;
  - the entries index is ragged `len=d`, `elm_shape=W`, int; packed `(d,)+W`;
  - a probe `z`-type object is ragged `len=d`, `elm_shape=F+W+[K]+C+(Ni,)`; packed `(d,)+F+W+[K]+C+(N,)`.
- **What packing loses** (plan §1.1):
  - the widths `N_i`;
  - for samples, the per-mode jet sizes. So the **equivalence contract** is
    `unpack(op_uniform(pack(v))) == op_ragged(v)` *up to zero coefficients on the jet axes of the leaves* (`xi`,
    `xi_dot`, `xi_U_dot`, the `'w'` echo): equal as polynomials.
- **G1, widths** (plan §1.2).
  - Data whose widths differ from the target's mode sizes are a user's bug, never a request to pad.
  - The frontend carries the widths (`PackedVectors`) and checks them automatically.
  - The backend gives checkers on the ragged form (the workflow is check, pack, sample).
  - On the packed form the engine checks `d`, `N`, `W`, `K`, `C`, and the shapes of `y` and the weights. It checks
    jet sizes only to the extent that every jet axis has at least one slot.
- **G2, liberal in, canonical out** (plan §1.3).
  - Scope (ruled): **sampling and what is downstream of it**.
  - Input padding is junk; output padding is exactly zero.
  - The functions that hold the masks neutralize junk: the engine, the twins, the oracle on a uniform frame,
    `ut3_unscale_coordinates`.
  - The engine masks **every input by selection**, `where(mask, x, 0)`: the cores, the directions, the sample, the
    data, the held variables.
  - The **user contract**: the padding of *data* may hold anything (`inf` and `nan` included); the padding of
    *cores* must be finite, because the rest of the uniform library masks by product.
  - Raw mask-free functions (`probe_data_metric`, `affine_jet`) state zero padding in and keep zero padding.
  - Every packer returns a canonical object.
- **G3, one mathematical operation per function, one return type** (plan §1.4).
  - A *switch* (an argument choosing the operation or the output type) is split into functions. An *index*
    (choosing one of a family of like terms) is data.
  - **The criterion for a `kind` argument:** split a function when its computation, *or the structural check of its
    arguments*, depends on the kind.
  - The same operation over both forms is **parametric**: one function, annotated with a constrained `TypeVar`.
    Mixed forms are a structural error.
  - The shape of a split, where only axis placement differs: one private array-level core taking the offset of the
    leading axes. The apply function calls it at offset 0; the probe function maps it over a tuple.
- **The engine's status** (plan §1.5).
  - `sampling_variables` (and `computed_names`) is exempt from G3 and from nothing else. `kind`, the call type, the
    layer and `want` are its data.
  - It reads the layer from the frame's own container (`frame_form`), and frame or point from the number of stores.
  - It reads the stacks from operand ranks given an explicit `order`. Its documented blind spot remains: an axis
    moved between `W` and `K` on every operand.
  - Every other public sampling function is a typed face that **fixes its layer** and refuses the other, naming its
    twin.
  - The other sanctioned generic pieces: the oracle, the batch, `pack_batch`, the geometry protocol.
- **Per-mode loops** (plan §1.6).
  - On the uniform layer a map over the modes is one array operation with the mode axis leading. A Python loop over
    the `d` slices of a packed array does not appear in library code. This includes shape reads: read from the
    supercores' own shapes.
  - Exempt: the conversions (`unpack_vectors`, `unpack_index`, `PackedVectors.unpack`) and the dense reference
    `sampling_definitions`.
  - Not covered: the per-site steps through `xmap` (Part 2, O-19).

### 3.3 The weights (plan §2)

- **The diagnosis.** The maintainer called the weights "a constant sticking point … This suggests that perhaps the
  design of the weights is not right." The M arc's rule (one weight "of the type of `z`", each axis 1 or full) met
  every seam differently:
  - packing (the edge-1 rule, `_pack_data_space`);
  - masking (only with an edge of `N`);
  - `take` (M-arc decision 18);
  - the mode axis (`blocks_to_weight`).
- **The design. Two named weights that multiply:** `M = gamma * block_weight**2 * full_weight**2`. `gamma` is the
  minibatch scale; `None` means ones, or 1.
  - **`block_weight`**: one number per block. Its shape is exact: probe `(d,)+F`, apply `F`, entries `()`. It is the
    same object on both layers, never packed or masked, and never drawn by `take`. It is applied **left-aligned** on
    the leading axes: against a tuple `r`, row `i` goes with `r[i]`. `K` sits after `W`, so no placement against
    `K` is needed.
  - **`full_weight`**: one number per measured number, of `z`'s shape. It is packed and masked like `y`, drawn by
    `take` like `y`, or kept as it is when its `W` axes are 1. It is applied elementwise.
- **The size-1 principle** (ruled 2026-11-25).
  - **A size of 1 is allowed exactly on stack axes (`W`, `C`), never on structural axes** (the mode, the jet slots,
    the edge).
  - A full weight is `z`'s shape, with each `W` and `C` axis 1 or full. The typical one is
    `F + (1,)*len(W) + (1,)*len(C) + (N_i,)` per mode.
  - **`y` is exact on `W`**; only its `C` axes may be 1.
  - **Never `K`** in data.
- **The modes agree.** A probe object of the type of `z` (`y`, a full weight, `r`, `Jp`, `c`) has the same shape in
  every mode except the edge: one pattern of size-1 stack axes for all `d` arrays. The sample is excluded, since its
  jet sizes may differ.
  - Checked by the engine, the probe data checker, `pack_batch` and the frontend batch.
  - The refusal names `np.broadcast_to`.
- **Equalization:** `block_weight = equalizing_weight(probe_data_block_norms(order, y))`.
- **Derivative coordinates.** `omega_t = k! omega_d`, so the `k!` goes into the block weight only, once.
  - `prepare_*_derivative_data` has no full-weight argument.
  - With no weight given, the Taylor block weight is the `k!` table.
  - Caution for the docs: the two weights multiply, so a relative full weight computed on Taylor data plus the
    returned `k!` table gives both.
- **Not yet: `sample_weight`** (shape `W`). The rule for extending is a named factor with one fixed shape when a
  structured case earns it. The candidate is the maintainer's outlier weight, which varies along `W`. On the probe
  kind it is a full weight at `y`'s memory until then.
- **The public metric is split by kind** (plan §2.3):
  - `probe_data_metric(order, r, block_weight, full_weight, minibatch_scale)`;
  - `apply_data_metric(order, r, ...)`;
  - `entries_data_metric(r, ...)`, which is apply at `order=()`.
  - Every argument is required; `None` written out means ones.
  - The block weight is checked exactly. For the full weight, the structural axes are exact (probe: the mode, `F`,
    the edge; apply: `F`) and the axes between them may be 1 or `r`'s size. That admits the engine's size-1 `K` axes
    from `_with_K`.
  - `probe_data_metric` is parametric over the two forms.
  - `LeastSquaresBatch.data_metric(r)` is the batch's method and calls the metric of its kind.
- **The engine's argument** `weight` becomes `block_weight`, then `full_weight`, after `y` (`computed_names` follows).
  On uniform, `y` and the full weight are always masked; the block weight never is.
- **The oracle's two data sums** (`<y, M y>`, `y_block_sumsq`) are one product and one reduction on the array:
  - `y` and the full weight are masked by selection first;
  - a `y` with `C` axes of 1 is counted over `z`'s shape (M-arc 13(c));
  - `_arrays_of` goes.
- **Removed in K1:** `blocks_to_weight`, `_pack_data_space`, `pack_data`, `check_weight`.
- **The display** reads the jet shape off the batch, and refuses a validation batch of another kind or order.

### 3.4 `backend/packing.py` (plan §3.1)

A new module of pure functions. It imports only `common` and the jet-shape reader of `contractions`.

- **`form_of(value) -> 'ragged' | 'packed'`**, else `TypeError`. It reads the container only. A 0-d array counts as
  packed and falls to the structural checks.
- **Packers and unpackers** (no shape argument; canonical out):
  - `pack_vectors(vectors, N=None, len_P=0)`: one packer for the sample and every probe `z`-type object;
  - `unpack_vectors(packed, mode_sizes)`;
  - `pack_index(index)` (`np.stack`) and `unpack_index(index)` (`tuple`).
  - There are no identity packers for apply and entries data.
- **Checkers on the ragged form against plain arguments, not a target:**
  - `check_vectors(vectors, order, shape)`;
  - `check_index(index, shape)`;
  - `check_probe_data(value, sample, order, stack_shape=())`;
  - `check_apply_data(...)`;
  - `check_entries_data(value, index, stack_shape=())`.

  Backend users read the arguments with `frame_shape` and **`frame_stack_shape`**, newly public (M-arc ruling 22).
  These checkers replaced `jets.check_sample` and `check_data` in K3.
- **`pack_batch(batch, N=None)`** stays in `uniform_fitting`, as a function, not a method; the import direction is
  unchanged. It packs the sample (probe and apply) and the probe `y` and full weight with `pack_vectors`, and the
  entries index with `pack_index`. It refuses members whose mode sizes disagree.
- **Deleted in K5:** `is_packed`, `pack_if_ragged`, `pack_sample`.

### 3.5 The engine, twins and helpers (plan §3.2, §3.3)

- **Uniform frame:** every per-mode and per-site input is in packed form; a sequence raises, naming the packer.
  **Ragged frame:** sequences only, the entries index included; a single array raises, naming `unpack_vectors` or
  `tuple(index)`.
- **Masking on entry is by selection,** through one helper (`_masked`), for everything the engine reads.
  - On exit, every output is masked, the `'w'` echo included.
  - The one exception: the sweeps' start values, which the engine makes itself, by a product.
  - Implementation cares: the zero takes the array's dtype; use `where`, never boolean indexing; compare values with
    the tree before, not bytes (signed zeros).
- **Twins** (`ut3_sampling`, `utv_sampling`): the `Vectors` union goes. A per-mode argument is one packed `NDArray`;
  a probe-type return is packed; each twin is one engine call.
- **Parametric over the forms:** `affine_jet` and `probe_data_metric`, annotated with the `TypeVar`. So are `xcat`,
  `xappend` and `xprepend`.
- **Ragged only** (refusing a single array and naming `unpack_vectors`):
  - every other probe helper of `jets` and `data_preparation`;
  - `index_to_one_hot(index, shape)`, which takes a tuple and names `tuple(index)` in its refusal.

  Reason: `probe_rescale_coordinates` and `probe_dual_jet_to_jet` divide by per-mode quantities, giving `0/0` in the
  padding (E3a). Workflow: prepare ragged, pack once.
- **`ut3_unscale_coordinates`** takes packed scales only, masks them by selection, and masks its output.
- **The `TypeVar`** is `RaggedOrPacked = typ.TypeVar('RaggedOrPacked', typ.Tuple[NDArray, ...], NDArray)` in
  `common.py`. The plan called it `PerSite`; the maintainer renamed it on 2026-12-01. **No alias for the plain
  union:** an object held in either form is annotated `typ.Union[typ.Sequence[NDArray], NDArray]`, written out
  (`K_BRIEF.md` §5).

### 3.6 The frontend: `PackedVectors` (plan §4.1, §4.2)

- **The class.** `PackedVectors(array, mode_sizes)` is a frozen dataclass in `uniform_tucker_tensor_train.py`,
  exported at the top level.
  - `array`: `(d,)+lead+(N,)`, `ndim >= 2`, a jax pytree leaf.
  - `mode_sizes`: a static tuple of Python ints.
  - Constructor: `PackedVectors.pack(vectors, N=None, order=())`. Inverse: `.unpack()`.
  - Reason: "padding does not encode widths", so the widths travel with the packed object. Binding packing to the
    tensor was rejected.
- **The name `mode_sizes`** (ruled 2026-11-25). Not `shape` (numpy reads `.shape`), not `widths`, not `tensor_shape`.
- **Every per-mode object of the uniform frontend is a `PackedVectors`:**
  - the sample of probe and apply;
  - probe-type outputs: `z`, `Jp`, a local model's residual;
  - `c` of the probe transposes and Hessians;
  - the batch's sample and probe `y` and full weight;
  - the scales of `unscale_coordinates`.

  Apply and entries data, the entries index and the block weight are bare arrays.
- **Each uniform method:**
  - raises `TypeError` for anything but a `PackedVectors`;
  - raises `ValueError` unless its `mode_sizes` equal the object's `shape` and its `N` the object's `N`;
  - passes `.array` to the backend;
  - wraps a probe-type result.

  The check compares static tuples, so it runs under jit.
- **No arithmetic on the class.** Compute on `.array`; re-wrap with `dataclasses.replace(z, array=new)`.
- **Padding is not validated at construction.** Structural validation: `ndim >= 2`, `shape[0] == len(mode_sizes)`,
  `0 <= N_i <= N`. It runs again on a jax rebuild, so `jax.vmap` over a `PackedVectors` is unsupported.
- **The frontend has no public `check_*` methods.** Ragged methods check their sample on every call.
- **Removed:**
  - `UniformTuckerTensorTrain._check_sample`;
  - `_as_index`: the ragged methods stopped using it in K3, and it was deleted in K4.
- **Refusals:** the ragged frontend refuses a `PackedVectors` or a single array; the uniform frontend refuses a tuple
  or a bare array. `ux.entries((9, 4, 7))` raises, naming `pack_index`.
- **The entries index** on ragged is a tuple or list of `d` integer arrays, each of one shape `W`, with no
  broadcasting between them; lists are accepted. Reason: it is numpy's own multi-index, so `x.entries(idx)` and
  `x.to_dense()[tuple(idx)]` take the same object, and `x.entries(np.nonzero(mask))` works.

### 3.7 Fitting: the batch (plan §4.3)

- **The batch knows its kind and order.** They are static fields in both tiers. The batch's methods:
  - `data_metric(r)`;
  - `take(indices)`;
  - `n_measurements` (a property);
  - `check(shape, stack_shape=())`.

  `LeastSquaresOracle` keeps the objective's rule (`query`), has **no fields**, and keeps its name.
- **The backend `LeastSquaresBatch`.** Fields: `kind, order, sample, y, block_weight, full_weight, minibatch_scale,
  drawn_indices`. No mode sizes. Its constructor makes the checks the oracle used to make (O-44, O-46): the kind is
  one of three; the order is a tuple of nonnegative ints; entries has order `()`. It normalizes `order`.
- **The frontend has its own class of the same name** (design F): `t3toolbox.fitting.LeastSquaresBatch`.
  - Its per-mode members are `PackedVectors` when packed; it hands the backend its `.data`.
  - It is validated at construction: the kind and order; one form; packed members agreeing in mode sizes and `N`.
  - It is a registered pytree: the members are children, the kind and order static.
  - Methods: `pack(N=None)` (raises on an already packed batch), `take`, `data_metric(r)` (comparing mode sizes),
    `check`, `n_measurements`.
  - Messages and `repr` name the module, to tell the two classes apart.
- **One kind and one order per fit.**
  - Frontend entries refuse a validation or drawn batch of another kind or order.
  - The backend display refuses it too; the optimizers do not look.
- **A frontend entry refuses the backend batch** (from K4).
- **Where a batch enters** (`prepare_batch`): for a uniform point it must be packed, with mode sizes equal to the
  point's `shape` and `N` equal to the point's `N`. `_is_packed` goes. `_frontend_draw` only hands over `.data`.
- **The frontend `LocalModel`'s** probe residual and Jacobian product are `PackedVectors`. Its `batch` is derived on
  request, so its pytree is unchanged.
- **The `Oracle` protocol's changed contracts:**
  - its optional members `check_batch`, `n_measurements`, `take` (O-29) now belong to the batch;
  - the default draw (`flat_draw`) calls `take` and `n_measurements` on the batch. A user oracle with its own batch
    type gives the batch those two, or passes `draw=`.
- **`aligned_padded_frame`** always returns four elements (`seconds=None` unless `timing`).
- **The translation of the 2026.5.0 call form** lives until P17 (plan §4.4). It is the one frontend entry that packs
  for the user. What it gained, slice by slice:
  - K1: `omega` passed as `block_weight`; the batch built with kind and order;
  - K3: an old entries array turned into a tuple;
  - K4: packs with `batch.pack(N=x0.N)`, including the validation data and each old draw.

### 3.8 The split of the `kind`-switched helpers (plan §5)

The helpers are named kind first. Sixteen kind-dependent public helpers become 28 functions: 3 metrics, 18 from the
split, 5 checkers, 2 packers with their unpackers.

- **In K1** (the weight carriers):
  - `probe_`/`apply_data_metric`, and `entries_data_metric`;
  - `probe_`/`apply_jet_to_dual_jet(order, jet, block_weight, full_weight)`;
  - `probe_`/`apply_dual_jet_to_jet`;
  - `derivative_block_weight_to_taylor(order, block_weight)`, one kind-free function;
  - `prepare_probe_derivative_data(order, y, block_weight=None, validation=None)` and the apply twin.
- **In K6:**
  - `probe_`/`apply_derivatives_to_taylor` and `_taylor_to_derivatives`;
  - `probe_`/`apply_`/`entries_data_block_norms`;
  - `probe_`/`apply_rescale_direction`;
  - `probe_`/`apply_rescale_coordinates`, in both tiers.
- **Unchanged:** `equalizing_weight`, `affine_jet`.
- **No successor:** `blocks_to_weight`, `check_weight`.
- Entries keeps faces without an `order` where it has data.

### 3.9 What the rules remove, and the gate (plan §6)

- **Single array operations replace:**
  - the engine's data-space loops (`_modes` in `_weighted_sum`, `w_tilde_step`, the block sums);
  - the uniform one-hot vectors (now a comparison against `arange(N)`);
  - the engine's uniform shape reads;
  - the oracle's data sums.
- **The program-size gate:** the instruction count of the *optimized* program
  (`jax.jit(f).lower(*args).compile().as_text()`, CPU) is equal at `d = 3` and `d = 5`, for the uniform engine and
  the oracle's query. Never test at `d = 1` or `2`.

### 3.10 The slices K0 to K7 (plan §7)

Every slice had a design note reviewed before its build. Large slices were built in reviewed parts on a side branch,
then squashed.

- **K0, the deletion** (medium). Today's P20, moved to the front:
  - deleted `backend/sampling_derivatives.py` (3,534 lines), the removed names in five sampling modules (74), the old
    kinds in `backend/fitting.py` (33) and `uniform_fitting.py` (17), and the bridge tests;
  - re-based every test that used an old kernel as its oracle, onto the dense reference, a difference quotient or
    jax AD, or deleted it with a reason;
  - re-ran the orphan scan reading every module-level statement (`_BATCH_FIELDS` must stay).
  - Gate: zero code references to deleted names in `t3toolbox/`, `tests/`, `examples/`. The pages' prose and the
    translation's `chunk_size` are left for P19 and P17.
- **K1, the weights** (large, in parts):
  - Part 0 moved kind and order into the batch, with its methods, under a bitwise battery.
  - Then, bottom-up: the dense reference and the test oracles on two weights; the engine; `jets` (the metrics, the
    dual-jet pair, the derivative functions renamed, `blocks_to_weight` removed); the fitting layer; the frontend,
    the translation, the display and the doctests.
  - Battery against the tree before: bitwise, or to rounding where `b**2 * f**2` is regrouped.
  - One slice, because a tree with the engine on two weights and the oracle on one runs and is wrong.
- **K2, `backend/packing.py`** (medium, additive): the module, `frame_stack_shape` public, the `TypeVar`. This is the
  first docs build with a constrained `TypeVar`; the fallback was a written-out `Union` with the contract in the
  comment.
- **K3, the ragged layer takes sequences only** (medium):
  - covers the engine's ragged path, the ragged functions (refusing a uniform object), the ragged frontend, the
    batch's readers, `pack_batch`'s index branch and the dense reference;
  - the new checkers replace the old;
  - `index_to_one_hot` takes a tuple; `_as_index` is dropped from the ragged methods;
  - 135 tests, 9 doctests, one page and one example change.
- **K4, the frontend** (large):
  - `PackedVectors`; the uniform methods; the frontend `LocalModel`; the frontend batch and `prepare_batch`;
  - `_frontend_draw` reduced to a hand-over;
  - `_is_packed`, `_check_sample`, `_as_index` removed; `unscale_coordinates`; the translation's K4 row.
  - Its design note had to measure the tests that cross the batch classes, and the docs' short references.
- **K5, the uniform backend takes packed only** (large):
  - the engine's uniform path, the twins (layer fixed), G2's masking by selection, `ut3_unscale_coordinates`;
  - the data-space steps and shape reads as single operations; the program-size gate;
  - `is_packed`, `pack_if_ragged` (45 call sites), `pack_sample`, `pack_data` deleted.
  - Tests: ragged against uniform per element; junk (1e3, `inf`, `nan`) in every padding; exact zero out; values,
    not bytes, against the tree before.
- **K6, the remaining helpers** (small to medium): the K6 rows of §3.8, ragged only; the frontend's
  `rescale_coordinates`; `aligned_padded_frame`. Each new function is tested bitwise against the one it replaces.
- **K7, the guards** (small; the maintainer's concern about erosion: "new code may start taking for granted that the
  padded regions are zero"). As planned:
  - hostile fixtures by default (garbage in the padding, with an opt-out);
  - a coverage meta-test over the public uniform sampling surface (`ut3_sampling.__all__`, `utv_sampling.__all__`,
    the engine, the uniform oracle route, `ut3_unscale_coordinates`), each case run garbage-padded against clean.

  K7 was built in a "lean" form instead; see §7.

**The order and why:**

- K0 first, so no rule needs an exemption list.
- The weights before the forms: they remove the data-packing rule.
- The module is additive, before anything is refused.
- Ragged before uniform.
- **The frontend (K4) before the uniform backend (K5)**: r1's blocking finding 1.
- The guards last.

**The gates for every slice** (plan §8):

- the full gate (`implementation/run_gate.sh`, `-n 2`);
- the slow tier, serially, for K0, K1, K4, K5;
- both CI legs read after every push;
- expected-red lists recorded by a run;
- bitwise where the computation moves, rounding where it is regrouped, never a loosened tolerance;
- comments are content;
- mutation passes by both agents.

### 3.11 What this superseded, by name

- P3's "type decided by `kind`".
- The M arc's Q5 and Q8 for weights and for `y`'s size-1 axes.
- Q1 and Q3's kind-free `data_metric`.
- "The oracle is all static, the batch is all leaves" (`TARGET_DECISIONS.md` 8.3).
- M-arc decisions 7, 10, 13(d).
- "One class each for both tiers", for the batch.
- O4's opt-in width check for frontend users (notes §3c).
- O-29 (the protocol's optional members on the oracle).
- "The optimizers pass the batch through unread": the default draw now reads it.
- `PART1_PLAN.md`'s text on the mirror (§2.4, P11, §2.5) and P20 (it became K0).
- `DATA_METRIC_PLAN.md` §2, §3's `data_metric`, and §4's "Uniform packing".
- `PACKING_REFACTOR.md` §1's "no sampling function … mirrors its input's form" sentence.

Kept from the M arc:

- the typing `J: X -> Y*`, `J^T: Y -> X*`, `M: Y* -> Y`;
- the transposes taking `c` with no weight inside;
- Taylor coordinates;
- the weighted block sums;
- 13(a) to (c) in substance.

---

## 4. Decisions

The plan's own ledgers are §11 (rulings, all attributed to the maintainer with notes references), §12 (Claude's
draft decisions), §13 (the maintainer's review) and §14 (Claude's decisions in revisions 4 and 5). Rows are grouped
where routine.

| Source | Decision | Who | How firm | Purpose and limit | In force? |
|---|---|---|---|---|---|
| notes §1c; plan §1.1 | The container is the form; no mixing; no guessing. Supersedes P3's "type decided by `kind`" | Nick, his own words (2026-11-24): "First, the sampling functions disallow mixing and matching of ragged with padded or uniform with unpadded. Second, if there is ambiguity, we force the user to specify what they want rather than guessing." (The checkable restatement is Claude's.) | firm | One rule at the ragged/uniform seam | Yes (built K3 to K5) |
| notes §1a | G2's scope: sampling and what is downstream of it; the rest of the uniform library goes to the Part 3 backlog | Nick ("ruled") | firm | The meta-test enumerates that surface only | Yes |
| notes §1b; plan §1.4; §13.3 | G3's criterion. Nick's version: split when the *computation* depends on the kind, so `data_metric` stayed one function. Extended in review to "or the structural check of its arguments", which splits the metric into three | Criterion: Nick. Extension: agent (critic C1) and the writer. The maintainer: "acceptable, but maybe we can deal with these by reconsidering the batch design" (notes §7); plan §13.3 records "accepted" | tentative | Stops a block weight being misread on a coincidence of sizes (E3b) | Yes. **REVISIT** (c, b): reverses the conclusion of his own 1b; part of why 16 helpers became 28 functions |
| notes §1d | `data_metric(r: DataSpace, weight, ...)` with a shared `DataSpace` `TypeVar` | Nick ("ruled") | firm at the time | — | No: superseded by the metric split; `DataSpace` dropped (plan §3.3, §13.3) |
| notes §2; plan §1.5 | The engine is exempt from G3 and from nothing else. Typed faces fix kind, call type, layer and `want`. (Fixing the layer was added in review, r1 finding 8.) | Nick ("ruled"); layer-fixing: agent and writer | firm | The exemption must not leak | Yes |
| notes §2; plan §10 | The option to skip the engine's input masking moves to Part 2; it may become part of the Plan object | Nick: "Not certain, let's deal with it when we get there." | firm on the deferral, open on the form | Changes no number when its precondition holds | Open (Part 2) |
| notes §3a, §3b; plan §3.1 | Checkers on plain arguments, not a target; module `backend/packing.py` ("the maintainer chose the name"); no identity packers; one unpacker | Nick ("ruled") | firm | Ambient transposes have no object; data may exist before a tensor | Yes. The build added three `check_*_full_weight` checkers (§7) |
| notes §3c, §5; plan §4.1 | `PackedVectors`: constructor is the packer, unpacks itself, no arithmetic, helpers on plain data, no frontend `check_*`, padding unvalidated. G1 automatic in the frontend (supersedes O4) | Nick ("ruled"). Binding packing to the tensor was rejected by him ("users start with data and build the tensor in the fit") | firm | Widths travel with the packed object | Yes (K4) |
| notes §3d; plan §2.2 | Two weights, `M = gamma * block_weight**2 * full_weight**2`; `y` exact; removes `blocks_to_weight`, the data-packing rule and the edge-1 cases | Nick, his own words (2026-11-24): "this design is better. Let's do it." Diagnosis: "a constant sticking point … perhaps the design of the weights is not right." | firm | Each seam of §3.3 had its own special case | Yes (K1) |
| notes §3d; plan §2.2 | No `sample_weight` yet; extend later by a named factor of one fixed shape | Nick (notes §3d; plan §11) | firm | The full weight is the catch-all | Yes; future item |
| notes §3e; plan §1.6, §6 | No Python loop over the `d` slices of a packed array; F3.1 (the oracle sums as one product); the program-size gate | Nick ("ruled"). The gate's measure (optimized HLO, `d = 3, 5`) came from the agent (r1 finding 11) | firm | Gate pins the rule; shape reads included | Yes (K5) |
| notes §3f | Old kernels deleted first (P20 becomes K0); the scope line moves the upstream C/C′ rulings to Part 3; the K slices go before P17 | Nick, agreeing to a recommendation: "Agreed on all 3 points" | firm | Rewrite examples and pages once | Done |
| notes §3f (end) | The plan's process: Claude writes, one Opus critic at extra-high effort, the writer has the final say "this time", then Nick and Claude review | Nick (2026-11-24) | firm | — | Done |
| notes §4; plan §3.6 | Ragged entries index is a tuple of `d` int arrays; lists accepted; no broadcasting; the uniform frontend refuses a tuple | Nick ("the O2 ruling confirmed, with three details") | firm | numpy's multi-index. Limit: the axis coincidence is reduced, not removed (`tuple(points)` with `M = d` passes) | Yes (K3, K4) |
| notes §5 | Names: `full_weight`; `PackedVectors.pack(vectors, N=None, order=())` and `.unpack()`; top-level export; split helpers kind-first; `from_t3` its own slice after K7 | Nick ("ruled") | firm | — | Yes; `from_t3` open |
| notes §7; plan §13.2 | Field name `mode_sizes`, on `PackedVectors`, the batch and `unpack_vectors` | Nick, his own words (2026-11-25): "shape" is ambiguous; "widths" does not say whose; `tensor_shape` names a tensor that may not exist; "mode sizes" is the library's phrase | firm | — | Yes |
| notes §7; plan §13.4 | Probe helpers ragged only, except `probe_data_metric` and `affine_jet` (proposed by the critic, C3) | Nick, agreeing (2026-11-25): "This also encourages the desired pipeline which is for a user to prepare the data and make it uniform once at the outset, then keep it that way during their optimization." | firm | "A packed branch can be added later if a need shows" | Yes (K6) |
| notes §7; plan §13.6 | Slice order, with K4 (frontend) before K5 (backend) | Nick, agreeing (2026-11-25): "In general I think you have a better sense of the proper order of operations here and I don't want to micromanage." | firm (delegated) | — | Done |
| notes §7; plan §13.5, §1.3, §3.2 | Masking by selection, `where(mask, x, 0)`, as the engine's one mechanism, the sample included. Contract: data padding may hold anything; core padding must be finite | Nick: "accepted in principle", then ruled after a check for hidden issues (2026-11-25) | firm at the time | Neutralizes `inf`/`nan` that users write in data (E4). Limit: cores elsewhere still masked by product | Built in the engine. **REVISIT** (c): reopened 2026-12-05. `K_ARC_DECISIONS.md` 220 (outside my set) lists "the masking mechanism" as a standing open question, `dev/OPEN_QUESTION_masking_mechanism.md` |
| notes §7 B1; plan §13.1 | `kind` and `order` move from the oracle into the batch (static); the oracle keeps `query`. Reverses "the oracle is all static, the batch is all leaves" | Nick ("ruled") | firm | The kind is a property of the measurements | Yes (K1 part 0) |
| notes §7 B2; plan §4.3 | Design F: a frontend batch class with `PackedVectors` members, handing `.data` to the backend. Reverses "one class each for both tiers" for the batch | Nick, his own words (2026-11-25): "Let's go with F", after seeing both designs as code | firm | Every packed per-mode object of the frontend has one type | Yes (K4) |
| notes §7; plan §13.7, §2.2 | A size of 1 is allowed exactly on stack axes `W`, `C`; a full weight's `W` may be 1; `y` exact on `W` | Nick: recorded as "ruled (the maintainer 'leaning towards' it)" | tentative ("leaning towards"), recorded as ruled | Typical weight costs nothing in `W`. Limit: a per-sample-and-slot weight still costs `y`'s memory | Yes. **REVISIT** (tentative recorded as fixed; it brings back a size-1 meaning that notes §3d's "No size-1 axes" removed; it forced the "modes agree" rule, r3 S4) |
| plan §2.2, §3.1 (r3 S4) | The modes of a probe `z`-type object agree except at the edge (one pattern of size-1 stack axes) | agent (critic) and orchestrator | not recorded | The single packer stacks the modes | Yes; consequence of the row above |
| plan §2.3 (r3 S3) | Public metric: structural axes exact, the axes between them 1 or full | agent and orchestrator | not recorded | Obeys the size-1 principle as far as the metric can see | Yes |
| plan §12.1 | The `k!` goes into the block weight only; `prepare_*_derivative_data` takes no full weight | orchestrator (Claude); the critic checked the algebra; Nick: "no objection" to §12 as a whole (notes §7) | tentative (blanket acceptance) | Correct math: `omega_t = (k! b_d) f_d` | Yes. **REVISIT** (d), light: an API/maths call accepted inside a list of ten |
| plan §12.2, 12.3, 12.6 to 12.9 | `derivative_block_weight_to_taylor` kind-free; no public block-weight checker; the translation packs until P17; the `TypeVar` fallback; `form_of` as a name; field and argument order | orchestrator; Nick "no objection" | tentative | Routine | Yes |
| plan §12.4 | `index_to_one_hot` ragged only (the notes had said it keeps its input's form) | orchestrator; Nick "no objection" | tentative | Nothing needs a packed one | Yes |
| plan §12.5 | The sample unmasked | orchestrator | — | — | No: overtaken by the selection ruling |
| plan §12.10 | Entries keeps faces without `order` (`entries_data_metric`, `entries_data_block_norms`) though each is apply at `order=()` | orchestrator; challenged by the critic (r1 #19), refused by the writer, accepted by the critic in r2; Nick "no objection" | tentative | "A user holding entries data should not have to know it is apply at `order=()`" | Yes. **REVISIT** (a): conflicts with the G3 criterion (same computation, so one function), which the critic raised |
| plan §14.1 | The frontend batch has the backend's name, `LeastSquaresBatch`; every message and `repr` names the module | orchestrator. Critic: precedent "weaker here". Nick (2026-11-25): "The decisions in 14 look fine, including the naming collision with LeastSquaresBatch." | firm (named explicitly by him) | Design F was chosen as code with this name | Yes. **REVISIT** (b): forced module-qualified messages and reprs, refusal of the other class, a risk of ambiguous docs cross-references |
| plan §14.8 | A frontend entry refuses the backend batch, and a validation or drawn batch of another kind or order | orchestrator; Nick "look fine" | tentative | G1 hole for a hand-built packed backend batch. Critic r4: on the ragged layer it is "type discipline … buys consistency at the price of some churn" | Yes. **REVISIT** (b): churn with no numerical reason on ragged |
| plan §14.2 to 14.7, 14.9 | Backend batch has no `mode_sizes`; `_frontend_draw` stays as a `.data` hand-over; the frontend batch validates at construction; the oracle keeps its name with no fields; methods move in K1 (frontend class in K4); `n_measurements` a property, `pack` on a packed batch raises, backend packing stays `pack_batch`; K1 part 0 | orchestrator; Nick "look fine" | tentative | Routine | Yes |
| plan §2.4 (r3 S6) | The backend batch's constructor takes over the oracle's checks (O-44, O-46) and normalizes `order`. Whether fields after `y` are keyword-only was left to K1's design note (3.9 floor) | orchestrator | not recorded | A positional old `LeastSquaresBatch(ww, y)` fails at once | Yes (the frontend class's docstring shows `*` before `block_weight`) |
| plan §1.1 (r1 #14) | Equivalence contract "up to zero coefficients on the jet axes of the leaves" | agent and orchestrator | not recorded | Packing zero-fills the jet axes | Yes; P19 documents it |
| plan §7, §8 | A side branch may be wrong between parts if the squash is right. Bitwise agreement of optimizer paths is welcome, not required | Nick (2026-11-24) | firm | — | Yes |
| plan §3.3; `K_BRIEF.md` §5 | `PerSite` renamed `RaggedOrPacked` | Nick, his own words (2026-12-01): "the user of the function needs to be able to look at the type and understand immediately that it is a sequential collection of arrays per site, which can be either a sequence of individual arrays, or one stacked supercore." | firm | — | Yes |
| `K_BRIEF.md` §5 | No alias for the plain union; write `typ.Union[typ.Sequence[NDArray], NDArray]` out | Nick, his own words (2026-12-01): "we can spell out the exact type in the function signature. The reader will not need to go searching for the definition" | firm | — | Yes |
| `K_BRIEF.md` §5 | `typ.Any` in a signature is a debt, counted in each handover. The audit was planned after K7 and moved to the start of the matcher arc (2026-12-03). The dense reference is exempt | Nick (2026-11-25): "sometimes typ.Any may be unavoidable, but often it signals a sub-optimal design"; the move by his other session's ruling 18 | firm | — | Yes; audit open |
| plan §9 | Seed-route slice for `c` between K7 and P17, with the `from_t3` slice | Nick, agreeing (2026-12-03, `K_ARC_DECISIONS.md` 145): "Let's plan it as a slice after K7 and before P17, as recommended." | firm | "Enter at the right type" | Open |
| plan §9 | P19 fixes only what is stale in `signature_style.md` and `reading_signatures.md`; their grammar goes to the matcher arc | Nick (his other session, ruling 18, 2026-12-03) | firm | — | Open (P19) |
| `K_BRIEF.md` §1 | Process: an orchestrator over two Opus 5.5 agents (implementer, reviewer) at high effort, a plan phase and an implementation phase per slice; the orchestrator decides except "big decisions or major unforseen problems", logs all decisions, and discusses the arc with Nick when it is complete | Nick, his own words (2026-11-25), quoted in full there. "my instructions here in chat supercede those in BRIEF.md and ORCHESTRATION.md" | firm | — | The post-arc discussion: status unknown (§5 item 25) |
| `K_BRIEF.md` §3 | Agents decide small choices and record them. They stop and report on departures, new public names, scope or order changes, silent wrong answers, weakened tests, new principles | orchestrator, implementing Nick's "use judgement" | not recorded | — | Yes |
| `K_BRIEF.md` §5 | Docs steps of the gate run on a copy made from the commit. Never touch the other sessions' files. Machine limits: `-n 2`, never Sphinx beside tests | Nick's relay (2026-12-04) for the copy; orchestrator for the machine limits | firm | Other sessions write untracked pages | Yes |
| notes header; `K_BRIEF.md` §2 | "Where the plan and the notes disagree, the notes win" | unclear (the writer's rule, restated by the orchestrator) | not recorded | — | **REVISIT** (a): notes §1 to §5 hold positions that notes §6 to §9 and the plan later overturned (the slice order in §3f; `shape`; a kind-free `data_metric`; `fitting.pack_batch(oracle, ...)`). A literal reading would restore them |

---

## 5. Open items

Each item gives its source and when it is scheduled.

**Slices after K7**

1. **The `from_t3` slice.** Source: plan §9 (last bullet), notes §5. Scheduled after K7, before P17, in either order
   with item 2.
   - My documents say only: "raise for a width below a rank", "decided earlier", "its own small slice".
   - From `TARGET_DECISIONS.md` (outside my set; `git show eb2abb4e`, the maintainer, 2026-11-21):
     - `UniformTuckerTensorTrain.from_t3(x, n=..., r=...)` with `n` or `r` below the largest Tucker or TT rank
       silently truncates by slicing (8.8% and 62% relative error in a check). `N` below a mode size already raises.
     - Decided: `from_t3` is a pure change of representation and raises `ValueError`, pointing to
       `TuckerTensorTrain.resize` or `t3svd`. Also at the backend conversion. Check `from_t3weights` for the same
       gap.
     - Fix P15's uniform frame-centers test, which used widths below the ranks. Add a CHANGELOG line.
   - **Not built:** no commit, and `from_t3` at HEAD has no such raise.
2. **The seed-route slice for `c`.** Source: plan §9; `K_ARC_DECISIONS.md` 144 to 146 (outside my set). Scheduled
   between K7 and P17, with its own plan phase. Not built.
   - **The problem.** A transpose's or two-hole's `c` is of type `Y`. Today 18 backend wrappers hold it in the
     engine's `Jp` or `r` slot, which is of type `Y*`. Per entry 144: 12 use `HeldVariables(Jp=c)` wanting `JtJp`, and
     6 use `HeldVariables(r=c)` wanting `Kp`, in `probing.py`, `apply.py`, `entries.py`, `utv_sampling.py` and
     `ut3_sampling.py`.
   - This was a chosen contract of P12. It is correct with no weight, which is how the wrappers call it; with a
     weight the result is `J^T M c`. No released result is wrong; it is a type inconsistency with a latent hazard.
   - **The fix:** `c` enters as the seed instead ("enter at the right type"; `dev/validator/FOR_THE_REFACTOR.md`
     item 1, `dev/validator/DECISIONS.md` ruling 17).
   - **Its design must settle:**
     - the engine's seed entry that carries a stack `K`, and its public name (today only the private node
       `_Jp.w_tilde` does);
     - a public way to turn a forward-order `c` (today `jets._flipped` is private);
     - the doctests and examples that pass a `Jp` or a `z` where a `c` is due (entry 144: six doctests, two
       examples);
     - entry 144 also lists the "one contract on a value" paragraph;
     - whether holding a `c` as `Jp` is then refused, or stays as the engine's documented linear route.
   - **Evidence required:** each of the 18 wrappers bitwise what it returns today, on every kind and both layers.
     Not checked by either session: the apply and entries kinds and the uniform layout on the seed route.

**P17** (examples and pages; plan §9, §4.4, K0)

3. Add the packing line to every uniform example, and the two weights to every weighted example. The two uniform
   examples still use the 2026.5.0 call form through the translation.
4. `point_value_and_gradient` takes the §4.3 batch: the frontend's in the frontend, its `.data` in the backend.
5. Delete the translation of the old call form (`t3toolbox/optimizers.py`, `_old_fit`, `_old_draw`, `_translate`)
   and the old-form tests that pin it (`TestTheTranslation`, 19 pre-P16 numbers). `chunk_size` in its old signatures
   goes with it.
6. P17 ends with its part of P20's grep for deleted names.

**P18** (the dry port of T3Polynomial; plan §2.2, §9)

7. Express T3Polynomial's weights:
   - per-order weights as a block weight;
   - its per-component weight as a full weight with sample axes of 1;
   - its wanted weight per sample and slot (open issue 29; today reached by scaling the directions) as a full
     weight, **measuring its memory cost**.

   Pack with the batch's `pack`. The measurement decides whether a structured factor (`sample_weight` or a
   per-coordinate weight) is earned (r2 §4 gives both costs).
8. T3Polynomial's code was never checked by the critic (r1 §5, r2 §6, r3 §5, r4). Unknowns:
   - whether its assembly or `κ_auto` calls a probe helper on packed data (now refused);
   - which tier it builds its batches in;
   - the coincidence `d = J+1` (E3b) it would meet.

**P19** (documentation; plan §9, §2.2, K0)

9. The equivalence contract's vector-I/O section: the contract of §3.2, "up to zero coefficients".
10. `docs/contributor/uniform_polymorphism.md:44-47`, whose strict wording becomes true.
11. The glossary's "packed vectors".
12. `naming_conventions.md`: the packers, the kind-first names, `PackedVectors`.
13. `testing_strategy.md`: hostile fixtures, the coverage test.
14. `fitting_and_optimization.md` §4.6: the two weights; the derivative-data recipe, with the caution that the two
    weights multiply (a relative full weight on Taylor data plus the returned `k!` table gives both).
15. The upgrade note (2026.5.0 to the new forms).
16. The pages' prose mentions of deleted names: 16 pages, 70 lines, including `sum_over_probes` at
    `uniform_equivalence_contract.md:118`. P19 ends with its part of P20's grep.
17. `signature_style.md` and `reading_signatures.md`: fix only what is stale (both pages' example signature is of a
    function no longer in the code).
18. **After P19, P20's leftover:** "the check-in on `t3_corewise_frame` and `ut3_corewise_frame`", i.e.
    `PART1_PLAN.md` P20: "`t3_corewise_frame` deleted if unused, after the maintainer is consulted". Plan K0: "stays
    after P19". Unscheduled beyond "after P19".

**Part 2** (plan §10, notes §2)

19. The option to skip the engine's input masking (an execution option; perhaps part of the Plan object).
20. All per-site steps at once on the uniform layout, instead of one site at a time through `xmap` (O-19, a memory
    trade-off).
21. Related, outside my set: the open question on the masking mechanism (`dev/OPEN_QUESTION_masking_mechanism.md`,
    `K_ARC_DECISIONS.md` 220, 2026-12-05). It "touches Part 2"; it reopens the selection-vs-product choice (§4).

**The backlog after Part 2, "a possible Part 3"** (plan §10, notes §1a, §3f; also `dev/HANDOFF.md`, "Before the
release, after Parts 1 and 2: consider this backlog")

22. The G2 audit of the rest of the uniform library: `ut3_linalg`, `ut3_svd`, uniform `+` and `*`, `resize`, the
    uniform retractions, the weights. The plan says "with the plugin of `packing_audit/`", which may be stale (§7).
    Partly done after K7 (§7).
23. The investigation's upstream rulings, standing, with only the timing moved:
    - `tt_left/right_orthogonalize` always return both;
    - the pad-safe sweep's move (a move, not a rewrite, checked bitwise);
    - `t3_orthogonal_representations` ragged only;
    - `fv_to_t3` ragged only;
    - masks required on the supercore orthogonalizations, and `content` on `ut3svd_supercores`;
    - the `ranks` functions (`TypeVar`, mixed forms, `use_jax` removed);
    - annotations and preconditions of `tt_reverse`, `tt_squash_tails`, `t3_absorb_tucker_into_tt`;
    - the `ut3_to_t3` tree types.

    Some of these functions were touched after K7 (`b58752e3`: `squash_tails` and the TT orthogonalization now return
    zero Tucker padding), so the state of this list is unknown.

**The matcher arc** (plan §9, `K_BRIEF.md` §5)

24. The `typ.Any` audit of the sampling layer and downstream, case by case. It starts from the handovers' lists of
    `typ.Any` left per slice. Part 1 closes with this debt open, by decision. The dense reference is exempt.

**Unscheduled, or status unknown**

25. **The post-arc discussion.** `K_BRIEF.md` §1: the orchestrator "logs all decisions, and then after the entire arc
    is complete, discusses it with me." The arc was paused complete at the maintainer's word (`K_ARC_DECISIONS.md`
    188). Whether the discussion of the K arc's decisions happened is not recorded in my set: unknown.
26. **The critic's last-round notes for the builders** (r4, "What the builders should know"). All three are absorbed
    into revision 5's text, so they are listed for completeness:
    1. Word S4's rule as "a probe object of the type of `z` (`y`, a full weight, `r`, `Jp`, `c`)". The sample's jet
       sizes may differ by mode (hence the packer's `len_P`). The sample agrees in `W` and differs in jet sizes and
       edge.
    2. The refusal of the backend batch starts in K4. K4's design note should measure backend batches handed to
       frontend entries: `tests/_fits.py:232` into `fitting.local_model`; `tests/test_dispatch.py`;
       `tests/test_jax_absent.py`; the translation's import of the backend class (`t3toolbox/optimizers.py:57`),
       which from K4 must build the frontend class to call `batch.pack`.
    3. Two sentences gave the backend batch a `pack` method (§4.3's opening paragraph; §5's oracle row). In the
       backend, packing stays the function `pack_batch`; `pack` is the frontend class's.

    Whether K4 resolved note 2's docs part (a second `LeastSquaresBatch` making short references ambiguous under
    `-W`, `docs/conf.py:144-178`) is not in my set. K4 was built and K7's CI docs leg was green, so presumably yes.
27. **Not in scope of this arc, pending with the maintainer at planning time:** the sampling audit's decisions 3 and
    4 (plan header). Decision 4 is whether `jet_to_dual_jet` and `dual_jet_to_jet` (now split
    `probe_`/`apply_...`) stay public in the backend (plan §5). Decision 3's subject is not stated in my set. Status
    unknown.
28. **Out of scope, not planned anywhere in my set:** a non-diagonal data metric; a `sample_weight` (item 7 decides).
29. **Caveats later slices must respect:**
    - the engine's blind spot (an axis moved between `W` and `K` on every operand) stays documented;
    - `jax.vmap` over a `PackedVectors` is unsupported (as for a stacked uniform T3);
    - the entries tuple reduces but does not remove the axis coincidence;
    - core padding must be finite outside the engine;
    - compare with earlier trees on values, not bytes (signed zeros);
    - a packed branch of a probe helper "can be added later if a need shows";
    - "one kind and one order per fit".
30. **`PART1_PLAN.md` and `DATA_METRIC_PLAN.md`** still contain the superseded text (plan §9's first two bullets say
    what it is superseded by). Whether those files carry a pointer is outside my set. The consolidation should not
    lift their old rules (the mirror; the single weight) as current.

---

## 6. Story material

- **Speed.** The plan went from draft r1 to a signed-off revision 5 in about two days (2026-11-24 to 25), through
  four critic rounds. The build then ran ten days, K0 on 2026-11-25 to K7 on 2026-12-05: eight library commits, each
  with a reviewed design note.
- **The weights turning point.** The maintainer saw the pattern before anyone fixed an instance: the weights are "a
  constant sticking point; it keeps coming up as an edge case in open decisions, here and in previous sessions. This
  suggests that perhaps the design of the weights is not right." (2026-11-24). The redesign deleted a whole class of
  special cases: "this design is better. Let's do it."
- **What the critic's experiments caught that reading would not:**
  - E5: a wrapper with a `.shape` field gave a silently wrong sample count, 5 for 10, because numpy reads `.shape`.
    This led to the name `mode_sizes`.
  - E4: `1/abs(y)`, the commonest thing a user writes on packed data, puts `inf` in the padding and makes `f` `nan`.
    This led to masking by selection.
  - E3b: the exact size coincidence T3Polynomial meets would have turned a raise into a silent misread. This led to
    the metric split.
  - r1's blocking finding 1: the slice order would have turned the whole uniform frontend red for a slice.
- **A recorded-too-strongly quotation.** Round 2's N6 found the plan quoting the maintainer ("the uniform batch
  remember its shape") with no source in `dev/`, while the notes recorded the opposite as his rejection. The full
  words were then restored (notes §6): "I like the idea of having the uniform batch remember its shape in the frontend
  with a frozen dataclass. The name LeastSquaresBatch seems too specific though. The user may be fitting with their
  own loss function which is not least squares. Or the fit may be done and now they are calling these functions to
  use the fitted model." Notes §6 admits notes §3c recorded them "too strongly as a rejection". This is a concrete
  instance of the maintainer's second problem.
- **The maintainer's other quotations** (2026-11-25):
  - "In general I think you have a better sense of the proper order of operations here and I don't want to
    micromanage."
  - "Let's go with F."
  - "The decisions in 14 look fine, including the naming collision with LeastSquaresBatch. I sign off on the
    design."
  - On erosion: "new code may start taking for granted that the padded regions are zero" (plan K7).
- **His process instruction** (2026-11-25, `K_BRIEF.md` §1): agents "instructed to get familiar with the library
  before starting, and to use judgement and first principles thinking rather than blindly following rules."
- **K7's planned guard was cut back.** The plan's K7 (hostile fixtures plus a meta-test, prototype plugin) became, in
  the build, a plugin proposal that the maintainer stopped (`K_ARC_DECISIONS.md` 177, outside my set): "This feels
  like an overly complicated solution which arises when trying too hard to satisfy mis-specified constraints". The
  lean design replaced it.
- **The brief's own lesson** (`K_BRIEF.md` §3): the plan "was reviewed four times, and each round still found real
  seams … Expect the same here."

---

## 7. Doubts

- **Stale status lines.**
  - The plan's header still says "**Nothing here is built.**" and "revision 5", yet it was edited after sign-off
    twice: `6229d101`, 2026-12-01, the `RaggedOrPacked` note; `f7520d38`, content of 2026-12-03, the §9 additions.
  - Notes §8 still says §14 is "pending the maintainer"; §9 resolves it.
- **The precedence rule** "where the plan and the notes disagree, the notes win" (notes header, `K_BRIEF.md` §2)
  conflicts with the notes' own later sections. Notes §1 to §5 hold positions overturned in review:
  - §3f's slice table has the backend slice as K4 and the frontend slice as K5, the reverse of the built order;
  - §3c's field `shape`, and `fitting.pack_batch(oracle, batch, N)`;
  - §3d's kind-free `data_metric` and "exactly `z`'s shape" for the full weight (now `W`/`C` may be 1);
  - §1d's `DataSpace`.

  Notes §7 also lists the backend batch's fields ending in `mode_sizes`, then B2 (design F) removes that field. Only
  the latest entries hold.
- **Built differs from the plan** (checked briefly in the code; decided in the slices, outside my set):
  - `backend/packing.py` has eight checkers, not five: `check_probe_full_weight`, `check_apply_full_weight` and
    `check_entries_full_weight` are added.
  - The frontend batch has an `unpack` method (`K_ARC_DECISIONS.md` 120).
  - `sampling_variables.frame_padded_width(frame)` is a new public reader (decision 145(b)).
  - The design document should be written from the code and the K-slice records, not from this plan alone.
- **K7 as built is not K7 as planned.** The plan's prototype `packing_audit/junk_in_plugin.py` and "hostile fixtures
  by default" were revised into the lean design (decisions 177 and 178, outside my set). Plan §10's Part 3 item "an
  audit … with the plugin of `packing_audit/`" may therefore point at a withdrawn tool.
- **Masking by selection** is stated as settled throughout my set (the engine's "one mechanism"). After K7 the
  library-wide masking mechanism became a standing open question (decision 220). The plan's user contract ("the
  padding of cores must be finite, because the rest of the uniform library masks by a product") depends on how that
  question is answered.
- **The Part 3 upstream list** (plan §10) may be partly overtaken by the post-K7 padding fixes (`b58752e3` and
  neighbours). I could not determine which items remain.
- **The sampling audit's decisions 3 and 4** were "pending with the maintainer" at planning time. My set does not say
  whether they were answered.
- **`from_t3`:** my documents describe it in a few words only. The fuller statement is in `TARGET_DECISIONS.md`
  (2026-11-21). Its commit subject said "a slice after P16"; the plan moved it after K7.
- **`K_BRIEF.md` stale details:** "the last full gate on record is M5's (1,979 passed)"; disk figures; an older
  session's scratch path. These are ephemeral, and stale after the arc.
- **Plan §11's attribution.** Every row says "the maintainer". Notes §5 and plan §12 show that several of those
  details (the `k!` placement, field orders, the list of supersessions) were Claude's, accepted later in a block.
