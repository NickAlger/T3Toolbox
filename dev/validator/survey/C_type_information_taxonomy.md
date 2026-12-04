# C. A taxonomy of the type information the language does not express

**Status.** Survey for the validator framework (planning, not building). Written 2026-12-03 against the working tree
of branch `k4-wip` as it stood (the K arc's uncommitted changes included). Read-only everywhere else; nothing here is
a decision. Sources: the docs and dev notes listed in the brief, then the code (`backend/probing.py`, `packing.py`,
`contractions.py`, `sampling_variables.py`, `jets.py`, `stacking.py`, `common.py`, `ufv_masking.py`, `safety.py`,
`tucker_tensor_train.py`, `frame_variations_format.py`, `uniform_tucker_tensor_train.py`, `fitting.py`). A few
claims were confirmed with a tiny numpy script (marked "verified").

## How to read an entry

Each kind has: **What** (with a code site), **Carried by**, **Notation today**, **Class**, **Checked today**, and
**Verdict** (should a validator check it, and at what cost).

**Class** is three letters of information, in this order:

- **Decidability.** `S` = structure: container types, lengths, ndims, shapes, dtypes, array class. Decidable at jax
  trace time, so free per call under `jit` (eager, it costs Python overhead only). `H` = host value: Python ints and
  strings, sharing labels, the static `shape` tuple, and the host numpy masks. These are values, but concrete at
  trace time, so they are just as free under `jit`. (This middle class matters: mask content looks value-dependent
  but is not.) `V` = device value: array contents (orthogonality, index ranges, padding zeros). Eager only, skipped
  under a trace, costs at least a pass over the data.
- **Scope.** `local` (one argument) or `relational` (between arguments, or between an argument and a static).
- **Observability.** `obs` = a check on the arrays can see a violation. `obs~` = observable only when some sizes
  happen to differ; with equal sizes a violation passes every shape check (the common case at minimal ranks or
  square problems). `nom` = nominal: pure meaning, invisible to any inspection of the arrays.

**Failure modes** when unchecked: *deep* (an exception far from the cause, usually inside an einsum), *silent
broadcast* (a size-1 axis or a right-aligned lower-rank array is broadcast), *silent wrong* (a wrong number, no
error), *accepted* (taken, and happens to work).

One fact sets the stakes for many entries: numpy's einsum broadcasts a size-1 axis against any extent on **any**
label, not only under `'...'` (verified: `np.einsum('i,i->', ones(1), ones(3))` is `3.0`), and so does `contract`
(verified: `contract('Wi,Wi->W', ones((1,3)), ones((4,3)))` has shape `(4,)`). Every "equal size" contract that is
not checked is therefore a silent-broadcast hazard whenever one side is 1, not merely a deep-error hazard.

---

## A. Containers and records

### A1. Container form of a per-mode object

- **What.** A per-mode object (the sample `ww`, an entries index, a probe `z`, `y`, `r`, `c`, a full weight) comes
  ragged (a tuple or list of `d` arrays) or packed (one array, mode axis first, edge zero-padded); "the container is
  the form" (`backend/packing.py:9-16`). Apply's and entries' objects of the type of `z`, and the block weight, are
  one array with no forms (`sampling_variables.py:1219-1222`). The entries index is numpy's multi-index (a tuple of
  `d` integer arrays) on ragged, one `(d,)+W` array on uniform.
- **Carried by.** Every sampling argument and output; `HeldVariables` slots; batches.
- **Notation today.** `len=d, elm_shape=...` vs `shape=(d,)+...`; the aliases `Vectors` and `RaggedOrPacked`
  (`common.py:80-86`); the frontend class `PackedVectors`.
- **Class.** S, local (relational to the layer, A2/F6), obs.
- **Checked today.** Yes on the sampling path: `packing._form`, `_require_ragged_engine_sample`
  (`sampling_variables.py:1857-1882`), `_require_per_mode` (`probing.py:421-430`), the uniform frontend's
  `_require_packed` (`uniform_tucker_tensor_train.py:340-361`). TypeError by house rule (`packing.py:57-59`). Not
  on the core containers: `TuckerTensorTrain` accepts lists and keeps the list inside the frozen object (verified).
  `jets.py:25-34`: a tuple given with `kind='apply'` "is not guarded against" and may read the mode axis as a jet axis
  (silent wrong when the modes have equal sizes).
- **Verdict.** Always. Free (`isinstance`). Normalize list to tuple at construction.

### A2. Record arity and call type

- **What.** Raw records have fixed arities whose count carries meaning: a ragged frame is 4 stores `(D,U,L,R)`, a
  corewise point 2 `(B,G)`; a uniform frame 6, a uniform point 4. "A count of four is a ragged frame or a uniform
  point, which only the layout tells apart" (`sampling_variables.py:1802-1834`). A direction is a pair of core tuples,
  never a `TuckerTensorTrain` (`tucker_tensor_train.py:73-90`).
- **Carried by.** `frame`/`x` of every sampling function, `core_directions`, `variations`, UT3 `.data`.
- **Notation today.** Role comments (`# the base point: (D, U, L, R)`), the aliases `UT3Data`, `UFrameData`,
  `FrameData`, `Cores`, `Tangent`.
- **Class.** S, local, obs.
- **Checked today.** Yes in the engine (`frame_form`, ValueError) and for `core_directions` (TypeError).
- **Verdict.** Always. Free.

### A3. Slot order inside a record

- **What.** Canonical orderings: `(tucker_cores, tt_cores)`, `(D, U, L, R)`, `(V, H)`, frame-first pairs; "pass
  `.data` straight through, do not reorder" (`batching_and_stacking.md` §9). Slots of different ndim (Tucker vs TT)
  cannot be swapped unseen; `U`, `L`, `R` are all 3-tensors, `L[i]` is `(rL_i,nD_i,rL_(i+1))`, `R[i]`
  `(rR_i,nD_i,rR_(i+1))`, `U[i]` `(rL_i,nU_i,rR_(i+1))` (`SAMPLE_VARIABLES.md` §1). At a minimal frame `rL = rR` and
  `nU = nD`, so the three have one shape and a swap is invisible.
- **Carried by.** Frames, variations, weights `(down, up, left, right)`, `HeldVariables` pairs `g`, `JtJp`, `Kp`.
- **Notation today.** Docstrings, the order of names in role comments, CLAUDE.md's "canonical orderings".
- **Class.** S, relational (between slots), obs~.
- **Checked today.** Partly, through the cross-slot size checks of `T3Frame.validate`
  (`frame_variations_format.py:550-576`: `U[i].shape[-3] == L[i].shape[-3]`, `U[i].shape[-1] == R[i].shape[-1]`),
  which see a swap only when sizes differ. Silent wrong otherwise.
- **Verdict.** Always check what sizes allow; the residue is nominal (section B). Free.

### A4. Sequence lengths in `d`

- **What.** Lengths are tied to `d`: cores `d`; bonds `d+1` (TT ranks, `mu`, `nu`, `tt_edge_mask`, `T3Weights.tt`);
  `d-1` (bond factors, `backend/fv_operations.py:785`); `len(order) = m`. Frame weights `d` per family.
- **Carried by.** Every core tuple, per-mode object, bond-indexed variable, weight, mask, rank tuple, rank cap.
- **Notation today.** `len=d`, `len=d+1`, `len=d-1`; `# scalar caps all, or len=d+1`.
- **Class.** S (H for rank tuples), relational (to `d`), obs.
- **Checked today.** Mostly: `TuckerTensorTrain.validate` (`tucker_tensor_train.py:894-904`), `T3Frame.validate`
  (`frame_variations_format.py:486-496`), `check_fv_pair` (1271-1275: "a zip over the holes would silently compare
  only the first min(d)"), `tree_zip` (`stacking.py:523-527`), weights (`tucker_tensor_train.py:5114-5116`). The
  failure mode it guards is Python's `zip` truncating silently.
- **Verdict.** Always. Free.

### A5. Index alignment between `d`- and `(d+1)`-indexed families

- **What.** Site `i` reads bonds `i` and `i+1`: `H[i]` is `(rL_i, nD_i, rR_(i+1))`; the variation masks are
  `(down, up, left[:-1], right[1:])`, a "gauge shift" that "was previously open-coded at four sites"
  (`ufv_masking.py:27-37`); a tangent metric slices `left = tt[:-1]`, `right = tt[1:]`
  (`frame_variations_format.py:1612-1620`); the carriers `L[d-1]` and `R[0]` are frame-internal and excluded from
  orthogonality and from weights (`frame_variations.md`, "`d` cores, `d+1` bonds").
- **Carried by.** Variations vs frames, variation masks vs frame masks, frame weights vs T3 weights, bond variables vs
  site variables in the sweeps.
- **Notation today.** Indexed symbols with offsets in comments (`rR(i+1)`), docstrings.
- **Class.** S, relational, obs~ (an off-by-one shift is visible only where adjacent bonds differ in size).
- **Checked today.** Indirectly, by the hole-shape checks (`check_fv_pair`, `_check_stacks`). Silent wrong under
  uniform interior ranks.
- **Verdict.** Always, through a shape language whose symbols carry index offsets (`rR[i+1]`), so that each check
  states the alignment instead of re-deriving it. Free.

### A6. Trees of objects, and the meaning of a tuple

- **What.** `backend/stacking.py` treats any non-string sequence as a branch (`stacking.py:39-42`), but a T3's
  `.data` is itself nested tuples, so where a tree of objects ends and an object begins is set by a `leaf_structure`
  template (`apply_func_to_leaf_subtrees`, 128-132). `tree_zip` returns pairs, which the same machinery would read as
  branches. `stack(T, axes)` needs `len(axes)` = the number of stacking levels.
- **Carried by.** `stack`/`unstack`, `T3Tangent.stack_*`, `T3Frame.stack`, `tree_zip`.
- **Notation today.** `# nested tuples of leaves`, `# len=num stacking levels`.
- **Class.** S, relational (two trees), the tuple's role (branch vs record) nom unless a template is given.
- **Checked today.** Structure equality yes (`trees_have_same_structure`, `tree_zip` raises). The depth is trusted.
- **Verdict.** Always at the tree functions, with the template mandatory. Free.

### A7. Argument presence, exclusion and dependency

- **What.** Which optional arguments must, may or must not be given, as a function of the request: `r` needs `y` or a
  held `r` ("`'r' needs the argument y`", `sampling_variables.py:834-860`); a corewise point takes `core_directions`,
  never `variations` (1669-1671); `Vc` is read only by probe's `z` and otherwise "accepted, as any argument nothing
  wanted reads" (1994-1997); `held` must be a `HeldVariables` (1665-1666).
- **Carried by.** The engine's keyword arguments; the fitting layer's optional data.
- **Notation today.** Docstrings; `# presence only` comments in `computed_names` (1738-1752).
- **Class.** H, relational, obs.
- **Checked today.** Yes, through the declared rule graph's closure. Unread arguments are accepted silently.
- **Verdict.** Always. Free (the closure is cached).

---

## B. Axes and sizes

### B1. Number of axes per element

- **What.** An element's ndim is the sum of its groups' lengths plus its core axes: `len(F)+len(W)+len(K)+len(C)+1`
  for a probe output. The frontends require only a minimum (`len(G.shape) < 3` raises,
  `tucker_tensor_train.py:906-911`): extra leading axes become the stack.
- **Carried by.** Every array argument.
- **Notation today.** Implicit in `elm_shape=...`; exact in `GroupLengths`.
- **Class.** S, local given the group lengths, obs.
- **Checked today.** Exactly where group lengths are pinned: `jet_contract` (`contractions.py:870-874`), the engine
  (`_check_stacks`, `sampling_variables.py:1153-1159`, 1184-1189). Elsewhere the excess is absorbed into a group,
  which is a group-identity question (C1).
- **Verdict.** Always, once the group lengths are known (C2). Free.

### B2. Named single axes and their equality across arguments

- **What.** Mode sizes `N_i`, Tucker ranks `n_i` (frame: `nD_i`, `nU_i`), TT bonds `r_i` (frame: `rL_i`, `rR_i`), and
  their equalities: bonds chain (`tucker_tensor_train.py:913-919`), Tucker edges match (928-935), `ww[i]`'s last axis
  is `D[i]`'s (`sampling_variables.py:1190-1192`: "a size-1 mode axis would broadcast too"), variations fit the
  frame's holes (`frame_variations_format.py:1277-1291`), weight widths match ranks (`tucker_tensor_train.py:5117-5122`).
- **Carried by.** Cores, variations, directions, samples, data, weights, edge variables.
- **Notation today.** Lowercase indexed symbols in comments (`ri`, `nDi`, `Ni`); the engine's `_SHAPES` table names the
  size of each variable by symbol (`sampling_variables.py:781-824`).
- **Class.** S, relational, obs.
- **Checked today.** Yes at construction and on the engine path. Unchecked sites fail deep or by silent broadcast.
- **Verdict.** Always. Free. This is the core of what a shared-symbol shape language buys (section C).

### B3. Edge family, or basis, of an axis

- **What.** Two axes of one edge in different bases are different types even with equal sizes: a bond in the `L` or
  the `R` basis, a Tucker edge in the `D` or the `U` basis (`SAMPLE_VARIABLES.md` §2, §7). The arrow checker of
  `TYPE_CATALOG.md` §9 rejects `mu` swept through an `R` core, `nu_L` where `nu` is wanted, a bond variable from the
  neighbouring bond, `mu + mu_R_dot`. At a minimal frame `rL = rR` and `nD = nU`, so none of these is visible.
- **Carried by.** Frame stores, variations, every edge variable, frame weights (`down`↔`nD`, `up`↔`nU`, ...).
- **Notation today.** The size symbols (`rL`, `rR`, `nD`, `nU`), the basis in a variable's name (`nu_L`, `eta_D`),
  the `_SHAPES` size column.
- **Class.** S, relational, obs~ (nom at minimal ranks).
- **Checked today.** Only through sizes. Silent wrong when sizes coincide.
- **Verdict.** Runtime: check the sizes (free). The residue needs a static lint over declared basis symbols
  (section B).

### B4. Boundary bonds `r_0`, `r_d`

- **What.** A T3 may have `r_0, r_d > 1`, read as contracted with vectors of ones (verified: `tt_ranks (3, 2, 2)` is
  accepted and `to_dense` sums the tail); `to_dense(squash_tails=False)` keeps them as axes. A frame's boundary bonds
  must be 1 (`uniform_padded_frames.py:202`); sweeps start from ones (`mu[0] = 1`, `nu[d] = 1`).
- **Carried by.** TT cores, frames, target rank tuples (`T3Frame.padded`: `# len=d+1, target (boundary 1)`).
- **Notation today.** Comments and docstrings; the glossary's "boundary bonds".
- **Class.** S (H for rank tuples), local, obs.
- **Checked today.** Partly (the padded-frame code). Elsewhere accepted.
- **Verdict.** Always where a function requires 1; declare it per function. Free.

### B5. Size inequalities and containment

- **What.** Order relations, not equalities: `0 <= N_i <= N` (`uniform_tucker_tensor_train.py:155-158`, 524-527);
  `N >= max N_i` when packing (`packing.py:284-286`); `1 <= max_rank <= min(N, M)` (`signature_style.md:36`); target
  ranks contain `x_old`'s structure (padded frames); the four feasibility inequalities of an orthonormal core
  (`frame_variations.md`, "Four rank stores": violate one and orthogonality "fails outright"); a group ceiling.
- **Carried by.** Padded widths, rank caps, target ranks, frame stores.
- **Notation today.** Constraint comments (`# 1 <= max_rank <= min(N,M)`), docstrings.
- **Class.** S/H, relational, obs.
- **Checked today.** The padding and containment ones yes. Minimality is never enforced, by ruling
  (`numerical_contracts.md`, "Minimal ranks: the settled verdict").
- **Verdict.** Always for the preconditions; never for minimality. Free.

---

## C. Axis groups

### C1. Group identity and the frame-inner order

- **What.** Which leading axes belong to which group, in the fixed order `P + W + K + C` before the core axes (`P`, the
  jet axes, leads; on the uniform layout `d` leads everything). The engine anchors each group on one operand: `W` on
  `w[0]` after its `m` jet axes, `C` on `D[0]`, `K` on `V[0]` (`sampling_variables.py:1094-1103`). Without anchors the
  order is meaning only: "a `y` with no `C` on a stacked model, with `W` of the size of `C`, would be read along `C`
  with no error" (`sampling_variables.py:1237-1240`).
- **Carried by.** Every batched array.
- **Notation today.** Capital letters in shape comments, body-local suffixes (`mu_WCa`), `contract` strings.
- **Class.** S, relational, obs~: once lengths are pinned, two groups of equal size on one operand in the wrong
  order are invisible.
- **Checked today.** Lengths via anchors, and per-axis extents by `contract` (a transposed `W=(2,3)` vs `(3,2)`
  raises, `grouped_contractions.md` §4). Order with equal sizes: no.
- **Verdict.** Always pin via anchors. The residue is nominal (section B).

### C2. Group lengths and how they are recovered

- **What.** Group lengths are rarely given; they are recovered: `contract` solves them from ndims and raises, naming
  `len_<G>=`, when the subscripts alone cannot (`grouped_contractions.md` §3); `GroupLengths` pins all four
  (`contractions.py:507-536`); `K` is the variation stack minus the frame stack, the frame stack being the trailing
  suffix (`check_fv_pair`, `frame_variations_format.py:1257-1267`; `_read_K`, `sampling_variables.py:1048-1075`).
  The split can be invisible without the right partner: a `K + C` frame weight "reads as `C_w = K + C`" to the
  variations, and only `check_fw_pair` beside the frame can reject it (`frame_variations_format.py:1662-1689`).
- **Carried by.** Every call with more than one group.
- **Notation today.** `len_W=`, `GroupLengths(P, W, K, C)`, the trailing-suffix rule in docstrings.
- **Class.** S, relational, obs (given the partner that pins it).
- **Checked today.** Yes where the partner is present.
- **Verdict.** Always. Free. The validator should require that every group of a declaration have an anchor.

### C3. Agreement vs broadcast, per argument

- **What.** Whether a group's axes must equal the anchor's exactly, or may be 1, or may be absent, is a per-argument
  property: the engine requires exact equality for `C`, `W`, `K` ("a size-1 axis ... would otherwise broadcast in a
  contraction and give a wrong answer with no error", `sampling_variables.py:1133-1137`); `y` may have `C` axes of 1
  (1232-1258); the full weight `W` and `C` axes of 1 (1261-1288); the block weight is exact (1291-1309); a
  `T3Weights` stack equals the train's or is `()` (`tucker_tensor_train.py:5123-5127`); a `T3FrameWeights` stack
  equals the frame's exactly (`check_fw_pair`); the backend allows heterogeneous but broadcastable stacks within one
  record, the frontend requires one `stack_shape` (`batching_and_stacking.md` §5). `contract` itself broadcasts.
- **Carried by.** All batched arguments.
- **Notation today.** Prose: "each C axis C's size or 1", "never K".
- **Class.** S, relational, obs.
- **Checked today.** On the engine and weight paths, yes. Elsewhere silent broadcast.
- **Verdict.** Always. Free. The shape language needs a per-group broadcast mark (exact, may-be-1, may-be-absent).

### C4. Optional and flag-dependent groups

- **What.** A group present only for some arguments or settings: `c` is `F+W+[K]+C+(Ni,)` (`probing.py:131`); blocks
  gain `[W]` with `sum_over_samples=False` (`probing.py:133-136`); `K` sits on what depends on the direction (the dot
  and tilde-dot grades, `Jp`, a seed made from `Jp`; `SAMPLE_VARIABLES.md` §7); with `sum_over_samples=False` the `W`
  of a residual becomes the `K` of the output tangent (`batching_and_stacking.md` §11). `y` and the full weight never
  carry `K`.
- **Carried by.** Transposes, Hessian blocks, held variables.
- **Notation today.** `[G]` in shape families (glossary, Symbols).
- **Class.** S + H (the flag), relational, obs.
- **Checked today.** Implicitly, by the engine's computed expected shapes (`_shape`, 1318-1343).
- **Verdict.** Always, with the declaration evaluated at the flag's value (H2). Free.

### C5. Group emptiness requirements

- **What.** Some operations need a group empty: `rtol` "requires unstacked" (`t3_linalg.py:303`,
  `tucker_tensor_train.py:2168-2169`); the four optimizers refuse a stacked point (glossary, "stacked point"); a
  uniform object cannot be `vmap`-ed over its stack (`batching_and_stacking.md` §7).
- **Carried by.** Truncation tolerances, optimizers.
- **Notation today.** `# requires unstacked`.
- **Class.** S, relational (conditional on another argument), obs.
- **Checked today.** In the frontends.
- **Verdict.** Always. Free.

---

## D. Jets

### D1. The jet shape `order` and the box `F`

- **What.** `order` is a tuple of nonnegative integers, one per jet variable, never an int or a list, never bool;
  `F = order + 1` (`contractions.py:539-555`). Entries takes `()` only (`sampling_variables.py:1660-1661`);
  `len(order) == lens.P` (`contractions.py:864-865`).
- **Carried by.** Every sampling call, `jet_contract`, the fitting kinds.
- **Notation today.** `# the jet shape; F=tuple(n+1 for n in order)`.
- **Class.** H, local, obs.
- **Checked today.** Yes (TypeError / ValueError).
- **Verdict.** Always. Free.

### D2. Per-operand jet sizes

- **What.** Unlike `W`, `K`, `C`, the jet axes do not agree across operands: each operand has its own sizes, zero
  beyond them, and "an axis of size 1 is a variable it does not depend on" (`contractions.py:750-753`). The sizes are
  `F` for full jets, `F_in_i` for an input `w[i]`, `min(F_in_i, F)` for a leaf (`sampling_variables.py:1342`). A
  size-1 jet axis means a constant polynomial, not a broadcast: adding it to a full jet must touch slot 0 only, which
  broadcasting would get wrong.
- **Carried by.** Input jets, edge variables, outputs.
- **Notation today.** `F`, `F_in_i`, `min(F_in_i,F)` in shape comments; `P` for the group in families.
- **Class.** S, relational (to `order`), obs.
- **Checked today.** At least one slot per axis (`contractions.py:881-884`); "the jet sizes of the sample are not
  checked beyond their count" (`sampling_variables.py:1929-1930`).
- **Verdict.** Always (each size `>= 1`; outputs exactly `F`). Free. The shape language must not apply its group
  broadcast rule to `P`.

### D3. Jet axis vs regular axis

- **What.** Whether a leading axis is a jet axis or a stack axis. Fixed by position and `GroupLengths` when given;
  otherwise by `kind`: "`kind` says which type an object is of ... the object itself is never looked at"
  (`jets.py:25-34`). A 1-D residual weight binds to the order axis for derivative kinds and to the mode axis for plain
  probe (`fitting.py:618-622`).
- **Carried by.** Data, weights, jets handed to `jets.py`.
- **Notation today.** `P` / `F` leading in families; `kind`.
- **Class.** S + H, relational, obs~ (a swap with equal sizes is invisible).
- **Checked today.** Ndim against `lens` in `jet_contract`; the `kind`-vs-container mismatch in `jets.py` is not.
- **Verdict.** Always for the container mismatch (A1); the equal-size residue is nominal.

### D4. Exact polynomial vs truncated jet

- **What.** "The truncation is the caller's: every operand is taken as an exact polynomial, so the output's box must
  not exceed that of an operand that is itself a truncation (a full jet), which this function cannot see"
  (`contractions.py:760-763`). An affine input jet is exact; a full jet of the same size may be a truncation.
- **Carried by.** `jet_contract` operands.
- **Notation today.** Docstrings only.
- **Class.** nom, relational.
- **Checked today.** No. Silent wrong (too-high orders read garbage).
- **Verdict.** Never at runtime; declare it (inputs exact, edge variables truncated at `F`) for a lint.

### D5. Taylor coordinates vs derivative coordinates

- **What.** The library works in Taylor coefficients; derivative data differ by `t!` per slot. "Derivative data passed
  to a fit unconverted are read as Taylor coefficients ... The library cannot detect this" (`jets.py:143-144`).
- **Carried by.** `y`, validation data, block weights of derivative kinds.
- **Notation today.** Docstrings; the converter names (`derivatives_to_taylor`, `prepare_*_derivative_data`).
- **Class.** nom, local.
- **Checked today.** No. Silent wrong.
- **Verdict.** Never at runtime. A tag at the boundary would remove it (section B).

### D6. Turned (stored flipped) vs forward order

- **What.** Tilde variables are dual jets stored with every jet axis flipped (`SAMPLE_VARIABLES.md` §7; decision 2.4
  in `TYPE_CATALOG.md` §12). The engine's converters are "for the engine's `w_tilde` and its held tilde variables,
  never for a transpose", which takes forward order (`jets.py:41-45`).
- **Carried by.** `HeldVariables` tilde slots; `w_tilde`.
- **Notation today.** The tag `turned` after the shape (`sampling_variables.py:936-942`).
- **Class.** nom, local.
- **Checked today.** No. Silent wrong.
- **Verdict.** Never at runtime. The slot name already acts as a tag inside the engine; a lint can track it.

---

## E. Algebraic type and role

### E1. Variance on an edge

- **What.** Whether a variable is a vector or a covector of its edge space, equivalently which way it travels along
  the edge's arrow: `w`, `xi`, `mu` vectors; `nu`, `eta`, `z`, `Jp` covectors (`SAMPLE_VARIABLES.md` §7;
  `TYPE_CATALOG.md` §2, §9). A contraction is well typed iff it joins the two ends of one arrow.
- **Carried by.** Edge variables, cores' legs, the sample and the outputs.
- **Notation today.** The letter of a variable's name; `V_i` vs `V_i*` in signatures.
- **Class.** nom, relational.
- **Checked today.** Not by the library. A review script checked the whole engine at order 2 (424 contractions,
  176 sums; `TYPE_CATALOG.md` §9).
- **Verdict.** Never at runtime. That script is the precedent for a static lint.

### E2. Primal vs dual space

- **What.** `X` (points and tangent coordinates) vs `X*` (blocks, gradients); `Y*` (measurements: `z`, `y`, `r`) vs
  `Y` (what a transpose takes: `c`); `P` vs `P*`; `E` vs `E*` (CP factors). Probe: `z[i]` is `P⊗V_i*`, `c[i]` is
  `P*⊗V_i`, `ww[i]` is `P_in_i⊗V_i`. Same shapes, so a swap runs: the doctests at `probing.py:211-225` and 340-351
  show `c` and `ww` swapped "runs and returns the transpose of a different problem".
- **Carried by.** Every sampling input and output; gradient blocks.
- **Notation today.** The algebraic type first in the comment (`# P*⊗V_i, len=d, ...`; `signature_style.md:90-106`).
- **Class.** nom, relational.
- **Checked today.** No. Silent wrong.
- **Verdict.** Never at runtime. Lint plus keyword-only parameters (section B).

### E3. Whether the data metric has been applied

- **What.** A transpose's `c` "carries no metric, and none is applied here: for the gradient of a weighted
  least-squares fit pass `batch.data_metric(r)`" (`probing.py:140-143`, 379-382). `M = gamma * block_weight**2 *
  full_weight**2` maps `Y*` to `Y`. The library itself identifies `Y` with `Y*` by the unit metric: `tv_probe_transpose`
  holds `c` in the `Jp` slot (`probing.py:171`), `t3_probe_corewise_hessian` in the `r` slot (410), and doctests pass
  `t3_probe(x, ww)` straight in as `c` (335).
- **Carried by.** `c` of every transpose and Hessian; the fitting layer's gradient path.
- **Notation today.** `Y` vs `Y*`; docstrings.
- **Class.** nom, relational (to the weights).
- **Checked today.** No. Silent wrong (an unweighted gradient for a weighted objective).
- **Verdict.** Never at runtime; lint, scoped to where weights exist.

### E4. Point vs direction

- **What.** A point's cores and a direction in them have one Python type and one shape: the aliases `Cores` and
  `Tangent` in `backend/optimizers.py:71-72` are the same `Tuple[Sequence[NDArray], Sequence[NDArray]]`. A
  `TuckerTensorTrain` holding a direction "is a trap (its `+` concatenates ranks)" (`tucker_tensor_train.py:77-79`).
  Passing the point as its own direction is sometimes intended (the Euler doctest, `probing.py:285`).
- **Carried by.** `x`, `core_directions`, `variations`, optimizer states.
- **Notation today.** Role comments (`# the point: X`), the aliases.
- **Class.** nom, relational.
- **Checked today.** Only the container guard against a `TuckerTensorTrain`.
- **Verdict.** Never at runtime beyond that guard; the frontend classes (`T3Tangent`) are the remedy where it matters.

### E5. Role among arguments of one type

- **What.** Two arguments of the same algebraic type and shape: the ambient transpose's `ww` and `c` are both
  `V_i, len=d, W+...` (`probing.py:178-179`); training vs validation data; the argument order of the transposes changed
  in this release (`probing.py:211-213`).
- **Carried by.** Transposes, fitting entry points.
- **Notation today.** Names and position.
- **Class.** nom, relational.
- **Checked today.** No. Silent wrong.
- **Verdict.** No validator can see it. Keyword-only parameters turn it into a name check (section B).

### E6. Basis and provenance agreement

- **What.** Two objects must be expressed in the same basis, or come from the same computation: singular-value weights
  pair only with a frame in the T3-SVD gauge, otherwise they "weight the wrong directions, silently"
  (`frame_variations_format.py:1631-1640`; `weighting.md`, "The gauge matters"); held variables are "shapes checked,
  values trusted" (`sampling_variables.py:1910`); the centers `Vc` must agree with `(D, L)`, "an error in safe mode"
  (`SAMPLE_VARIABLES.md` §1, a refactor decision); tilde names mean the residual's application (§5.3).
- **Carried by.** Frame weights, held variables, `Vc`, sweeps reused across calls.
- **Notation today.** Docstrings.
- **Class.** V where a cheap witness exists (`Vc` against `(D, L)`: one contraction), nom otherwise (a held sweep at
  another sample with equal shapes).
- **Checked today.** No (the `Vc` check is decided, not yet seen in code).
- **Verdict.** Safe mode where a witness costs no more than the operation; never otherwise.

---

## F. Uniform layout

### F1. The `d`-leading layout

- **What.** Supercores are `(d,) + stack + core`, ragged cores `stack + core`; "inside a uniform object, the stack axes
  are offset by one" (`uniform_supercore_layout.md`, "The cost"). Uniform blocks are `(d,)+[W]+[K]+C+core`
  (`ut3_sampling.py`, `ut3_apply_corewise_transpose`). `vmap` over axis 0 slices `d`, not the stack.
- **Carried by.** Every uniform supercore, packed per-mode object, uniform mask.
- **Notation today.** A leading `(d,)` or `d` in suffixes (`dWCa`).
- **Class.** S, local, obs~ (`d` and a stack axis of the same size).
- **Checked today.** By `validate` shape cross-checks (`uniform_tucker_tensor_train.py:529-544`).
- **Verdict.** Always. Free.

### F2. Padded widths vs real sizes

- **What.** A padded axis has width `N` (or `n`, `r`); its real size travels beside it, because "a zero of the padding
  cannot be told apart from a zero of the data" (`packing.py:32-35`): the static `shape` tuple of a uniform tensor,
  `PackedVectors.mode_sizes` (`uniform_tucker_tensor_train.py:122-123`), the masks for ranks.
- **Carried by.** Packed per-mode objects, supercores.
- **Notation today.** `N` vs `Ni`; `PackedVectors`; `# len=d; ... real mode dims`.
- **Class.** H, relational, obs where the side information is present, otherwise not at all.
- **Checked today.** The frontend compares mode sizes and `N` (`_require_packed`, 355-360). The backend engine checks
  `d` and `N` of a packed sample but not its widths (`sampling_variables.py:1199-1202`, 1929-1930).
- **Verdict.** Always where side information exists. A bare packed array has none: that is why the wrapper exists.

### F3. Mask representation

- **What.** Masks have fixed shapes (`(d,)+C+(n,)`, `(d+1,)+C+(r,)`), dtype bool, live on the host as numpy, are never
  traced, and are held read-only "so an aliased writeable caller array mutated in place" cannot leave a stale jit key
  (`uniform_tucker_tensor_train.py:408-417`). `_is_static_leaf` classifies a leaf as static by type and dtype: Python
  int/bool or a numpy bool array; an integer numpy array stays traced (`common.py:720-729`).
- **Carried by.** `UT3Masks`, frame and variation mask holders, weights' masks, raw `.data[3]`.
- **Notation today.** `HOST bool, static` (`signature_style.md:81-88`).
- **Class.** S, local, obs.
- **Checked today.** Yes: bool dtype (`validate`, 513-517), concreteness (`require_concrete_masks`,
  `common.py:780-803`), device arrays refused in aux (`common.py:659-662`).
- **Verdict.** Always. Free.

### F4. Mask content

- **What.** Real slots form a prefix (canonical) or not (gappy, after `+` or `kronecker`); ranks are `mask.sum(-1)`
  and may vary along `C`, never along `K` (glossary, "varying-rank stack"); tangent `+`/`-` and weight absorption need
  equal masks, since padding would "silently zero a real slot" (`weighting.md`, "On the uniform layer";
  `uniform_masks_vs_ranks.md`, "The one precondition"); variation masks are derived from the frame's (A5).
- **Carried by.** Uniform objects.
- **Notation today.** Prose ("prefix", "gappy", "same-mask").
- **Class.** H, relational, obs. Values, but host-static: decidable at trace time.
- **Checked today.** Same-mask yes (structural, both modes). Prefix-ness is an output property, "never an input
  assumption" (glossary, "prefix mask").
- **Verdict.** Always. Free under `jit`; `O(mask size)` eagerly.

### F5. Padding contents

- **What.** Padding is don't-care but must be finite ("`0 × NaN = NaN`", `uniform_equivalence_contract.md`, "The fill
  must be finite"). Packers write exact zeros (`packing.py:46-48`); `PackedVectors` padding "is not checked ... a
  non-finite value there is not guarded against" (`uniform_tucker_tensor_train.py:80-82`); `reciprocal` guards it.
- **Carried by.** Supercores, packed per-mode objects.
- **Notation today.** Prose.
- **Class.** V, local, obs.
- **Checked today.** No. Silent NaN.
- **Verdict.** Safe mode at most (one `isfinite` pass over the padding); arguably never.

### F6. Form mirroring

- **What.** An output's form follows its input's: `ut3_probe` "MIRRORS `ww`" (`ut3_sampling.py:69-78`);
  `RaggedOrPacked` means "the same form in and out", mixed forms a structural error (`common.py:80-86`; `xcat`,
  371-389); a batch's per-mode members are in one form (`fitting.py:265`).
- **Carried by.** Uniform backend sampling functions, batch helpers.
- **Notation today.** `MIRRORS`, the TypeVar.
- **Class.** S, relational (input to output, and between inputs), obs.
- **Checked today.** Between inputs yes; the output rule holds by construction.
- **Verdict.** Always between inputs. Free.

---

## G. Array representation

### G1. Element dtype

- **What.** The library is real (`TYPE_CATALOG.md` §1: "The cores are real"), but nothing refuses complex cores, and
  then `norm` is silently wrong (verified: `39.53` against the dense `40.61`). Integer cores are accepted (verified).
  An entries index is integer and not bool (`sampling_variables.py:1621-1623`); masks are bool. Outputs take the
  lowest floating precision among the counted inputs (`sampling_variables.py:1933-1936`; `jets.py:234-246`), so
  float32 cores with float64 samples give float32 (verified). The safety tolerance is chosen by array module, not
  dtype (`safety.py:27-32`), so numpy float32 operands are checked at the float64 tolerance.
- **Carried by.** Every array.
- **Notation today.** `int`, `bool` in comments where load-bearing; otherwise nothing.
- **Class.** S, local (relational for promotion), obs.
- **Checked today.** Index and mask dtypes yes; real-vs-complex no.
- **Verdict.** Always: refuse complex and non-numeric where the math is real. Free. Consider keying tolerances on
  dtype.

### G2. Array module: numpy vs jax

- **What.** Dispatch is inferred from the inputs (`tree_contains_jax`, `common.py:446-449`); mixing is allowed and jax
  wins (verified: a T3 with one jax core is accepted, `to_dense` returns jax). `HOST` arguments must be numpy.
- **Carried by.** Every array; `HOST` arguments.
- **Notation today.** `HOST`; no tag means polymorphic.
- **Class.** S, local, obs.
- **Checked today.** `HOST` yes (masks); mixing not refused by design.
- **Verdict.** Always for `HOST`. Free.

### G3. Traced vs concrete

- **What.** Some arguments must be concrete: masks, ints read with `int()`, an index whose range is to be checked ("a
  jax index (maybe traced) cannot be checked for its range", `sampling_variables.py:1620`). Numerical checks skip
  under any trace (`safety.py:207-216`).
- **Carried by.** Masks, static ints, the entries index, every numerically checked operand.
- **Notation today.** `static`; prose.
- **Class.** S, local, obs (`isinstance(x, jax.core.Tracer)`, plus the jit probe in `safety.py:170-192`).
- **Checked today.** Yes for masks; the rest degrade to "skip".
- **Verdict.** Always where concreteness is required. Free.

### G4. Python int vs numpy int vs 0-d array vs number

- **What.** Static integers must be Python ints (or are normalized to them) because they key caches: `order` accepts
  numpy integers, refuses `bool` (`contractions.py:550-555`); `_read_int` refuses `bool` (`packing.py:195-201`); mode
  sizes refuse arrays because "a jax array of them may be traced" (`packing.py:299-300`); `GroupLengths` holds plain
  ints (`contractions.py:535`). Conversely a Python number stands for a 0-d array where one array is due
  (`packing.py:172-178`).
- **Carried by.** Shapes, orders, widths, group lengths; scalar data.
- **Notation today.** Python annotations (`int`, `Tuple[int, ...]`), partly.
- **Class.** S, local, obs.
- **Checked today.** Yes on the sampling path; ad hoc elsewhere.
- **Verdict.** Always, with normalization at entry. Free.

### G5. Mutability, aliasing and ownership

- **What.** Masks are copied read-only (F3); packers return new arrays and unpackers return views, "copy one before
  writing" (`packing.py:46-48`); a shared T3's group factors are the same array object (`sharing.md`:
  `xs.data[0][0] is xs.data[0][1]`); frozen classes keep the caller's arrays (and lists, verified), so a cached
  property such as `T3Frame.orthogonality_residual` would go stale if a core were mutated in place.
- **Carried by.** Every class that caches a derived value; shared factors.
- **Notation today.** Docstrings.
- **Class.** S (identity, write flags), relational, obs~.
- **Checked today.** By construction for masks only.
- **Verdict.** Never as a runtime check; enforce by construction (read-only copies) where a cache or a jit key depends
  on it.

---

## H. Static configuration and pytree status

### H1. Enumerated option strings

- **What.** `kind` in `('probe', 'apply', 'entries')` (`sampling_variables.py:1657-1658`), `over_orders` in
  `('scan', 'loop')` (`contractions.py:859-860`), `hessian`, `step_control`, `g0_reference`, directions, `update`
  letters `D`, `U`, `L`, `R`.
- **Carried by.** Options everywhere.
- **Notation today.** `# 'left' | 'right'`; `typ.Literal` in one place (`packing.form_of`).
- **Class.** H, local, obs.
- **Checked today.** Yes.
- **Verdict.** Always; `typ.Literal` would make most of them annotations rather than comments. Free.

### H2. Types indexed by a static argument

- **What.** A signature is a function of statics. `kind` sets the type of `z`, `y`, `c` (probe: a `len=d` tuple
  `F+W+C+(Ni,)`; apply: one array `F+W+C`; entries: `W+C`; `sampling_variables.py:1899-1904`, `jets.py:11-14`);
  `order` sets `F`; `sum_over_samples` adds `[W]`; the call form (frame or point) decides which variable names exist
  (`SAMPLE_VARIABLES.md` §9).
- **Carried by.** The engine, the kind-generic fitting functions.
- **Notation today.** `# Y*, of the type of z: probe ...; apply ...` (`signature_style.md:93`).
- **Class.** H, relational, obs.
- **Checked today.** Yes, inside the engine, by computing expected shapes from a `_Setting` (`sampling_variables.py:
  1027-1040`, 1318-1363).
- **Verdict.** Always. This is the key design requirement for a declaration language: dependent types over statics.

### H3. Structured specifications

- **What.** `sharing`: a `len=d` tuple of hashable labels, groups of equal `N_i` and `n_i` (`numerical_contracts.md`,
  "The shared (SF-T3) surface"); rank caps: an int or a `len=d` / `len=d+1` sequence (`t3_svd.py:40-41`); the residual
  weight `ω[mode, order]`: 1 or at least `d` rows (extra rows ignored), 1 or `order+1` columns, and a 1-D weight binds
  by kind (`fitting.py:618-650`); positive tolerances (`safety.py:122-125`), `oversample >= 1`.
- **Carried by.** Truncation, sharing, fitting options.
- **Notation today.** Constraint comments and docstrings.
- **Class.** H, relational (to `d`, `shape`, ranks), obs.
- **Checked today.** Yes.
- **Verdict.** Always. Free.

### H4. Option compatibility and layer agreement

- **What.** Options valid only together: `curvature_damping` only with the exact Hessian, `tr_radius0` only with the
  trust region (`numerical_contracts.md`, "The exact Hessian"); `oversample` only with `method='swap'`
  (`tucker_tensor_train.py:2220-2222`). Layers must agree: point and geometry (`fitting.py:907-919`), point and batch
  form, mode sizes and `N` (`fitting.py:1000-1010`).
- **Carried by.** Optimizers, fitting, `t3m`.
- **Notation today.** Docstrings.
- **Class.** H, relational, obs.
- **Checked today.** Yes (structural errors).
- **Verdict.** Always. Free.

### H5. Pytree status, value identity and equality

- **What.** Each field is a traced leaf or static `aux_data`: masks, `shape`, geometries, kinds, `GroupLengths`,
  `PackedVectors.mode_sizes` are aux; cores, frames, sweeps, samples are leaves. Aux must hash by value, or a rebuilt
  object recompiles or, worse, "silently receives the other's compiled program" (`common.py:668-691`); device arrays
  may not be aux (`common.py:659-662`); runtime classes refuse `==` (`common.py:539-574`).
- **Carried by.** Every frontend class; backend parameter classes.
- **Notation today.** `static`, `aux`; mixin names.
- **Class.** S, local, obs.
- **Checked today.** At construction or first hash.
- **Verdict.** Always. Free.

---

## I. Numerical properties (value-dependent)

### I1. Orthogonality

- **What.** Each frame store orthonormal in its own unfolding, the carriers excluded (`is_orthogonal`,
  `frame_variations_format.py:351-390`); a T3's left or right orthogonal form. `t3svd(assume_orthogonal=True)` asserts
  right form and "is **not** checked" (`tucker_tensor_train.py:856-857`).
- **Carried by.** Frames; T3s given to orthogonality-assuming routines.
- **Notation today.** `ORTH` in the contract tables; checker names.
- **Class.** V, local, obs.
- **Checked today.** Safe mode at the manifold entry points; not for `assume_orthogonal`.
- **Verdict.** Safe mode, including `assume_orthogonal`. Cost: Gram products per core, cached per object.

### I2. Gauge conditions

- **What.** `D_i V_i^T = 0` and `L_i` left-orthogonal against `H_i` for `i < d-1`, relative to a scale that is the
  tangent's own norm or, for an arithmetic result, its operands' (`numerical_contracts.md`, "The gauge-check scale").
- **Carried by.** Variations at a frame.
- **Notation today.** `GAUGE`; `is_gauged`, `gauge_residual`.
- **Class.** V, relational (to the frame), obs.
- **Checked today.** Safe mode (`MANIFOLD.inner`, `norm`).
- **Verdict.** Safe mode. Cost: one contraction per core, cached.

### I3. Same frame

- **What.** Two tangents share a tangent space iff their frames are numerically equal (`safety.frames_equal`,
  `safety.py:226-239`), with an identity fast path; numerical, not structural.
- **Carried by.** Tangent arithmetic, `LocalModel` arguments.
- **Notation today.** `FRAMES`.
- **Class.** V, relational, obs.
- **Checked today.** Safe mode.
- **Verdict.** Safe mode. Cost: one pass over the frame cores unless identical.

### I4. Internal consistency of a multi-part object

- **What.** The parts of one object describe one thing: the four stores of a frame represent one base point ("four
  inconsistent stores give a wrong answer, with no error", `sampling_variables.py:1931`); `start_frame` represents
  `x0`, and `x0` is `x_old` zero-padded (safe mode, `numerical_contracts.md`, "The padded and aligned frames").
  `T3Frame.validate` checks shapes only.
- **Carried by.** Frames, padded starts, centers.
- **Notation today.** Docstrings.
- **Class.** V, relational (within one object), obs.
- **Checked today.** Safe mode for the padded starts; not for a hand-built frame.
- **Verdict.** Safe mode where a witness costs about one sweep; that covers the frame stores.

### I5. Tied factors

- **What.** Tucker factors numerically equal within each sharing group (`has_shared_tucker_factors`).
- **Carried by.** Shared points and frames.
- **Notation today.** `TIED`.
- **Class.** V, relational (to `sharing`), obs.
- **Checked today.** Safe mode at the grouped entry points.
- **Verdict.** Safe mode. Cheap (factor differences).

### I6. Minimal ranks

- **What.** Structural (integer arithmetic on ranks: H) vs numerical (an SVD: V). A precondition for nothing
  (`numerical_contracts.md`, "the settled verdict").
- **Carried by.** Any T3 or frame.
- **Notation today.** `minimal_ranks` vs `numerically_minimal`.
- **Class.** H / V, local, obs.
- **Checked today.** Diagnostic only.
- **Verdict.** Never.

### I7. Entries index range

- **What.** Each `index[i]` in `[-N_i, N_i)`, negative counted from `N_i`, not the padded `N`. A numpy index out of
  range raises `IndexError`; a jax one "cannot be checked ... one out of range reads a zero column"
  (`sampling_variables.py:1615-1634`).
- **Carried by.** The entries sample.
- **Notation today.** Docstrings.
- **Class.** V, relational (to `shape`), obs.
- **Checked today.** Numpy yes; jax no (silent zero).
- **Verdict.** Always on concrete input (cheap: `O(d |W|)`); for jax, only an opt-in debug path.

### I8. Finiteness and sign of values

- **What.** Data and weights finite; scalar options positive (`g0norm_*`, tolerances: structural errors). Real-slot
  zeros in a reciprocal are deliberately allowed, so infinite weights can be legitimate (`weighting.md`, "`reciprocal`
  guards the padding").
- **Carried by.** Data, weights, scalar options.
- **Notation today.** Prose.
- **Class.** H for scalars, V for arrays; local; obs.
- **Checked today.** Scalars yes; arrays no.
- **Verdict.** Always for scalars; never for arrays by default.

---

## Synthesis A. The kinds against the four axes

`Checked` uses: yes (structural, always), safe (safe mode), part (some sites), no. `Verdict` uses: always, safe, never,
lint (static analysis of declarations), wrapper.

| kind | decidability | scope | observability | checked today | verdict |
|---|---|---|---|---|---|
| A1 container form | S | local | obs | part (sampling yes; cores no) | always |
| A2 record arity / call type | S | local | obs | yes | always |
| A3 slot order | S | relational | obs~ | part | always + lint |
| A4 lengths in `d` | S/H | relational | obs | yes (mostly) | always |
| A5 `d` vs `d+1` alignment | S | relational | obs~ | part | always |
| A6 trees, tuple meaning | S | relational | obs / nom | part | always |
| A7 argument presence | H | relational | obs | yes | always |
| B1 ndim | S | local | obs | part | always |
| B2 named axes, equality | S | relational | obs | yes (constructors, engine) | always |
| B3 edge basis | S | relational | obs~ | sizes only | always + lint |
| B4 boundary bonds | S/H | local | obs | part | always where required |
| B5 size inequalities | S/H | relational | obs | part | always (not minimality) |
| C1 group identity, order | S | relational | obs~ | part | always + residue nominal |
| C2 group lengths | S | relational | obs | yes with partner | always |
| C3 agreement vs broadcast | S | relational | obs | part (engine, weights) | always |
| C4 optional groups | S+H | relational | obs | part | always |
| C5 group emptiness | S | relational | obs | yes (frontend) | always |
| D1 `order`, `F` | H | local | obs | yes | always |
| D2 per-operand jet sizes | S | relational | obs | part (count, >= 1) | always |
| D3 jet vs regular axis | S+H | relational | obs~ | part | always + residue nominal |
| D4 exact vs truncated jet | – | relational | nom | no | lint |
| D5 Taylor vs derivative | – | local | nom | no | wrapper at the boundary |
| D6 turned vs forward | – | local | nom | no | lint (slot tags) |
| E1 variance | – | relational | nom | no (review script only) | lint |
| E2 primal vs dual | – | relational | nom | no | lint + keyword-only |
| E3 metric applied | – | relational | nom | no | lint (scoped) |
| E4 point vs direction | – | relational | nom | part (container guard) | wrapper (exists) |
| E5 role among same-typed args | – | relational | nom | no | keyword-only |
| E6 basis, provenance | V / – | relational | obs (some) / nom | no | safe where cheap |
| F1 `d`-leading layout | S | local | obs~ | yes | always |
| F2 padded vs real sizes | H | relational | obs with side info | part | always (side info) |
| F3 mask representation | S | local | obs | yes | always |
| F4 mask content | H | relational | obs | part (same-mask yes) | always |
| F5 padding contents | V | local | obs | no | safe or never |
| F6 form mirroring | S | relational | obs | part | always |
| G1 dtype | S | local/relational | obs | part (no complex check) | always |
| G2 numpy vs jax, HOST | S | local | obs | yes for HOST | always for HOST |
| G3 traced vs concrete | S | local | obs | yes for masks | always where needed |
| G4 Python int vs others | S | local | obs | part | always (normalize) |
| G5 mutability, aliasing | S | relational | obs~ | masks only | by construction |
| H1 option strings | H | local | obs | yes | always |
| H2 types indexed by statics | H | relational | obs | yes (engine) | always |
| H3 structured specs | H | relational | obs | yes | always |
| H4 option compatibility, layers | H | relational | obs | yes | always |
| H5 pytree status, identity | S | local | obs | yes | always |
| I1 orthogonality | V | local | obs | safe (not `assume_orthogonal`) | safe |
| I2 gauge | V | relational | obs | safe | safe |
| I3 same frame | V | relational | obs | safe | safe |
| I4 multi-part consistency | V | relational | obs | part (safe) | safe where cheap |
| I5 tied factors | V | relational | obs | safe | safe |
| I6 minimal ranks | H/V | local | obs | diagnostic | never |
| I7 index range | V | relational | obs | numpy yes, jax no | always (concrete) |
| I8 finiteness, sign | H/V | local | obs | scalars yes | scalars always |

Counted, 53 kinds: 35 are S or H (A, B, C, D1 to D3, F1 to F4, F6, G, H), so a validator can check them at trace
time for free, though four of them (A3, B3, C1, D3) keep a nominal residue at equal sizes; 10 are V (E6, F5, I1 to I8),
eager and safe-mode material; 8 are wholly nominal (D4 to D6, E1 to E5).

---

## Synthesis B. What a validator can do about the nominal kinds

### The library's own algebra: which pairings are legal

From the glossary's Symbols and `TYPE_CATALOG.md` §§1-12, for the probe kind (apply drops the `V_i` factors: `Y* = P`,
`Y = P*`; entries has `Y* = Y = ℝ` per sample):

- Spaces: `V_i = ℝ^{N_i}`; `P` the jets on the box `F` (a ring), `P*` its dual; `P_in_i` the input jets of mode `i`;
  `X` the core space (points and tangent coordinates), `X*` its dual (blocks); `Y* = ⊕_i P⊗V_i*` (the measurements:
  `z`, `y`, `r`, `Jp`); `Y = ⊕_i P*⊗V_i` (`c`, `M r`); `E = ⊗_i V_i` (dense tensors), `E*` (ambient transposes, as
  CP factors).
- Maps: `S: X → Y*` (nonlinear), `J: X → Y*`, `Jᵀ: Y → X*`, `M: Y* → Y` (the data metric, a Riesz map, the only one
  in the sampling layer), the core Riesz map `X* → X` (the identity on arrays, before `Π`), the ambient transpose
  `Y → E*`.
- Legal: the pairings `⟨Y, Y*⟩` (slot by slot, forward order) and `⟨X*, X⟩`; `Y* − Y*` (the residual); `X ± X` at
  one frame; `X* ± X*`; `P × P → P` (the truncated product) and `P × P* → P*` (the action), a turned `P*` paired with
  `P` at the corner coefficient. On an edge, a contraction joins the two ends of one arrow: `mu` (a vector of the `L`
  bond) only with an `L` core's left leg, `nu` (a covector of the `R` bond) only with an `R` core's right leg.
- Illegal but shape-identical: `ww` for `c` and back (E2, E5); `z` or `r` where `c` is due when weights are present
  (E3); a turned jet beside a forward one (D6); derivative data as Taylor data (D5); `X*` retracted as `X` on the
  manifold without `Π`; a point as a direction (E4); `mu` through `R`, `nu_L` for `nu`, `mu + mu_R_dot` (B3, E1).

Note the library uses the unit-metric identification `Y ≅ Y*` deliberately and often: `tv_probe_transpose` holds its
`c` in the `Jp` slot, the corewise Hessian holds its `c` in the `r` slot (`probing.py:171`, 410), and the doctests pass
`t3_probe(x, ww)` straight in as `c`. A strict nominal checker would flag every one of these. The distinction carries
weight only where a nontrivial metric (weights, `gamma`) or the turn is in play.

### Options, from cheapest to strongest

1. **Pin first, and most "nominal" becomes observable.** The engine's anchors (`W` from `w[0]`, `C` from `D[0]`, `K`
   from `V[0]`, `P` from `order`) plus exact ndims leave only one residue for group identity: two groups of equal
   size swapped on one operand. The same holds for jet vs regular axes. The validator should require an anchor for
   every group in a declaration; that alone closes the right-alignment hole of `_check_y`.
2. **Keyword-only parameters.** For E5 (and the positional part of E2) no validator helps, but `def f(x, *, ww, c)`
   turns a positional swap into a name check. It is an API change, not a validator feature, and it is the only remedy
   for two arguments of one algebraic type (the ambient transpose's `ww` and `c` are both `V_i`).
3. **A declared signature in a formal language.** The trailing comments are already close to one (`# Y: P*⊗V_i,
   len=d, elm_shape=F+W+[K]+C+(Ni,)`), and the engine already has a machine-readable table of the same information
   (`_SHAPES`, `sampling_variables.py:781-824`: index kind, jet sizes, size symbol) and a typed rule graph. Arrays
   cannot confirm the algebraic part, but a declaration is machine-readable, which buys three static lints:
   - **declaration against the callees' declarations**: a value declared `Y*` (a return of `t3_probe`) flowing into a
     parameter declared `Y` (a transpose's `c`) without a sanctioned cast (`data_metric`, or an explicit unit-metric
     marker) is flagged. Scope it to the fitting layer and the engine, where weights and turns exist, or it drowns in
     the legitimate identifications above;
   - **declaration against the `contract` / `jet_contract` strings in the body**: operands are named with layout
     suffixes (`mu_WCa`), so a linter can check that each operand's suffix, or its declared family, matches its term,
     and that the output lands in a name whose suffix matches the output term. Cheap, purely syntactic, and it catches
     group-order mistakes that equal sizes hide at runtime;
   - **variance and basis on edges** (E1, B3): `TYPE_CATALOG.md` §9 already ran this check over the engine with typed
     term functions (424 contractions, 176 sums). Declaring each core leg's edge and arrow once, and each variable's
     letter, basis and grade (the naming grammar of `SAMPLE_VARIABLES.md` §2 already encodes them), makes it a
     maintained lint instead of a one-off script.
4. **Tagged wrappers.** The library already uses them where a nominal fact bit: `PackedVectors` (widths), `HeldVariables`
   (the slot name is the type, `turned` included), `T3Tangent` (frame pairing), `T3Weights` vs `T3FrameWeights`,
   `LeastSquaresBatch` (kind, order, form). Candidates: a Taylor-data type returned by `prepare_*_derivative_data`
   (D5), a metric-applied `Y` returned by `data_metric` (E3). Costs: the backend razor (raw-`.data` users must be able
   to do everything), pytree registration, and arithmetic friction (unwrap, compute, rewrap).
5. **Nothing.** Exact-vs-truncated jets (D4) and held-variable provenance at equal shapes (E6) have no cheap witness;
   declare them in docs and the formal signature, and stop there.

---

## Synthesis C. The relational contracts that recur most

What a shared-symbol shape language buys is stating each of these once, by symbol, instead of re-deriving it in every
`validate`, checker and engine helper.

| # | contract | where (example) | checked today | if unchecked |
|---|---|---|---|---|
| 1 | Bond chain: `G[i].shape[-1] == G[i+1].shape[-3]`; frame `L`, `R` chains likewise; `U[i]` takes `rL_i` left, `rR_(i+1)` right | `tucker_tensor_train.py:913-919`; `frame_variations_format.py:534-576` | yes | deep or silent broadcast |
| 2 | Tucker edge: `B[i].shape[-2] == G[i].shape[-2]`; frame `D[i]`, `L[i]`, `R[i]` share `nD_i` | `tucker_tensor_train.py:928-935`; `frame_variations_format.py:553-560` | yes | deep or silent broadcast |
| 3 | Mode size: `ww[i].shape[-1] == B[i].shape[-1]` (ragged); packed `ww.shape[0] == d`, `ww.shape[-1] == N`; `PackedVectors.mode_sizes == x.shape` | `sampling_variables.py:1190-1202`; `uniform_tucker_tensor_train.py:355-360` | yes (engine, frontend) | silent broadcast at size 1 |
| 4 | One `d`: `len(tucker) == len(tt) == len(ww) == len(c) == len(index)`; bonds `d+1`; weights `d` and `d+1` | `tucker_tensor_train.py:894-898`; `frame_variations_format.py:1271-1275` | yes | silent `zip` truncation |
| 5 | Variations fill the holes: `V[i]` `(nU_i, N_i)`, `H[i]` `(rL_i, nD_i, rR_(i+1))`; `D_dot` like `D`, `L_dot` like `L` | `check_fv_pair` 1277-1291; `_check_stacks` 1161-1182 | yes | deep, or silent at equal sizes |
| 6 | Frame stack is the trailing suffix: `variations.stack_shape[-len(C):] == frame.stack_shape`; `K` is the rest | `frame_variations_format.py:1257-1267` | yes | silent broadcast |
| 7 | One `C` everywhere: every core of every store, `Vc`, the masks, exact (no broadcast) | `sampling_variables.py:1153-1159`, 1193-1197 | yes (engine) | silent broadcast |
| 8 | One `W`: `ww[i].shape[m:-1] == W` for all `i`; index members of one shape, never broadcast | `sampling_variables.py:1184-1189`; `entries_apply_probe.md` §1 | yes | silent broadcast |
| 9 | One `K`: `V`, `H`, `D_dot`, `L_dot` and a held `Jp` share it | `_read_K` 1048-1075; 1104-1112 | yes | silent broadcast (element `k` mispaired) |
| 10 | Data `y` has `z`'s shape, but each `C` axis may be 1, one pattern across modes, never `K` | `_check_y` 1232-1258; `packing.check_*_data` | yes | read along the wrong group |
| 11 | Full weight has `z`'s shape, each `W` and `C` axis may be 1, jet and edge exact, never `K`; block weight exactly `(d,)+F`, `F` or `()` | `_check_full_weight` 1261-1288; `_check_block_weight` 1291-1309 | yes | silent broadcast |
| 12 | Weights fit their object: `T3Weights` widths `== x.ranks`, stack `== x.stack_shape` or `()`; `T3FrameWeights` stack `== frame.stack_shape` exactly, families to holes (`down`↔`nD`, `up`↔`nU`, `left`↔`rL`, `right`↔`rR`) | `tucker_tensor_train.py:5108-5127`; `check_fw_pair` 1662-1704 | yes | silent (wrong metric per tangent) |
| 13 | Jets fit the jet shape: `len(order) == m == lens.P`; jet sizes `>= 1`; outputs exactly `F`; leaves `min(F_in_i, F)` | `contractions.py:864-884`; `_shape` 1342 | part | wrong orders read |
| 14 | Masks fit the supercores: `(d,)+C+(n,)`, `(d+1,)+C+(r,)`; equal masks for tangent `+` and for weights; variation masks `(down, up, left[:-1], right[1:])` | `uniform_tucker_tensor_train.py:529-544`; `ufv_masking.py:27-37` | yes | silent (real slot zeroed) |
| 15 | Layers and forms agree: point layer with geometry and batch form; per-mode members in one form; output form mirrors input | `fitting.py:907-919`, 1000-1010; `common.py:371-389` | yes | TypeError today; was deep |
| 16 | Index within the mode: `-N_i <= index[i] < N_i` | `sampling_variables.py:1611-1634` | numpy only | silent zero (jax) |

Rows 1 to 9 are the same few symbols (`d`, `N_i`, `n_i`, `r_i` with their bases, `W`, `K`, `C`, `F`) related by
equality, offset (`i+1`) and suffix. Rows 10 to 12 add one more notion, a per-argument broadcast permission per group.
Rows 13 and 14 add the two non-group constructs: per-operand jet sizes and host masks. A language with indexed size
symbols (with offsets and bases), groups with anchors and broadcast marks, and dependence on statics (`kind`, `order`,
flags) states all sixteen.

---

## Remarks on the evidence

- The comments drift, as `signature_style.md` concedes ("unverified ... free to drift"). Two instances in the tree today,
  both expected mid-refactor (the docs are brought in line in slice P19): the docs' exemplar signature `compute_mu`
  (`reading_signatures.md:11-17`, `signature_style.md:55-62`) names a function no longer in the code, and the docs' pages
  say `sum_over_probes` (35 lines of `.md`/`.rst`) where the code now says `sum_over_samples` (none of the old name
  remains in `t3toolbox/`). A
  machine-checked declaration would have caught both.
- `_check_stacks` is marked "a removable check, pending O-18" (`sampling_variables.py:1146-1147`): whether the engine
  keeps its own structural checks or hands them to a validator is already an open question.
