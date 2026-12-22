# I. A static duality (arrow) lint: what it can check today

Written 2026-12-03 by Claude, read-only over `t3toolbox/`, `tests/`, `docs/` and the other `dev/` folders, on the tree
at `b7f54141` (no uncommitted library changes at the time). The prototype is in `dev/validator/prototype/duality/`;
every number below is from its saved outputs (`*.out.txt`). **One incident** during the work touched an existing
survey file; it is described at the end, with the one-line fix that was refused to me and is yours to decide.

## Summary

**The arrows exist as a decision, not as code.** Target decision 9.5 fixed the convention (an arrow leaves an array
at a plain index and enters at a dual one; a contraction joins the two ends of one arrow; every frame arrow points
away from its store, toward the hole). It is recorded only in `dev/` (`TYPE_CATALOG.md` sections 9 to 11,
`SAMPLE_VARIABLES.md` section 7). No file of `t3toolbox/` or `docs/` mentions arrows. But the code already carries
almost everything a lint needs, in three places: the **names** of the engine's variables (letter, basis, grade), the
engine's **graph rows** (which variable and which store each step is given), and the **size symbols** of the
signature comments (`nD`, `nU`, `rL`, `rR` name the basis of every frame leg).

**Level (a), contractions: high value, zero noise, in the engine.** A lint that binds each graph row to its step's
`jet_contract` strings, types every operand from its name and a 10-row core table, and checks every summed leg
passes on **all 268 rows of the 6 graphs (3 kinds x manifold/corewise, Jp twins included), 519 term instances,
0 violations**, and catches **11 of 12 seeded mistakes**: `nu_L` for `nu`, `mu` through `R`, `L` and `R` swapped, the
frame's `eta` read through `D`, a trunk swept as a leaf (a sign-only error), the residual put back without the Riesz
map, two tilde operands in one term, three mutated strings. The miss is the expected one: the raw and the frame's
`eta_D_dot` are one type by design, so reading the wrong one is a provenance error. Outside the engine, **no**
contract call is typable from names: 0 of the other 113 call sites (84 of the 116 strings), and the 10 frame-letter
`einsum`s of the gauge code that are typable are **all** flagged by the strict rule, because each is an inner
product through an edge's identity form (the gauge and orthogonality conditions). A basis-only rule flags none of
them.

**Level (b), signatures: works now, zero noise after two rules.** The 409 typed comments pair up by name into
**44 forward/transpose, two-hole, ambient and inverse pairs: 0 violations**, and **5 of 5 seeded** declaration
mistakes are caught. The two rules are that `Y` / `Y*` expand per kind (probe `P*⊗V_i` / `P⊗V_i*`, apply `P*` /
`P`, entries `ℝ`) and that an ambient transpose is the forward at order `()`. Handing typed arguments to engine
slots shows **12 mismatches, all one deliberate identification**: every transpose holds `c: Y` in the engine's
`Jp` slot and every two-hole holds it in the `r` slot, both `Y*`. Six more such sites are hidden because entries
has `Y = Y* = ℝ`. The taxonomy named 2 of these 18.

**Level (c), dataflow: little to check in the library.** The fitting and optimization layer has **0 typed flows**,
because the metric is applied inside the engine and nothing there passes a typed value to a typed callee. All 8
hits are deliberate unit-metric identifications: 6 doctests feed a forward output back as `c`, and 2
apply-derivative examples pass `r` through `taylor_to_derivatives` into `c`, a commented contragredient trick. A
seeded snippet is flagged as expected.

**What the code would need to declare.** For the engine, nothing in comments: a 10-row arrow table (about 12
lines of data), the naming rule (already decided) and a typing of 11 steps that contract nothing. For frame and
tangent signatures, nothing new either. The size symbols name the basis, the six shape patterns name the store
(and so the signs), and `X*` flips them. Per-leg markers would be needed only where a shape is not a store's
(Gram matrices, transfer messages, lift factors), in two-frame contractions (a frame tag on the basis), and for the
plain T3 cores once an arrow convention for them is decided. The noise comes from `Y ≅ Y*` (18 code sites, 6
doctests, 2 examples), from forms on edges in the gauge code, from `ℝ = ℝ*` (entries), from `P = ℝ` at order `()`
(`ww` and `c` are then both `V_i`) and from provenance.

**Side finding (not duality).** `backend/sampling_steps.py` holds three dead, nested copies of the next function:
`H_tilde_step` contains `xi_dot_step`, `H_tilde_dot_step` contains `eta_top_step`, and `H_readout_step` contains
`xi_gather_step`. Each sits after the `keep_W` branch, is never called, and came in with P10 (`fcb20bcd`). They add
2 to the survey's count of contract call sites.

---

## 1. The conventions, as they exist

### 1.1 Edges and legs

A leg is `(edge, which, basis, sign)`. `sign` is `+` where the edge's arrow enters the array (a dual index) and `-`
where it leaves (a plain index): decision 9.5, `TYPE_CATALOG.md` section 10. The edges at site `i`:

| edge | bases | arrow (by basis) |
|---|---|---|
| bond `i`, bond `i+1` (`rL`, `rR`) | `L`, `R` | `L` basis left-to-right; `R` basis right-to-left |
| Tucker edge `i` (`nD`, `nU`) | `D`, `U` | `D` basis bottom-to-top (out of the leaf); `U` basis top-to-bottom (into the leaf) |
| mode edge `i` (`N`) | one | bottom-to-top: the input `w` points in |

The frame cores, in code layout (`SAMPLE_VARIABLES.md` section 1). The `L` and `R` rows are the maintainer's
(2026-11-15, 05:26); `D`, `U`, `V` and `H` are Claude's continuation. All six are confirmed by
`arrow_type_check.py`, and they are exactly the gauge conditions (`gauge_arrow_check.py`: as a map from its `+`
legs to its `-` leg, every frame core satisfies `M Mᵀ = I`).

| core | layout | legs (sign) | the `+` legs are summed in its orthogonality |
|---|---|---|---|
| `D[i]` | `(nD_i, N_i)` | Tucker/`D` `-`, mode `+` | mode |
| `L[i]` | `(rL_i, nD_i, rL_(i+1))` | bond i/`L` `+`, Tucker/`D` `+`, bond i+1/`L` `-` | left bond, Tucker |
| `R[i]` | `(rR_i, nD_i, rR_(i+1))` | bond i/`R` `-`, Tucker/`D` `+`, bond i+1/`R` `+` | Tucker, right bond |
| `U[i]` | `(rL_i, nU_i, rR_(i+1))` | bond i/`L` `+`, Tucker/`U` `-`, bond i+1/`R` `+` | both bonds |
| `V[i]` (hole) | `(nU_i, N_i)` | Tucker/`U` `+`, mode `+` | |
| `H[i]` (hole) | `(rL_i, nD_i, rR_(i+1))` | `+`, `+`, `+` | |

`D_dot` and `L_dot` have the types of `D` and `L`, and the centers `Vc` and `Hc` those of `V` and `H`. A block has
the legs of the core it stands for with every sign flipped: `V_tilde` = flip(`V`), `H_tilde` = flip(`H`),
`V_tilde_dot` = flip(`D`), `H_tilde_dot` = flip(`L`). On a corewise call `(B, G)` the blocks are flip(`D`) and flip(`L`).

### 1.2 The engine's variables (the naming grammar)

`SAMPLE_VARIABLES.md` section 2 gives the grammar of a name, `<letter>[_<basis>][_tilde][_dot]`. The letter fixes
the edge and the usual basis: `mu` is a bond in `L`, `nu` a bond in `R`, `xi` a Tucker edge in `D`, `eta` a Tucker
edge in `U`. **The sign rule is the one fact the lint needs** (section 7, "The arrows"): a name with no basis
travels with the arrows (its leg is `-`), and a name that carries a basis travels against them (`+`). The grade
fixes the order factor: plain and dot are jets, tilde and tilde-dot are dual jets stored turned. The bond is fixed
by the driver: a site op reads the `mu` family at bond `i` and the `nu` family at bond `i+1` (`_BOND_OFFSET`); a
left sweep carries bond `i` to `i+1`, and a right sweep carries `i+1` to `i`.

| leg | variables |
|---|---|
| bond/`L` `-` | `mu`, `mu_dot`, `mu_tilde`, `mu_tilde_dot` |
| bond/`L` `+` | `nu_L`, `nu_L_dot`, `nu_L_tilde`, `nu_L_tilde_dot` |
| bond/`R` `-` | `nu`, `nu_tilde` |
| bond/`R` `+` | `mu_R_dot` |
| Tucker/`D` `-` | `xi`, `xi_dot`, `xi_tilde`, `xi_tilde_dot` |
| Tucker/`D` `+` | `eta_D`, `eta_D_dot`, `eta_D_tilde`, `eta_D_tilde_dot` |
| Tucker/`U` `-` | `eta`, `eta_tilde` (and `_eta_tilde_top`) |
| Tucker/`U` `+` | `xi_U_dot` |
| mode `-`, jet in | `w`, `index` (it stands for `e_index`), `w_tilde` (the seed, after the Riesz map and the turn) |
| mode `+`, jet out | `z`, `r`, `y`, `Jp` (read at the exterior, in forward order); no mode edge for apply and entries |

The old library names (`mus`, `sigmas`, `tau_tildes`, `dxis`, `detas`, ...) are gone from `t3toolbox/`, so the
grammar covers the whole engine. The engine's own type table (the `sampling_variables` module doc, column "Type")
declares only the **order factor** (`P`, `P* turned`, `Y*`, `Y turned`, `X*`). The network legs are not in any
library table.

**An inconsistency to fix before anyone codes from the pages.** `SAMPLE_VARIABLES.md` section 7 has two rules:
"the letter gives the variance: `mu` and `xi` are vectors, `nu` and `eta` covectors", and the arrows paragraph. The
first is the older fixed left-to-right orientation of `TYPE_CATALOG.md` section 2, which section 8 there corrects.
Under the decided arrows `nu` travels with its arrow, so it is plain. A lint must use the arrows paragraph, and the
prototype does.

### 1.3 The spaces and the maps

The spaces (glossary "Symbols"; `signature_style.md`):

- `V_i = ℝ^{N_i}` and its dual `V_i*`.
- `P`, the jets on the box `F` (a ring), and `P*`, its dual in slot coordinates. `P_in_i` holds the input jets of
  mode `i`.
- `X`, the core coordinates: points, tangent variations and raw directions. `X*` is its dual, the blocks.
- `Y*`, the measurements (`z`, `y`, `r`, `Jp`): probe `⊕ P⊗V_i*`, apply `P`, entries `ℝ` per sample.
- `Y`, its predual, where `c` lives and `M` lands: probe `P*⊗V_i`, apply `P*`, entries `ℝ`.
- `E = ⊗ V_i`, the dense tensors, and `E*`, given as CP factors.

The maps:

- `S: X → Y*`, nonlinear.
- `J: X → Y*` and `Jᵀ: Y → X*`.
- `M: Y* → Y`, the data metric `γ·diag(ω²)`. It is the only Riesz map in the sampling layer, and in the engine it
  is applied in `w_tilde_step` together with the turn.
- The core Riesz map `X* → X`, the identity on arrays, applied before `Π`.
- `Π`, the gauge projection on `X`.
- The forward `dense_*: E → Y*` and the ambient transposes `Y → E*`.
- Taylor to derivative coordinates (not a Riesz map): slot `t` times `t!` on `Y*`, and the inverse, contragredient
  map on `Y`.

On an edge, plain and dual are a matter of the arrow alone. Only at the exterior do `w` (plain, pointing in) and
`z`, `r` (dual, pointing out) have definite types, and putting `r` back requires `M` and the turn
(`TYPE_CATALOG.md` section 8).

### 1.4 Where the pages say plain T3 cores carry no arrows

- **Decision 9.5** (`TARGET_DECISIONS.md`) fixes arrows for the frame only: "Every arrow of a frame points away
  from its store, towards the hole."
- **`TYPE_CATALOG.md` section 11** records the maintainer's two options for the base-point cores. One is all
  arrows inward, with hidden identity forms on the edges. The other is a gauge convention, "bottom to top and left
  to right, so that all edges are pointing towards the last TT core", with the last `L` and first `R` cores as
  known exceptions. It is a lean, not a decision.
- **Section 10** ("Forms on edges; parked") reads the plain T3 as "having secret identity matrices along each
  internal edge", and parks that for another arc.
- **`docs/frame_variations.md`** states the direction of frame edges in words ("as a directed edge, a core's edge
  points away from its side"). It names `B` and `G` with no direction, and so does the glossary's Symbols section.
- **The engine** types a corewise call `(B, G)` as the base point `(D, L)` (`SAMPLE_VARIABLES.md` section 9). In
  effect that is the section 11 lean, inside the engine only. Outside it (`t3_linalg`, `tt_operations`, `t3_svd`,
  the orthogonalizations, `t3m`) the cores carry no arrows.

### 1.5 The script of TYPE_CATALOG section 9

`dev/archive/graded_messages_2026-12-05/scripts/review/arrow_type_check.py` (with `jet_steps_check.py` and `type_catalog_check.py`)
**runs on the current tree**, in seconds. It reports 424 contractions and 176 sums at order 2 with `d = 4`, no
error, and the seven rejections of section 9. But it is a runtime typed-array check of a **standalone prototype
program**. It never imports the library, and it covers the probe kind only, on ragged cores with one sample axis.
A change to `sampling_steps.py` or to the graph cannot affect it. So the library's engine was never arrow-checked
until this prototype.

---

## 2. What can be linted, at three levels

### (a) The contraction level

**What is checked.** For each graph row the lint does five things.

1. It binds the row's reads, and a sweep's carry, to the step's positional parameters.
2. It types each operand from its name: the grammar, the core table and the exterior table.
3. For every `jet_contract` term in the step's body (read by AST, without entering nested defs), it checks that
   each summed letter joins one `+` and one `-` end of the same edge, offset and basis.
4. It checks the order leg and the grades. An operand with the jet group `P` must point in, so an exterior `z`,
   `r`, `y` or `Jp` never enters a product. A term has at most one tilde and at most one dotted operand, and a
   readout (`P` in the inputs and not in the output) has exactly one tilde.
5. It checks that all terms of a step have one type (a sum of like types) and that this type is the declared type
   of the row's name.

**What must be declared.**

- The 10 core rows of section 1.1.
- The sign rule of section 1.2.
- The exterior table: `w`, `index` and `w_tilde` point in; `z`, `r`, `y` and `Jp` point out.
- The types of the 11 steps that contract nothing: `identity_step`; `r_step` (`z - y`, like types); `w_tilde_step`
  (the one sanctioned flip, from out to in, adding the tilde); `f_step`, `r_block_sumsq_step` and `Jp_norm_sq_step`
  (pairings of out jets); `g_step`; `close_step` (bond `d` closed by ones, a boundary left untyped by design);
  `w_one_hot_step`; `xi_gather_step` (typed as `xi_term(B, e_index)`); `V_scatter_step` (a readout).

Nothing else is needed: the graph, the strings and the names exist already.

**Coverage.** There are 206 call sites with a literal string (survey: 214, which includes the 8 non-literal calls
inside `contractions.py`) and 116 distinct strings.

| | sites | strings | typed by |
|---|---|---|---|
| engine (`sampling_steps.py`) | 93 (91 live, 2 in the dead copies) | 32 | names, 35 sites; names + graph binding, 58 sites (a generic `G_Caib` or `B_Cio` is typed only by what the row gives it) |
| padded frames (ragged + uniform) | 69 | | partly, 24 sites (a frame letter beside an untyped message `Phi`, `Psi`, `Vb`); none, 45 |
| `t3_linalg`, `tt_operations`, `linalg`, `sharing` (plain T3 and matrices) | 32 | | none (2 "partly" in `tt_operations` are a local `B` that is another train's TT core) |
| `tv_`, `utv_`, `fv_`, `ufv_operations` (lift, transfer) | 12 | | none (`lift_factors.tucker_pinvs[ii]`, ...) |

Through the graph the lint reaches **every live engine term**. Of the 47 functions in `sampling_steps.py`, the 39
steps that the rows use hold all 91 live terms. The unbound functions are helpers and start values.

**Letters.** In the engine the letters are a perfect convention: `a` and `b` are bonds (TT positions 0 and 2), `i`
the Tucker edge, `o` the mode edge, with 0 exceptions over 93 sites. Library-wide there is none. `i` is a Tucker leg
in the engine and a matrix row elsewhere (`'Cia,Cib->Cab'`), and `k`, `x`, `z`, `n` and `u` each fill three to five
different slot roles (`measure_contracts.out.txt`). Even where consistent, a letter gives only the edge family,
never the basis or the sign. **The names carry the types and the strings carry only the wiring**, so the lint needs
no letter convention: it reads each letter's role off each string.

**What it cannot see.**

- Provenance between equal types, such as the raw against the frame's `eta_D_dot` (the seeded miss).
- The bond offset of a read, which the driver fixes and no row can get wrong.
- The `K` and `C` groups, which are the shape lint's job.
- Anything outside the engine.

### (b) The signature level

**What is checked.**

1. **Pairs found by name.** Each forward `f: A → B` has a transpose `g` with `c: B*`, a return `A*`, and every
   other argument of `f`'s type.
   - `tv_`/`utv_<kind>` with `_transpose`, and `T3Tangent`/`UT3Tangent.<kind>` with `_transpose` (`A` = `X`).
   - `t3_`/`ut3_`/`TuckerTensorTrain.`/`UniformTuckerTensorTrain.<kind>_corewise_tangent` with `_corewise_transpose`
     and with the two-hole `_corewise_hessian` (which also takes the direction `A`).
   - `dense_<kind>` with `t3_<kind>_ambient_transpose`, and `TuckerTensorTrain.<kind>` with
     `<kind>_ambient_transpose` (`A` = `E`, at order `()`).
   - `<kind>_jet_to_dual_jet` with `<kind>_dual_jet_to_jet` (inverse, so the types are swapped).
   - The 4 data metrics: `r: Y* -> Y`.
2. **Engine slots.** Each argument a typed function hands to `HeldVariables(...)` or `sampling_variables(...)` is
   checked against the slot's type in the engine's own table: `Jp`, `r`, `z` and `y` are `Y*`, `w_tilde` is `Y`
   (turned), and `variations` and `core_directions` are `X`.

**What must be declared.** Nothing new. It needs the two normalization rules (`Y` per kind; ambient means order
`()`) and the reading of "of the type of z" as `Y*`.

**Result on the tree** (`lint_signatures.out.txt`). There are 409 typed comments. The 44 pairs give **0
violations**, and the 4 metrics are consistent. The seeded copies are all caught (5 of 5): `c: P⊗V_i*`, `c: P` for
apply, `ww` without jets, `c: Y*` on a two-hole, and a transpose returning `X`.

The engine slots give 33 flows, of which 21 are ok and **12 are mismatches**, all of the form "`c` (`Y`) held as
`Jp` (`Y*`)" or "held as `r`" in the two-holes:

- `probing.py`: 171, 355, 410.
- `apply.py`: 216, 313, 365.
- `utv_sampling.py`: 128, 147.
- `ut3_sampling.py`: 135, 208, 265, 287.

Six more are the same thing with `ℝ = ℝ*` hiding it: `entries.py` 231, 332 and 386, `utv_sampling.py` 164, and
`ut3_sampling.py` 169 and 307. **All 18 are one design.** The engine has no forward-order `Y` slot, so a transpose
holds `c` as `Jp` and the seed step applies `M = I` (no weights given) and the turn. That composition is the
identity, so the numbers are right; the typing of the slot is not.

**Gaps it exposed.**

- `utv_{probe,apply,entries}_transpose` (and two helpers) write their return type after the closing `):` as
  `# -> X*: ...`, where the extractor does not look. The prototype reads it there.
- A one-line def's trailing comment is attributed to every parameter: `optimizers.py:384`,
  `LocalModel.jacobian(self, p)`, whose comment `J Π p: Y*` describes the return, makes `p` read as `Y*`.
- `taylor_to_derivatives` declares a union, "`Y*` in Taylor coordinates (or `Y` in derivative ones: the
  contragredient)". The comment grammar has no way to say an overloaded type, so the first alternative wins.

**What it cannot see.** Types that are not written: 1,684 of the 1,864 functions with a signature comment have
no algebraic type in any of them (180 have one), including most of the frame and tangent algebra, the optimizers (`Cores` and `Tangent` are aliases of one
tuple type) and `geometry.py`. It also cannot see `ℝ` against `ℝ*` (entries) or `ww` against `c` at order `()`
(both `V_i`).

### (c) The flow level

**What is checked.** A simple intra-function (or intra-snippet) dataflow over the AST. A local gets a type when it
is assigned a call whose callee declares a return type. `asarray`, `pack_if_ragged` and `*`, `/`, `+`, `-` keep it,
so the lint cannot tell a scaling from a metric. At each call to a callee with declared parameter types, a typed
argument is compared with the parameter, `Y` / `Y*` expanded for the kind, which comes from the callee's name or a
literal `'probe'`/`'apply'`/`'entries'` argument.

**Result** (`lint_flow.out.txt`):

| scope | typed flows | mismatches |
|---|---|---|
| `backend/fitting.py`, `backend/optimizers.py`, `backend/uniform_fitting.py`, `fitting.py`, `optimizers.py` | **0** | 0 |
| `examples/` (14 files) | 32 | 2 |
| doctests of 13 sampling, tangent and fitting modules | 33 | 6 |
| seeded snippet | 5 | 3 of 3 intended |

- **Library.** The oracle calls the engine with `y` and the weights, and `M` is applied inside the engine, so no
  `Y*` value ever reaches a `Y` parameter. The layer also passes nothing typed to a typed callee: there is nothing
  to check. **So for `backend/fitting.py` a simple dataflow is "enough" only in the sense that the question does
  not arise there.**
- **Examples.** `fit_hilbert_from_apply_derivatives.py:145` and `..._flat.py:140` pass
  `taylor_to_derivatives('apply', ..., r / sv)` as `c`. This is the commented contragredient trick: `r / sv` is
  identified with `Y` by the per-order unit metric and then mapped from derivative to Taylor coordinates.
- **Doctests.** The doctests of `tv_probe_transpose`, `t3_probe_corewise_transpose`, `t3_probe_corewise_hessian`
  and their three apply twins feed the forward's output back as `c`. The taxonomy named one of the six.
- **Seeded.** `t3_probe` into `c`, and `tv_probe` into `c`, are flagged; the same `r` through
  `probe_data_metric` passes. A swap of `c` and the sample is flagged only because the metric's output was typed,
  and the bare `ww` was not.

**Is a simple dataflow enough?** For what exists, yes: no hit needed more than a chain of assignments. The doctests
of `manifold.py` show the limit: their `z` comes from `np.random.randn` and carries no type, so nothing is
checked. Lambdas (the examples' `transpose = lambda r, frame: ...`) and calls between functions would need an
interprocedural pass. That has no target in the library today.

### The gauge and frame algebra (measured, not proposed)

`probe_gauge_code.out.txt`. The 7 frame and tangent modules hold 62 `einsum` calls (the 12 `contract` calls there
are counted above). Only 10 have operands that are all bare frame letters. The other operands are intermediates
such as `X_ji`, `H1`, `core_env`, `cur` and `down_tucker_cores[ii]`. The strict rule flags **10 of 10**. Each sums
exactly the `+` legs of a store's core against `+` legs: `D Dᵀ`, `U Uᵀ`, `Lᵀ L`, `R Rᵀ` (`fv_operations.py`
221-228), and the gauge terms `L·H` and `V·Dᵀ` (`tv_operations.py` 130, 137, 188, 830, 833; `utv_operations.py`
487). These are inner products through an edge's identity form, which is how the orthogonality and gauge
conditions are written (`TYPE_CATALOG.md` section 10). The basis-only rule (same edge and basis, any sign) flags
**0 of 10**.

---

## 3. The prototype

`dev/validator/prototype/duality/`, about 1,400 lines in all. The core is `arrows.py` (103 lines) and
`lint_engine.py` (389, of which about 90 are seeds and output). Each script writes its `.out.txt`, runs in 0.2 to
5 s and needs no more than 165 MB.

| file | what |
|---|---|
| `arrows.py` | **the hand declarations**: the 10 core rows, the blocks, the exterior, the sign rule of the grammar |
| `lint_engine.py` | level (a) on the engine: graph x steps; 7 seeded rows, 2 sign/basis rows and 3 mutated strings, all in copies |
| `measure_contracts.py` | the coverage of all 206 literal call sites; the letter census |
| `corpus.py` | re-extracts the signature comments of the current tree (the survey's extractor, run without its `main`) and lists the typed ones (`typed_comments.txt`) |
| `lint_signatures.py` | level (b): pairs, metrics and engine slots; 5 seeded declarations |
| `lint_flow.py` | level (c): the library's fitting layer, the examples, the doctests and a seeded snippet |
| `probe_gauge_code.py` | the strict and basis-only rules on the frame and tangent `einsum`s |

**Restriction of the level (a) lint.** It covers the sampling engine only: rows of `sampling_variables._GRAPHS`
and steps of `sampling_steps.py`. It imports `sampling_variables` to read the graph, which is plain data. Nothing is
computed.

**Declared by hand, in total**: 10 core rows, 4 block rows, 7 exterior names, 1 sign rule and 11 step typings for
level (a); 2 normalization rules and the slot table, copied from the engine's doc table, for level (b).

**Seeded results.**

- Level (a): 11 of 12 caught; the miss is the expected provenance case.
- Level (b): 5 of 5.
- Level (c): 3 of 3 intended flows. Of these, the swap of `c` and the sample is caught only through a typed
  argument.

---

## 4. Inputs for the planner (facts, not a decision)

**The minimal vocabulary, by place.**

1. **Engine: no comment edits.** A machine-readable arrow table beside `_SHAPES` (10 rows, about 12 lines), and a
   typing column, or a short table, for the 11 steps that contract nothing. The naming rule is already decided
   (9.6), and "basis in the name means against the arrows" is one line of code. The lint itself would be a test of
   about 300 lines. It would replace `arrow_type_check.py`, which guards a prototype, not the library.
2. **Signatures: about 5 comment edits.** Put the 3 `utv_*_transpose` return types in the place the extractor
   reads, put the one-line def's comment on a return line, and give the grammar a way to write an overloaded type
   (`Y* -> Y* | Y -> Y`, for `taylor_to_derivatives`). The 409 typed comments already suffice for the pair checks.
3. **Frame and tangent signatures: no per-leg markers needed.** 302 comments in 134 functions already use the
   basis symbols `nD`, `nU`, `rL` and `rR`, which give each leg's edge and basis. The six shape patterns are
   distinct and name the store, and so the signs: `(nD, N)` is `D`, `(nU, N)` is `V`, `(rL, nD, rL)` is `L`,
   `(rR, nD, rR)` is `R`, `(rL, nU, rR)` is `U` and `(rL, nD, rR)` is `H`. `X*` flips the signs. A per-leg marker
   such as `C+(rLi+, nDi+, rL(i+1)-)` would be redundant there. It is needed only where a shape is not a store's:
   Gram matrices `(nD, nD)`, the padded-frame messages, the lift factors, and forms. If it is ever added, a sign
   suffix on the axis symbol is the smallest change, but it needs a grammar extension (`axis := NAME ['+'|'-']`).
4. **Engine slots: one API question, not a lint question.** Either mark the 18 sites as a sanctioned cast (for
   example `# Y ≅ Y*: M = I, undone by the seed`), or give the engine a forward-order `Y` slot for `c`, so that the
   types are true and no cast is needed.

**High value, low noise.**

- The engine lint: 0 noise on 268 rows. It catches the basis, store, sign, Riesz-map and grade mistakes that equal
  sizes hide at a minimal frame.
- The transpose-pair lint: 0 noise after two rules.

**Medium.** The engine-slot check: 18 deliberate sites, so it is useful only with a marker or the API change.

**Low value today.** The intra-function flow lint: there are no typed flows in the library's fitting layer, and
its 8 hits are deliberate doctests and examples. It is worth having only as a guard for new code that calls
transposes, and only with a sanctioned marker for `Y ≅ Y*`.

**Would drown.**

- The strict arrow rule on the gauge, orthogonality, lift and padded-frame code flags every inner product (10 of
  the 10 typable). It needs a **form rule**, for example "two `+` ends of one edge may meet only when the summed
  legs are exactly a frame store's `+` legs", which passes all 10. It also needs types for the intermediates of the
  other 52 `einsum`s of those modules, which have no typed name. Numerical tests already cover these conditions.
- A flow lint that does not know that `M = I` without weights. The core Riesz map `X* ≅ X` would add more noise
  the moment the optimizers declare gradients `X*` and steps `X`. Today they declare neither.

**What an arrow convention for plain T3 cores would have to decide.**

1. **The orientation.** Either the section 11 lean (`B` like `D`, `G` like `L`, every edge toward the last TT core;
   the engine already types a corewise call this way), or all arrows inward with identity forms on every edge (the
   weighted-network picture parked in section 10).
2. **Convention or gauge state.** Orthogonalizing changes which legs of a core are orthonormal. A right-orthogonal
   train fits `R`'s arrows, not `L`'s. Arrows on `B` and `G` are therefore either a fixed convention, with every
   orthogonality check a form use, or a state that orthogonalization changes and something must track. A
   `TuckerTensorTrain` has no such field.
3. **The boundary.** Tails `r_0, r_d > 1` are closed by vectors of ones (`close_step` and `to_dense` do this), and
   the ones vector's type must be fixed. Inside the engine it is untyped.
4. **The operations.** How `+` (block concatenation keeps the arrows), `⊙` (a Kronecker product of two edges
   needs equal orientations), `t3svd`, `t3m` and the weights act on arrows. A `T3Weights` on an edge is a form, two
   legs of one kind.
5. **Two-train contractions.** Inner products, `t3m`, the inner-product sweeps of `t3_linalg` and the padded
   frames need a train or frame tag on each basis (`L` of `x` against `L` of `y`). Every such contraction pairs
   like legs through a form, so the convention has to say where the forms are.

---

## An incident, and the decision left to you

To re-extract the signature comments I imported `dev/validator/tools/extract_signature_comments.py`. Its module
ends in a bare `main()`, with no `__name__` guard, so importing it **rewrote `dev/validator/survey/signature_corpus.jsonl`**
from the current tree (16:19). `corpus.py` now executes the extractor's source without that call and fails safe if
the file changes.

**What changed.** The survey ran on the uncommitted K4 tree. Before the K4 commit (`614676f9`) one blank line was
added inside the signature of `_old_fit` in `t3toolbox/optimizers.py` (now line 249). So in the rewritten file,
105 records of `t3toolbox/optimizers.py` at line 250 or later carry `line` (and some `def_line`) one higher than
the original. Nothing else differs, as far as the evidence reaches:

- The record count is the same (7,593).
- The multiset of all 4,915 comment texts is identical.
- Undoing that one-line shift in memory reproduces all 4,915 records of `F_comment_lint.jsonl` exactly: file,
  line, kind, name and text. As rewritten, 4,832 match.

The records without a comment cannot be checked this way.

**The fix, which was refused to me when I tried it.** In `survey/signature_corpus.jsonl`, for records with `"file":
"t3toolbox/optimizers.py"`, subtract 1 from `line` where it is at least 250, and from `def_line` where it is at least
250. The alternative is to keep the file as it is, a faithful extract of `b7f54141`. `F_comment_lint.jsonl` (and
anything that quotes its ids) uses the original line numbers.

**Since then.** At 16:36 someone else added a `__name__` guard to the extractor, so importing it is now safe;
`corpus.py` accepts both forms and refuses any other ending. The survey file has not been touched again (its
modification time is still 16:19:06).
