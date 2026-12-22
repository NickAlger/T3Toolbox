# 04 · Design: the data space, and how ragged and packed forms cross the layers

_**Names:** written before the redesign of frames, tangents and geometries (built 2026-12-12 to 12-14). Where this page says "variations", `frame_variations_format`, `uniform_manifold`, `shared_geometry`, `T3Variations`, "carriers" or `project` on a geometry, read it through `../names_after_the_redesign.md`._

## Purpose

T3Toolbox has two layers. The **ragged** layer holds an object as tuples of arrays of different shapes. The **uniform**
layer holds the same object as one padded array per role plus boolean masks marking the real entries, so that jax
can compile and vectorize it. After the first plan of the graded-messages refactor, two bodies of design were added:

- **the data space** (the data-metric arc, slices M0 to M5, 2026-11-21 to 23): what the measurements of a fit are as
  mathematical objects, how weights enter, and which functions apply a metric and which do not;
- **the forms** (the packing arc, slices K0 to K7, 2026-11-23 to 2026-12-05, and the small pieces after it): how a
  per-mode object is held on each layer, how it crosses between them, and what the padding of a uniform object may
  hold.

Both answer real failures: a gradient that silently ignored the user's weights; a uniform function that silently
zero-padded a vector of the wrong width; a weight whose size-1 axes were read differently at every seam; `inf` in the
padding turning a result into `nan`. This document states both designs as they are in the code today, with their
reasons.

It needs more care than most, because this is where the maintainer found rules written as law and followed past their
purpose. So each rule below comes with the problem it answers, who formulated it and how firmly it is held, where it
stops, and, where the record has it, how it was misapplied and how the maintainer restated it.

## What this covers

1. The data space: spaces and maps, the type-error principle, `c`, the typing of signature comments, the two weights
   and the metric functions, and what the packing arc replaced.
2. Ragged and packed: definitions, the layer rule, `backend/packing.py`, `PackedVectors`, the frontend batch, what
   each layer accepts, which helpers exist in which form.
3. The principles of the packing investigation (G1 and G3; G2 was withdrawn).
4. Padding and masking: the principle as it stands since 2026-12-06.
5. (Withdrawn: the guards against code that assumes zero padding.)
6. Known soft spots, each in two or three lines, with a pointer to `09_DECISIONS.md`.

Not covered here: the sampling engine, jets, the three sampling kinds, the oracle and the optimizers
(`03_DESIGN_sampling.md`); how each slice was built (`05_BUILT_part1.md`, `06_BUILT_packing_and_after.md`).

## Connected documents

- **Before:** `01_OVERVIEW.md` for the arcs and the timeline. `02_GLOSSARY.md` has every letter used here.
- **With:** `03_DESIGN_sampling.md`, for the engine that consumes these objects (its held variables, its dual-jet
  form, the oracle's outputs).
- **After:** `05_BUILT_part1.md` (M0 to M5) and `06_BUILT_packing_and_after.md` (K0 to K7, the pieces of 2026-12-05)
  for how it was built; `09_DECISIONS.md` for the open questions and the decisions to revisit;
  `07_REMAINING_PART1.md` and `08_ROADMAP.md` for the work still owed.

*Status: written 2026-12-05; names and behaviour checked against `8530f679` on the branch `graded-messages`.*

**Tags.** A rule or decision carries "(who; firmness)". *Who*: `Nick` (his own formulation), `Nick agreed` (he
accepted a recommendation), `orchestrator` (Claude, running the work), `agent`. *Firmness*: `firm` only where his
words or the record say so; `tentative` where his words are hedged; otherwise `firmness not recorded`. A bare number
in parentheses, such as (191), is an entry of the packing arc's decision log,
`dev/archive/graded_messages_2026-12-05/implementation/K_ARC_DECISIONS.md`.

**Letters used throughout.** `d` the number of modes (tensor dimensions); `N_i` the size of mode `i`; `N >= max N_i`
the padded width on the uniform layer; `order = (n_1, ..., n_m)` the jet shape and `F = (n_1+1, ..., n_m+1)` the jet
axes; the stacks, in this order: `W` the samples, `K` a stack of tangent directions at one frame, `C` a stack of base
points. The **kinds** are the three sampling operations: `probe` (leaves one mode open: `d` vectors out), `apply`
(contracts every mode: a number per sample), `entries` (reads entries). `z` is a sampling output, `y` the data,
`r = z - y` the residual.

---

## 1. The data space

### 1.1 The spaces and the maps

| Symbol | What it is | In the code |
|---|---|---|
| `X` | the model space: what is fitted (a frame's variations `(V, H)` on the manifold geometry, raw cores `(B, G)` at a corewise point) | directions `p`, `x_dot` |
| `X*` | its algebraic dual | what the transposes return; the oracle's `g`, `JtJp`, `Kp` before projection |
| `Y*` | the measurement space | `z`, `y`, `r`, `Jp` |
| `Y` | its predual (`Y** = Y`) | the transposes' argument `c`; `M r` |
| `J: X → Y*` | the tangent map, `dz(x)` | `tv_*`, `t3_*_corewise_tangent` |
| `J^T: Y → X*` | the transposes, `<J^T c, ẋ> = <c, J ẋ>`, no metric inside | `tv_*_transpose`, `t3_*_corewise_transpose`; `t3_*_ambient_transpose` returns CP factors in `E*` |
| `M: Y* → Y` | the data metric, diagonal | `probe_data_metric`, `apply_data_metric`, `entries_data_metric`; `LeastSquaresBatch.data_metric` |
| `R_X` | the parameter metric; `R_X^{-1}` is `geometry.project` | unchanged by these arcs |

**Notation.** Nick's first note (2026-11-21) wrote `J: X → Y'`, `J^T: Y → X'` and the weight as `W: Y' → Y`, "the
Riesz map". In the plan he settled two changes (Nick; firmness not recorded): `'` became `*`, because "these are
algebraic duals" (a prime suggests topological duals); and the weight map became `M`, because `W` names the sample
stack. `M` collides with the manifold's `M`; he declined `Ω` (it means physical domains in applications).

**Which side is the covector.** In Nick's typing the *measurements* are the covectors: `z`, `y`, `r` and `Jp` are
elements of `Y*`. The vector side `Y` is what a transpose takes. So "a data-space covector" in the notes is a
measurement-like object, and "a data-space vector" is a transpose's argument. Per sample:

- apply: `Y* = P`, the jets on the box `F`; `Y = P*`;
- probe: `Y* = ⊕_i P⊗V_i*`, `Y = ⊕_i P*⊗V_i`, with `V_i = ℝ^{N_i}` the input space of mode `i` (probe is apply with
  mode `i` left open);
- entries: `ℝ` and `ℝ`.

In the arrays an element of `Y` and one of `Y*` have the same shape. They differ in how they transform:

- under a rescaling of the jet variables `s_j → ℓ_j s_j`, slot `k` of a `Y*` element scales by `ℓ^k`, of a `Y` element
  by `ℓ^-k`;
- in derivative coordinates, a measurement converts as `r_d[k] = k! r_t[k]`, an element of `Y` the opposite way,
  `c_t[k] = k! c_d[k]` (the contragredient), so an element of `Y` goes from derivative to Taylor coordinates with
  `*_taylor_to_derivatives`. Both natural-looking calls, a transpose applied to `*_derivatives_to_taylor(order, r_d)`
  or to `r_d` itself, are wrong.

**The pairing** of `Y` with `Y*` is slot by slot on the Taylor coefficients: `<c, a> = Σ c·a` over modes, slots,
samples and the edge, one pairing per element of `K` and `C`. It holds no metric. Inside the engine an element of `Y`
is stored flipped (every jet axis reversed: the dual jet, e.g. `w_tilde`), so that the pairing becomes the corner
coefficient of a jet product. The flip is a change of representation, not half of a metric (Claude corrected its own
earlier claim on this, 2026-11-21). The engine side is in `03_DESIGN_sampling.md`.

### 1.2 The type-error principle, and `c`

**The principle** (Nick, 2026-11-21; firmness not recorded): "any place where there is a silent conversion of a data
space co-vector to vector without the option to use weights should be viewed as a kind of type error." He clarified
it the next day: it concerns "the *absence of the option* of weights; a default of ones in the natural coordinates is
not silent in that sense."

**The problem it named.** Before the arc, the transposes and the corewise Hessians took an argument `residual`,
documented "of the type of `z`" (so in `Y*`), and the frontend docstrings called the output "the usual Gauss-Newton
`J^T r`". To get from `r ∈ Y*` to `X*` one needs a map `Y* → Y`. It was silently the identity, with no way to pass a
weight. The numbers were right if the argument is read as an element of `Y`; the declared type was wrong, and a user
with weights who followed the docstrings computed the unweighted gradient with no error.

**The resolution** (the sampling audit's option T-a; Nick agreed, 2026-11-21; firmness not recorded): the transposes
take `c ∈ Y` and contain no weight. The conversion `Y* → Y` is a separate, visible, first-class call that takes the
weights. The weighted gradient is `J^T(M r)`. Note that Nick's first request was weights "first-class in all these
functions"; the adopted design puts the weight *beside* them, which follows from his own refinement the same day that
the dividing line is dependence on the objective: objective-free maps (forwards, tangents, transposes, second-order
transposes) hold no `M`; `M` belongs to the objective.

**Why `c` replaced `residual`** (plan question Q2, Nick agreed; built in M4): a residual is a measurement, in `Y*`,
but the transpose's argument lives in `Y`. The name `covector` was rejected because in this typing the measurements
are the covectors. In the code today 42 functions take `c` (21 backend, 21 frontend): the transposes, the corewise
"Hessians" (second-order transposes, `d(J(x)^T c)[ẋ]`, the second derivative of `φ_c(x) = <c, z(x)>`), and the
ambient transposes. For a weighted fit pass `c = batch.data_metric(r)` (or the kind's `*_data_metric`); with no weight
and no scale `c = r`. There is no shim: `residual=` raises `TypeError`; positional calls are unaffected (owed to the
P19 upgrade notes).

**Limits.** No scaling law can see `c` and the sample swapped in a probe transpose (an exact symmetry); the right and
wrong adjoint doctests are the guard. One silent identification remains on the parameter side: the ambient
transposes return CP factors in `E*`, and reading them as a tensor identifies `E*` with `E` by Hilbert-Schmidt.
Inside the library, a transpose's `c` enters the engine as a seed of type `Y`, flipped (`JtJp_seed` for the 12
transposes, `w_tilde` for the 6 second-order ones), where no weight reaches it (the seed-route slice, 2026-12-07). Where
the corewise operations live and whether "Hessian" is the right name (the audit's decisions 3 and 4) are still
pending with Nick (`09_DECISIONS.md`).

### 1.3 Where the metric sits in a fit

The misfit is `f = ½<M r, r>`, its gradient `g = J^T M r`, the Gauss-Newton product `JtJp = J^T M J p`, and
`Jp_norm_sq = <M Jp, Jp>`. The **minibatch scale** `γ` is inside `M`: 1 on a full batch, `n / b` on a draw of `b` of
`n` samples, so `J^T(M r)` equals the oracle's `g` on any batch; `r` and `Jp` carry no `γ`. The objective's
resolution is written in the metric's norm. The oracle and the optimizers that use these are in
`03_DESIGN_sampling.md`.

The per-block sums are weighted too (Nick, 2026-11-22; firmness not recorded): `r_block_sumsq = <r, M r>` and
`y_block_sumsq = <y, M y>` per block, because "a plain sum of squares of a data-space element does not type without a
metric". The display's relative error is `‖ω⊙r_b‖ / ‖ω⊙y_b‖`, each table under its own batch's weight. Where a text
writes `ω`, read it as `block_weight · full_weight`.

A weight may be zero (that drops entries), so `M` need not be invertible; that is why the name is "data metric" and
not "Riesz map".

### 1.4 The types in signature comments

Nick folded typing into the plan on 2026-11-22 (Q11: types in backend and frontend signatures, "arguably more
important in the backend, since we have less guardrails there"; firmness not recorded). The grammar is in
`docs/contributor/signature_style.md`: the algebraic type first, then `len`, then the shape. From
`t3toolbox/backend/probing.py`:

```
ww:  typ.Sequence[NDArray],   # input jets: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,)
c:   typ.Sequence[NDArray],   # P*⊗V_i, len=d, elm_shape=F+W+[K]+C+(Ni,)
...                           # Tucker-core blocks: X*, len=d, elm_shape=[W]+[K]+C+(nDi,Ni)
```

- Algebraic types in Unicode (`⊗`, `⊕`, `ℝ`, `*`), identifiers in ASCII (`omega`, `gamma`) (orchestrator; Nick
  agreed, 2026-11-24).
- Function-level types (`J: X → Y*`) are read off the lines, not written in docstrings (orchestrator, M5). A table
  of them is owed to a page in P19.
- The weights, the frame and the centers `Vc` take a role, not a type: a weight is not an element of `Y` or `Y*`
  (only `ω²` is `M`'s diagonal).
- The engine's variable table has a `Type` column (`P`, `Y*`, `Y flipped`, `P* flipped`, `X*`), pinned by
  `tests/test_sampling_typed.py`.
- Two homogeneity laws are tested in `tests/_typing_laws.py`: the jet law (`ℓ^k` on `P`, `ℓ^-k` on `P*`) and the
  input law (`w_i → Δ_i w_i`). They are necessary, not sufficient: blind to a constant factor and to the `(c, ww)`
  swap. Dense oracles stay the primary test.
- The `T3Tangent` transposes return `X*` inside a `T3Tangent` container. Nick: "left as it is for now; a known pun"
  (tentative).

Typing the contraction grammar (a group letter `Q` for dual jets) and the engine's declared graph is carried to
Part 2 (`08_ROADMAP.md`).

### 1.5 The two weights

**The diagnosis** (Nick, 2026-11-24): the weights were "a constant sticking point; it keeps coming up as an edge case
in open decisions, here and in previous sessions. This suggests that perhaps the design of the weights is not right."
The M arc had one weight `ω` "of the type of `z`", each axis 1 or full, so that a size-1 axis carried meaning by
broadcasting. Each seam treated it differently: packing (an edge of 1 broadcast, not padded), masking (only an edge
of `N` could be masked), `take` (draw it or keep it), the mode axis (a helper, `blocks_to_weight`, to place block
values). He accepted the redesign: "this design is better. Let's do it." (Nick; firmness not recorded.) Built in K1
(`6229d101`, 2026-12-01).

**The formula.** `M r = γ · block_weight² · full_weight² · r`, entry by entry.

- **`block_weight`**: one number per **block**. The measurement space is a direct sum of blocks: one per mode and
  jet slot (probe), one per jet slot (apply), one in all (entries). Its shape is exact: `(d,)+F` (probe), `F`
  (apply), `()` (entries; a number is accepted). It is the same array on both layers, never packed, masked or drawn
  by `take`, never a tuple or list. It sits **left-aligned** on the leading axes of what it weighs (row `i` on mode
  `i`'s jet axes), so a stack `K` after `W` needs no placement. Equalizing weights, a noise level per mode, a weight
  per slot and the `k!` of derivative data are block weights.
- **`full_weight`**: one number per measured number, of `z`'s shape: probe `d` arrays `F+W+C+(N_i,)` (packed
  `(d,)+F+W+C+(N,)`), apply `F+W+C`, entries `W+C`. It is packed and masked like `y`, drawn by `take` like `y`, or
  kept with an axis of 1 when its `W` axes are all 1 (no gather). It is never converted to Taylor coordinates.
- **`minibatch_scale`** is `γ`. For each of the three, `None` means ones (or 1).

**Where a size of 1 is allowed.**

| Object | Shape | A size of 1 allowed on |
|---|---|---|
| block weight | probe `(d,)+F`, apply `F`, entries `()` | nowhere: exact |
| full weight | `z`'s shape | each `W` and `C` axis (1 or full); mode, jet slots and edge exact |
| data `y` | `z`'s shape | `C` axes only (data shared by a stack of models) |
| `y`, the weights | — | no `K` axis at all: the engine places `K` itself |
| full weight in the public metrics | `r`'s rank | structural axes exact; each axis between them 1 or `r`'s size |

- **The size-1 principle** (plan §13.7, 2026-11-25; recorded as "ruled (the maintainer 'leaning towards' it)", so
  tentative in his words): a size of 1 is allowed exactly on **stack axes** (`W`, `C`: collections of independent
  instances, where 1 means "the same for every instance"), never on **structural axes** (the mode, the jet slots, the
  edge: the parts of one measurement, "where every troublesome seam was"). Purpose: the typical weight costs nothing
  in `W`. His view of the uses: "In the typical scenario, the weighting is independent of the W and C stacks. I can
  envision some weighting ideas that use the W stack (e.g., reduce the impact of outlier samples)." Limit: a weight
  per sample and slot that is constant along the edge needs an edge of 1, so for probe it is a full weight at `y`'s
  memory.
- **`y` exact on `W`** (part of the same ruling): "a `y` that is the same for every sample is not a dataset";
  refusing it catches one sample's data passed against many.
- **The modes agree** (the plan's critic and the orchestrator, 2026-11-25; firmness not recorded): the `d` arrays of a
  probe object of the type of `z` (`y`, a full weight, `r`, `Jp`, `c`) share one pattern of size-1 stack axes, so that
  one packer can stack them. The refusal names `np.broadcast_to`. The sample is exempt (its jet sizes may differ by
  mode). Limit: a probe `y` or weight with different size-1 patterns per mode cannot be packed; such rows stay ragged
  only.
- **The public metrics are looser** on the middle axes because they cannot tell `W`, `K` and `C` apart; only the batch
  knows that `y` is exact on `W` and that a batch has no `K`.

**Where each rule is stated.** The rule of `y` and the full weight is stated once, in `packing._check_against_z`,
used by the checkers, the batch's `check`, the engine (through `sampling_variables._check_data_space`) and the
oracle's own sums, on both layers. The block weight's rule is `jets._read_block_weight`. (One statement per rule was
an aim of K1 to K5; it holds in the code.)

**`jets._metric`** is the one place in the library where the weights are squared and multiplied (the dense reference
`sampling_definitions` squares by its own code on purpose, to stay independent). Its dtype is the lowest floating
precision of `r` and the weights given; `γ` is cast to it last and does not raise it. It holds no masks: padding in a
packed `r` comes back multiplied, and masking it is the caller's (the engine and the oracle select).

**Taylor coordinates, and the `k!`** (plan Q7, Nick agreed; firmness not recorded). The library works in Taylor
coefficients everywhere; data measured as derivatives are converted once, at the boundary, and a weight computed from
the data is computed after converting. A derivative residual is `k! r_t` slot by slot, so the `k!` goes into the
**block weight only, once** (orchestrator, plan §12.1; Nick raised "no objection" to that list of ten as a whole):
`prepare_probe_derivative_data(order, y, block_weight=None, validation=None)` and its apply twin return
`(y in Taylor coordinates, the Taylor block weight, validation or None)`, take no full weight, and with no weight
return the `k!` table, never `None`. The documented trap: the two weights multiply, so a relative full weight
`1/|y_taylor|` passed beside the returned `k!` table weighs slot `k` by `k!` more than the relative misfit; computed
on the derivative data it gives the derivatives' relative misfit exactly.

**Defaults** (Nick, 2026-11-22, stated as "a general principle"): "'unweighted' or 'default' means weights of 1.0 in
the natural coordinates of the object in question."

**Not yet.** A per-sample factor `sample_weight` (shape `W`): the rule for extending is a named factor of one fixed
shape when a structured case earns it (Nick, 2026-11-24). P18's port of T3Polynomial is to measure whether it is
earned. A non-diagonal metric (covariance, a loss Hessian) is out of scope, "Part 2 at the earliest"; only because the
transposes take `Y` is there room for it. Both are in `08_ROADMAP.md`.

### 1.6 The metric and data functions

| Function (module) | What it does |
|---|---|
| `probe_data_metric(order, r, block_weight, full_weight, minibatch_scale)` (`backend/jets.py`) | `M r` for probe; `r` ragged or packed (`RaggedOrPacked`), result in `r`'s form |
| `apply_data_metric(order, r, block_weight, full_weight, minibatch_scale)` | `M r` for apply; one array |
| `entries_data_metric(r, block_weight, full_weight, minibatch_scale)` | apply at `order=()`, with its own name |
| `LeastSquaresBatch.data_metric(r)` (backend and frontend) | the kind's metric with the batch's weights and scale: "the call that cannot forget the scale" |
| `probe_jet_to_dual_jet`, `apply_jet_to_dual_jet` and the inverses `*_dual_jet_to_jet` | metric then flip (and back), for the engine's `w_tilde` and held tilde variables, never for a transpose; backend only |
| `derivative_block_weight_to_taylor(order, block_weight)` | the `k!` on a block weight; kind-free |
| `prepare_probe_derivative_data`, `prepare_apply_derivative_data` | data, block weight and validation to Taylor coordinates in one call |
| `probe_/apply_derivatives_to_taylor`, `probe_/apply_taylor_to_derivatives` | the coordinate conversions (K6) |
| `probe_/apply_/entries_data_block_norms`, `equalizing_weight` (`backend/data_preparation.py`) | block norms of the data; the equalizing block weight from them |

Every argument of the metrics is required (`None` written out), so a forgotten scale is visible. All of these except
the dual-jet converters are re-exported by `t3toolbox.fitting` ("a fit needs no import from `t3toolbox.backend`").
Entries has no converters: it has no jets.

The metric is split by kind because a kind-free metric could not check a block weight: at `d = n+1` a per-slot table
(T3Polynomial's case) would be silently read as a per-mode one (the plan critic's experiment E3b). This came from
extending the G3 criterion (section 3.3); it is a soft spot (section 6).

### 1.7 What the packing arc replaced

The data-metric plan (`dev/archive/graded_messages_2026-12-05/DATA_METRIC_PLAN.md`) still reads as complete, but its
§2 to §4 were replaced within two days. It had one weight "of the type of `z`" with meaningful size-1 axes, a
kind-free `data_metric(r, weight, minibatch_scale)`, `blocks_to_weight(kind, order, blocks, y)` to place block values,
a probe object accepted on the ragged layer as one mode-leading array, and ragged data packed on entry to the uniform
engine. All of these are gone (K1, K3, K5). What stands from the M arc: the typing (`J: X → Y*`, `J^T: Y → X*`,
`M: Y* → Y`), the transposes taking `c` with no weight inside, Taylor coordinates, the defaults principle, the
weighted block sums, the type comments and the `J → P` rename of the jet group letter (`J` now means only the
Jacobian). The decisions are in `dev/archive/graded_messages_2026-12-05/implementation/M_ARC_DECISIONS.md`.

---

## 2. Ragged and packed

### 2.1 Definitions

| Term | Meaning |
|---|---|
| per-mode object | one array per mode: the sample `ww` of probe and apply, the entries index, the probe objects of the type of `z` (`z`, `y`, full weight, `r`, `Jp`, `c`), the scales of `unscale_coordinates`. Apply's and entries' data and the block weight have no mode axis: one array, the same on both layers, with no forms. Directions, centers `Vc` and held sweep variables are per-site objects in the frame's own layer. |
| ragged | a tuple or list of `d` arrays, mode `i`'s of width `N_i` |
| packed | one array, the mode axis first (exactly `d`), the last axis (the **edge**) padded to `N`; a sample's jet axes are brought to the largest size across modes by zero *coefficients* (data, not padding) |
| padding | on a per-mode object, the edge slots beyond `N_i`; on uniform cores, the unmasked rank and width slots |
| junk | whatever is in the padding. It is don't-care: only the real slots mean anything (section 4) |
| mask-holder | a function that receives an object's `.data` with its masks (the engine, the uniform twins, the oracle on a uniform frame, `ut3_unscale_coordinates`) |
| raw primitive | a function on bare arrays without masks, which computes on padded slots like any others (`affine_jet`, `probe_data_metric`, the backend batch's `data_metric`) |

**What packing loses**: the widths `N_i` (a zero of the padding cannot be told from a zero of the data), and for a
sample the per-mode jet sizes. So the uniform layer's equivalence contract for vectors is
`unpack(op_uniform(pack(v))) == op_ragged(v)`, up to zero coefficients on the jet axes of input jets
(`docs/uniform_equivalence_contract.md`, "The vector I/O boundary — one form per layer").

### 2.2 The container is the form: no mixing, no guessing

Nick's words (2026-11-24; firmness not recorded): "First, the sampling functions disallow mixing and matching of
ragged with padded or uniform with unpadded. Second, if there is ambiguity, we force the user to specify what they
want rather than guessing." The checkable restatement is Claude's (plan §1.1):

- **The container is the form**, and nothing else is read from it: a tuple or list is ragged, one array is packed
  (`packing.form_of`).
- **No mixing.** A function with a T3 object (point, frame, tangent) takes its object's layer's form and raises on the
  other, naming the converter. A function without an object takes all its per-mode arguments in one form and returns
  that form.
- **No guessing.** What the container cannot say (the kind; where the jet axes sit) is said by the function's name or
  an explicit argument.

**The problem it answers.** In July 2026 the uniform functions accepted either form and returned their input's form
(the "packedness mirror"); the docs held contradictory statements about it for five months. And on 2026-11-17 a
packed probe array was silently read as the apply type because its shape fit (the axis-order coincidence). This rule
replaced slice P3's "the type is decided by `kind`, never by the type of the object".

### 2.3 The layer rule

**Statement**: each layer takes and returns its own form. No sampling function packs or unpacks, mirrors its input's
form, or infers a form from an object's type; a wrong form raises, naming the helper that converts it.

**Who**: Nick's "eagle's-eye view" (2026-11-24): every sampling function takes inputs in its layer's form, so "the
whole of sampling is internally consistent. The only possible failure is a user preparing inputs wrongly outside
sampling." Claude named it "the layer rule". Claude had recommended the opposite (absorb conversion at the engine);
Nick chose no automatic packing. Firmness not recorded.

**Purpose** (Nick's reasons): the likely mixed use is a user packing and unpacking in a loop in uniform optimization
code, "almost certainly suboptimal", and forcing an explicit pack brings it to their attention ("a list comprehension
deep in a subfunction is easily hidden, a direct call to a packing function is not"); and "The absorbing rule is a
whole framework built to support something we do not want users to do." Also his requirement for the session: a
principle that "makes the behaviour predictable".

**Limits.** Functions with no object have no layer: the form out is the form in. The uniform layer is no longer a
drop-in for ragged: "one opts into a representation by preparing inputs in it" (accepted). One frontend entry still
packs for the user: the translation of the 2026.5.0 optimizer call form (`t3toolbox/optimizers.py`), kept until P17
deletes it.

**History**: this reversed the July "packedness mirror ... agreed with Nick" (a June "packing-strict" decision had
never been implemented). The full story is in `dev/archive/graded_messages_2026-12-05/PACKING_INVESTIGATION.md` §3
and §9.

### 2.4 `backend/packing.py`

One module of pure functions (its name chosen by Nick), importing only `common` and the jet-shape reader of
`contractions`. Its public names:

- `form_of(value)` → `'ragged'` or `'packed'`; a `TypeError` for anything else. A 0-d array is packed; a traced array
  is packed.
- `pack_vectors(vectors, N=None, len_P=0)`: the one packer, for a sample (`len_P = len(order)`) and every probe object
  of the type of `z` (`len_P = 0`). A new array, every padded slot exactly zero, numpy or jax by the inputs, usable
  under `jit`. `unpack_vectors(packed, mode_sizes)`: `packed[i, ..., :N_i]` per mode, views on numpy.
- `pack_index(index)` (`(d,)+W` integer array) and `unpack_index(index)` (a tuple).
- The checkers, on the ragged form against plain arguments (no tensor needed: data may exist before the tensor):
  `check_vectors(vectors, order, shape)`, `check_index(index, shape)`, `check_{probe,apply}_data(y, sample, order,
  stack_shape=())`, `check_entries_data(y, index, stack_shape=())`, and `check_{probe,apply,entries}_full_weight`.
  "Checkers, not guarantees": no backend function calls them except the backend `LeastSquaresBatch.check`, itself a
  checker. No public checker exists for `z`, `r`, `c` or the block weight (the engine checks those exactly on every
  call). The three full-weight checkers, and the absence of the others, were the orchestrator's call after Nick
  delegated the question ("I'm ambivalent ... You can use your judgement.").

Packers return canonical objects; no identity packers exist for apply and entries data (they have no forms). A backend
user holding a frame reads the checkers' arguments with `sampling_variables.frame_shape` (mode sizes),
`frame_stack_shape` (`C`) and `frame_padded_width` (`N`; name confirmed by Nick, 2026-12-03). The workflow is **check,
pack, sample**, then unpack a probe result with `unpack_vectors` and the mode sizes (pinned by
`tests/test_packing.py::TestABackendUsersWalk`). Packing a whole backend batch is `uniform_fitting.pack_batch(batch,
N=None)`: it packs a ragged batch once, and refuses a packed or mixed one.

The form-preserving type is `RaggedOrPacked = typ.TypeVar('RaggedOrPacked', typ.Tuple[NDArray, ...], NDArray)` in
`backend/common.py`: "the form passed is the form returned"; mixed forms are a `TypeError`. The name is Nick's
(2026-12-01): "the user of the function needs to be able to look at the type and understand immediately that it is a
sequential collection of arrays per site, which can be either a sequence of individual arrays, or one stacked
supercore." An object merely held in either form is annotated with the union written out,
`typ.Union[typ.Sequence[NDArray], NDArray]`, with no alias (Nick, 2026-12-01: "I lean towards option C. For the
union, we can spell out the exact type in the function signature. The reader will not need to go searching for the
definition." Tentative in wording, recorded as a ruling; see section 6).

### 2.5 `PackedVectors`, the frontend's packed per-mode object

`PackedVectors(array, mode_sizes)` in `t3toolbox/uniform_tucker_tensor_train.py`, exported as `t3toolbox.PackedVectors`
(Nick ruled its design, 2026-11-24; firmness not recorded).

- **Why it exists.** Packing erases the widths, so the widths travel with the packed array. Mathematically a per-mode
  object is in `⊕_i (lead ⊗ ℝ^{N_i})`; packing is a zero-padding embedding into `ℝ^d ⊗ lead ⊗ ℝ^N`, injective but not
  surjective, whose left inverse needs the `N_i`. So the pair `(array, mode_sizes)` is the faithful object, and the
  padding is not part of the value. Binding packing to the tensor was rejected by Nick ("users start with data and
  build the tensor in the fit").
- **The name `mode_sizes`** (Nick, 2026-11-25): "shape" is ambiguous and numpy reads `.shape` (a critic's experiment
  got a sample count of 5 for 10 through a wrapper's `.shape`); "widths" does not say whose; `tensor_shape` names a
  tensor that may not exist yet; "mode sizes" is the library's own phrase.
- **Surface.** `array`: `(d,)+lead+(N,)`, a jax pytree leaf. `mode_sizes`: Python ints, static (`aux_data`), so the
  comparison runs under `jit`. `PackedVectors.pack(vectors, N=None, order=())`, `.unpack()`, read-only `d` and `N`,
  `allclose` (real parts, a 0-d boolean, traceable), `corewise_equal` (a Python `bool`); `==` and `hash` refused, as
  on every runtime class.
- **No arithmetic.** Compute on `.array`, re-wrap with `dataclasses.replace(v, array=new)`.
- **Structure is validated, padding is not.** Every uniform method compares `mode_sizes` with its tensor's `shape` and
  `N` with its tensor's `N`, so data of other widths are refused where they enter. `jax.vmap` over the mode axis is
  unsupported and not always refused.

### 2.6 The frontend batch

`t3toolbox.fitting.LeastSquaresBatch` (also `t3toolbox.LeastSquaresBatch`) is a class of its own, beside the backend
`t3toolbox.backend.fitting.LeastSquaresBatch` of the same name and fields (Nick, 2026-11-25, after seeing both designs
as code: "Let's go with F"; on the shared name: "The decisions in 14 look fine, including the naming collision with
LeastSquaresBatch.").

- **Why**: its packed per-mode members are `PackedVectors`, so a packed batch carries its mode sizes, while the
  backend batch holds bare arrays that have lost them. With one shared class, a packed probe object would have had two
  types (`batch.y` an array, `model.residual` a `PackedVectors`). A frontend user can build, pack, draw from and fit
  with a batch using top-level names only.
- **Methods**: `pack(N=None)`, `unpack()` (Nick: "I lean towards adding a public unpack. But I could be convinced
  otherwise", then "Ok sounds good. Agree to add it."), `take`, `data_metric(r)`, `check`, `n_measurements`, and
  `data` (the backend batch with each `PackedVectors` as its `.array`, what the frontend hands the backend).
- **Validated at construction**: the kind and order; each member in a form its field has; the per-mode members in one
  form, agreeing in mode sizes and `N` when packed.
- **Where a batch enters** (`fitting.prepare_batch`, used by `local_model` and the optimizers): a backend batch is
  refused; a ragged point takes a ragged batch, a uniform point a packed batch of its mode sizes and `N`; a batch of a
  user's own type passes with its `check` called. Both classes' messages and `repr` name their module.

The batch also knows its kind and jet shape (static fields), which moved there from the oracle, because the kind is a
property of the measurements (Nick ruled, 2026-11-25; firmness not recorded). The rest of the fitting layer is in
`03_DESIGN_sampling.md`.

### 2.7 What each layer accepts and refuses

| Layer | Per-mode objects | Entries index | A wrong form gets |
|---|---|---|---|
| ragged backend and frontend | a tuple or list of `d` arrays | a tuple or list of `d` integer arrays of one shape `W` exactly (members may be ints or nested lists; bool refused; no broadcasting) | one array: `TypeError` naming `packing.unpack_vectors` (index: `tuple(index)`); a `PackedVectors`: "its .unpack() is the ragged form" |
| uniform backend (engine, `ut3_*`, `utv_*`) | one packed array, `(d,)+...+(N,)`; a direction or `Vc` one supercore | one integer array `(d,)+W`, not bool | a sequence: `TypeError` naming `packing.pack_vectors(..., N=<N>)` or `pack_index`; a `PackedVectors`: "its .array is the packed array" |
| uniform frontend | a `PackedVectors` | one bare integer array `(d,)+W` | a sequence or bare array: `TypeError` naming `PackedVectors.pack(..., N=...)`; a tuple index: names `t3toolbox.backend.packing.pack_index` (Nick: "Backend packing function") |

- **The entries index on the ragged layer is numpy's own multi-index** (Nick, overruling Claude's recommendation to
  keep a one-array form: "This is a real risk." and "Entries is not exempt because of the same axis-order coincidence
  ambiguity."). So `x.entries(idx)` and `x.to_dense()[idx]` take the same object, and `x.entries(np.nonzero(mask))`
  works. The released form `x.entries(np.array([9, 4, 7]))` is refused. Limit: the coincidence is reduced, not
  removed; a list mixing bools and integers (`[True, 0]`) is read by numpy as integers and passes.
- **Each ragged sampling function refuses a uniform point** naming its twin (`sampling_variables._require_layout`),
  and each twin refuses a ragged one. The engine reads the layer off the frame's container (`frame_form`); since K7 it
  also refuses a frame's stores in the other layer's container (a generator included).
- **The G1 gap on the uniform backend**: a bare packed array built for other mode sizes at the same `N` is accepted and
  read against the frame's sizes. This is stated as the caller's precondition, not enforced; `PackedVectors` closes it
  in the frontend (section 3.1).
- **Error types**: a wrong container is a `TypeError`; a wrong count, shape, size or dtype a `ValueError`. Every
  refusal names its fix, and tests run the fix. The orchestrator set this for the whole sampling layer in K2
  (decision 85(c)), without the maintainer (section 6).

### 2.8 Helpers in both forms, and helpers in the ragged form only

- **Parametric over the forms** (`RaggedOrPacked`): `jets.probe_data_metric`, `jets.affine_jet`, and
  `common.xcat` / `xappend` / `xprepend`. The frontend batch's `data_metric` takes its batch's form.
- **Ragged only** (a single array is a `TypeError` naming `unpack_vectors`; a `PackedVectors` is told `.unpack()`):
  every other probe helper of `jets` and `data_preparation` (the dual-jet converters, the derivative converters,
  `prepare_probe_derivative_data`, `probe_data_block_norms`, `probe_rescale_direction`, `probe_rescale_coordinates`),
  `index_to_one_hot`, the checkers, and `t3_unscale_coordinates` (its uniform twin `ut3_unscale_coordinates` takes
  packed scales and a uniform tensor).
- **No forms**: the apply and entries helpers take one array, the same on both layers.

Why ragged only (Nick agreed to the critic's proposal, 2026-11-25): helpers such as `probe_rescale_coordinates`
divide by per-mode quantities and would produce `0/0` in the padding; and "This also encourages the desired pipeline
which is for a user to prepare the data and make it uniform once at the outset, then keep it that way during their
optimization." Limit, in the same ruling: "a packed branch can be added later if a need shows."

### 2.9 Per-mode loops, and the program-size gate

On the uniform layer a map over the modes is one array operation with the mode axis leading; library code has no
Python loop over the `d` slices of a packed array, shape reads included (Nick ruled, 2026-11-24; his earlier remark:
"looping over slices unnecessarily is highly suspect"). Exempt: the conversions and the dense reference. Not covered:
the per-site steps through `xmap` (Part 2). The gate is `tests/test_dispatch.py::TestTheProgramIsTheSameInD`: the
instruction count of the optimized compiled program, and the equation count of the traced program counted through
every sub-program, are the same at `d = 3` and `d = 5` for the uniform engine and the oracle's query (the measure was
an agent's proposal). Before K5, 9 of 16 cases grew with `d` compiled and all 16 traced.

---

## 3. The three principles of the packing investigation

The scouting session of 2026-11-23/24 (Nick and Claude; "This session works out **what** to do, not how") set three
library-wide principles, labelled G1, G2 and G3 in the notes. Its ground rule (Nick): the arc is "a deliberate
breaking change toward a clean mathematical design, aiming at simplicity, performance and user control over
computational trade-offs", reasoned from first principles, and the M arc's decisions were not binding on it.
Record: `dev/archive/graded_messages_2026-12-05/PACKING_INVESTIGATION.md`; consolidated in `PACKING_REFACTOR.md`,
amended within a day by `PACKING_PLAN_NOTES.md` (same folder).

### 3.1 G1: where mode sizes are checked

**The problem** (the investigation's finding F1): the uniform backend and the engine silently zero-padded a ragged
vector of width 3 given for a mode of size 4, "a wrong answer", where the frontend and the ragged layer raised.

**First statement** ("Agreed (Nick, 2026-11-24)"; the author is not recorded and the wording reads as Claude's):
automatic packing raises on a width mismatch; mismatched widths "are almost certainly a bug in the caller's code, not
a request to be padded."

**As it stands**: data whose widths differ from the target's mode sizes are a user's bug, never a request to pad.
Since packing erases the widths, they can only be checked where they still exist:

- **ragged frontend**: the methods check their sample on every call, with `packing`'s checkers;
- **uniform frontend**: automatic, because `PackedVectors` carries its mode sizes (compared statically, so also
  under `jit`). This superseded an "opt-in on the uniform layer" ruling made earlier the same day (O4, Nick
  agreed, 2026-11-24);
- **backend**: opt-in, by the workflow check, pack, sample. On a packed array the engine checks what survives packing
  (`d`, `N`, `W`, `K`, `C`, the shapes of `y` and the weights); a packed array of other mode sizes at the same `N` is
  accepted and read wrongly, a precondition stated in the engine's, `ut3_sampling`'s and `utv_sampling`'s module
  docstrings.

Why not a check of zero padding on packed data: it would catch data wider than `N_i` but never narrower (a missing
real entry looks like a zero pad), and it reads data, so it cannot run under `jit`.

K5 also closed a released silent wrong answer of this family: 2026.5.0's uniform backend packed a ragged sample
without reading its widths, so `ut3_apply` with widths `(7, 7, 7)` on a tensor of shape `(4, 5, 6)` padded to 7 ran
and dropped coordinates.

### 3.2 G2: "liberal in, canonical out" (withdrawn)

G2 was the principle that every input's padding is junk a function must tolerate and every output's padding is
zero. It grew between 2026-11-24 and 2026-12-05 from a question about sampling data into a library-wide guarantee,
a rule that masking is by selection, and tests with `inf` and `nan` in the padding. Nick withdrew it on 2026-12-06
and returned to the principle of the released library (section 4). How it grew is recorded in the survey reports
(`dev/archive/consolidation_2026-12-05/survey/`, reports 15, 16, 20 and 21).

### 3.3 G3: one mathematical operation per function, one return type

**Origin.** Nick proposed splitting `pack_data(kind, ...)` into one packer per kind "so that each signature states its
input and output types". Claude asked whether this was a one-off or a principle, laid out three positions, and advised
the one-off now and the principle later; Nick chose the principle (2026-11-24, "agreed"; firmness not recorded).

**Statement**: functions that perform different mathematical operations have different names and are not bundled
behind a `kind` argument; a function has a single return type, not `typ.Any`.

**Purpose**: signatures that state their types; no reading by structure (the P3 misread of 2026-11-17; the
ambiguous return of `ut3_to_t3`).

**How it is read today**, case by case (Nick: "let the principles emerge from them, rather than prescribing rules
ahead of time"):

- a **switch** (an argument choosing the operation or the output type) is split; an **index** (choosing one of a
  family of like terms) is data (Nick: "The index is data, not a switch");
- **the criterion for `kind`**: Nick's version (2026-11-24) was "split when the computation depends on the kind", not
  when only its types do. In review the critic and the plan's writer extended it to "or the structural check of its
  arguments" (tentative; see section 6). That extension split the metric in three;
- the same operation over both forms is **parametric**: one function with `RaggedOrPacked`; mixed forms are a
  structural error;
- a recursive container type is one type (Nick, overruling Claude's proposal to split `ut3_to_t3`; built later);
- a diagnostic may keep its layer's natural form (Nick on `aligned_padded_frame`'s movements: "It's a diagnostic.").

**Where it stops.** The engine (`sampling_variables`, `computed_names`) is exempt from G3 "and from nothing else":
`kind`, the call type, the layer and `want` are its data (Nick). Other sanctioned generic pieces: the oracle's `query`,
the batch, `pack_batch`, the geometry protocol. The dense reference definitions keep `kind` (Nick).

**What it produced**: the kind-first helpers (`probe_*`, `apply_*`, `entries_*`; 16 kind-switched helpers became 28
functions); `aligned_padded_frame` always returning four elements (its `timing` switch had chosen the return type);
`pack_batch` packing a ragged batch only. Its cost, named by a reviewer as "the honest cost of G3 on kind-generic user
code": callers that held the kind as a variable now pick the function from a dict keyed by kind (34 sites in tests). A
`typ.Any` in a signature is treated as a debt (Nick, 2026-11-25: "sometimes typ.Any may be unavoidable, but often it
signals a sub-optimal design"); the audit of those left was moved to the start of the matcher arc (`08_ROADMAP.md`).

---

## 4. Padding and masking

**The principle (Nick, 2026-12-06, "for now").** The padding of a uniform object is don't-care junk: only the real
slots mean anything. Nothing is promised about what a function leaves in its padding. Nothing is promised about
`nan` or `inf` in the padding: some functions tolerate them, many do not. Padding may be masked by any means. The
user-facing statement is `docs/uniform_equivalence_contract.md` (garbage is don't-care, and assumed finite).

**What the code does today** (a description, not a rule for new code). Most of the uniform layer masks by
multiplying, through `ut3_masking.ut3_apply_masks`, `ufv_masking.ufv_apply_frame_masks` and
`ufv_masking.ufv_apply_variations_masks`. The sampling layer (the engine, the fitting oracle's own sums,
`ut3_unscale_coordinates`) masks its inputs on entry and its outputs on exit by selection, since slice K5; a few
places added on 2026-12-05 select as well. The uniform random constructors of tangents and variations take
`zero_padding=`; the corewise comparing and reducing functions take `mask=`; the uniform `corewise_equal` and
`allclose` compare real slots only. All of this stays as built.

**A design that may be considered later** (`08_ROADMAP.md`, item 56b): real outputs independent of the padding of
inputs, `nan` included, with padding selected away from operands before they are used. The measurements bearing on
it are in `dev/archive/OPEN_QUESTION_masking_mechanism_2026-12-06_resolved.md`.

## 5. The guards against code that assumes zero padding (withdrawn)

Slice K7 added a registry test (`tests/test_junk_coverage.py`), test helpers that put `inf` and `nan` in padding by
default, and a section of the testing page. They were removed on 2026-12-06 with the rules they enforced. The
shared test helpers still put junk in padding by default, finite now (`tests/_junk.py`).

## 6. Known soft spots

Each is held in full in `09_DECISIONS.md`.

1. to 3. (Withdrawn 2026-12-06 with the padding rules: the masking mechanism, the wording of G2 in the texts, the
   guidance page.)
4. **The size-1 principle was recorded as "ruled"** where Nick said he was "leaning towards" it. It also brought back a
   meaning for size-1 axes that the two-weight design had removed, and forced the "modes agree" rule.
5. **The error-type rule** (`TypeError` for a container, `ValueError` for a shape) was set layer-wide by the
   orchestrator (decision 85(c)), not the maintainer, and drove refusal tables of 150 to 388 rows. A Python float
   where one array is due is a `TypeError`, a number among a ragged sequence's members a `ValueError`; a reader may
   find these at odds.
6. **"Spell out the exact type"** was Nick's lean ("I lean towards option C"), recorded as a ruling, and extended by
   the orchestrator into "the type written is exactly true", attributed to him. It produced long annotations.
7. **G3's extended criterion** ("or the structural check of its arguments") came from the critic and the plan's
   writer; Nick called it "acceptable, but maybe we can deal with these by reconsidering the batch design". It split
   the metric and grew 16 helpers into 28 functions. Inside it: the entries faces kept without `order` (against the
   criterion), and `derivative_block_weight_to_taylor`, kept kind-free with a known silent misreading when an apply
   weight's shape coincides with a probe table.
8. **Refusals of inputs that worked** (K6, K7, by the orchestrator under "structural problems always error"): data at
   another jet shape in the rescalings, list members of a sample, a generator as a store, a number member on the
   oracle's sums; and the data checkers require a ragged sample even for apply and entries, where only `W` is read.
   These sit uneasily with "be generous in what you accept".
9. (Withdrawn 2026-12-06 with the padding rules: the `'w'` echo.)
10. **The Part 2 option to skip the engine's input masking** was premised on "canonical outputs everywhere". Nothing
    is promised about any output's padding now, so the option needs its own precondition.
11. **The local model's same-frame guard** is now partly structural (rank masks and shapes compared in every safety
    mode and under `jit`), which changes a released safety contract; `docs/numerical_contracts.md` and the contract
    catalog still call it numerical.
12. **Typing left open**: the `T3Tangent` that holds an `X*` ("for now"), and the audit's decisions 3 and 4 (where the
    corewise operations live; the name "Hessian"), pending since 2026-11-21.
13. **Two classes named `LeastSquaresBatch`.** Nick accepted the shared name explicitly; it forced module-qualified
    messages and `repr`s, and a refusal of the backend class at every frontend entry (the orchestrator's addition).
14. **The released extension protocol `aligned_padded_frame`** now always takes `timing` and returns four elements, a
    G3 consequence; Nick was told, with no recorded answer.
