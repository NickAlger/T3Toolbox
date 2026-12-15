## Summary (the full report follows below)

**The report file was not written.** The Write tool refused `REPORT.md` for a subagent ("return findings as text"), and I did not route around that with a shell redirect. The full report is the second part of this message, ready to save. Scripts and run outputs are in `/tmp/claude-1000/s/175156383156/scratchpad/scout4/`. The repository is untouched (`git status` clean).

**What of the duality lint the classes now do.** Only `X` against `X*`, and only in the frontend. Four pairs of classes (`T3Tangent`/`T3Cotangent`, the corewise pair, their uniform twins) refuse every mixed use I tried with a `TypeError`, in safe and unsafe mode alike. The only conversions are `riesz` and re-wrapping the arrays by hand. A transpose returns a cotangent, a two-hole takes a tangent and returns a cotangent, and `LocalModel.gradient` is a cotangent.

**What is left that only a lint of declarations could see.**
- `Y` against `Y*` (`c` against `z`, `Jp`, `r`): plain arrays in both tiers. `frame.apply_transpose(ww, v.apply(ww))` is accepted.
- Everything on raw backend tuples. Of about 151 backend functions that handle coordinate-shaped arrays, about 37 carry `X` or `X*` in a comment, all sampling wrappers; `backend/algebra/` has no typed comment at all (heuristic count).
- The algebraic type against the shape. Typed comments fell: 104 functions carry one today, against 180 at the survey.

**The engine already declares its shapes.** `_SHAPES` (40 entries) with `_KIND_SHAPES` gives every variable's shape as a triple of symbols, not a pattern string. `_shape` computes concrete shapes from it, and held variables are checked against it on every call. The frame, centers, directions, sample and boundary vectors are checked by hand-written code (`_check_stacks`, `_read_K`, `_check_boundary`) that restates the same sizes. Results are checked by tests, not at run time. A matcher at the entry would replace the hand-written checks and be a second statement for `y` and the held variables.

**Coming work that would force matcher or lint work to be redone.**
- Graded boundary messages: the engine's boundary arguments grow from a vector to a record of partners; new public names, rows and held slots.
- The default environment (ones or open): return shapes of every function with boundary arguments.
- "PackedTensors" / T5: the packed pattern of a per-mode object.
- Part 2's "hard typing inside the engine" (roadmap item 19): this is the engine duality lint, done at import by the interpreter.
- Site vectorization and leg letters in the roughly 92 step strings: the engine lint only.
- T8: the 41 held-slot comments.
- The matcher would instead help the four `zip` truncations and T14.
- Traced masks: on the uniform layer a boundary leg's real length is a count of mask values, and an open leg's output axis has that length, so a result shape depends on mask values; the `HOST` tag is also affected.

**Surprises, and where the questions assume something no longer so.**
- The arrow table and the convention already exist, added 2026-12-08 in `c2adf311`, five days after the plan: `_CORE_LEGS`, `_leg`, `_block_legs` beside `_SHAPES`; the convention in `docs/sampling_variables.md:381-445`; `TestTheLegs` (5 tests) checks them numerically, against `_SHAPES` and against the docs page. Two of V7's three items are done. What does not exist is a static check of the steps' strings.
- The seed route is built in all 18 wrappers and the six doctests are fixed; the two examples are unchanged.
- The prototype lints need more than a path fix. `lint_engine` refuses 90 of 274 rows for names it does not know (`G`, `JtJp_seed`, `b_right`), with no leg violation on the rows it can type. `lint_signatures` reports "0 mismatches" at the engine slots only because it no longer sees those flows.
- "409 typed comments" is one script's count; the extractor's own was 298, now 288.
- `tangent_vectors.py` drifted to `N[i]`, `rR[i+1]` (28 comments; 542 use the glued form) and dropped the type prefixes its uniform twin kept.
- The glossary's Symbols section defines neither `X` nor `X*` as spaces (it writes `T`, `T*`); `reading_signatures.md` still shows `compute_mu`.

---

# Scout 4: the duality lints of the matcher plan, against today's tree

Tree: `/home/nick/repos/T3Toolbox`, branch `graded-messages`, HEAD `74f6bc35`, clean before and after (ran `git status`). Nothing in the repository was changed. Everything I wrote is under `/tmp/claude-1000/s/175156383156/scratchpad/scout4/`.

Each claim is tagged **[ran]** (a script or command I executed; its output is in the scratch folder) or **[read]** (source or notes read, not executed).

## 0. The findings, in one table

| # | Finding | Tag |
|---|---|---|
| 1 | **The arrow table and the arrow convention already exist in the library**, added 2026-12-08 in commit `c2adf311`. `_CORE_LEGS`, `_BLOCK_CORES`, `_COREWISE_BLOCK_CORES`, `_USUAL_BASIS`, `_MODE_SIGNS`, `_leg`, `_block_legs` sit beside `_SHAPES` (`t3toolbox/backend/sampling/sampling_variables.py:940-998`); the convention is written in `docs/sampling_variables.md:381-445`; `tests/test_sampling_typed.py::TestTheLegs` (5 tests) checks the table against the engine's numbers, against `_SHAPES` and against the docs page. V7's "arrow table beside `_SHAPES`" and "convention in `docs/`" are done. What was built is a numerical check, not the plan's static lint of the steps' strings | read; `_CORE_LEGS` absent at `b7f54141` (ran `git show`) |
| 2 | **`X` against `X*` is enforced by classes in the frontend, in every mode.** 8 classes (4 pairs); every mixed use I tried raises `TypeError` in safe and unsafe mode. The only ways across are `riesz` and re-wrapping the arrays by hand | ran (`q1_enforce.py`, `q1_uniform.py`) |
| 3 | **`Y` against `Y*` (the data side) is enforced nowhere.** `c`, `Jp`, `r`, `z`, `y` are plain arrays or `PackedVectors` in both tiers; a forward's output is accepted as `c` | ran |
| 4 | **The engine declares a shape for every variable** (`_SHAPES`, 40 entries, plus `_KIND_SHAPES`), computes concrete expected shapes from it and checks held variables against it at run time. Its other inputs are checked by hand-written code restating the same sizes | read; counts ran |
| 5 | **The seed route is built in all 18 wrappers**; no `HeldVariables(Jp=c)` or `(r=c)` is left. The six doctests pass `c` through the data metric. The two examples are unchanged | read; lint ran |
| 6 | **The prototype lints do not run unchanged.** After a path fix `lint_signatures` and `lint_flow` run but are partly blinded by renames; `lint_engine` refuses 90 of 274 rows for names it does not know. No leg violation on any row it could type | ran |
| 7 | **The ragged frontend's comments drifted** from the uniform twin's and from the plan's grammar: `N[i]`, `rR[i+1]` (28 comments; 542 use glued `Ni`, `rR(i+1)`), and the algebraic type prefix was dropped | ran (count), read |
| 8 | **The glossary's Symbols section does not define `X` or `X*` as spaces** (it writes `T → Y*`, `Jᵀ: Y → T*`; its `X` row is "the T3 iterate"), though 97 comments use them | read; count ran |
| 9 | Typed comments went **down**: 104 functions carry an algebraic type today, against 180 at the survey; 288 typed comments against 298 by the same extractor | ran |

### Where the questions rest on something that is no longer so

- "The convention was written in no shipped file": it is written now, and tested.
- "An arrow table of about 12 lines beside `_SHAPES`": it is there.
- "409 typed comments": that is `lint_signatures`' count (it reads "of the type of z" as `Y*` and returns written after `):`). The prototype's own `typed_comments.txt` says 298 at the survey. Today: 392 and 288 by the two counts.
- `_SHAPES` is not in the notation of signature comments or of `contract`: it is a table of triples of symbols.
- The duality the classes carry is `X` / `X*` only. The plan's signature lint was mostly about `Y` / `Y*`, which the redesign did not touch.

## 1. Duality in classes

### 1.1 The classes

| Pair | Vector | Covector | Shared base | File |
|---|---|---|---|---|
| manifold, ragged | `T3Tangent` | `T3Cotangent` | `_CoordinatesAtFrame` | `t3toolbox/tangent_vectors.py:1449`, `:1861`, `:1198` |
| manifold, uniform | `UT3Tangent` | `UT3Cotangent` | (twin) | `t3toolbox/uniform_tangent_vectors.py` |
| corewise, ragged | `T3CorewiseTangent` | `T3CorewiseCotangent` | `_CorewiseCoordinates` | `t3toolbox/corewise_vectors.py:306`, `:356`, `:83` |
| corewise, uniform | `UT3CorewiseTangent` | `UT3CorewiseCotangent` | `_UniformCorewiseCoordinates` | `corewise_vectors.py:632`, `:721`, `:407` |

A tangent and its cotangent hold the same arrays in the same slots (`docs/tiers_and_preconditions.md:24`). [read]

### 1.2 What takes and returns which (frontend)

| Function or method | Takes | Returns | Evidence |
|---|---|---|---|
| `T3Tangent.probe / apply / entries` (and `UT3Tangent`) | self: vector | arrays of type `Y*` (no class) | `tangent_vectors.py:1683`, `:1723`, `:1751` |
| `T3Frame.probe_transpose / apply_transpose / entries_transpose` (and `UT3Frame`) | `c`: arrays, type `Y` by comment only | **cotangent** | `tangent_vectors.py:671-682`, `:716`, `:747`; `uniform_tangent_vectors.py:585-595` |
| `TuckerTensorTrain.<kind>_corewise_tangent` | corewise **tangent** | arrays (`Y*`) | `tucker_tensor_train.py:4295`, `:4347`, `:4362` |
| `TuckerTensorTrain.<kind>_corewise_transpose` (and uniform) | `c`: arrays | corewise **cotangent** | `tucker_tensor_train.py:3985`, `:4164`, `:4234`; `uniform_tucker_tensor_train.py:1100`, `:1156`, `:1179` |
| `TuckerTensorTrain.<kind>_corewise_hessian` (and uniform) | `core_directions`: corewise **tangent**; `c`: arrays | corewise **cotangent** | `tucker_tensor_train.py:4389`, `:4443`, `:4465`; `uniform_tucker_tensor_train.py:1278`, `:1330`, `:1371` |
| `TuckerTensorTrain.<kind>_ambient_transpose` | `c`: arrays | CP factors (`E*`), no class | `tucker_tensor_train.py:3912`, `:4031`, `:4098` |
| `TuckerTensorTrain.pushforward(v)` | corewise tangent | a T3 | `tucker_tensor_train.py:4258` |
| `MANIFOLD.riesz(g)` | cotangent | tangent, gauged | `manifold.py:312-354` |
| `shared(MANIFOLD, s).riesz(x, g)` | base point, cotangent | tangent | `manifold.py:797-821` |
| `COREWISE.riesz(g)` | corewise cotangent | corewise tangent (same arrays, or the group mean when tied) | `manifold.py:1155-1192` |
| `MANIFOLD.inner / norm / retract / transport / project_tied`; `COREWISE.inner / norm / retract` | tangent(s) | number, T3 or tangent | `manifold.py:359-479`, `:549-591`, `:993-1037`, `:1196-1253` |
| `MANIFOLD.project_ambient`, `randn` | a T3 or dense tensor; a frame | tangent | `manifold.py:486`, `:600-653` |
| `T3Cotangent.pair(v)`, `.coordinate_dot(v)` | cotangent, **tangent** | number | `tangent_vectors.py:1898-1934` |
| `T3Tangent.coordinate_dot(other)` | tangent, **tangent** | number | `tangent_vectors.py:1585` |
| `+`, `-`, `stack_tangents`, `concatenate`, `allclose` | two of the **same** class | that class | `tangent_vectors.py:1287-1306`, `:1185-1194`, `:776-787` |
| `LocalModel.gradient` | | cotangent | `fitting.py:972-976` |
| `LocalModel.gn_hessian(p)`, `hessian(p)`, `curvature_hessian(p)` | tangent | cotangent | `fitting.py:693-711` (`_require_at_frame`); comments "T -> T*" |

A cotangent has no `to_dense`, `to_t3`, `gauged`, `probe`: the call is an `AttributeError`. [ran]

### 1.3 Where the type is enforced, and how

| Mechanism | Where | Kind | In unsafe mode? |
|---|---|---|---|
| `type(other) is not other_type` → `TypeError('%s takes a %s, not a %s')` | `_CoordinatesAtFrame._check_same_frame`, `tangent_vectors.py:1287-1295`; corewise `_check_same`, `corewise_vectors.py:174`, `:507` | exact class identity | yes |
| `isinstance(obj, cls)` → `TypeError`, docstring "Structural, every mode" | `manifold._require_type`, `manifold.py:104-107`; about 30 call sites | isinstance | yes |
| `_flatten_leaves`, `_require_pieces` | `tangent_vectors.py:1185`, `:776` | isinstance | yes |
| `cv._require_at_point(x, v, who, what, cls)` | `corewise_vectors.py:771`; used at `tucker_tensor_train.py:83` and in `COREWISE.retract` | class, then core shapes | yes |
| `fitting._require_at_frame` | `fitting.py:693-711` | isinstance, then the same-frame check | class: yes; frame values: safe mode |
| absence of the method | `T3Cotangent` | `AttributeError` | yes |

What I ran (`q1_enforce.py`, 38 cases, each in safe and unsafe mode; `q1_uniform.py`, 7 cases):

| Call | Result |
|---|---|
| `v + g`, `g + v`, `g - v` | `TypeError`, both modes |
| `MANIFOLD.inner(g, v)`, `inner(v, g)`, `norm(g)`, `retract(x, g)`, `transport(g, frame)` | `TypeError`, both modes |
| `MANIFOLD.riesz(v)` | `TypeError`; `riesz(g)` returns a `T3Tangent` |
| `g.pair(g)`, `v.coordinate_dot(g)`, `g.coordinate_dot(g)`, `v.allclose(g)`, `g.allclose(v)` | `TypeError` |
| `g.pair(v)`, `g.coordinate_dot(v)` | a number |
| `T3Tangent.stack_tangents((v, g))`, `T3Tangent.concatenate([v piece, g piece])` | `TypeError` |
| corewise: `vc + gc`, `COREWISE.inner(gc, vc)`, `COREWISE.retract(X, gc)`, `gc.pair(gc)`, `X.pushforward(gc)`, `X.apply_corewise_hessian(ww, gc, c)` | `TypeError` |
| `X + vc` | `TypeError` ("a corewise vector or covector is not a tensor") |
| the uniform twins of the first four rows | the same |
| **`T3Tangent(g.frame, g.coordinates)`**, `T3Cotangent(v.frame, v.coordinates)` | **accepted**: re-wrapping is the open door, and is how a doctest makes a covector (`tangent_vectors.py:1890`) |
| **`frame.apply_transpose(ww, Jp)`** with `Jp = v.apply(ww)` (a `Y*` where a `Y` is due) | **accepted**, returns a `T3Cotangent` |

### 1.4 The backend: raw tuples

On raw tuples a tangent's and a cotangent's coordinates are the same pair `(V, H)`; nothing can tell them apart at run time. What marks the difference:

| Family (folder) | Functions | Handle coordinate-shaped arrays | `X` or `X*` in a comment | word "covector/cotangent" in a comment | only the name says it (`transpose`, `riesz`, `hessian`, `gradient`) | no mark |
|---|---|---|---|---|---|---|
| sampling wrappers: `probing`, `apply`, `entries`, `ut3_sampling`, `utv_sampling` | 48 | 24 | 24 | 0 | (12, also typed) | 0 |
| engine: `sampling_variables`, `sampling_steps` | 129 | 10 | 1 | 0 | 0 | 9 |
| algebra, tangents: `tv_operations`, `utv_operations` | 62 | 33 | 0 | 0 | 2 | 31 |
| algebra, frames: `fv_*`, `ufv_*`, padded frames | 180 | 22 | 3 | 0 | 0 | 19 |
| algebra, `sharing` | 32 | 9 | 1 | 0 | 0 | 8 |
| algebra, `t3_linalg`, `ut3_linalg`, `ut3_operations` | 73 | 7 | 0 | 0 | 5 | 2 |
| optimization: `geometry` | 100 | 35 | 4 | 0 | 6 | 25 |
| optimization: `optimizers`, `fitting`, `regularization` | 135 | 11 | 4 | 1 | 3 | 4 |
| **total** (backend less the reference) | **759** in these modules, 1,119 in all | **151** | **37** | **1** | **28** | **98** |

[ran `q1_backend_counts.py`.] A heuristic count, by parameter names (`coordinates`, `centers`, `core_directions`) and by the two slot shapes with a `K+C` stack: read it as proportions.

Exact counts from the prototype's own extractor on today's tree [ran `corpus.py` unchanged]:

| | At `b7f54141` (survey) | Today |
|---|---|---|
| signature comments | 4,915 | 5,832 |
| typed comments (extractor's count) | 298 | 288 |
| typed comments (`lint_signatures`' count) | 409 | 392 |
| functions with a comment | 1,864 | 2,000 |
| functions with an algebraic type in some comment | 180 | 104 |
| `X` / `X*` comments | | 55 / 42, all in the five sampling wrapper modules, the two T3 frontend classes, and 4 in the oracle and optimizers |
| typed comments in `backend/algebra/` | | **0** |
| typed comments in `tangent_vectors.py`, `manifold.py`, `corewise_vectors.py` | 13 in `manifold.py`, 14 in `uniform_manifold.py` | **0** |
| typed comments in `uniform_tangent_vectors.py` | | 8 |

In `backend/optimization/geometry.py` the Riesz map is `def riesz(self, frame, coordinates, aux=None)` with no annotation and no comment; "T* -> T" is in the docstring (`geometry.py:384-392`, `:641-645`). [read]

### 1.5 What the classes now do of the plan's signature lint, and what is left

| The plan's check (PLAN section 8, item 4; survey I, level b) | Now |
|---|---|
| a transpose returns `X*`, its forward takes `X` | **classes**, frontend: the return annotation is `'T3Cotangent'`, the forward is a method of `T3Tangent`. Run time, every mode |
| a two-hole takes a direction in `X` and returns `X*` | **classes** |
| a gradient `X*` reaches a step `X` only through the Riesz map | **classes** in the frontend; the solver applies `riesz` |
| `c` is `Y`, the forward's output is `Y*`; the four data metrics map `Y*` to `Y` | **comments only**, both tiers |
| the algebraic type against the shape (`P` means `F` leads; `V_i` means the last axis is `Ni`) | **comments only**; fewer comments carry a type than before |
| the same `X` / `X*` facts on raw backend tuples | **comments and names only**: about 37 of about 151 functions typed |
| `E` / `E*` (ambient transposes) | comments only; 3 + 3 |
| `P` / `P*`, "flipped" storage | comments, and the engine's type column, tested numerically (`TestTheEngineTypeColumn`) |
| the engine's contractions join `+` with `-` on one edge in one basis | the **declaration** is in the engine and tested numerically on every public variable of probe and apply; the **strings of the steps** are read by no test |

Existing run-time tests that cover part of what the signature lint was for [read]: `tests/test_transposes_typed.py` (the 42 transposes and second-order transposes take `c`; the input law and the jet law on all 42, with `c` moved as an element of `Y`); `tests/test_type_laws.py` (the data metric `Y* -> Y`; negative controls: "`c` read as a measurement" fails at order 1); `tests/test_sampling_typed.py` (36 forwards and tangents, the helpers, the oracle's outputs). These predate the plan (2026-11-22/23: `c16aa640`, `2ac0013c`, `fa72e22a`). They test that a function **behaves** as its declared type; they do not read the comments.

## 2. The engine's declarations

### 2.1 What each thing is

| Name | What | Where | Used at run time? |
|---|---|---|---|
| the rule graph | plain data: tuples of `Rule(name, step, reads, needs, carries_K, start)`. 6 graphs (3 kinds × manifold / corewise), **274 rows** (58, 43, 51, 37, 49, 36). The corewise and entries graphs are derived by tables | `sampling_variables.py:447-457`, `:475-836` | yes: `_closure` picks the rows (`:1002-1038`); each row names a step function by string |
| `_SHAPES` | name → `(index, jet sizes, size)`. Index: `'bond'`, `'site'`, `'mode'`. Jet sizes: `'F'`, `'leaf'`, `'none'`. Size: `'rL'`, `'rR'`, `'rG'`, `'nD'`, `'nU'`, `'N'`, or for a block its core (`'V'`, `'H'`, `'VD'`, `'HG'`). **40 entries** | `:883-925` | yes, through `_shape` and `_expected` |
| `_KIND_SHAPES` | for apply and entries, `z`, `r`, `w_tilde`, `Jp`, `JtJp_seed` have the index `'one'`. 5 entries per kind | `:929-934` | yes |
| `_FRAME_DOT_SHAPES` | one entry: `nu_L_dot` in the frame's form | `:938` | yes |
| `_shape(name, i, setting)` | the concrete shape: `jet sizes + W + [K] + C + [left leg] + (size,) + [right leg]`, or for a block `[W] + [K] + C + core shape` | `:1470-1496` | yes |
| `_Setting` | `d`, `order`, `F`, `F_in`, `W`, `C`, `K`, the sizes, the open legs: read once. A solved match, written by hand | `:1196-1211`; `_read_setting` `:1275-1335` | yes |
| `HeldVariables` | a frozen dataclass with **41 slots**, each with a shape comment; "It checks no shape: the engine checks every held variable it is handed, at every call" | `:1064-1136` | yes |
| `_CORE_LEGS`, `_BLOCK_CORES`, `_USUAL_BASIS`, `_MODE_SIGNS`, `_leg`, `_block_legs` | the legs: `(edge, offset, basis, sign)` per axis of a core; a variable's leg from its name. 11 cores | `:940-998` | **no**: "The engine does not read these tables. They are the declaration" (`:947`) |
| the type column (`P`, `Y*`, `Y flipped`, `P* flipped`, `X*`) | the order factor of a type; a column of a table **in the module docstring** only | `:258-299` | no; `TestTheEngineTypeColumn` parses the docstring |
| the naming grammar | `<letter>[_<basis>][_tilde][_dot]`: letter = the side contracted (`mu`, `nu`, `xi`, `eta`); basis spelled only where not the usual one; `_dot` a direction put in; `_tilde` the seed put in | `backend/reference/sampling_definitions.py:36-55`; `docs/sampling_variables.md` | `_leg` and `_letter` parse names by it |

Counts [ran]: `_SHAPES` 40; `HeldVariables` 41 slots; rows 274; 40 functions named `*_step`; 91 literal `jet_contract` terms.

### 2.2 The notations side by side

| Where | Example | Groups | Per-mode sizes |
|---|---|---|---|
| a step's contraction string | `'PWCa,Caib,PWCi->PWCb'` (`mu_step`) | one uppercase letter per group: `P`, `W`, `K`, `C` | one lowercase letter per axis: `a`, `b` bonds, `i` the Tucker edge, `o` the mode edge |
| a step's signature comment | `F+W+C+(ra,)` | `F`, `W`, `C` | `ra`, `n` |
| a step's local name | `mu_PWCa`, `G_Caib` | the string's letters | |
| `_SHAPES` | `'mu': ('bond', 'F', 'rL')` | jet sizes as a word; `W`, `K`, `C` implied by the formula in `_shape` | a size symbol, no index |
| the docstring's shape table | `mu` : bond : F : `rL_i` : P | prose "`P + W + C + (size,)`" | `rL_i` |
| `HeldVariables`' slot comments | `len=d+1, elm_shape=F+W+C+(rLi,)` | signature-comment notation | glued `rLi` |
| the docs page | `P + W + [K] + C + [(r0,)] + (size,) + [(rd,)]` | | `rL_i` |

One fact, "`mu` at bond `i` is `F+W+C+(rL_i,)`", is stated five times in three spellings; the jet group is `P` in strings and families but `F` in shape comments. [read]

### 2.3 What is checked at the engine's entry today

| Input | Checked by | From `_SHAPES`? |
|---|---|---|
| the frame's stores, the centers (`C` prefix, `d`) | `_check_stacks`, `:1338-1433` | no: hand-written, with a local `trailing` dict restating `(nU, N)`, `(rL, nD, rR)`, `(nD, N)`, `(rG, nD, rG)` |
| `coordinates`, `core_directions` (the stack `K + C`, the core sizes) | `_read_K` `:1232-1272`; `_check_stacks` | no |
| the sample (`W`, `N_i`, the number of jet axes) | `_check_stacks` | no |
| `y`, the full weight | `_check_data_space` → `packing._check_against_z`, expected shape built as `F + W + C + legs + (N_i,)` | no: built in place, the same formula as `_shape` for `z` |
| the block weight | `jets._read_block_weight` | no |
| the boundary vectors | `_check_boundary`, `:1641-1656` | no |
| **held variables** | `_check_held` → `_check_form(name, value, _expected(name, setting))`, `:1574-1578` | **yes** |
| the form (ragged or packed) of per-mode objects | `_require_uniform_engine_arguments`; ragged refusals `:2690-2700` | uses `_per`, from the table's index |

**Results are not checked at run time.** That every variable has the shape `_shape` gives is a test (`tests/test_sampling_variables.py:336`); that the docstring's tables equal the graph and `_SHAPES` is a test (`tests/test_sampling_graph.py::TestGraph`). [read]

Plainly: the engine already has a declared shape for every variable it computes, a solved record of the call's sizes (`_Setting`), and a table-driven check of whatever it is handed back. The frame, centers and directions are not in `_SHAPES` (they are stores and arguments, not variables); their shapes are restated in `_check_stacks`. A `match_shapes` call at the entry would restate, as patterns: (a) `_check_stacks`' and `_read_K`'s rules, replacing them; and (b) the shape of `y` and of the held variables, which the engine computes from its table, so there it would be a second statement. The entry's multi-line signature comments (`:2425-2467`) are a third.

## 3. Do the old checkers still run?

Copies in a mirror of their folder depth in scratch, with `t3toolbox` and `examples` as symbolic links, so "unchanged" means byte for byte. `PYTHONDONTWRITEBYTECODE=1`. [all ran]

### 3.1 The duality prototype

| Script | Unchanged | After a path fix only (7 changed lines over three files) | Why it falls short |
|---|---|---|---|
| `corpus.py` | **runs**: 288 typed of 5,832 comments, 8,859 records | | |
| `lint_engine.py` | fails: `ModuleNotFoundError: t3toolbox.backend.sampling_variables` (the folder move) | **runs; 184 of 274 rows checked, 325 terms, 90 rows refused** | every refusal is "no declared type": `G` 74 (the redesign: the point is read from its centers), `JtJp_seed` 10 (the seed route), `b_right` 6 (the boundary work). **None is about an edge, a basis or a sign.** Seeded mistakes: 11 of 12 caught, as before. The three dead nested step copies are gone |
| `lint_engine.py`, with three declarations added to my copy of `arrows.py` (`G`, `G_dot` as `L`; `JtJp_seed` as `w_tilde`) | | 218 rows checked, 56 refused | the rest are the prototype's own grade rules: it does not know `G_dot` is a dotted operand (36 rows "a sum of unlike types", differing only in the dot mark), nor that `JtJp_seed` is a tilde and a dot (6), nor the boundary vector (10); 4 others of the same kind. Again no leg violation. Reviving it means more work on its declarations, none on the library |
| `lint_signatures.py` | fails: `FileNotFoundError .../backend/probing.py` | **runs: 392 typed comments, 38 pairs, 0 violations, 6 pairs half-missing, 6 "partly unchecked"; engine slots 14 ok, 0 mismatch; seeded 4 of 5** | (a) the half-missing pairs look for `T3Tangent.probe_transpose`; the transposes are now `T3Frame.*_transpose`. (b) "partly unchecked" and the missed seed: the lint hard-codes the forward's linear argument as `variations`; it is `coordinates`. (c) **"0 mismatches" at the engine slots is not a verification of the seed route**: the wrappers pass `jets._flipped_held(c, ...)`, a call the lint does not look through, so those 18 flows are no longer seen. I verified the seed route by reading (section 5) |
| `lint_flow.py` | fails: `FileNotFoundError .../backend/fitting.py` | **runs: library 0 typed flows; examples 32 flows, 2 mismatches; doctests 46 flows, 0 mismatches (was 33, 6); seeded 3 of 3** | the two examples are the same two as at the survey. I put `tangent_vectors.py`, `uniform_tangent_vectors.py`, `corewise_vectors.py` in its module list in place of the deleted `uniform_manifold.py` |

Outputs: `run_unchanged_*.txt`, `run_pathfixed_*.txt`, `run_declfix_lint_engine.txt`; the survey's saved outputs are in `orig_out/`.

### 3.2 The older trio (`dev/archive/graded_messages_2026-12-05/scripts/review/`)

| Script | Result | Note |
|---|---|---|
| `arrow_type_check.py` | **runs unchanged**: 424 contractions, 176 sums, 22 step functions, no error; the seven rejections | it never imports the library: it checks a standalone prototype program, probe kind only |
| `type_catalog_check.py` | **runs unchanged** | likewise standalone |
| `jet_steps_check.py` run on its own | **broken**: needs the repository path as an argument, then `import t3toolbox.backend.fitting` fails (the folder move); it also calls `bfit.ProbeDerivativesKind`, which I take to be gone (not checked) | the other two import it for its step functions and never call its `main`, which is why they still run |

### 3.3 What is already wired into `tests/`

| Test | What it checks | Static or numerical |
|---|---|---|
| `tests/test_sampling_typed.py::TestTheLegs` (5 tests; `c2adf311`, 2026-12-08) | (1) a frame core is orthonormal from its `+` legs to its `-` leg, and from no other axis; (2) every internal edge of the base point's network and of the `2d` tangent networks joins a `-` with a `+` in one basis, and flipping any one declared sign breaks it; (3) under an invertible change of basis of every internal edge, every public variable of probe and apply, on a frame (both forms of direction) and on a corewise point, moves as `_leg` and `_block_legs` say; (4) `_leg` agrees with `_SHAPES`; (5) the tables of `docs/sampling_variables.md` are parsed and equal the declaration | (2), (4), (5) static on declarations; (1), (3) numerical |
| `::TestTheEngineTypeColumn` (4 tests) | the type column of the docstring table, name by name, under the jet law and the input law | numerical; parses the docstring |
| `tests/test_transposes_typed.py` | 42 signatures take `c` (by `inspect`); the two laws on all 42 | names static; types numerical |
| `tests/test_type_laws.py` | the data metric and the converters; negative controls | numerical |
| `tests/test_sampling_graph.py` | the docstring tables equal the graph and `_SHAPES`; every step name is a function; the namespaces of `reads`; the held slots are the public computed variables; every sweep declares its start | static, on the engine's data |
| `tests/test_import_graph.py` | the import graph, by `ast` | static, on source |
| `tools/check_signature_columns.py` | aligned comment columns | static, on source; a tool, not a test |

**What no test does today:** read the steps' `jet_contract` strings and check each summed letter against the declared legs (the plan's engine lint); read signature comments for their algebraic type; check a comment's type against its shape. Test (3) reaches the same mistakes through the numbers for the public variables of probe and apply. It does not reach the private nodes (`_Jp.*`, `_frame.*`, `_raw.*`, the `_top` forms) by name, nor the entries kind.

A stale line found on the way: `TestTheLegs`' first test still says "The last left core and the first right core hold the point and are left out" (`tests/test_sampling_typed.py:564`) and skips those two sites; since the redesign a frame's end cores are genuine orthonormal cores. [read; not run]

## 4. The arrow convention

| Question | Answer | Evidence |
|---|---|---|
| Is "every frame arrow points away from its store, towards the hole" written in a shipped file? | **Yes**, in two | `docs/sampling_variables.md:392-393` (bold, with the `M Mᵀ = I` reading); `sampling_variables.py:944-948` |
| Is the sign rule for names written? | Yes: "A name with no basis travels with the arrows: its leg is `-`. A name that carries a basis travels against them: its leg is `+`" | `docs/sampling_variables.md:421-422`; `_leg`'s docstring `:975-978` |
| Is the per-core table written? | Yes: 6 rows (`D`, `U`, `L`, `R`, `V`/`Vc`, `H`/`Hc`), a block table, a leg table of 10 rows, and the types of the maps (`J: X → Y*`, `Jᵀ: Y → X*`, `M: Y* → Y`, the flip, the core Riesz map) | `docs/sampling_variables.md:395-469` |
| Older statement, in words | "as a directed edge, a core's edge points away from its side" | `docs/frame_variations.md:97-98` (there at the survey too) |
| Did the redesign change which legs of a frame are plain and which dual? | **No.** The six rows of `_CORE_LEGS` are the six rows of the prototype's `arrows.py`, sign for sign | compared by reading; `lint_engine` reports no sign conflict |
| Did it change the basis symbols? | **No**: `nD`, `nU`, `rL`, `rR` stand. New beside them: **`rG`**, the bond sizes of the point's TT cores (`rL` at bonds `0..d-1`, `rR` at bond `d`), and the centers `Vc`, `Hc` with the legs of `V`, `H` | `sampling_variables.py:879-882`, `:957-960` |
| What did it change in the legs? | The engine's store `G = (L[0], ..., L[d-2], Hc[d-1])` is new: `G[i]` has the legs of `L[i]`, but the last has those of `H`, so the base point's chains end on bond `d` in the `R` basis. A frame's end cores are genuine orthonormal cores | `sampling_variables.py:958-960`; `docs/sampling_variables.md:404-406`, `:437-438` |
| Any arrow convention for plain T3 cores? | **Only inside the engine**: a corewise point `(B, G)` is read as `(D, L)` (`_COREWISE_BLOCK_CORES`, `_MANIFOLD_NAME`: `nu` there is `nu_L`). Outside the engine there is none, as at the survey. `grep -i arrow` over `t3toolbox/` finds only `sampling_variables.py` | ran the grep |
| The roadmap's tension 6 ("who documents the arrows first, P19 or V7") | settled by the event: the page of P19's item 43 was written 2026-12-08 with the arrows in it | `dev/refactor/08_ROADMAP.md:404-405`; commit `c2adf311` |

`grep -ri "covariant\|contravariant"` over `docs/` and `t3toolbox/` finds nothing. [ran]

## 5. The seed route, as built

All 18 wrappers hold the flipped `c` in a seed slot of type `Y` (flipped). [read every site]

| Wrapper | Slot | Site today |
|---|---|---|
| `tv_probe_transpose` | `JtJp_seed=jets._flipped_held(c, order, None)` | `backend/sampling/probing.py:193` |
| `t3_probe_corewise_transpose` | `JtJp_seed` | `probing.py:387` |
| `t3_probe_corewise_hessian` | `w_tilde` | `probing.py:449` |
| `tv_apply_transpose` | `JtJp_seed` | `apply.py:238` |
| `t3_apply_corewise_transpose` | `JtJp_seed` | `apply.py:346` |
| `t3_apply_corewise_hessian` | `w_tilde` | `apply.py:405` |
| `tv_entries_transpose` | `JtJp_seed=c` (no jet axes: `c` is its own flip) | `entries.py:252` |
| `t3_entries_corewise_transpose` | `JtJp_seed=c` | `entries.py:363` |
| `t3_entries_corewise_hessian` | `w_tilde=c` | `entries.py:423` |
| `utv_probe_transpose`, `utv_apply_transpose`, `utv_entries_transpose` | `JtJp_seed` | `utv_sampling.py:144`, `:169`, `:192` |
| `ut3_apply_corewise_transpose`, `ut3_entries_corewise_transpose`, `ut3_probe_corewise_transpose` | `JtJp_seed` | `ut3_sampling.py:173`, `:219`, `:267` |
| `ut3_probe_corewise_hessian`, `ut3_apply_corewise_hessian`, `ut3_entries_corewise_hessian` | `w_tilde` | `ut3_sampling.py:328`, `:355`, `:382` |

| Check | Result |
|---|---|
| any `HeldVariables(Jp=...)` or `HeldVariables(r=...)` with a `c` left in `t3toolbox/` or `examples/`? | **none**. The only other constructions are the oracle's empty record (`backend/optimization/fitting.py:683`) and docstring examples that hold `mu` or `z` [ran grep] |
| does the engine have a seed entry that carries `K`? | yes: the public slot `JtJp_seed`, `elm_shape=F+W+K+C+(Ni,), flipped` (`sampling_variables.py:1128`); its type `Y flipped` is in the table (`:281`) and in `_MODE_SIGNS`; `_read_setting` reads `K` off it (`:1320-1329`) |
| a held `Jp` still has its own route | yes, and rightly: the oracle's `JᵀM Jp` holds a true `Jp` (`Y*`), which goes through the data metric (`_HELD_JP`, `:467`, `:749`) |
| a public way to flip a forward-order `c` | yes: `jets.probe_flip_jet_axes`, `jets.apply_flip_jet_axes` (`jets.py:597`, `:652`); the wrappers use the private `_flipped_held` |
| **the six doctests** (left open by the maintainer) | **done as proposed**: each passes its `Jp` or `z` through the data metric with no weight, with a comment. `probing.py:186`, `:367`, `:442`; `apply.py:231`, `:339`, `:398`; the three entries twins `entries.py:245`, `:356`, `:416`. `lint_flow` (path-fixed) reports 0 mismatches in 46 doctest flows [ran] |
| **the two examples** | **unchanged**: `examples/fit_hilbert_from_apply_derivatives.py:145` and `..._flat.py:140` still pass `apply_taylor_to_derivatives((order,), r / sv)` as `c`, with the comment explaining the contragredient rule (`:139-142`). `lint_flow` still flags both [ran] |
| a `Y*` in a `Y` slot elsewhere | the frontend accepts it silently (section 1.3, last row); one doctest passes a bare random array named `r` to an ambient transpose (`probing.py:240-245`): untyped, so no lint sees it |

## 6. What is coming that would move the ground

"Twice" means matcher or lint work done before the item would be redone after it.

| Planned work | Source | What it changes (signatures, objects, tables) | Matcher arc before it: done twice, or a help? |
|---|---|---|---|
| **P19**, the documentation slice (not built) | `dev/refactor/07_REMAINING_PART1.md` §6; `P19_owed_by_the_redesign.md` | prose, CHANGELOG, glossary entries (item 86), the stale exemplar `compute_mu` in the two signature pages (item 89). No signature | neither. P19 leaves the grammar of the two pages to the arc (ruling 18). Its item 46 and V7 both planned to write the arrow convention; it is written |
| **The bug-fix block** (20 promoted findings; four `zip` truncations; S1 to S19) | `08_ROADMAP.md` §1; `dev/howdoi/LIBRARY_FINDINGS.md` | behaviour of a few backend functions | a help: the matcher closes the four truncations by construction. Fixing them by hand first is the work done twice |
| **Graded boundary messages (tier 3)** | `dev/graded_boundary_messages/` | the **engine's entry**: `left_boundary=`, `right_boundary=` grow from a vector to a record of partners per end (plain, dot, tilde, tilde-dot, each with jets), stacks `W+C` or `W+K+C`, the dot partners **in the other basis**; every sweep's start derived from that record (starts become sums); private chains get public names (`_Jp.mu_tilde`, `_Jp.nu_tilde`, `_frame.nu_L_dot`), so new rows in `_SHAPES` and slots in `HeldVariables`; uniform masks for each incoming message; `G` and apply's `z` stop assuming the piece holds the last site | **twice** for the engine's entry and its table. The frontend "stays at tiers 1 and 2", so frontend patterns survive. The arrow table gains boundary data, untyped today (`b_left`, `b_right` have no leg in `_CORE_LEGS`) |
| **The default environment: ones or open** (the maintainer's open question; "do not change the default") | same, §4 item 10 | the **return shape** of every function with boundary arguments. 86 comments write `[(r0,)]` / `[(rd,)]`, 146 write the three allowed shapes of a boundary vector [ran count] | **twice** for return comments and for signature-check mode on those functions, if the default changes after V3 and V6 |
| **"PackedTensors" / T5** | `graded_boundary_messages/README.md`; `dev/simplification/README.md` T5, question 4 | the packed form of a per-mode object, `(d,) + lead + (N,)` today; where the mode axis is; whether the frontend's `ww`, `c`, `z` are a class or an array | **twice** for the named pattern of "the type of `z`" on the uniform layer and every comment `(d,)+F+W+[K]+C+(N,)`. A help in one way: "how is the mode axis located once axes may follow it" is a question about what the pattern language can say |
| **Fitting an open tensor** | same README | the data space (packing, data preparation, oracle, batch) gains legs | twice for the data-space patterns, if ever scheduled (it is not) |
| **Part 2, the plan and the hooks** | `08_ROADMAP.md` §4, items 1 to 11 | optional arguments and fields: "Part 2 adds to Part 1's interface and does not change it" | not twice |
| **Part 2, hard typing inside the engine** (item 19; Nick, 2026-11-22) | `08_ROADMAP.md:754-758` | a group letter `Q` for dual jets in `jet_contract`'s grammar; types on the declared graph, "each variable and step typed, checked at import". "Meant to take the matcher arc's declaration language and arrow table" | **the engine duality lint would be built twice**: item 19 is the same check, done at import by the interpreter. The arrow table it was to receive already exists. `Q` would also change the tilde operands of the steps' strings and comments |
| **Part 2, sites scanned or vectorized** (item 1; expected by the maintainer, 2026-12-11) | `08_ROADMAP.md:666-670` | "All-sites code would be uniform code of its own with the `d` axis": new step functions and strings | the engine lint's binding of a row to one site's string would be redone. The matcher is not called in private steps, so no matcher work is lost |
| **Part 2, an open leg as a leg letter in each step's string** (about 92 strings) | `dev/refactor/IDEA_open_leg_leaves_for_part2.md` | every step's string and comment | the engine lint: twice. The matcher: not |
| **Part 2, traced masks** | `dev/howdoi/IDEA_traced_masks_for_part2.md`; `08_ROADMAP.md` §4e | masks become jax tracers "at least somewhere", the sampling functions first | see 6(a) |
| **T8**, the engine's held values: a class with 41 typed slots, or a dictionary with checked keys (question 5) | `dev/simplification/README.md` | the type of `held=`; 41 slot comments | twice for those comments and the `held` pattern, if decided after V3. The check is already table-driven |
| **T14**, jets, packing, data preparation: "checks first" | same | the same hand-written checks the matcher prototype replaces (`pack_vectors` 24 lines to 7, `check_probe_data` 60 to 3) | T14 **before** the matcher is the work done twice; the matcher covers much of T14's checking |
| **T12**, `contractions.py` laid out to mirror its specification | same | the module the matcher is to share `_solve_group_lengths` with (V1) | better in one pass with V1, or T12 first |
| **T3**, rank 0 and `d = 1` through the general formulas (question 1) | same | value relations on a match (`d >= 1`, the rank floor) | small |
| **T4**, an experimental folder for edge weights and regularizers | same | where `T3Weights`, `T3FrameWeights` live; `regularizer: typ.Any` at 13 sites | twice for those functions if they move after V5; they could be excepted |
| **T15**, **T7** | same | `LocalModel` and `LeastSquaresBatch` exist in both tiers; internal structure | small; the `typ.Any` audit (V0) lands in the same files |
| **T19**, **T20** (compatibility code, dead code) | same | fewer functions | do before V3 and V5: less to annotate |
| **A rename of `fv_`, `ufv_`, `tv_`, `utv_`** (about 150 functions; "not asked") | same | names only | twice for refusal messages carrying the function's name, and for any lint that pairs functions by name |
| **The functions split by kind** (question 6) | same | see 6(c) | a question **for** the arc |
| **The `allclose` audit** | same | semantics of `allclose` | none |

### 6(a) Traced masks: does anything a matcher would check live in mask values?

Yes, three things. [read]

| What | Where | Why it matters |
|---|---|---|
| **The real length of a boundary leg on the uniform layer** is the count of `True` in the end mask. An open leg's output axis has that length, and a closing vector must have it | `sampling_variables._leg_sizes`, `:1628-1638`; `backend/algebra/ut3_masking.py:97-116` (`ut3_end_slots`) | a pattern such as `[(r0,)]` on a uniform function binds `r0` to a number no array's shape gives; the matcher would need it as a `given`. Under traced masks the **result's shape** would depend on a traced value. This constrains traced masks more than the matcher, and the two notes do not mention each other |
| **"One real length per leg across a stack"**; the precondition "each boundary leg open or of size 1" on the uniform layer | `ut3_end_slots` raises on unequal counts | structural checks that read values |
| **The `HOST` tag** | 32 call sites of `require_concrete_masks` (`backend/base/common.py:802`); the plan's `UT3_MASKS = '... HOST bool ...'`; the decode table of `reading_signatures.md` | traced masks make `HOST` false wherever they are allowed |

The real ranks themselves are not something a shape pattern states today: uniform comments write padded widths (`(d,)+C+(n,N)`). So for closed legs a matcher reading only `.shape` is unaffected.

### 6(b) How the graded boundary messages change the engine's entry

Today (`sampling_variables.py:2460-2464`): `left_boundary`, `right_boundary`, each `'ones'`, `None`, or one vector of shape `(r,)`, `C+(r,)` or `W+C+(r,)`; checked by `_check_boundary`; sweeps start from `b_left`, `b_right`, `'zeros'`, or a node times `b_right`. Planned (`SEGMENTS_AND_ENVIRONMENTS.md` §3, §4, §7): per end, a record of incoming messages of every grade the wanted quantity needs; the engine derives every start from it, and "the caller never sets the start of an individual sweep variable"; outgoing messages of every grade are outputs; held variables depend on the boundary data; composition is in rounds, by a driver or by the caller. Not decided: the form of the record and the words for the partners (item 1 of ten open questions). "At the engine's entry the argument must be able to grow from a vector to a record without a rename."

### 6(c) "Functions split by kind": the question, in the notes' own words

`dev/simplification/README.md`, the rulings table: "Functions split by kind (`probe_*`, `apply_*`, `entries_*`): The reason is strict shape typing: different domains and ranges; an output type must not depend on a string. Whether to merge any is undecided."

`dev/simplification/briefing.html`, question 9: "Functions split by kind. Your reason is typing. Whether one function could serve where the computation is the same depends on whether the shape language can say 'the output has the input's type' without a string. That is a question for the matcher arc. Leave the split alone in this arc."

Under "Withdrawn": "Merging by kind is not withdrawn but re-posed as a question for the matcher arc's shape language."

The plan's answer so far goes the other way: a kind-dependent shape is "a dictionary indexed by" the static argument, `Z[kind]` (PLAN §5), and comments write `probe: ... | apply: ... | entries: ...` (ruling 13). That is a type that depends on a string. The engine's `_KIND_SHAPES` does the same.

### 6(d) Where the arc sits now

The roadmap puts the matcher arc after Part 1 and the bug fixes, before Part 2 (ruling 3, firm). Since then the simplification arc was opened (2026-12-08) and its question 8, "the order of arcs: the rest of this one against P19, the matcher and Part 2", is unanswered; the place of the graded boundary messages "is not set". [read]

## 7. `reading_signatures.md` and the glossary

### 7.1 State

| Page | State | Evidence |
|---|---|---|
| `docs/reading_signatures.md` (42 lines) | **not current.** Its example is still `compute_mu` (P19's item 89, not done). Its decode table has six rows and predates jets, kinds, the boundary and the algebraic types | `reading_signatures.md:11-17`, `:21-28` |
| `docs/contributor/signature_style.md` (103 lines) | closer: it names "the space the object lives in, primal or dual: `P⊗V_i*`, `X*`" (`:27`), has a `probing.py` example with `P_in_i⊗V_i` and `F_in_i`, explains `[W]` (`:97`) | read |
| `docs/glossary.md`, Symbols (`:842-883`) | partly current. Has `P`, `P*`, `P_in,i`, `index^d`, `Q`, `F`, `F_in,i`, `M`, `Y*`, `Y`, `[G]`. Missing or stale rows below | read |

### 7.2 A dozen comments against the decode table

| Comment | Where | Decodable from `reading_signatures.md`? |
|---|---|---|
| `len=d, elm_shape=C+(rR[i], nD[i], rR[i+1])` | `tangent_vectors.py:127` | partly: the table teaches `ri`, `r(i+1)`; the bracket form is not shown |
| `(V: len=d, elm_shape=K+C+(nU[i], N[i]); H: len=d, elm_shape=K+C+(rL[i], nD[i], rR[i+1]))` | `tangent_vectors.py:1202` | no: two parts in one comment |
| `input jets: len=d, elm_shape=F_in_i+W+(N[i],)` | `tangent_vectors.py:673`, `:1685` | no: `F_in_i` undefined there |
| `len=d, elm_shape=F+W+[K]+C+[(r0,)]+(N[i],)+[(rd,)]` | `tangent_vectors.py:674` | no: `F`, `[K]`, `[(r0,)]` undefined there |
| `(r0,) \| C+(r0,) \| W+C+(r0,)` | `tangent_vectors.py:678` | no: alternatives with a bar |
| `stack [W]+[K] over C` | `tangent_vectors.py:682` | no |
| `shape=K+C+[rL0]+(N0,...,N(d-1))+[rRd]` | `tangent_vectors.py:1504` | no |
| `shape=K+C` | `tangent_vectors.py:1930` | yes |
| `weighted tt_coordinates, elm_shape=stack+(rLi, nDi, rR(i+1))` | `backend/algebra/fv_operations.py:1076` | partly: `stack` as a group is not in the table |
| `T_i^{+eps}. len=d-1, elm_shape=C+(rR(i+1), rL(i+1))` | `fv_operations.py:965` | yes for the shape |
| `shape=C+(1,)*n_core_axes` | `fv_operations.py:464` | no: an expression |
| `C+(a, n, k): an isometry ...; ragged k = min(a*n, b), uniform k = b` | `backend/algebra/fv_conversions.py:130` | partly |
| `dB: (d,)+S+(n, N)` | `corewise_vectors.py:449` | no: `S` undefined on both pages |

### 7.3 Symbols used in comments that the two pages do not define

Counts are of today's 5,832 signature comments. [ran]

| Symbol or form | Comments | `reading_signatures.md` | glossary Symbols |
|---|---|---|---|
| `X`, `X*` (the core coordinates and their dual) | 55 + 42 | no | **no**: the `X` row is "the T3 iterate; the sample location"; the `Y*` row writes `T → Y*` and `Jᵀ: Y → T*`, and lists `X*` only inside a parenthesis of duals. `docs/sampling_variables.md` defines both |
| `V_i`, `V_i*` | in 95 typed comments | no | no row (they appear inside the `P` and `Y*` rows) |
| `E`, `E*` | 3 + 3 | no | no |
| `ℝ` | 27 | no | no |
| `rG` | 21 | no | no (defined in `docs/sampling_variables.md`) |
| `S`, the stack of a corewise vector | 11 | no | no: `S` has four other meanings there |
| `N[i]`, `rR[i+1]`: the bracket form | 28 (22 in `tangent_vectors.py`, 5 in `corewise_vectors.py`) | no | no. 542 comments use the glued form, which ruling 5 kept |
| `r0`, `rd`, `rL0`, `rRd`; `[(r0,)]`, `[(rd,)]` | 429; 86 | no | `[G]` is defined; the leg symbols are not |
| `[W]`, `[K]` | 55; 109 | no | yes (`[G]` row) |
| `F`, `F_in_i`, `min(F_in_i, F)` | 129 with `F_in`; 18 with `min(` | no | yes, less `min(...)` |
| alternatives with a bar | 146 | only for string values | no |
| `flipped` | 75 | no | once, in the `Q` row |
| `stack_shape+` as a group | 180 | no | no (the plan's V3 rule: write `C` or `K+C`) |
| `mode_sizes=` | 5 | no | no |
| `stack ... over C` | 6 | no | no |

Stale in the glossary's Symbols rows [read]: the `sh` row cites `backend/sampling_derivatives.py`, deleted in K0; the `H` row gives "the centers `Hi = Li Ti`". `P19_owed` §4 lists about a dozen stale entries elsewhere in the page.

## 8. Things noticed and left alone

| What | Where |
|---|---|
| The ragged and uniform frontend disagree in comment style for the same function: `T3Frame.probe_transpose` has no algebraic type and bracket sizes; `UT3Frame.probe_transpose` has `P_in_i⊗V_i`, `P*⊗V_i`, `mode_sizes=self.shape` | `tangent_vectors.py:673-682`; `uniform_tangent_vectors.py:587-595` |
| `TestTheLegs`' first test still leaves out the two end cores | `tests/test_sampling_typed.py:564-573` |
| `FOR_THE_REFACTOR.md` and the roadmap's §2b item 7 still say the convention "appears in no file today"; the roadmap's "Inputs" still says "V7's lint replaces" the trio | `dev/validator/FOR_THE_REFACTOR.md:63-64`; `08_ROADMAP.md:273-274`, `:373-376` |
| The roadmap's Part 2 item 19 still expects the arrow table from the matcher arc | `08_ROADMAP.md:757` |
| The prototype's saved outputs in `dev/validator/prototype/duality/*.out.txt` describe `b7f54141`; rerunning the scripts in place would overwrite them (they write beside themselves). I ran copies | |
| `lint_signatures`' engine-slot check silently sees fewer flows now; anyone rerunning it and reading "0 mismatches" would be misled | section 3.1 |

## 9. Files in the scratch folder `/tmp/claude-1000/s/175156383156/scratchpad/scout4/`

| File | What |
|---|---|
| `q1_enforce.py`, `q1_uniform.py` | the type-refusal checks of section 1.3 |
| `q1_backend_counts.py`, `recs_now.json` | the comment counts of sections 1.4 and 7.3 (the survey's extractor on today's tree) |
| `mirror/dev/validator/prototype/duality/` | the prototype, byte for byte, with links to the library |
| `mirror/dev/validator/prototype/dualfix/` | the same with path fixes only |
| `mirror/dev/validator/prototype/declfix/` | plus three declarations in `arrows.py` (the experiment of section 3.1) |
| `run_unchanged_*.txt`, `run_pathfixed_*.txt`, `run_declfix_lint_engine.txt`, `run_old_*.txt` | the outputs |
| `orig_out/` | the survey's saved outputs, for comparison |
| `old_trio/` | the three archived scripts |