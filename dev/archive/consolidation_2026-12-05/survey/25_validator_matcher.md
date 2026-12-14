# Survey 25: the matcher plan (`dev/validator/`)

Surveyed 2026-12-05 by a survey agent, read-only. Assigned set: everything under `dev/validator/`. Read in full:
`README.md`, `PLAN.md`, `DECISIONS.md`, `FOR_THE_REFACTOR.md`, `prototype/GRAMMAR_DRAFT.md`, `survey/D_refactor_and_constraints.md`,
`survey/H_refactor_plans.md`, `survey/I_duality_lint.md`. Read in part: `PLAN_r1.md` (sections 0, 2.4, 3, 7 to 13), surveys
A, B, C, E, F, G (summaries, conclusions, the sections the plan quotes; bodies scanned). Folders `prototype/`, `experiments/`,
`tools/`: inventoried, heads read, nothing run. A few facts were checked against the tree at `HEAD` (`8530f679`) with
`grep` / `git log`; each is marked "checked 2026-12-05".

**Vocabulary used below (the documents' own; defined here once).**

- **Matcher**: the planned function `match_shapes`, which checks arguments against shape patterns and returns what it
  solved. The maintainer may say "checker" or "validator"; ruling 11 says to read those as "matcher". (Beware: in the
  shipped library a "checker" is also a non-enforcing tool such as `packing.check_vectors` or `is_orthogonal`.)
- **Shape pattern**: a string such as `len=d, elm_shape=C+(ri,ni,r(i+1))`, the formal version of the shape comments the
  library writes beside each argument. Formerly called a "contract"; retired as too close to "contraction".
- **Match** (`ShapeMatch`): the solution a successful call returns (the values of `d`, `C`, `N_i`, ...).
- **Named pattern / `TuplePattern`**: a pattern for a fixed tuple of named parts, e.g. `T3` for `(tucker_cores, tt_cores)`.
- **Group**: a named block of zero or more axes. `C` = the stack of base points (on every core), `W` = the sample stack
  (on the probe vectors), `K` = the stack of tangent directions at one frame (on variations only), `F` = the jet box
  (`order + 1` per jet variable), `F_in_i` = the jet axes of input `i`, `P` = the jet group.
- **Frame / stores / holes**: a tangent space's orthogonal frame `(D, U, L, R)` (down, up, left, right "stores"); the
  variations `(V, H)` fill the "holes". `nD`, `nU`, `rL`, `rR` are the stores' sizes; `N` the mode size.
- **Engine**: `backend/sampling_variables.sampling_variables`, the one function of the graded-messages refactor that
  computes every sampling quantity; **typed faces** are the thin public wrappers (`t3_probe`, `tv_probe_transpose`, ...).
- **Spaces** (the refactor's typing): `X` core coordinates, `X*` its dual; `Y*` the measurements (`z`, `y`, `r`, `Jp`);
  `Y` its predual, where a transpose's argument `c` lives; `M: Y* -> Y` the data metric (weights); `E` dense tensors.
  "Turned" = stored with the jet axes flipped. `w_tilde` is the engine's seed (type `Y`, turned).
- **Two-hole**: the corewise second-order transpose (`t3_*_corewise_hessian`).
- **KAD n** = entry n of `dev/graded_messages/implementation/K_ARC_DECISIONS.md`; **O-18** = the refactor's rule "the engine
  checks what it needs to run, and nothing more"; **G3** = "one mathematical operation per function, one return type".

---

## 1. Inventory

| path | what it is | dates | status | disposition |
|---|---|---|---|---|
| `README.md` | index of the planning workspace | 2026-12-03 | REFERENCE | FOLD |
| `PLAN.md` | the matcher plan, revision 2, carrying rulings 1 to 14 | 2026-12-03 | LIVE (the arc's starting plan) | KEEP |
| `PLAN_r1.md` | first revision: "contracts", options A/B/C, alternatives considered | 2026-12-03 | SUPERSEDED by `PLAN.md` + `DECISIONS.md` | ARCHIVE (§9 "Alternatives considered" is the only full record of why annotations/decorators/jaxtyping were rejected) |
| `DECISIONS.md` | the maintainer's rulings 1 to 18, five rounds, with his words | 2026-12-03 | LIVE | KEEP (or FOLD into a single decision register) |
| `FOR_THE_REFACTOR.md` | what the rulings ask of the graded-messages refactor | 2026-12-03 | LIVE (items 1, 2, 5, 6 and the findings still open) | FOLD |
| `prototype/GRAMMAR_DRAFT.md` | the draft grammar the lint and replay ran on | 2026-12-03 | SUPERSEDED by `PLAN.md` §3 | ARCHIVE |
| `survey/A_language_census.md` | census of the signature-comment language (4,915 comments) | 2026-12-03, tree `k4-wip` | RECORD (counts stale) | ARCHIVE |
| `survey/A_census_auto.md` | machine tables pasted into A | 2026-12-03 | DATA | ARCHIVE |
| `survey/B_validation_census.md` | every `raise` classified; 54 backend mistakes replayed today | 2026-12-03, `k4-wip` | RECORD | ARCHIVE (its silent-wrong list is FOLDed, §5) |
| `survey/C_type_information_taxonomy.md` | 53 kinds of implicit type information, with verdicts | 2026-12-03, `k4-wip` | REFERENCE | FOLD (syntheses A to C) |
| `survey/D_refactor_and_constraints.md` | refactor state and every ruling that binds a validator | 2026-12-03 13:57, `bfd1a5c2` + K4 part R | RECORD | ARCHIVE (constraints are in §3/§7 here) |
| `survey/E_mistake_replay.md` | the 56 mistakes replayed against the prototype | 2026-12-03 | RECORD | ARCHIVE (gaps FOLDed, §5) |
| `survey/F_comment_lint.md` | comments vs draft grammar: parse rates, rewrite rules, per-file counts | 2026-12-03, `k4-wip` | RECORD (to be regenerated) | ARCHIVE |
| `survey/G_ellipsis_and_broadcast.md` | `'...'` einsum census; three classes of accepted broadcasting | 2026-12-03 | REFERENCE (its class-C list is the arc's exception list) | FOLD |
| `survey/H_refactor_plans.md` | what the refactor plans on kinds, broadcasting, metric, timing | 2026-12-03 16:25, `b7f54141` | RECORD | ARCHIVE |
| `survey/I_duality_lint.md` | feasibility of a static arrow/duality lint; the corpus incident | 2026-12-03, `b7f54141` | REFERENCE (arrow tables, gaps) | FOLD |
| `survey/` data (4 files: `signature_corpus.jsonl`, `F_comment_lint.jsonl`, `contract_strings.txt`, `extraction_totals.txt`) | extracted comment corpus and lint results | tree `b7f54141` and before | DATA, stale | ARCHIVE (regenerate on resuming) |
| `prototype/` (24 files; plus 4 in `__pycache__`) | matcher `shapespec.py`, named patterns `contracts.py`, 7 demo scripts with saved `.out.txt`, `lint_comments.py` + `lint_report.py`, mistake replays + `replay_rows.json` | 2026-12-03 | TOOL | KEEP (`shapespec.py` is V1's starting point; `lint_comments.py --write` is the regeneration step) |
| `prototype/duality/` (13 files) | duality lints: `arrows.py` (hand declarations), `lint_engine.py`, `lint_signatures.py`, `lint_flow.py`, `measure_contracts.py`, `probe_gauge_code.py`, `corpus.py`, outputs, `typed_comments.txt` | 2026-12-03 | TOOL | KEEP (V7's starting point) |
| `experiments/` (13 files; plus 1 in `__pycache__`) | `exp_mistakes/followups/frontend.py` (+`harness.py`) = survey B's mistake runs; `d_contract_overhead.py` (timings); `transpose_covariance.py` (round 3); `c_typed_routes.py` (round 4) | 2026-12-03 | RECORD / TOOL | ARCHIVE, except `c_typed_routes.py`: the seed-route slice's evidence (KEEP until that slice is built) |
| `tools/` (20 files; plus 2 in `__pycache__`) | survey scripts and outputs: `extract_signature_comments.py` (corpus), `census.py`, `inventory.py`, `categorize.py`, `unvalidated.py`, `validation_dominated.py`, `ellipsis_census.py`, `ellipsis_classify.py`, `extract_contract_strings.py`, `h_kind_alts.py`, JSON and text outputs | 2026-12-03 | TOOL | ARCHIVE, except `extract_signature_comments.py` (the regeneration step, `DECISIONS.md` round 5) |

**Still used.** Nothing here is a gate script. On resuming, `tools/extract_signature_comments.py` and
`prototype/lint_comments.py --write` are to be rerun (`DECISIONS.md` "On resuming"). `experiments/c_typed_routes.py` is the
evidence the seed-route slice cites.

**Does the prototype run as it stands?** `prototype/shapespec.py` (565 lines) imports only the standard library and numpy
(head and imports read), so it should import as is; its `__all__` is `match_shapes, Struct, Bindings, parse_spec,
TuplePattern, ShapeMatch`, the last two being aliases of the first revision's `Struct` and `Bindings` (`shapespec.py`
563-565). The demos and replays import library functions that still exist at `HEAD` (`t3_corewise_randn`,
`t3_orthogonal_representations`, `packing.pack_vectors`, `contractions.contract`, `HeldVariables`; checked 2026-12-05) and
need `PYTHONPATH=<repo root>`. Their saved outputs were made at `k4-wip` / `b7f54141`; 79 commits have landed since
(K5 to K7 and later pieces), so outputs that touch the uniform layer may differ. Not run (per the brief): whether they
still run is unknown. `prototype/duality/lint_engine.py` imports `sampling_variables` to read `_GRAPHS`, which still exists.
`tools/extract_signature_comments.py` now ends in an `if __name__ == '__main__'` guard (checked), so importing it is safe.

---

## 2. What was done

All on 2026-12-03, in one planning session that was read-only on the library ("Nothing in `t3toolbox/`, `tests/` or
`docs/` was changed", `README.md`). No library code, tests or CI changed; there are no test counts to report.

1. **Surveys A, B, C, E, F, G** (tree `k4-wip`, K4 part R uncommitted) and **D** (13:57 CT, `bfd1a5c2` + part R) by survey
   agents ("a survey agent of the validator-planning session", D line 3). Main findings in §3; the corpus is 4,915
   comments on 1,885 functions (A "Headline numbers").
2. **Prototype** `shapespec.py`, the named patterns `contracts.py`, the demos, the mistake replay (E: 50 of 56 mistakes
   caught, 18 of 18 controls pass), the comment lint (F).
3. **`PLAN_r1.md`** written (at `bfd1a5c2`). It recommended: an explicit call in the body; option **B** (checks only at
   the ~70 public functions of the algebra backend, the engine untouched); the marks `~G`, `*G` and a `broadcast` tag;
   named contracts allowed in comments; reviewed refusals left as they are; stage 1 after K7 and the `typ.Any` audit,
   stage 2 with P19 (`PLAN_r1.md` §10, §12, §13).
4. **Round 1** rulings (1 to 10). Three more surveys answered the questions it raised: **G** (`'...'` and broadcasting),
   **H** (16:25, `b7f54141`: the refactor's plans on kinds, broadcasting, metric, timing), **I** (duality lint).
5. **Incident, 16:19**: survey I's agent imported the corpus extractor, whose bare `main()` rewrote
   `survey/signature_corpus.jsonl` from `b7f54141`; the only difference is 105 records of `t3toolbox/optimizers.py` with
   `line` one higher. The agent's one-line fix "was refused to me"; at 16:36 someone else added the `__name__` guard
   (`I_duality_lint.md` "An incident"; `DECISIONS.md` "A note on the survey data").
6. **Round 2** (rulings 11 to 15); **`PLAN.md` revision 2** written the same day to rounds 1 and 2.
7. **Round 3** (ruling 16): the transposes' typing checked by `experiments/transpose_covariance.py`; Claude retracted a
   wrong sentence of its own (§6).
8. **Round 4** (ruling 17, the seed route): `experiments/c_typed_routes.py`. In parallel, in the refactor's session, Claude
   checked the 18 sites at `614676f9` (KAD 144) and the maintainer placed the seed-route slice "after K7 and before P17"
   (KAD 145, 18:08 CT).
9. **Round 5** (ruling 18): P19 and the `typ.Any` audit; relayed to the refactor as KAD 146 (18:20 CT) and recorded in
   `PACKING_PLAN.md` §9, `K_BRIEF.md` §5 and the K orchestrator's handoff.
10. **Commit `89df9995`** "dev: the matcher plan (shape patterns), with its rulings, prototype and surveys", 2026-12-03
    18:19 CT, on branch `validator-plan`; pushed to `origin` 2026-12-05 (memory note); **merged into `graded-messages` as
    `2200e159` on 2026-12-05 23:13 CT** (checked: `git branch --contains 89df9995`). No file under `dev/validator/` has
    changed since `89df9995` (checked: `git diff --stat`).

Not done: anything in the library. The matcher arc has not started.

---

## 3. The design as it stands

The latest statement wins: `DECISIONS.md` over `PLAN.md` where they differ (`DECISIONS.md` line 3), `PLAN.md` over
`PLAN_r1.md` and `GRAMMAR_DRAFT.md`.

### 3.1 The idea

A shape comment is already a Python tuple expression with free variables: `C+(ri, ni, r(i+1))` says there are a tuple `C`
and integers `r[i]`, `n[i]`, `r[i+1]` with `array.shape == C + (r[i], n[i], r[i+1])`. Checking a call's arguments is
solving for the variables, each of which has one value across the whole call. So the tool is a matcher, and it returns
what it solved, because the function body needs those values anyway ("parse, don't validate", `PLAN.md` §0, §1). Three
layers: the **language** (the comments made formal), the **matcher** (one public function, ~500 lines, no dependencies),
the **lints** (keep comments and calls in step, verify comments against the values that flow, and check duality).

Three principles (`PLAN.md` §1): **parse, don't validate** (the body stops re-deriving `d`, `C`, `K`, `GroupLengths`);
**no guessing** (as in `contract`, the number of axes in each group is solved from the arrays' numbers of axes, never
from sizes; where they do not determine a split the caller gives `len_W` etc.); **one source of truth** (the pattern is
written twice, in the comment for the reader and in the call for the machine, and a lint proves they agree).

### 3.2 A shape pattern (`PLAN.md` §3.1)

```
pattern := [tags ','] body [',' tags] ['|' 'None']
body    := 'len=' length ',' 'elm_shape=' shape     a tuple or list of arrays (ragged)
         | ['shape='] shape                         one array
         | 'len=' length                            a sequence of non-arrays: only its length
shape   := term ('+' term)*
term    := GROUP | '~' GROUP | '[' GROUP ']' | '(' axis, ... ')'
axis    := NAME | INT | '_' | NAME ('+'|'-') INT | NAME 'i' | NAME '(i+1)'
tags    := HOST bool int float static
```

Reading rules: a term **outside** parentheses is a group (zero or more axes); a name **inside** parentheses is one axis;
position decides, not capitalisation (survey A found case unreliable). In an `elm_shape`, a trailing `i` or a following
`(i+1)` makes a per-mode family indexed by the element's position (`Ni` at element 2 is `N[2]`); so `ri` and `r(i+1)`
in one pattern state the bond chain, and `Ni` in two arguments states that their mode sizes agree. A group ending in
`_i` (`F_in_i`) is per-mode. `len=d` and a leading axis `(d,)` are the same variable (ragged length vs packed axis).
**Every variable has exactly one value**: einsum and `contract` silently broadcast a size-1 axis on any label, so a
pattern refuses size 1 unless it says `~`.

Marks: `~G` = this occurrence of `G` has `G`'s number of axes, each `G`'s size or 1, one pattern of size-1 axes across
the argument; `[G]` = a group absent (zero axes) in some settings; `_` = an axis of any size; `HOST` = a host numpy
array; `bool`/`int`/`float` = dtype kinds; `| None` = the argument may be `None`. **No anonymous `...`** (every prefix in
the library is one or two named groups, survey G), no `*G`, no `broadcast` tag (both dropped by ruling 12).

Examples:

| pattern | means |
|---|---|
| `len=d, elm_shape=C+(ri,ni,r(i+1))` | `d` TT cores; core `i` has shape `C + (r[i], n[i], r[i+1])`; adjacent ranks chain |
| `len=d, elm_shape=F_in_i+W+(Ni,)` | input jets: per mode, its own jet axes, the shared sample stack `W`, the mode size `N[i]` |
| `len=d, elm_shape=F+W+~C+(Ni,)` | probe data `y`: as `z`, but each `C` axis may be 1 (data shared over base points) |
| `HOST bool, shape=(d,)+C+(n,)` | uniform Tucker masks: one host numpy bool array |
| `shape=(d,)+F \| None` | an optional probe block weight |

**Broadcasting** (`PLAN.md` §3.2): two levels only. `~G` serves the two rules the packing ruling (2026-11-24/25) leaves:
`y` on its `C` axes and the full weight on `W` and `C` ("a size of 1 exactly on stack axes ... never on structural
axes"). Numpy-style broadcasting (axes absent) is **out of the language**; the ~16 functions that accept it (survey G
class C: frame/weights/masks over `K`, heterogeneous core stacks in `t3_to_dense` and `t3_broadcast_to_common_stack`,
`T3Weights` of stack `()` over a stacked train, `scale`, `rcond`, `eps`, masks, rank specs, Kronecker weights) are
exceptions: the broadcasting argument is matched under a renamed group and one line of Python states the rule
(`if s.Cw not in ((), s.C): raise ...`).

**What shapes cannot say is given** (`PLAN.md` §3.3): `given={'len_F_in': len(order), 'F': ..., 'C': stack_shape}`; a
given group value also fixes its number of axes. **Variations alone** (`PLAN.md` §3.4): pattern `K+C+(nUi,Ni)` always;
alone, the block `K+C` is compared as one unit and `s['K+C']` is readable but `s.K` raises naming `len_K`/`len_C`;
beside a frame (cores `C+...`) the split is determined. So `stack_shape` in comments becomes `C` for a T3 or frame and
`K+C` for variations.

### 3.3 The comment grammar (`PLAN.md` §3.5, §3.6)

```
comment := [role ':'] [type ','] alts [';' note]   |   NAME '=' expr [';' note]   |   note
alts    := alt ('|' alt)*        alt := [label ':'] pattern | parts | 'None'
label   := probe | apply | entries | ragged | packed
parts   := '(' NAME, ... ')' ',' ['lens' length, ... ','] 'elm_shapes' shape, ...
type    := P, P*, P_in_i, V_i, V_i*, X, X*, Y, Y*, E, E*, ℝ, index^d, joined by ⊗
```

Example lines: `ww: typ.Sequence[NDArray],  # input jets: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,)`;
`r: RaggedOrPacked,  # Y*, probe: len=d, elm_shape=F+W+[K]+C+(Ni,) | apply: F+W+[K]+C | entries: W+[K]+C`;
`order: typ.Tuple[int, ...],  # F = order+1; the jet shape`. Rules: `;` ends the pattern and starts the note; shapes
are **spelled out** in comments (tuples of parts included; a frame becomes two comment lines); named patterns appear
only in code, and a small tool (`as_comment`) prints a named pattern as comment text to paste; a kind-dependent shape
uses labels and bars; role, algebraic type and note are carried, not matched at run time (the type is checked against
the shape by a lint). Rewrites the survey counted (F, at `k4-wip`): 1,065 comments by rule in 49 files (largest: 493
need `;`, 390 a role colon, 319 `C` for `stack_shape`), about 470 by hand. The glued `Ni` (537 comments) stays.

### 3.4 The matcher's interface (`PLAN.md` §4)

```python
s = match_shapes('t3_inner_product', x=(x, T3), y=(y, T3.renamed(n='ny', r='ry')))
s.d, s.C, s.N_i, s['K+C'], s.len('W'), s.lens('W'), s.group_lengths()
```

- `match_shapes(message_prefix=None, /, *, given=None, notes=None, **args)`, each arg `name=(value, pattern)`; returns a
  `ShapeMatch` or raises: wrong container `TypeError`; wrong count, number of axes, size or dtype `ValueError` (the
  refactor's rule, KAD 85c). `given` and `notes` are therefore reserved argument names.
- Reads only containers, `.shape` and `.dtype`: runs once at trace time under `jax.jit`, works on
  `jax.ShapeDtypeStruct`; inside `vmap` the mapped axis is hidden and `C` simply has one fewer axis.
- `ShapeMatch`: frozen; `values`, `lengths`; `s.len`, `s.lens(...)` (feeds `contract(..., len_W=)`), `group_lengths()`
  (feeds `jet_contract`). `TuplePattern.of(...)`, `.renamed(...)`, `.as_comment()`. `parse_pattern(text)`;
  `shapes_match(...)` is the non-raising twin "in the checker grammar".
- Solving: (1) numbers of axes by the exact linear solve of `contractions._solve_group_lengths`, shared, not copied;
  groups that always travel together are compared as a block; (2) sizes walked in argument order, first sighting
  binds and records where, later sightings compare; `~G` compared at the end.
- Frozen dataclasses everywhere; the only mutable state is two bounded memo caches keyed by pattern **text** and
  shapes (as `contract`'s `_expanded_subscripts`).
- Public: users' code and tests may call it (`t3.match_shapes(...)` as a one-line output-shape assertion).
- Value relations (`d >= 1`, `N >= max(Ni)`, the seam of `t3_concatenate`) stay plain Python on the match.

**Named patterns** (`PLAN.md` §5): `T3`, `FRAME` (`D, U, L, R`), `VARIATIONS` (`V, H`), `INPUT_JETS`, `INDEX`, `Z[kind]` (a
dict indexed by the static kind: "of the type of z"), `T3_WEIGHTS`, `UT3_CORES`, `UT3_MASKS`. `FRAME` and `VARIATIONS` share
`rL, rR, nD, nU, N, C, d`, so matching both in one call is `check_fv_pair`. The shape of a T3 is then stated once, in
the backend, for both tiers. First draft with file:line sources: `prototype/contracts.py`.

**Messages** (`PLAN.md` §4.3; ruling 8): a disagreement shows both sides and presumes neither
(`ww[2] has shape (7, 9) so N[2] = 9` / `x.tucker_cores[2] has shape (2, 6) so N[2] = 6`); after a refusal the matcher
retries the parts of a tuple and pairs of arguments in other orders and says if one fits ("Were they given out of
order?"); a caller can attach a fix per argument via `notes`. A reviewed refusal is replaced only by a better one,
function by function. A test of a refusal pins the first line.

### 3.5 Where it is called (`PLAN.md` §7)

- **Every public backend function** (ruling 2): 440 functions in a backend `__all__`, at least 337 with array or tuple
  arguments, exceptions case by case. This revises the 2026-11-16 ruling for structural checks (§4).
- **The frontend's 13 `validate()` methods** become matches plus their value lines on the same named patterns; a
  frontend method stops re-checking what its backend function now checks ("no check twice, none missing").
- **The engine's entry** `sampling_variables` (public): its structural checks (`_check_stacks`, `_read_K`, shapes of `y`
  and the weights) become matches where the refusal is at least as helpful; its `GroupLengths` come from the match. Its
  private steps and `jet_contract` are not touched (a check there is multiplied 57 times per gradient).
- **Private helpers**: no call. **Not gated by safe mode**: structural checks always run; the backend may not import
  `safety` (a pinned test); and `safety.checks_active` costs ~27 µs, more than the match.
- **Numerical preconditions** (orthogonality, gauge, same frame) unchanged: frontend safe mode, no backend guarantee.
- **Each function's pattern is written from what it accepts today**, tested on it (five permissive inputs found by the
  replay would start being refused; §5).
- **Exceptions so far**: the dense reference `sampling_definitions.py` (37 public functions; it may not share a checker
  with the engine, KAD 99), now in a "reference tier" of its own; the ~16 numpy-broadcasting functions (exact match plus
  one line).

### 3.6 What is linted (`PLAN.md` §8)

1. **Every signature comment parses** in the comment grammar; a comment is a pattern or prose, and one that contains a
   shape expression but does not parse fails. Run as a **ratchet**: an allow-list of files not yet converted, the grammar
   enforced on everything else and every new signature. No run-time change.
2. **A call agrees with its comments**: for a function that calls `match_shapes`, each argument's pattern in the call
   (named patterns resolved) equals the spelled-out comment; each `given` equals the `NAME = expr` comments.
3. **Signature-check mode** (r1's "contract mode"): a test-time wrapper replaces each public function of chosen modules by
   one that matches the arguments **and the returns** against the function's own comments; the ordinary suite runs under
   it. The only check on return comments; covers functions with no `match_shapes` call, the dense reference included.
   CI if reasonably fast, else a release gate; cost unknown until built.
4. **Duality, statically** (§3.7).

### 3.7 Duality: what it means here and how it is checked (`PLAN.md` §8.4; survey I)

"Duality" = whether an array is a vector or a covector (an element of a space or of its dual): `X` vs `X*`, `Y` vs `Y*`,
`P` vs `P*`, `V_i` vs `V_i*`, and on each internal edge of the network, which way the "arrow" points. No array shape can
show this, so it is a **lint on declarations**, where they exist. The convention it rests on is the refactor's decision
9.5 (2026-11-15): an arrow leaves an array at a plain index and enters at a dual one; a contraction joins the two ends
of one arrow; **every frame arrow points away from its store, towards the hole** (survey I §1.1 tabulates the legs of
`D, L, R, U, V, H`). That convention is in the refactor's records and **in no shipped file**; the arc writes it into
`docs/`. Three checks:

- **Engine contractions**: bind each row of the engine's rule graph to its step's `jet_contract` strings; type each
  operand from its name (the naming grammar `<letter>[_<basis>][_tilde][_dot]`, where "a name with a basis travels
  against the arrows") plus a 10-row table of core legs; every summed leg must join an out end and an in end of one edge
  in one basis, and each result must have its name's type. Measured: 268 rows, 519 terms, 0 violations; 11 of 12 seeded
  mistakes caught (the miss, a provenance error between two variables of one type, is unobservable). Needs an arrow
  table (~12 lines) beside `_SHAPES` and no comment edits.
- **Signatures**: a function and its transpose declare dual types; the four data metrics map `Y*` to `Y`. Measured: 409
  typed comments, 44 pairs, 0 violations; 5 of 5 seeded caught.
- **Algebraic type vs shape**: a `P` in the type means `F` leads the shape; a `V_i` means the last axis is `Ni`. 0
  violations in 236.
- **Frame and tangent signatures need no per-leg markers**: the size symbols `nD, nU, rL, rR` name each leg's basis and
  the six shape patterns name the store, hence the signs; `X*` flips them.
- **Not covered**: plain T3 cores (no arrow convention yet, ruling 10); the 113 `contract` sites outside the engine
  (none typable from names); the gauge code (next item).
- **The transposes are Banach-space transposes**: `J: X -> Y*`, `J^T: Y -> X*`, with no metric and no dualizing (the
  maintainer's reading, round 3), confirmed by change of coordinates to 1e-15 for `tv_probe_transpose`,
  `t3_probe_corewise_transpose`, `tv_apply_transpose`; the ambient transpose is also covariant, as a map into `E*`, and the
  Euclidean metric enters only when its result is read as a tensor.

### 3.8 Gauge correctness

The documents do **not** plan an automatic check of gauge correctness beyond what exists. What they say:

- **Numerically** (do the variations satisfy the gauge conditions `D_i V_iᵀ = 0`, `L_i` against `H_i`?) it stays as
  today: the frontend's safe-mode checks (`is_gauged`, `gauge_residual`, at `MANIFOLD.inner`/`norm`), no backend
  guarantee (`PLAN.md` §7; survey C entry I2, verdict "Safe mode"). The matcher is structural only.
- **Structurally**, the arrow convention *is* the gauge conditions: each frame core, as a map from its entering legs to
  its leaving leg, satisfies `M Mᵀ = I`, and the entering legs are those summed in its orthogonality condition (survey I
  §1.1; `gauge_arrow_check.py` of the refactor, 4e-16 to 9e-16). So the engine duality lint enforces orientation
  consistently with the gauge.
- **The gauge code itself is excluded.** The 10 typable `einsum`s of `fv_operations.py`/`tv_operations.py`/
  `utv_operations.py` (`D Dᵀ`, `Lᵀ L`, `L·H`, `V·Dᵀ`, ...) are inner products through an edge's identity form; the strict
  arrow rule flags all 10, a basis-only rule none. A "form rule" ("two `+` ends of one edge may meet only when the summed
  legs are exactly a frame store's `+` legs") would pass all 10, but needs types for 52 untyped intermediates; "Numerical
  tests already cover these conditions" (survey I §2 "The gauge and frame algebra"; §4 "Would drown"). `PLAN.md` §8.4:
  the gauge code "need[s] a rule of their own before a strict check means anything there". Unscheduled (§5).

### 3.9 The type of `c`, and the reference tier (rulings 16, 17)

Per the refactor's `TYPE_CATALOG.md` §§2, 5, 6: `z`, `y`, `r`, `Jp` are in `Y*`; the seed `w_tilde` and a transpose's
`c` are in `Y`; `M: Y* -> Y` is applied in the seed step and is the only Riesz map in the sampling layer. Today 18 backend
wrappers hold `c` in the engine's `Jp` slot (12, wanting `JtJp`) or `r` slot (6, wanting `Kp`), a `Y` in a `Y*` slot;
correct numbers only because no weight is passed (with a full weight of 2 the same call returns `4 J^T c`). **Ruled:
the seed route** — `c` enters as the seed, of type `Y`; the engine gains a seed entry that carries `K`; then all 18 move.
The duality lint then has no exception. **The reference tier**: `sampling_definitions.py` stays public in a tier of its
own, "reference", with its own stated rules, where other reference code may go later.

### 3.10 The rollout (`PLAN.md` §10; a proposal, deferred to the arc's design note)

Placement: between Part 1 and Part 2 (ruling 3), because Part 2 "adds to Part 1's interface and does not change it", so
it is written against checked signatures.

| slice | what | changes |
|---|---|---|
| V0 | the `typ.Any` audit (moved from Part 1): 268 lines outside the dense reference at `b7f54141`; its list of survivors starts the exception list | annotations |
| V1 | `backend/shape_patterns.py`: parser, matcher, `TuplePattern`, `ShapeMatch`, named patterns, length solver shared with `contractions`; public exports; tests; no call sites | one module; import-graph pins |
| V2 | the comment grammar on the two signature pages; the comment lint as a ratchet; `as_comment` | tests, docs |
| V3 | comments normalized a module at a time, `;` and the role colon first; each rule's edits reviewed (scripted rewrites have broken aligned columns before) | ~1,065 by rule, ~470 by hand, 49 files |
| V4 | the frontend `validate()` methods on patterns | 13 methods, frontend messages change |
| V5 | the public backend by family: ragged algebra; uniform twins; linear algebra, ranks, sharing; packing, jets, data prep; typed sampling faces and the engine's entry | 440 functions less exceptions; silent/opaque failures become refusals |
| V6 | signature-check mode: built, measured, then CI or gate | tests |
| V7 | the duality lints; arrow table beside `_SHAPES`; the arrow convention written in `docs/` | tests, one table, one page |

V1, V2, V6, V7 change no behaviour and no message.

### 3.11 What it replaces

Hand-written structural checks: `TuckerTensorTrain.validate` (43 lines of checks -> one pattern and a `d >= 1` line); the
other 12 `validate()` methods; `check_fv_pair` (26 lines); `check_probe_data` with its helpers (~60 lines -> 3);
`pack_vectors`' 24 checking lines (-> 7); the engine's `_check_stacks`, `_read_K`, `y`/weight shape readers (with a
`size_one=('C',)` hand reader); bodies' re-derivations (`lead = arrays[0].shape[len_P:-1]`, building `GroupLengths`); the
refactor's own `arrow_type_check.py`, which guards a prototype program, not the library (survey I §4). Context: 590
`raise` sites, checking is 19% of body lines; the algebra backend is nearly check-free (survey B). The refactor's
process handoff counts this kind of code among the sources of "bloated functions" and names the matcher as its
intended replacement (`dev/PROCESS_HANDOFF.md` §4 item 6; outside this set).

### 3.12 Cost (`PLAN.md` §9; laptop, eager numpy, tiny arrays, shared machine)

Repeated shapes: 3.5 µs (a T3) to 9 µs (frame + variations + jets, 21 arrays); new sizes 62 µs; new numbers of axes
93 µs (unoptimized). For scale: today's `TuckerTensorTrain` with `validate` 10 µs; `contract` 11 µs; tiny
`t3_inner_product` 540 to 680 µs; a tiny probe 1,100 to 1,500 µs. Under `jit` all of it is trace time only.

### 3.13 What the prototype can do

`shapespec.py` parses patterns, solves group lengths exactly, binds sizes with provenance, caches, produces the
two-sided and reordering messages (`demo_messages.out.txt`), handles `K+C` variations (`demo_variations_stack.py`), runs
under `jit` (`demo_validate_and_jit.py`), and reproduces the before/after examples (`examples_before_after.py`). It is
the **first revision's** prototype with the ruled names as aliases. Not built (`PLAN.md` §4.4): frozen dataclasses and
text-keyed caches, `renamed`, `as_comment`, `lens`, `group_lengths`, `shapes_match`, `notes`, the `parts` and
`NAME = expr` comment forms, a sequence of tuple patterns; still contains the dropped `...`, `*G` and `broadcast`.

---

## 4. Decisions

All dated 2026-12-03 unless stated. "Firm" is used only where the maintainer's own words are decisive. `DECISIONS.md`
labels every item of rounds 1 to 5 "Ruled"; where no words of his are recorded that label is Claude's, shown as "not
recorded (logged 'Ruled')".

| source | decision | who | how firm | purpose / limit | in force? |
|---|---|---|---|---|---|
| `DECISIONS.md` 1 | The entry point is an explicit `match_shapes` call in the body, kept in step with the comment by a lint (not annotations, not a decorator, not comments read at run time) | Nick, agreeing to a recommendation (`PLAN_r1.md` §9, §13.1) | not recorded (logged 'Ruled') | one copy for the reader (comment), one for the machine, a lint ties them; annotations would break the three-column signature table | yes |
| `DECISIONS.md` 2 | **Every public backend function calls the matcher**, "minor exceptions can be granted on a case-by-case basis". Wider than r1's recommended option B (algebra backend only, ~70 functions) | Nick, his own words | firm | "this checker obviates the main reasons against backend checking"; structural only | yes. **REVISIT** (a): supersedes the 2026-11-16 ruling (next row), and the K arc's text "The checkers are checkers, not guarantees: no backend function calls them but `LeastSquaresBatch.check`" (`packing.py` 60, 560, 601; checked 2026-12-05); also sits beside O-18; scale is 440 functions, so worth confirming before V5 |
| `TARGET_DECISIONS.md` 318-327, cited `DECISIONS.md` 2 | (2026-11-16) "We make no checking guarantees about backend functions ... we must provide the *tools* ... There is no safe mode in the backend" | Nick, his own words (2026-11-16 20:04) | firm at the time | why: backend users take responsibility | **revised for structural checks** by ruling 2; its numerical side stands (no backend numerical guarantee, no safe mode in the backend). Scope of the change: structural checks only |
| `DECISIONS.md` 3 | The work is its own arc between Part 1 and Part 2 ("Part 1b", or its own name) | Nick, his own words | firm | signatures settled first; Part 2 written against checked signatures | yes |
| `DECISIONS.md` 4 | Signature comments keep shapes spelled out; named patterns in code only | Nick, his own words: "having to remember definitions or jump between files to find the definition adds considerable friction" | firm | reader friction | yes; replaced r1's named contracts in comments |
| `DECISIONS.md` 5 | `;` ends the pattern and starts the note (spelling a); tags before the shape (d); glued `Ni` kept (e) | Nick, agreeing to a recommendation ("ok") | not recorded | | yes |
| `DECISIONS.md` 6 | `match_shapes`: yes; `Struct`: no; `Bindings`/`Struct` "too generic"; immutable objects are frozen dataclasses; module `backend/shape_contracts.py` "tentatively"; named-pattern names `T3, FRAME, VARIATIONS, INPUT_JETS, Z`: yes | Nick, his own words | firm on `match_shapes`, frozen dataclasses; tentative on the module name | worry: "contract" too close to "contraction" | yes, except the module name (superseded by 11) |
| `DECISIONS.md` 7 | The matcher is public (users' code, tests); the caller's name optional ("message_prefix or something") | Nick, his own words | firm (public); tentative (the parameter's name) | | yes |
| `DECISIONS.md` 8 | Messages: "The iron imperative is to make the messages helpful to the user who encounters them ... If the fix is clear, also consider mentioning the fix (but within reason). Messages that are already reviewed can be changed if better ones are available." | Nick, his own words | firm (principle) | overrides r1's recommendation to leave reviewed refusals as they are | yes; see §7 on the refactor's pinned words |
| `DECISIONS.md` 9 | Signature-check mode: CI if reasonably fast, else a release gate; return comments kept true by machine | Nick, agreeing to a recommendation | not recorded | | yes; cost to be measured (V6) |
| `DECISIONS.md` 10 | Duality linted where the typing is declared or clear (frames and tangents: arrows by convention); plain T3 cores have no arrow convention yet and are not checked | Nick, his own words (as recorded) | firm | | yes. **REVISIT** (a): survey H §3.4 reads the records as having a base-point "gauge convention used unless otherwise stated" (`TARGET_DECISIONS.md` 3134-3140, "I think so"), survey I §1.4 as "a lean, not a decision"; the ruling follows I |
| `DECISIONS.md` round 1, "Asked, and answered" | No anonymous `...` in the language (76 of 79 prefixes are one or two named groups) | orchestrator (Claude), answering the maintainer's question from survey G | not recorded | named groups make better messages | yes (in `PLAN.md` §3.1). **REVISIT** (d): a language call never put to him as a choice |
| `DECISIONS.md` round 1, "Changes" | Standalone variations written `K+C`; split read only beside a frame or with `len_K`; `stack_shape` in comments becomes `C` / `K+C` | orchestrator (Claude) | not recorded | follows from "no guessing" | yes |
| `DECISIONS.md` 11 | Vocabulary: shape pattern, `TuplePattern`, `ShapeMatch`, `backend/shape_patterns.py`; the tool is the "matcher": "if I slip up and say 'checker' again, please read it as 'matcher'" | Nick, agreeing (names) and his own words (matcher) | firm | | yes |
| `DECISIONS.md` 12 | Numpy-style broadcasting out of the language; accepting functions are exceptions case by case; `~G` stays for the two packing rules | Nick, agreeing to a recommendation (round 1 open point 2) | not recorded | | yes |
| `DECISIONS.md` 13 | Kind-dependent shape in a comment: `probe: ... \| apply: ... \| entries: ...` | Nick, agreeing | not recorded | | yes |
| `DECISIONS.md` 14 | A static argument carrying a variable's value: `# F = order+1` | Nick ("no strong preference") | tentative | | yes |
| `DECISIONS.md` 15 | The dense reference `sampling_definitions.py` is an exception to ruling 2; he reconsiders whether it should be public "since it keeps coming up as an exception, and may cause drift" | Nick, his own words | firm (exception) | KAD 99: an oracle sharing the checker "would agree with whatever it checks" | yes; publicness settled by 16 |
| `DECISIONS.md` 16 | The dense reference stays public, in its own "reference" tier: "This tier also becomes a place where [we] may add other reference code later" | Nick, his own words | firm | | yes; open sub-question in §5 |
| `DECISIONS.md` round 3 | Proposal: slots stay `Y*`; a `Y` passed into one is "a recognized identification, allowed only where no weights are given" | orchestrator (Claude) | proposed, awaiting confirmation | | **no**: overruled by round 4 / ruling 17 |
| `DECISIONS.md` round 3 | The public transposes are Banach-space transposes (`J^T: Y -> X*`), no metric, no dualizing | Nick, his own words ("I think `tv_probe_transpose` types correctly as a Banach-space transpose ..."), checked by Claude's experiment | firm as a finding | Nick said the ambient transposes "require the ambient space Euclidean metric"; the experiment found them covariant into `E*`, the metric entering only when read as a tensor (see §7) | yes |
| `DECISIONS.md` 17 | **The seed route**: "enter at the right type"; a transpose's and a two-hole's `c` is handed to the engine as the seed (type `Y`), not held in a `Y*` slot; "No strong preference about whether to move together or separately; weak lean to move together" | Nick, his own words (after Claude's round-4 proposal) | firm on the route; tentative on moving all 18 together | removes the hazard `J^T M c` when a weight is given | yes; built as a Part 1 slice (KAD 145), not yet done |
| KAD 145 (outside set, cited by `FOR_THE_REFACTOR.md`) | The seed-route slice goes between K7 and P17: "Let's plan it as a slice after K7 and before P17, as recommended." (18:08 CT) | Nick, agreeing to a recommendation | firm | | yes |
| `DECISIONS.md` 18 | P19 fixes only what is stale in the two signature-convention pages and leaves their grammar to the matcher arc; the `typ.Any` audit goes to the beginning of the matcher arc | Nick (relayed as KAD 146, 18:20 CT; no words quoted) | not recorded (logged 'Ruled') | grammar written once; audit is a pass over the same signatures | yes; revises his own 2026-11-25 instruction to audit "at the end of the arc (once all planned K slices are done)"; Part 1 closes with that debt open, by decision |
| `PLAN.md` §7 | Structural checks not gated by safe mode; private helpers, engine private steps and `jet_contract` get no call; patterns written from what each function accepts today | orchestrator (Claude) | not recorded | house rule (structural always), import pin, cost; hot paths | yes |
| `PLAN.md` §4.3 | Message devices: both sides, retry orders, caller `notes`; tests pin the first line | orchestrator (Claude), under ruling 8 | not recorded | | yes; see §7 |
| `PLAN.md` §10 | The slices V0 to V7 | orchestrator (Claude), a proposal | not recorded; deferred to the arc's design note (round 5) | | proposal |
| `PLAN_r1.md` §10, §13 | Option B; `*G`/`broadcast`; named contracts in comments; leave reviewed refusals; stage 1 after K7 + audit, stage 2 with P19 | orchestrator (Claude), recommendations | superseded | | **no** (rulings 2, 4, 8, 12, 3, 18) |

---

## 5. Open items

Each with source and schedule. "Matcher arc" = between Part 1 and Part 2.

**First step on resuming (matcher arc, before V0).** Regenerate the survey data: every count and line number in
`PLAN.md`, the surveys and `FOR_THE_REFACTOR.md` describes the tree at `b7f54141` or before (A, B, C, E, F at `k4-wip`),
and K5 to K7 (done since) and P17 to P19 rewrite many of those signatures. Run `tools/extract_signature_comments.py`,
then `prototype/lint_comments.py --write` (`DECISIONS.md` "On resuming after Part 1"). Also: in A and F, line numbers of
`t3toolbox/optimizers.py` from 250 on are one low (the incident); regeneration removes the question.

**Items for the graded-messages refactor (`FOR_THE_REFACTOR.md`).**

1. **The seed route** (item 1; ruling 17; Part 1 slice between K7 and P17, with `from_t3`, KAD 145). The 18 wrappers
   that hold `c` as `Jp` (12) or `r` (6) hand it over as the seed. Sites at `b7f54141`: `HeldVariables(Jp=c)` at
   `probing.py` 171, 355; `apply.py` 216, 313; `entries.py` 231, 332; `utv_sampling.py` 128, 147, 164; `ut3_sampling.py`
   135, 169, 208; `HeldVariables(r=c)` at `probing.py` 410; `apply.py` 365; `entries.py` 386; `ut3_sampling.py` 265,
   287, 307. **Checked 2026-12-05: all 18 still present; uniform lines moved** (`utv_sampling.py` 129, 148, 166;
   `ut3_sampling.py` 149, 187, 226, 284, 306, 329). Exists: the slot `w_tilde` (type `Y`, turned, no `K`); holding the
   turned `c` there and asking for `g` or `Kp` is bit-identical at orders `()` and `(2,)`, probe kind, ragged. **Not run**:
   apply, entries, the uniform layout. Missing: a seed entry that carries the stack `K` (only the private node
   `_Jp.w_tilde` does; a transpose's `c` may carry `[K]`, a two-hole's does not); a public way to turn a forward-order `c`
   (`jets._flipped` is private; `<kind>_jet_to_dual_jet` turns but is typed `Y* -> Y`). Goes with it: the "one contract on
   a value" paragraph of `HeldVariables`' docstring (still at `sampling_variables.py` 121, 926; checked). Still to settle
   in the slice's design (KAD 144): the seed entry's public name; whether holding `c` as `Jp` is then refused or kept as a
   documented linear route; the evidence on every kind and both layers.
2. **Doctests and examples that pass a `Jp` or a `z` (type `Y*`) where a `c` is due** (item 1; round 5): **left open by
   the maintainer**, "I will decide that with the orchestrator when we get to it". Proposal: pass them through the data
   metric with no weights. Sites (survey I §2c): the doctests of `tv_probe_transpose`, `t3_probe_corewise_transpose`,
   `t3_probe_corewise_hessian` and their three apply twins; examples `fit_hilbert_from_apply_derivatives.py:145` and
   `..._flat.py:140` (pass `taylor_to_derivatives('apply', ..., r / sv)` as `c`, a commented contragredient trick).
   Schedule: the seed-route slice's plan phase.
3. **The reference tier** (item 2; ruling 16). Create the tier for `backend/sampling_definitions.py` with its own stated
   rules. To settle: whether `dense_probe`, `dense_apply`, `dense_entries` (public "in the same spirit", row 9.7) move
   with it. Advice: create the tier before P19 writes the sampling-variables page. Schedule: unscheduled (before P19
   advised).
4. **Backend checking texts** (item 3; ruling 2). O-18 and `_check_stacks`' docstring "(A removable check, pending O-18:
   delete this function, its one call and its test class.)" (still at `sampling_variables.py` 1206; checked) read
   differently after ruling 2; the matcher arc replaces those checks; "nothing needs doing before then". Survey H §2.3
   also notes that label is stale (the maintainer kept the checks, TD 757-761). The `packing.py` "checkers are checkers,
   not guarantees" texts (lines 60, 560, 601) will read differently too (this survey's observation, not in the item).
   Schedule: matcher arc (V5).
5. **P19 and the two signature-convention pages** (item 5; ruling 18). `docs/contributor/signature_style.md` and
   `docs/reading_signatures.md`: P19 fixes what is stale (both use `compute_mu`, a function deleted in K0, as the example:
   `signature_style.md` 55-62, `reading_signatures.md` 11-17; still there, checked) and **leaves the grammar** (the
   micro-grammar, the decode table, tag order, kind-dependent shapes, tuples of parts) to V2. Survey H §4.3 records P19's
   own plan as choosing "a new exemplar ... among the engine's public functions". Schedule: P19.
6. **The `typ.Any` audit** (item 6; ruling 18): moved to V0. 268 `typ.Any` lines outside the dense reference at
   `b7f54141` (`backend/optimizers.py` 108, `sampling_variables.py` 28, `t3toolbox/optimizers.py` 22, `sampling_steps.py`
   22, ...; survey H §4.4); with the maintainer, "from a reasoned list and not from a grep" (KAD); its list of survivors
   starts the arc's exception list. Also deferred to it by the K arc: union sites not rewritten by a slice (KAD 92) and
   `typ.Union[LeastSquaresBatch, object]` (survey H §4.4). Schedule: matcher arc, first.

**Found along the way (`FOR_THE_REFACTOR.md` last section).**

7. ~~Three dead nested copies in `backend/sampling_steps.py` (from P10, `fcb20bcd`)~~ — **resolved**: no nested copies
   at `HEAD`; removed by K6 `e2dbba9b` (checked 2026-12-05 with `git log -S`).
8. `dev/graded_messages/SAMPLE_VARIABLES.md` §7 states both the older letter-variance rule ("`mu` and `xi` are vectors,
   `nu` and `eta` covectors") and the decided arrow rule; they disagree; a lint must use the arrow rule. Unscheduled
   (fix before anyone documents arrows: P19 or V7).
9. The arrow convention (every frame arrow points away from its store, towards the hole; row 9.5) is in no file under
   `t3toolbox/` or `docs/`. Scheduled: V7 (and see §7 on P19).
10. Complex cores are accepted and `norm` is then silently wrong (39.53 vs dense 40.61; survey C G1, verdict "refuse
    complex ... where the math is real"). Unscheduled (a dtype tag could do it).
11. An entries index out of range reads a zero column under jax where numpy raises (survey C I7). A value check, outside
    the matcher. Unscheduled.
12. `t3svd(assume_orthogonal=True)` is not checked (survey C I1, verdict "safe mode"). Unscheduled.
13. **Four silent wrong answers on raw tuples**, all `zip` truncation on unequal lengths: `t3_apply` with a short
    `tt_cores`; `t3_add` and `t3_inner_product` on `d = 3` against `d = 2`; `t3_to_dense` with a short `tucker_cores`
    (survey B §5). "The matcher arc closes them; they are open until it does." `t3_inner_product` at `HEAD` still checks
    only the stack (checked); the others not checked. The howdoi project's `LIBRARY_FINDINGS.md` (outside this set) may
    schedule silent wrong answers earlier ("after Part 1, before the matcher arc", per memory): reconcile.
14. A fifth silent wrong answer: `ut3_apply` with garbage padding and all-True masks (phantom rank, off by 3.4e4).
    Value-dependent; no matcher can see it (survey E #73). Unscheduled; K7's hostile fixtures may bear on it (unknown).

**Deferred to the arc's own design note (`DECISIONS.md` round 5).**

15. The arc's name and slices (V0 to V7 is a proposal).
16. The exception list for the functions that accept numpy-style broadcasting (survey G class C, 11 rules: C1 frame/
    factors `C` over variations `K+C`; C2 heterogeneous T3 cores in `t3_to_dense`/`t3_broadcast_to_common_stack`; C3
    `T3Weights` `()` over a stacked train; C4 frame weights over `K`; C5 gauge-residual `scale`; C6 `rcond`; C7 `eps`;
    C8 masks in `pad_safe_svd` etc.; C9 frame masks over `K`; C10 rank specs; C11 Kronecker weights). Six of the 11 have
    no check today.
17. Whether inputs a strict pattern would newly refuse become refusals: float or jax masks in eager mode (masks are
    documented as host numpy bool); variations broadcast over the frame stack in `tv_to_dense` and `tv_retract`
    (deliberate, `t3_conversions.py:35`); a ragged point given to `ut3_apply` (K5 made the uniform backend packed-only, so
    this may already be refused: unknown); an entries index as nested lists (match after normalizing).
18. The reserved keyword names (`given`, `notes`); where the public export lives; whether group names must be
    capitalised (the lint prototype requires it; `lead` is a group today).

**Owed by V1 (prototype gaps, `PLAN.md` §4.4; survey E "Prototype bugs").**

19. Build what the prototype lacks: frozen dataclasses, text-keyed caches, `renamed`, `as_comment`, `lens`,
    `group_lengths`, `shapes_match`, `notes`, the `parts` and `NAME = expr` comment forms; remove `...`, `*G`,
    `broadcast`; optimize the new-sizes path (62 µs); decide a sequence of tuple patterns (`t3_concatenate(xx)`, a list of
    T3s of differing `d`). Edit the import-graph pins (`tests/test_import_graph.py`) for the new module.
20. Message gaps from the replay: an awkward length message with an offset (`len=d+1`); self-referential provenance (two
    axes of one array, the uniform `r`); stack-count errors that should say "one extra leading axis"; no tail binding
    (`r_0`, `r_d`; the `t3_concatenate` seam rank, survey E #61) and no way to say the end ranks are 1; static values
    cannot bind variables (a uniform point's `shape` tuple: passed by hand as `given={'N_i': ...}`); no value relations.
21. How a parametric function over two forms (`RaggedOrPacked`) is matched: the grammar has `ragged:`/`packed:` labels at
    the comment level, but the matcher has no alternatives; survey E says the caller picks the pattern by form. Not
    stated in `PLAN.md` (see §7).

**Owed by V2/V3 (comment grammar).**

22. About 470 comments need a person (prose where a shape belongs, `min(F_in_i, F)`, one comment for two arguments); some
    become notes. Grammar gaps the lint found and the plan does not settle (`F_comment_lint.md` "Where the draft grammar
    looks wrong"): 136 shapes stated by reference ("of the type of z", "in r's form"); the d mode sizes as one tuple
    `(N0,...,N(d-1))` (52); alternatives labelled by argument, not kind (38); `None = ones` meaning (310, left as notes);
    "the i-th element" comments (135); complex dtypes; constraint words (`exactly`, `>= 0`); formula roles (80).
23. Survey I §4.2, about five comment edits: the 3 `utv_*_transpose` return types written after `):` where the extractor
    does not look; the one-line def `LocalModel.jacobian(self, p)` (`optimizers.py:384`) whose comment is read as `p`'s;
    an overloaded type for `taylor_to_derivatives` (K6 split it into `probe_`/`apply_` versions, so this may have
    dissolved: unknown).

**Owed by V6/V7, and unscheduled.**

24. Signature-check mode's cost: unknown until built; decides CI vs release gate (ruling 9).
25. V7: the arrow table beside `_SHAPES`; typing of the 11 engine steps that contract nothing; the lint (~300 lines)
    replacing `dev/graded_messages/scripts/review/arrow_type_check.py`; writing the convention into `docs/`.
26. An arrow convention for plain T3 cores (unscheduled; five things to decide, survey I §4: orientation, convention vs
    gauge state, the boundary ones-vectors, how `+`, `⊙`, `t3svd`, `t3m`, weights act on arrows, two-train
    contractions). Until then plain cores are not duality-checked (ruling 10).
27. A "form rule" for the gauge/orthogonality code before any strict arrow check there (§3.8). Unscheduled.
28. The 113 `contract` sites outside the engine: no library-wide letter convention; untypable from names. Unscheduled.
29. Keyword-only parameters for the transposes' same-typed arguments (`ww` and `c` are both `V_i` at order `()`): "an API
    decision outside this plan", flagged, not proposed (`PLAN.md` §8). Unscheduled.
30. Part 2's "hard typing inside the engine" (a `Q` letter for dual jets in `jet_contract`'s grammar; types on the
    declared graph checked at import, TD 931-936) is meant to get "the declaration language and the arrow table
    ready-made" from this arc (`PLAN.md` §10). Part 2.
31. What stays unobservable, by design: which of two equal-size groups is which (`W`/`C` order); `U` vs `L` at equal
    ranks; exact vs truncated jets; provenance between variables of one type. Documented limits, no action.

---

## 6. Story material

- **One day.** The whole plan (ten survey reports, a working matcher prototype, a comment lint over 4,915 comments,
  three duality-lint prototypes, two plan revisions and 18 rulings in five rounds) was produced on 2026-12-03, in a
  separate session from the K arc, by Claude with survey agents (at least nine reports' worth; exact agent count not
  recorded).
- **The idea's turn.** A shape comment is already a pattern with free variables; checking is solving, so the checker
  becomes a matcher that returns what it solved ("parse, don't validate").
- **The maintainer widened the scope.** Claude recommended checks at ~70 algebra-backend functions; the maintainer chose
  every public backend function, revising his own ruling of 2026-11-16: "this checker obviates the main reasons against
  backend checking."
- **The `c` episode (rounds 3 and 4).** Claude first wrote that "the slot is `Y*` only when weights come with it"; the
  maintainer objected ("For probing I think `Jp` and `r` are of type `Y*`"); Claude checked the refactor's own type
  catalog and an experiment and retracted ("He is right"). Claude then proposed tolerating the `Y`-in-`Y*` slot as a
  "recognized identification"; the maintainer: "passing a `c` in `Y` into a slot typed `Y*` seems like a bug or
  oversight; exactly the kind of oversight that we are trying to catch." The check found that the identification was a
  chosen contract of P12, not an oversight, but a latent hazard (`J^T M c` with a weight). Result: the seed route.
- **The maintainer's mathematics confirmed by experiment.** "I think `tv_probe_transpose` types correctly as a
  Banach-space transpose, without any dualizing and without even assuming the existence of a metric" — confirmed under
  non-orthogonal changes of basis to 1e-15.
- **Words matter.** "Contract" retired as too close to "contraction"; "if I slip up and say 'checker' again, please read
  it as 'matcher'".
- **An agent's import rewrote a data file** (16:19); its fix was refused, a guard was added at 16:36, and the data note
  records the exact difference.
- **The dense reference kept being the exception**: "since it keeps coming up as an exception, and may cause drift" —
  then given a tier of its own: "This tier also becomes a place where [we] may add other reference code later."
- **Numbers that sell it**: of 56 recorded mistakes on raw backend tuples, 50 refused with a message naming the
  argument, including four of the five silent wrong answers (all `zip` truncation) and 21 of 23 opaque errors;
  `TuckerTensorTrain.validate`'s 43 lines become one pattern and one line.
- **Messages** (2026-12-03): "The iron imperative is to make the messages helpful to the user who encounters them."

---

## 7. Doubts

**Conflicts with decisions of the refactor (question 4 of the brief).**

1. **Backend checking.** Ruling 2 revises the 2026-11-16 two-tier ruling for structural checks, explicitly. It also cuts
   against the K arc's built principle "The checkers are checkers, not guarantees: no backend function calls them but
   `LeastSquaresBatch.check`" (survey D D2; `packing.py` 60, 560, 601, current), which `FOR_THE_REFACTOR.md` item 3 does
   not mention. G1's reason for it (widths `N_i` can only be checked on the ragged form, before packing) still holds and is
   compatible: the matcher cannot check packed widths either.
2. **O-18** ("the engine checks what it needs to run, and nothing more"). The plan replaces the engine entry's existing
   checks by matches "where the matcher's refusal is at least as helpful" and adds none inside; survey D Part 4 warned
   that adding engine checks beyond O-18 "reopens" it. The plan stays on the line, but a match of the whole entry may check
   more than O-18 allows; watch in V5.
3. **Pinned refusal words.** The refactor treats every refusal's exact wording as a reviewed design artifact (KAD 97;
   374 pinned sites, table-driven tests over hundreds of rows), with a specified shape (`<who>: ` prefix, parameter,
   "; got <given>", the fix named as a call; survey D C2) and the rule "**tests match the words before the first `;`**".
   The matcher generates multi-line messages and its plan says "a test of a refusal pins the **first line**". Ruling 8
   allows replacing reviewed messages "if better ones are available", so this is a migration cost, not a contradiction;
   but the two pinning conventions differ and the arc must pick one.
4. **The order of checks is specified and tested in the refactor** (container before kind, count before members,
   structural before packing; KAD 133, 100, 43). A generic matcher walks arguments in the order given; whether it
   reproduces those orders is not discussed.
5. **"The container is the form" / no guessing / `RaggedOrPacked`** (PP §1.1; KAD 92): the comment grammar has
   `ragged:`/`packed:` labels, but `match_shapes` has no alternatives, so a parametric function must read the form first
   and choose a pattern. Consistent in spirit; the mechanism is not stated in `PLAN.md` (open item 21).
6. **Comment rewrites at scale vs the K arc's scope rule** "No slice edits a signature only to change its annotation"
   (KAD 92). V3 rewrites comments, not annotations, in an arc of its own, so the rule does not bind; noted because the
   maintainer's memory note "Comments are content" asks that scripted comment edits be reviewed, which V3 plans.
7. **Who documents the arrows first.** The refactor's plan puts the arrows into P19's note `docs/sampling_variables.tex`
   and "Every diagram shows its arrows (9.5)" (survey H §3.4, P1P §8), while V7 "writes the arrow convention into
   `docs/`". `FOR_THE_REFACTOR.md` does not ask P19 to hold back on arrows as it does on the signature grammar. Overlap,
   not conflict; and `SAMPLE_VARIABLES.md` §7's contradiction (open item 8) should be fixed before either.
8. **The plain-T3 arrow convention.** Ruling 10 says none exists; survey H §3.4 cites the maintainer's base-point "gauge
   convention used unless otherwise stated" (TD 3134-3140, "I think so"); survey I §1.4 calls it "a lean, not a
   decision". Not adjudicated here.
9. **The `typ.Any` audit timing** (ruling 18) revises the maintainer's own 2026-11-25 instruction ("at the end of the arc
   ... once all planned K slices are done"); recorded in the refactor (KAD 146), so consistent now.
10. **P12's chosen contract** ("holding any vector of `Jp`'s shape as `Jp` gives `J^T` of that vector") is reversed by
    ruling 17; the refactor recorded the reversal (KAD 144-146, PACKING_PLAN §9). Consistent, pending the slice.

**Stale or inconsistent within the set.**

11. The memory index says the plan's branch is "not merged anywhere"; `git` shows `validator-plan` merged into
    `graded-messages` (`2200e159`, 2026-12-05 23:13 CT). The session's opening `git status` listed `dev/validator/` as
    untracked, so the merge appears to have happened during this consolidation session.
12. All counts and line numbers are at `b7f54141` or `k4-wip`; 79 commits since. `FOR_THE_REFACTOR.md` item 1's uniform
    line numbers have moved (open item 1); its "dead nested copies" finding is resolved (item 7).
13. Counting differences, reconciled: `PLAN.md` §2 says "54 mistakes", survey E replays 56 (B's grouped rows split);
    "about 470 need a person" = F's 741 HARD less the 271 length-only comments the grammar now accepts; "about sixteen
    functions" accept numpy broadcasting = G's 6 category-(iv) functions plus 10 with a secondary broadcasting argument
    (G's 11 rules). README says "nine reports"; there are ten `.md` files, `A_census_auto.md` being A's machine appendix.
14. **The ambient transposes.** The maintainer said they "require the ambient space Euclidean metric"; Claude's
    experiment found them covariant as maps into their declared `E*`, the metric entering only when the result is read
    as a tensor; `PLAN.md` §8.4 states Claude's version. No record that he accepted the refinement.
15. **Gauge correctness**: the brief asks how gauge correctness is checked automatically. The documents plan no new
    automatic gauge check: numerical gauge stays in frontend safe mode, and the static arrow lint deliberately excludes
    the gauge code until a "form rule" exists (§3.8). If the maintainer expects the matcher arc to deliver gauge checking,
    that expectation is not in the plan.
16. Scale vs proportion. V3 (~1,535 comments) and V5 (440 functions) are large; the maintainer's later process notes
    (memory "Proportion over rule-following"; `PROCESS_HANDOFF.md`, outside this set) warn against over-complication,
    while also naming the matcher as the intended cure for hand-written checking code. Flagged for the arc's design
    note, not judged.
17. Could not determine: whether the demo scripts still run against `HEAD`; whether K5 already refuses a ragged point to
    `ut3_apply`; whether K6's split dissolved the `taylor_to_derivatives` overloaded-type gap; the exact number of agents.
