# Scout 1: the signature-comment corpus, regenerated at HEAD 74f6bc35 (branch graded-messages)

Scripts (copies in this folder; the repo is untouched, `git status` clean):
- `tools/extract_signature_comments.py` -> `survey/signature_corpus.jsonl` (8,859 records, 5,832 with a comment).
  Change made: `OUT` now points into the scratch `survey/`; ROOT passed as argument. Walks `t3toolbox/` recursively, so the new folders needed no change.
- `prototype/lint_comments.py --write` (+ `lint_report.py`, `shapespec.py`) -> `survey/F_comment_lint.{md,jsonl}`. No code change at all: it reads `../survey/signature_corpus.jsonl` and writes `../survey/` relative to itself, so the scratch tree `scout1/{tools,prototype,survey}` mirrors `dev/validator/`. Runs in seconds.
  Caveat: the "(of 7,593)" in the header of the generated F_comment_lint.md is hard-coded text; the true corpus size is 8,859.
- Own small scripts: `an1.py` (per-area table), `an2.py`/`an3.py`/`an4.py` (notation regexes, old corpus vs new), `an5.py` (HARD buckets), `any.py`, `surf.py`, `ex.py` (verbatim examples).
- Old numbers come from the committed `dev/validator/survey/` (corpus and F_comment_lint.jsonl, read only), so old-vs-new regexes ran on both corpora.

## 1. Headline numbers (item 2)

| | old (b7f54141) | new (74f6bc35) |
|---|---|---|
| signature records in corpus | 7,593 | 8,859 |
| records with a comment ("signature comments") | 4,915 | 5,832 |
| comments with a shape contract ("pattern") | 2,151 | 2,828 |
| PARSES whole | 345 (16.0%) | 543 (19.2%) |
| FIXABLE by rule | 1,065 (49.5%) | 1,316 (46.5%) |
| parse after rewrites (sum) | 1,410 (65.6%) | 1,859 (65.7%) |
| HARD | 741 (34.4%) | 969 (34.3%) |
| of HARD: length-only (`len-only`) | 271 (12.6%) | 284 (10.0%) |
| of HARD: "need a person" (HARD minus len-only) | 470 (21.9%) | 685 (24.2%) |
| PROSE (no contract) | 2,764 | 3,004 |
| FIXABLE needing 2+ rules | 528 (49.6%) | 453 (34.4%) |

Percentages are of comments with a contract. Producer: `prototype/lint_comments.py` (Counter printed + F_comment_lint.md). "Need a person" uses the plan's own reading (HARD minus len-only; PLAN section 3.6 says "about 470").

## 2. Rewrite rules (PLAN section 3.6 and survey F; comments needing each rule)

| rule | old | new | note |
|---|---|---|---|
| note_sep (`;` before the prose) | 493 | 671 | |
| role_sep (colon after role) | 390 | 372 | |
| stack (`stack_shape`/`stack` -> `C`) | 319 | 261 | down |
| shape_eq_space (`shape = X`) | 128 | 41 | big drop |
| kind_alts | 107 | 96 | |
| struct_name (tuple-of-parts -> name) | 88 | 103 | |
| none_alt (`or None`) | 72 | 149 | doubled; 119 of them in reference |
| missing_elm_kw | 49 | 39 | 38 in reference |
| wildcard (`(..,r)`) | 48 | 44 | 34 in base, 10 algebra |
| dtype_eq | 30 | 30 | |
| or_packed | 15 | 2 | |
| K_axis_size | 12 | 12 | all algebra |
| broadcastable | 10 | 10 | |
| tag_comma | 8 | 8 | |
| struct_elm_shapes | 8 | 7 | |
| type_before_role | 6 | 11 | |
| trailing_punct | 3 | 3 | |
| ith_elm_shape | 3 | 3 | |
| len_hyphen, or_alt | 0 | 0 | unused |

HARD buckets (old -> new): prose-in-slot 171 -> 344; len-only 271 -> 284; struct-parts 75 -> 66; size-enum 36 -> 50; ith-element 16 -> 41; arg-union 40 -> 39; call 30 -> 30; map 14 -> 29; packed-prose 12 -> 28; prose-axes 20 -> 17; math-role 20 -> 17; group-alias 22 -> 13; dependent 5 -> 6; enum-value 7 -> 3; elm-no-len 2 -> 2.

## 3. Per area (producer `an1.py` on F_comment_lint.jsonl)

| area | records | commented | contract | PARSES | FIXABLE | HARD | of which len-only | of which person | PROSE |
|---|---|---|---|---|---|---|---|---|---|
| frontend `t3toolbox/*.py` | 2,920 | 1,326 | 730 | 219 | 250 | 261 | 84 | 177 | 596 |
| backend/base | 375 | 292 | 97 | 6 | 58 | 33 | 12 | 21 | 195 |
| backend/algebra | 2,162 | 1,754 | 970 | 91 | 511 | 368 | 150 | 218 | 784 |
| backend/sampling | 1,449 | 1,037 | 546 | 198 | 181 | 167 | 24 | 143 | 491 |
| backend/optimization | 1,130 | 720 | 71 | 9 | 33 | 29 | 7 | 22 | 649 |
| backend/reference | 823 | 703 | 414 | 20 | 283 | 111 | 7 | 104 | 289 |
| total | 8,859 | 5,832 | 2,828 | 543 | 1,316 | 969 | 284 | 685 | 3,004 |

(Old corpus split, frontend vs flat backend: 1,083 vs 3,832 commented records; new 1,326 vs 4,506.)
Where each rule lives now: `stack` 141 algebra, 114 frontend; `note_sep` 290 algebra, 152 frontend; `none_alt` and `kind_alts` and `missing_elm_kw` are almost all in reference (119, 83, 38); `wildcard` base/algebra only; sampling is the cleanest area (198 of 546 parse as written).
HARD buckets by area: prose-in-slot algebra 149, frontend 101, sampling 67; len-only algebra 150, frontend 84; struct-parts reference 41, sampling 17; arg-union reference only (39); map frontend 22 of 29; packed-prose sampling 27 of 28; ith-element frontend 25, sampling 11.

## 4. How the notation has moved (item 3; regex counts over comment text, old corpus vs new, `an2.py`/`an3.py`; counts are comments matching, crude but same regex both sides)

Stack groups:
| | old | new |
|---|---|---|
| comments with `stack_shape` | 301 | 317 (algebra 144, frontend 160, base 8, sampling 3, optimization 2) |
| comments with the bare group letter `C` | 951 | 1,390 (algebra 542, sampling 397, frontend 387) |
| `K` | 436 | 511 |
| `W` | 598 | 829 (reference 235, sampling 384) |
| `W+K+C`/`K+C`/`W+C`/`W+K` | 314 | 518 (sampling 240, frontend 201) |
| word `variation` | 78 | 0 |
`C` is now about 4x as common as `stack_shape` overall, and `stack_shape` survives mainly in algebra (144) and frontend (160, i.e. `tucker_tensor_train.py`). Sampling, optimization and reference use only the groups. Examples: `backend/algebra/fv_operations.py:102` `(D, U, L, R) frame data; len=d each, elm_shape=stack_shape+(...)`; `tucker_tensor_train.py:322` `len=d, elm_shape=stack_shape+(ni, Ni)`; vs `backend/sampling/apply.py:155` `X, (V, H), elm_shapes K+C+(nUi,Ni), K+C+(rLi,nDi,rR(i+1))`; `backend/sampling/apply.py:195` `False: W joins the stack, W+K+C`.

Boundary legs: the biggest change. Old: `r0`/`rd` in 8/7 comments. New: `r0` 253, `rd` 246, `rL0` 12, `rRd` 11, "leg" 64, "boundary" 42, `open`/`closed` 130 (reference 86). Three spellings:
- an open leg as a shape: `(r0,) or C+(r0,)` in 104 comments (algebra 54, frontend 46): `backend/algebra/fv_conversions.py:195` `shape=(r0,) or C+(r0,)`; `backend/algebra/fv_operations.py:243` `shape=(rL0,) or C+(rL0,)`.
- optional end axes in brackets, `[(r0,)]`, `[rL0]`, `[(rd,)]`: 89 comments (frontend 38, sampling 36, reference 10, algebra 5), zero in the old corpus: `backend/sampling/apply.py:161` `Jp: P, shape=F+W+K+C+[(r0,)]+[(rd,)]`; `backend/algebra/tv_operations.py:67` `shape=K+C+[rL0]+(N0,...,N(d-1))+[rRd]`; `backend/algebra/t3_conversions.py:31` `shape=stack_shape+[(r0,)]+(N0,...,N(d-1))+[(rd,)]; a bracketed leg is present when open`.
- prose: `backend/algebra/tt_operations.py:57` `the closing vector, shape=C+(r,); None if the leg is open`; `backend/reference/sampling_definitions.py:270` `the vector closing bond d: (rd,) or W+(rd,); None if open`.
The draft grammar has `[GROUP]` (an optional group) but no `[(r0,)]` (an optional tuple or axis): 88 comments with a bracketed leg `[(r0,)]`/`[rL0]` are HARD (prose-in-slot 74, packed-prose 6, size-enum 5, ith-element 2, dependent 1) for exactly that reason (error "cannot read the term '[(r0,)]'"), the largest single new gap. Boundary-size-1 as a fixed fact is rare (5 comments say "boundary ... 1").

New classes and tuples (comments matching; old -> new): `(D, U, L, R)`/down-up-left-right 100 -> 105 (still mostly algebra 36, reference 33, sampling 21); `(V, H)` 54 -> 119 (algebra 54, reference 39, frontend 15); `(Vc, Hc)` 5 -> 61 (reference 39, optimization 11, frontend 7); "cotangent" 0 -> 3 (frontend `fitting.py:969` `T* coordinates -> a cotangent at frame (corewise: at the point)`); "corewise" 26 -> 41 (optimization 16, frontend 13); "mask(s)" 167 -> 212; "supercore" 152 -> 182 (algebra 121); leading `(d,)` axis 326 -> 351; "packed" 70 -> 64. Verbatim: `backend/algebra/ufv_masking.py:42` `a point's (tucker, tt) masks, (d,)+C+(n,), (d+1,)+C+(r,); HOST bool`; `uniform_tangent_vectors.py:92` `supercores, each (d,)+stack+core, the padding zeroed`; `backend/algebra/fv_conversions.py:34` `(D, U, L, R) = (B, G, G, G); the raw cores ARE the frame`; `backend/optimization/geometry.py:182` `(Vc, Hc): the point's centers at the frame`; `backend/optimization/geometry.py:235` `a frame or a corewise point, any of the four forms`. Cotangent comments are nearly absent; tangent/frame comments name the tuple, not a type.

Algebraic-type prefixes (`P`, `V_i`, `X*`, `Y`, `P⊗V_i*`, `P_in_i`, `E`, `ℝ`, `index^d`; strict heuristic: atom at the start of a comment or with `⊗`/`*`; `an4.py`): old 332 comments -> new 317. By area now: sampling 210, frontend 96, optimization 11, algebra 0, base 0, reference 0. 86 have `⊗`, 128 have a `*`. Roughly: `X*` 42, `Y` 17, `P⊗V_i*` 12. Examples: `backend/sampling/probing.py:148` `P*⊗V_i, len=d, elm_shape=F+W+[K]+C+[(r0,)]+(Ni,)+[(rd,)]`; `backend/sampling/apply.py:307` `TT-core blocks:     X*, len=d, elm_shape=[W]+[K]+C+(ri,nDi,rR(i+1))`; `tucker_tensor_train.py:4234` `X*, stack [W]+[K]+C`. (A looser regex finds 424 comments with such tokens; the strict figure is what I would quote.) Algebra and reference carry no type prefixes at all: the typing is a sampling/frontend phenomenon.

Forms with no slot, ten most common (HARD buckets, comments, with the lint's own text in `survey/F_comment_lint.md`):
1. prose-in-slot 344: includes a type tag and `[(r0,)]` legs; e.g. `backend/algebra/ut3_operations.py:134` `(dB_sc, dG_sc): (d,)+K+C+(n, N), (d,)+K+C+(r, n, r)`; `tangent_vectors.py`-style `P*⊗V_i, len=d, elm_shape=F+W+[K]+C+[(r0,)]+(Ni,)+[(rd,)]` (frontend `tucker_tensor_train.py:3979`).
2. len-only 284: `tucker_tensor_train.py:1827` `len=d+1`; `backend/algebra/t3_svd.py:701` `TT singular values, len=d+1`.
3. struct-parts 66: `backend/sampling/entries.py:265` `X, (B_dot, G_dot), the shapes of B, G with K+C`.
4. size-enum 50: `tangent_vectors.py:530` `(N0,...,N(d-1))`.
5. ith-element 41 (was 16): `tangent_vectors.py:1221` `H: len=d, elm_shape=K+C+(rL[i], nD[i], rR[i+1])`.
6. arg-union 39 (reference only): `ww (...) | index (entries)`.
7. call 30: `min(F_in_i,F)`-style arithmetic.
8. map 29 (was 14; frontend 22): `->: shape...`.
9. packed-prose 28 (was 12; sampling 27).
10. prose-axes 17 / math-role 17 (tie).
Grown most: prose-in-slot (+173), ith-element (+25), map (+15), packed-prose (+16), size-enum (+14). Bracketed legs account for 88 of the HARD comments (74 of them in prose-in-slot, i.e. about a fifth of that bucket's 344).

## 5. `typ.Any` (item 4; `any.py`)

- Plain grep of `typ.Any` lines in `t3toolbox/`: 468 (234 in `backend/reference/sampling_definitions.py`, 234 elsewhere). The plan's 268 outside reference is now 234. AST-based count of annotation lines (params and returns): 438 (234 reference + 204 outside; 449 annotations, 269 of them bare `typ.Any`).
- Only 21 files carry any, not "30 or so". By file (grep lines): reference/sampling_definitions 234; optimization/optimizers 108; sampling/sampling_variables 34; optimization/fitting 13; optimizers.py (frontend) 15; sampling/jets 11; sampling/packing 9; optimization/geometry 7; sampling/data_preparation 7; algebra/uniform_padded_frames 6; fitting.py 6; sampling_steps 4; algebra/padded_frames 3; uniform_fitting 2; base/common 2; one each in the 6 remaining.
- By area (annotation lines): reference 234, optimization 107, sampling 66, frontend 20, algebra 9, base 2.
- What they are: reference `sample` (42; the sample data, an input-jets tuple or entry index depending on kind, sampling_definitions.py:276), `y`, `block_weight`, `full_weight`, `w_tilde` (38 each, `Optional[Any]`: the data array or weights); optimizers `geom` (15, "a Geometry, aux_data must hash by value", optimizers.py:366), `batch` (15, "opaque to the optimizers"), `oracle` (13), `regularizer` (7), `options` Dict[str, Any]; sampling_variables `value` (8; an array or tuple of arrays or jets, by variable), `->` (9), `dtype`; fitting/jets/packing `value` (a tree of arrays; ragged or packed); geometry/padded_frames `hint`, `aux` ("opaque: handed to `project` unread"). So: duck-typed objects (geometry, oracle, regularizer, batch) in optimization; array-or-tuple-of-arrays in sampling and reference; opaque pass-through in geometry. Algebra and base barely use it.

## 6. Public backend surface (item 5; `surf.py`)

Counted from each module's `__all__` (all 48 modules have one; `sampling_steps` has an empty one, its 4 `Any` lines are private). "Array argument": a function in `__all__` having a parameter whose annotation mentions `NDArray`/`ndarray`/`Array` (strict; understates modules typed with `typ.Any` or plain `typ.Tuple`, such as geometry and optimizers).

| folder | modules | names in `__all__` | functions | classes | other | funcs with array arg | public top-level defs (cross-check) |
|---|---|---|---|---|---|---|---|
| base | 4 | 74 | 59 | 5 | 10 | 37 | 64 |
| algebra | 27 | 295 | 288 | 2 | 5 | 199 | 292 |
| sampling | 10 | 92 | 91 | 1 | 0 | 85 | 136 |
| optimization | 6 | 35 | 16 | 15 | 4 | 3 | 32 |
| reference | 1 | 38 | 38 | 0 | 0 | 38 | 38 |
| total | 48 | 534 | 492 | 23 | 19 | 362 | 562 |

Plan: 440 public, at least 337 with arrays. Now 534 names (492 functions) and 362 functions with array args under the strict rule. Sampling has 44 public defs not in `__all__`. The count includes the reference module (38), which the plan's flat layout would have included too if it was in `__all__`; I cannot tell.

## 7. Column baseline (item 6)

`tools/check_signature_columns.py` takes files, not a directory (running it on `t3toolbox` raises IsADirectoryError). Run over all 64 `.py` files under `t3toolbox/` (`find`): 420 findings in 144 distinct (file, function) signatures: 220 "annotation starts in column X, the others in Y" and 200 "comment starts in column X, its block in Y". By area (signatures): algebra 73, frontend 34, base 20, optimization 12, sampling 5, reference 0. Output: `cols.txt`. It inspects only multi-line signatures; the library has 2,068 defs.

## 8. Wrong assumptions and surprises

- "30 or so files with the most `typ.Any`": only 21 files have any; the first 4 hold 90%.
- `check_signature_columns.py` does not accept a directory.
- The lint's header "of 7,593" is stale text in the generator; the corpus is 8,859.
- Counts are comments (a comment counted once per rule), as in the plan.
- The three counts that need the closest look for the design: the bracketed optional leg `[(r0,)]` (new, 89 comments, no slot in the draft), `ith-element` (doubled), and `prose-in-slot` (doubled, partly the same bracketed-leg cause).
- Not measured: how many `[(r0,)]`-style comments are in docstrings (not signatures), and `.py` files outside `t3toolbox/`.
