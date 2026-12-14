# A. The shape-comment language as written today: corpus + census

Generated 2026-12-03 from the working tree as it stood (branch `k4-wip`, with uncommitted changes) by
`dev/validator/tools/extract_signature_comments.py` (AST + tokenize), `dev/validator/tools/census.py`
(regex classifiers + a rough shape-expression parser) and `dev/validator/tools/extract_contract_strings.py`.
Raw data: `survey/signature_corpus.jsonl` (one record per param / return line / commented dataclass field),
`survey/contract_strings.txt`, `survey/extraction_totals.txt`. Re-run the three scripts to regenerate; the
tables below between "(a)", "(b)", "(c-auto)", "(d)", "(f)" are pasted from `survey/A_census_auto.md`.
"Shape comment" always means the trailing `#` comment on a signature line (or its continuation lines);
the corpus covers all 60 `.py` files under `t3toolbox/` (frontend + backend), nested functions included.

## Headline numbers

- 1,885 functions/methods (92 nested); 5,406 parameters of which 3,311 (61%) carry a trailing comment; 1,943 return records of which 1,360 carry a comment; 244 dataclass/NamedTuple fields with comments.
- Of the 4,915 comments, **1,562 (32%) contain a recognisable shape expression**; 270 more are `len=` only; the rest are role/prose, enumerations, constraints or tags.
- **919 parameters are `NDArray`-typed; 477 (52%) have a shape comment, 442 (48%) do not** (204 with no comment at all, 238 with a prose/role comment that states no shape). Worst: `backend/sampling_steps.py` (110 of 175), `backend/t3_linalg.py` (36 of 37), `backend/jets.py` (29 of 53).
- The documented "canonical" form `len=d, elm_shape=...` is **323 comments (~21% of the shape-bearing ones)**; `shape=` 480; a bare expression with no keyword 738 (the largest single form).
- Parse rate (rough tokenizer): whole comment clean 22%; shape expression itself machine-readable 91-99% (section d).
- Of 1,885 functions: 484 have NDArray params; of these 221 are fully shape-commented, 55 partly, 208 not at all.

## (a) Counts by comment form

Corpus: `survey/signature_corpus.jsonl` (self/cls excluded). Each comment gets ONE primary form (first match in the order listed) plus orthogonal feature flags.

| primary form | param | return | field | all |
|---|---|---|---|---|
| len+elm_shape | 142 | 126 | 55 | 323 |
| elm_shape (no len) | 5 | 7 | 2 | 14 |
| shape= | 159 | 300 | 21 | 480 |
| bare shape expr (no keyword) | 529 | 188 | 21 | 738 |
| len= only | 217 | 45 | 8 | 270 |
| enumeration | 92 | 6 | 12 | 110 |
| numeric constraint | 57 | 5 | 4 | 66 |
| tag only | 38 | 14 | 11 | 63 |
| prose only | 1956 | 669 | 110 | 2735 |
| none | 1499 | 583 | 0 | 2082 |
| **total** | 4694 | 1943 | 244 | 6881 |

Notes: "none" for a `field` is not counted (fields are only emitted when they carry a comment). "return" records are one per commented return line plus one empty record for an uncommented annotated return.


Orthogonal feature flags (a comment can carry several; counted over all commented records):

| feature | param | return | field | all |
|---|---|---|---|---|
| algebraic-type prefix / symbols (`P*⊗V_i,` `X*` `ℝ` ...) | 176 | 57 | 0 | 233 |
| role-name prefix (`mus.` `z:` `left.`) -- regex; includes some false positives like "True: ..." | 302 | 275 | 17 | 594 |
| dtype/placement tag (`HOST`, `static`, `dtype=`, `bool`) | 155 | 71 | 26 | 252 |
| enumeration / alternatives with `\|` | 133 | 22 | 12 | 167 |
| numeric/ordering constraint (`1 <= .. <=`, `>= `) | 63 | 6 | 7 | 76 |
| `stack_shape = ...` style (shape stated as an equation) | 8 | 0 | 0 | 8 |

Selected micro-forms (all kinds):

| micro-form | comments |
|---|---|
| `len=` followed by `, elm_shape=` (comma form) | 314 |
| `len=` followed by `. elm_shape=` (period form) | 0 |
| `len=...  elm_shape` with only a space | 0 |
| `shape =` (spaces around =) | 124 |
| `shape=` (no spaces) | 356 |
| `elm_shapes` (plural, a list of per-element shapes) | 45 |
| `ith elm_shape` / `[i]. shape=` | 31 |
| `; None ...` / `None =` null convention | 455 |
| leading dtype `HOST int,` / `HOST bool,` before the shape | 81 |
| trailing tag `HOST bool, static` | 13 |
| trailing `static` | 87 |
| `dtype=` form | 22 |
| unicode math (⊗ ⊕ ℝ ⟨ ᵀ ρ ω) | 182 |

### NDArray-typed parameters with no shape comment

NDArray-annotated params (annotation contains `NDArray`, incl. `Sequence[NDArray]`, `Tuple[NDArray,...]`, `Union`): **919**. With a shape-bearing comment: **477** (51.9%). With NO shape comment: **442** (48.1%), of which NO comment at all: **204**, a comment that carries no shape (role/prose/len-only): **238**.

Excluding private (`_name`) functions: 339 of 642 NDArray params lack a shape comment.

| file | NDArray params w/o shape comment | NDArray params |
|---|---|---|
| backend/sampling_steps.py | 110 | 175 |
| backend/t3_linalg.py | 36 | 37 |
| backend/jets.py | 29 | 53 |
| backend/fv_operations.py | 21 | 34 |
| backend/tv_operations.py | 19 | 21 |
| backend/sharing.py | 17 | 25 |
| backend/uniform_padded_frames.py | 17 | 75 |
| backend/t3_operations.py | 15 | 18 |
| backend/fitting.py | 13 | 14 |
| backend/t3_orthogonalization.py | 12 | 14 |
| backend/common.py | 11 | 12 |
| backend/sampling_variables.py | 11 | 18 |
| backend/ufv_operations.py | 10 | 14 |
| backend/ut3_svd.py | 10 | 16 |
| backend/optimizer_display.py | 9 | 10 |

What the shape-less NDArray params look like (first-word of comment, or "(none)"):

Top uncommented names: `index` x22, `x` x21, `frame` x20, `data` x13, `variations` x9, `block_weight` x6, `weights` x6, `tt_cores` x6, `z` x5, `f` x4, `sample` x4, `mu_PWCa` x4, `nu_PWCb` x4, `frame_data` x4, `variations_data` x4



## (b) Vocabulary actually used inside shape expressions

Extracted with the rough parser in `census.py` from every shape expression (after `elm_shape=` / `shape=` / `stack_shape =`, or a bare expression): 1563 expressions, 1547 parse. Top-level identifiers are "group" symbols (zero or more axes); identifiers inside `( ... )` tuples are single-axis symbols.

### Group symbols (top level of `+` concatenation)

| symbol | count |
|---|---|
| C | 729 |
| W | 439 |
| F | 307 |
| stack_shape | 237 |
| K | 210 |
| i | 122 |
| [K] | 104 |
| F_in_i | 99 |
| stack | 58 |
| [W] | 49 |
| F_in | 25 |
| X | 19 |
| M | 17 |
| d | 16 |
| frame | 11 |
| variation | 10 |
| a | 9 |
| lead | 8 |
| P | 7 |
| G | 5 |
| j | 4 |
| int | 4 |
| n | 3 |
| core | 3 |
| K_new | 3 |
| sizes | 2 |
| broadcastable | 2 |
| m | 2 |
| widths | 2 |
| shape | 2 |
| stack_i | 2 |
| N | 2 |
| common | 2 |
| t | 2 |
| ranks | 1 |
| box | 1 |
| s | 1 |
| relative | 1 |
| p | 1 |
| q | 1 |
| e | 1 |
| stacks | 1 |
| source_tail | 1 |
| target_tail | 1 |
| w | 1 |

Symbols appearing once or twice are mostly prose words caught by the bare-expression parser (`broadcastable`, `common`, `relative` ...).


### Single-axis symbols (inside tuples)

| symbol | count |
|---|---|
| d | 329 |
| Ni | 302 |
| n | 127 |
| N | 100 |
| ni | 89 |
| nDi | 81 |
| r | 71 |
| rLi | 66 |
| 1 | 65 |
| rR(..) | 48 |
| nUi | 38 |
| ri | 34 |
| r(..) | 31 |
| rL | 31 |
| m | 31 |
| rR | 29 |
| nD | 24 |
| k | 22 |
| rb | 20 |
| ra | 19 |
| N0 | 17 |
| N(..) | 16 |
| nU | 16 |
| M | 16 |
| nj | 16 |
| na | 14 |
| rL(..) | 13 |
| size | 12 |
| nx | 12 |
| a | 12 |
| k1 | 12 |
| rAi | 12 |
| Kb | 12 |
| rBi | 11 |
| rRi | 10 |
| 0 | 10 |
| rA(..) | 10 |
| rT | 10 |
| rT1 | 10 |
| K | 9 |
| s | 9 |
| q | 9 |
| rB(..) | 9 |
| core | 8 |
| rows | 8 |
| Ka | 8 |
| length | 7 |
| w | 7 |
| R | 6 |
| max_passes | 6 |
| min(..) | 6 |
| z | 6 |
| C | 6 |
| slots | 6 |
| nT | 6 |
| nT1 | 6 |
| tucker | 6 |
| tt | 6 |
| xi | 5 |
| kf | 5 |
| new_ni | 5 |
| width | 5 |
| a1 | 4 |
| cols | 4 |
| nb | 4 |
| b | 4 |
| n_g | 4 |
| rZi | 4 |
| rZ(..) | 4 |
| bi | 3 |
| b(..) | 3 |
| kU | 3 |
| kR(..) | 3 |
| r_i | 3 |
| n0 | 3 |
| L | 3 |
| canonical_rank | 3 |
| cr | 3 |
| nZi | 3 |
| n2 | 3 |
| len | 3 |
| wa | 3 |
| wb | 3 |
| K1 | 3 |
| a0 | 2 |
| b0 | 2 |
| b1 | 2 |
| nk | 2 |
| p | 2 |
| ak | 2 |

(`rR(..)`, `r(..)`, `N(..)` etc. are the offset forms `rR(i+1)`, `r(i+1)`, `N(d-1)`; the argument is `i+1`, `d-1`.)


### Syntax / operators

| construct | count |
|---|---|
| tuple1 | 889 |
| (a,) | 861 |
| tuple2 | 257 |
| tuple3+ | 235 |
| op+ | 185 |
| call | 162 |
| [G] | 153 |
| ... | 89 |
| op- | 17 |
| op* | 5 |
| () | 4 |
| .-wild | 2 |

Legend: `tupleN` = parenthesised axis tuple with N elements; `(a,)` = trailing-comma singleton such as `(Ni,)`; `[G]` = optional group `[K]`, `[W]`; `call` = function-call or offset form `rL(i+1)`, `min(F_in_i, F)`; `op+/-/*` = arithmetic inside a tuple/call.


### Length expressions (`len=...`)

| len expression | count |
|---|---|
| d | 528 |
| d+1 | 72 |
| d group labels | 20 |
| d+1) | 9 |
| m | 5 |
| num_inputs | 4 |
| num_outputs | 4 |
| d each | 3 |
| d-1 | 3 |
| members | 3 |
| d or HOST int (d | 3 |
| d+1 or HOST int (d+1 | 3 |
| d) | 2 |
| k | 2 |
| d (or packed) | 2 |
| d (or a mode-leading array) | 2 |
| num stacking levels | 2 |
| length | 2 |
| scan_length | 1 |
| map_length | 1 |
| m >= 1 | 1 |
| lens.P | 1 |
| m: one length per jet variable (numbers or 0-d arrays | 1 |
| m): slot k of the input jets and of y times length_1**k_1 .. | 1 |
| d (read mode by mode) or packed (read whole) | 1 |

### dtype / placement tags (word-level counts, all comments)

| token | count |
|---|---|
| bool | 159 |
| HOST | 111 |
| int | 107 |
| static | 87 |
| dtype=int | 14 |
| float | 11 |
| dtype=bool | 8 |

### The 40 most common whole shape expressions (as written)

| expression | count |
|---|---|
| `stack_shape` | 100 |
| `F_in_i+W+(Ni,)` | 89 |
| `(d,)+F` | 65 |
| `F+W+(Ni,)` | 49 |
| `C` | 43 |
| `K + C` | 41 |
| `K+C` | 29 |
| `W+K+C` | 27 |
| `F+W+C+(Ni,)` | 18 |
| `(d,)+W` | 18 |
| `W+C` | 16 |
| `(d,)+C` | 15 |
| `F+W+[K]+C` | 14 |
| `(d,)+F_in+W+(N,)` | 13 |
| `F+W+C` | 12 |
| `F+W+[K]+C+(Ni,)` | 12 |
| `frame` | 11 |
| `(d+1,)+C` | 10 |
| `variation` | 10 |
| `(d+1,)+stack` | 10 |
| `W+[K]+C` | 9 |
| `(d,)+K+C+(...)` | 9 |
| `F+W+K+C` | 8 |
| `F+W+K+C+(Ni,)` | 8 |
| `M+(Ni,)` | 8 |
| `F+W+(rLi,)` | 8 |
| `F+W+[K]+C+(rb,)` | 8 |
| `stack_shape+(r,r)` | 8 |
| `W+(Ni,)` | 7 |
| `(Ni,)` | 7 |
| `W` | 7 |
| `(d,)+stack+(n,)` | 7 |
| `stack_shape+(rLi,ni,rR(i+1))` | 7 |
| `K+C+(nUi,Ni)` | 6 |
| `F` | 6 |
| `(max_passes,)+C` | 6 |
| `C+(n, m)` | 6 |
| `(d+1,) + stack_shape` | 6 |
| `(nDi,Ni)` | 6 |
| `(rLi,nDi,rL(i+1))` | 6 |


## (c) Variants and inconsistencies

| variant | comments | examples (file:line  comment) |
|---|---|---|
| stack as `stack_shape` | 272 | backend/apply.py:76 `canonical (CP) factors: E*, len=d, ith elm_shape=stack_shape`; backend/common.py:807 `HOST int, any shape (e.g. (d,)+stack_shape, or a plain int t`; backend/entries.py:101 `canonical (CP) factors: E*, len=d, ith elm_shape=stack_shape` |
| stack as `C` (group letter) | 742 | backend/apply.py:39 `the point: X, (tucker_cores, tt_cores), elm_shapes C+(nDi,Ni`; backend/apply.py:43 `z: P, shape=F+W+C`; backend/apply.py:74 `ℝ, shape=W+C` |
| stack as prose "stack" / "leading stack" | 351 | backend/apply.py:178 `False: W joins the stack, W+K+C`; backend/apply.py:274 `False: W joins the stack, W+K+C`; backend/apply.py:325 `False: W joins the stack, W+K+C` |
| stack as `...` ellipsis | 54 | backend/fitting.py:511 `packed: (d,)+...+(N,)`; backend/jets.py:397 `probe: len=d, or packed (d,)+F+...+(N,)`; backend/linalg.py:90 `shape=(...,N,M)` |
| stack as `lead` | 12 | backend/optimizer_display.py:134 `lead + column axes`; backend/optimizer_display.py:139 `the row label's format (lead 1)`; backend/packing.py:205 `len=d, elm_shape=F_in_i+lead+(Ni,); lead agrees across the m` |
| stack as `K+C` / `W+K+C` product written literally | 211 | backend/apply.py:142 `X, (V, H), elm_shapes K+C+(nUi,Ni), K+C+(rLi,nDi,rR(i+1))`; backend/apply.py:145 `Jp: P, shape=F+W+K+C`; backend/apply.py:178 `False: W joins the stack, W+K+C` |
| optional group `[K]`/`[W]` | 129 | backend/apply.py:176 `P*, shape=F+W+[K]+C`; backend/apply.py:180 `V blocks: X*, len=d, elm_shape=[W]+[K]+C+(nUi,Ni)`; backend/apply.py:181 `H blocks: X*, len=d, elm_shape=[W]+[K]+C+(rLi,nDi,rR(i+1))` |
| jet box `F` | 432 | backend/apply.py:42 `the jet shape; F=tuple(n+1 for n in order)`; backend/apply.py:43 `z: P, shape=F+W+C`; backend/apply.py:144 `the jet shape; F=tuple(n+1 for n in order)` |
| jet box `F_in_i` / `F_in` | 130 | backend/apply.py:41 `input jets: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,)`; backend/apply.py:143 `input jets: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,)`; backend/apply.py:175 `input jets: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,)` |
| P as jet group | 51 | backend/apply.py:43 `z: P, shape=F+W+C`; backend/apply.py:145 `Jp: P, shape=F+W+K+C`; backend/apply.py:227 `J x_dot: P, shape=F+W+K+C` |
| mode index written `i` in name (`Ni`, `nDi`) | 537 | backend/apply.py:39 `the point: X, (tucker_cores, tt_cores), elm_shapes C+(nDi,Ni`; backend/apply.py:41 `input jets: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,)`; backend/apply.py:73 `apply vectors: V_i, len=d, elm_shape=W+(Ni,)` |
| mode index written `_i` (`r_i`, `n_i`, `M_j`) | 22 | backend/data_preparation.py:651 `the mode sizes N_i, len=d`; backend/fitting.py:421 `a manifold frame or a corewise point: its layout, its N_i an`; backend/fitting.py:512 `the real N_i` |
| mode index `[i]` subscript on array name | 112 | backend/data_preparation.py:396 `len=d, elm_shape=(Ni,): coordinate j of mode i times scales[`; backend/data_preparation.py:400 `y: Y*; for probe, mode i's data divided by scales[i]; for ap`; backend/data_preparation.py:503 `tucker_cores, same shapes: column j of core i times scales[i` |
| offset `(i+1)` written `r(i+1)` | 167 | backend/apply.py:39 `the point: X, (tucker_cores, tt_cores), elm_shapes C+(nDi,Ni`; backend/apply.py:142 `X, (V, H), elm_shapes K+C+(nUi,Ni), K+C+(rLi,nDi,rR(i+1))`; backend/apply.py:181 `H blocks: X*, len=d, elm_shape=[W]+[K]+C+(rLi,nDi,rR(i+1))` |
| offset written `r_{i+1}` / `ri+1` / `i1` | 0 |  |
| `d` leading stacked axis `(d,)+...` | 364 | backend/common.py:807 `HOST int, any shape (e.g. (d,)+stack_shape, or a plain int t`; backend/data_preparation.py:134 `ℝ per block, the block shape: probe (d,)+F; apply F; entries`; backend/data_preparation.py:200 `ℝ per block, from data_block_norms: probe (d,)+F; apply F; e` |
| dots as wildcard axes `(.., r)` / `(...,N,M)` / `(., xi, .)` | 119 | backend/apply.py:379 `the jet shape (n_1, ..., n_m); F = (n_1 + 1, ...)`; backend/common.py:733 `a tuple/list tree of arrays and static structure (a frame's `; backend/contractions.py:90 `a numpy 'optimize=' path: ('einsum_path', (i,j), ...) -- all` |
| prose "scalar unstacked" / "0-d when unstacked" | 100 | backend/common.py:351 `state -> 0-d bool (eager) / traced bool (jit): loop while Tr`; backend/data_preparation.py:255 `len=m: one length per jet variable (numbers or 0-d arrays, m`; backend/data_preparation.py:284 `a number or a 0-d array, or one per jet variable (len=m): sl` |
| prose "any layout"/"any shape"/"anything" | 2 | backend/common.py:807 `HOST int, any shape (e.g. (d,)+stack_shape, or a plain int t`; backend/uniform_padded_frames.py:721 `any layout and mask pattern` |
| `HOST` tag before shape vs after | 67 | backend/common.py:781 `HOST bool, static -- the uniform structure masks (must NOT b`; backend/common.py:807 `HOST int, any shape (e.g. (d,)+stack_shape, or a plain int t`; backend/common.py:809 `HOST bool, static, shape = ranks.shape + (pad,)` |
| Unicode in comments (⊗ ℝ ᵀ ⟨ ...) | 159 | backend/apply.py:41 `input jets: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,)`; backend/apply.py:74 `ℝ, shape=W+C`; backend/apply.py:143 `input jets: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,)` |

### Cross-argument statements written as prose

257 comments contain a cross-reference phrase (regex `same as|of the type of|in r's form|agree|match|exactly|broadcast|...`). First 40 distinct:

- backend/contractions.py:645 `->`  -- `the len_<G> keywords of `contract`, for exactly the groups the string names`
- backend/data_preparation.py:400 `->`  -- `y: Y*; for probe, mode i's data divided by scales[i]; for apply, as given`
- backend/data_preparation.py:504 `->`  -- `tt_cores, as given`
- backend/data_preparation.py:576 `->`  -- `tt_supercore, as given`
- backend/data_preparation.py:577 `->`  -- `shape, as given`
- backend/data_preparation.py:578 `->`  -- `masks, as given`
- backend/fitting.py:198 `r`  -- `Y*, of the type of z (no K), on this batch's samples`
- backend/fitting.py:199 `->`  -- `M r: Y, gamma * block_weight**2 * full_weight**2 * r, in r's form`
- backend/fitting.py:548 `value`  -- `y or the full weight, of the type of z: probe a tuple or a list of d arrays (ragged), or one packed array; else one array; None`
- backend/fv_operations.py:1002 `->`  -- `True iff shape-consistent`
- backend/geometry.py:667 `->`  -- `the masks, broadcast (constant) over K -- themselves when K = ()`
- backend/jets.py:222 `order`  -- `the jet shape as given`
- backend/jets.py:275 `jets`  -- `of the type of z: probe one array F+X per mode; apply F+X; entries X`
- backend/jets.py:279 `->`  -- `of the type of z, same shapes (probe: a tuple)`
- backend/jets.py:399 `full_weight`  -- `in r's form, or None`
- backend/jets.py:504 `->`  -- `y in Taylor coordinates, in y's form`
- backend/jets.py:552 `block_weight`  -- `shape=(d,)+F exactly; None = ones`
- backend/jets.py:659 `block_weight`  -- `shape=F exactly; None = ones`
- backend/jets.py:922 `full_weight`  -- `in r's form and rank: the mode, F and the edge exact, each other axis 1 or r's size; None = ones`
- backend/jets.py:926 `->`  -- `M r: Y, in r's form`
- backend/jets.py:1072 `block_weight`  -- `shape=() exactly (a number); None = 1`
- backend/linalg.py:568 `row_mask`  -- `bool, shape=broadcastable to (...,N); True = REAL row, False = padded`
- backend/linalg.py:569 `col_mask`  -- `bool, shape=broadcastable to (...,M); True = REAL column, False = padded`
- backend/linalg.py:572 `->`  -- `ss, shape=(...,K);   ss[q:] == 0 exactly`
- backend/linalg.py:728 `eps`  -- `damping, shape=C (broadcast over k); None -> exact clipped 1/s`
- backend/linalg.py:730 `rcond`  -- `relative clip vs s[..., :1]: a scalar, or broadcastable to C+(1,); None -> dtype eps * k`
- backend/linalg.py:786 `rcond`  -- `relative clip: a scalar, or broadcastable to C+(1,); None -> dtype eps * max(m, n)`
- backend/linalg.py:1005 `pinned_mask`  -- `HOST bool, static, broadcastable to C+(s,): True = a real pinned column`
- backend/linalg.py:1007 `seed_mask`  -- `HOST bool, static, broadcastable to C+(m,): True = complete this seed (per-element counts)`
- backend/linalg.py:1008 `row_mask`  -- `HOST bool, static, broadcastable to C+(n,): True = a real row`
- backend/optimizer_display.py:553 `val_batch`  -- `optional validation batch, laid out like batch -> a train|val table`
- backend/optimizers.py:384 `p`  -- `J Π p: Y*, of the type of z with K (the oracle's optional Jp)`
- backend/optimizers.py:526 `geom`  -- `as local_model`
- backend/optimizers.py:1052 `x0`  -- `as padded_start`
- backend/optimizers.py:1926 `switch_cg_forcing_power`  -- `None = _SWITCH_CG_FORCING_POWER; unchecked, as cg_forcing_power`
- backend/packing.py:196 `n`  -- `an integer as given`
- backend/packing.py:205 `vectors`  -- `len=d, elm_shape=F_in_i+lead+(Ni,); lead agrees across the modes`
- backend/packing.py:612 `sample`  -- `as given`
- backend/packing.py:632 `value`  -- `y or the full weight, as given`
- backend/ranks.py:529 `cap_tucker_ranks`  -- `min(current, max) Tucker ranks, same form as tucker_ranks`


### (c-prose) Reading the variant counters: the same concept, several spellings

All counts are over comments (params + returns + fields) from `signature_corpus.jsonl`; examples are file:line, relative to `t3toolbox/`.

1. **Core/frame stack: `C` vs `stack_shape` vs `stack` vs `...` vs `lead`.** `C+` appears in 742 comments, `stack_shape` in 272, the bare word "stack" in 351 (often prose, "the stack"), `(...,` ellipsis in 54, `lead` in 12. They name one concept (the C block, `stack_shape`). Mixed in one file: `backend/fv_operations.py:97` `elm_shape=stack_shape+(...)` vs `backend/fv_operations.py:785` `elm_shape=C+(rL(i+1), rR(i+1))`; `backend/ut3_constructors.py:68` `(d,)+stack array`; `backend/packing.py:205` `elm_shape=F_in_i+lead+(Ni,); lead agrees across the modes...` (here `lead` plays W+K+C collectively, a fifth spelling). The older core files (`tt_operations.py`, `sharing.py`, `frame_variations_format.py`) use `stack_shape`; the sampling files use `C`/`W`/`K` almost exclusively.
2. **`stack_shape + (` with and without spaces:** 120 vs 101 (`backend/sharing.py:193` `stack_shape+(ni, Ni)`; `backend/ranks.py:72` `(d+1,) + stack_shape`). Internal separators inside tuples are `(rLi,nDi,r(i+1))` (no space, sampling files) vs `(ri, ni, r(i+1))` (space, older files).
3. **`shape=` vs `shape =` vs none:** 356 `shape=`, 124 `shape =`, plus 738 bare expressions with no keyword (`# (d,)+C+(rL, nD, rR)`, `# C+(Ka, nT)`). `elm_shape=` is the per-element keyword (323 with `len=` before it, 14 without). Variations: `elm_shapes` (plural, a LIST of per-element shapes, 45: `backend/apply.py:39`), `ith elm_shape` (`backend/apply.py:76`, `backend/ut3_operations.py:140`), and the subscript form `w_tilde[i]. probe F+W+(Ni,)` (`backend/sampling_definitions.py:1051`).
4. **Separators between `len=` and `elm_shape=`:** comma (314) is dominant; the period form the docs warn against (`len=d. elm_shape=`) occurs 0 times literally, but `len=d. D_xo D_yo = I_xy, Di.shape = ...` (`frame_variations_format.py:157-159`) uses a period then a math identity; a role prefix with period (`mus.`, `left.  len=d, ...`; `backend/padded_frames.py:85`, `backend/padded_frames.py:104` `rL. len=d+1`) is a different use of the period. Semicolons (893 comments contain one) separate alternatives, never fields.
5. **Per-mode rank/size symbols: several names for the same bond.** TT left rank: `rLi` (111), `ri` (37), `rAi` (`tt_operations.py:163`), `r_i` (4: `ranks.py:303`, `sampling_steps.py:1001`), `rL` without the mode index (56: `geometry.py:750`), `bi` (`backend/padded_frames.py:230-231`: `elm_shape=C+(bi, 0, b(i+1))`). Right neighbour: `r(i+1)` (34), `rR(i+1)` (92), `rL(i+1)` (13), `rA(i+1)` (10); the ordinary TT rank `ri`/`r(i+1)` and the frame's left/right ranks `rLi`/`rR(i+1)` coexist. Tucker core row size: `nDi` (126), `nD` (39), `ni` (103, lowercase), `nUi` (77), `n` bare (112), and `xi`, `na`, `nj`, `nx`, `nT`, `nZi`. Ambient mode size: `Ni` (348), bare `N` (135), `N0`..`N(d-1)` (52) with one `N1..Nd` (`backend/t3_svd.py:435`; contradicts `(N0,...,N(d-1))` used in the same file's docstring peers: `t3_svd.py:434/545` docstrings say `(N1, ..., Nd)`, `backend/apply.py:377` says `N0,...,N(d-1)`). Free/ad-hoc symbols (`Ka`, `Kb`, `Kb1`, `rT`, `rT1`, `nT`, `Rb`, `rZi`) appear in the padded-frame files as local names (`backend/uniform_padded_frames.py:408,453`), and **`K` is used both as the tangent-stack group and as a single axis size** (`C+(Ka, nT)`, `(d,)+C+(Ka, N)`: `uniform_padded_frames.py:370-374`).
6. **Length expressions:** `len=d` (528), `len=d+1` (72), `len=d-1` (3), `len=m`, `num_inputs`, `num_outputs`, `members`; and `len-d seq` / `len-(d+1) seq` / `len=d or HOST int (d,)+C` (`ut3_constructors.py:68-69`, `uniform_padded_frames.py:620`) with a hyphen; `len=d each` / `len=d group labels` (prose after the length). A leading-axis form `(d,)+C+(...)` (325 comments) is used for packed (supercore) layouts INSTEAD of `len=d`, so "d-sequence of arrays" has two spellings, ragged `len=d, elm_shape=X` vs packed `(d,)+X`; and an explicit "ragged OR packed" alternation appears in 70 comments (`backend/data_preparation.py:573` `len=d, elm_shape=(Ni,); or packed, shape=(d,N)`).
7. **Sum types written as prose: `probe ...; apply ...; entries ...`.** 124 comments describe a shape that depends on the sampling kind with semicolon-separated alternatives (`backend/data_preparation.py:133`: `the data: Y*, probe len=d, elm_shape=F+W+(Ni,); apply F+W; entries W`). This is the single largest structural thing the current notation cannot say formally.
8. **Optional groups:** `[K]`/`[W]` (129 comments; `F+W+[K]+C+(Ni,)`, `backend/apply.py:176`); "None" as the absent value is written `; None = ones`, `None -> exact`, `or None` (455 comments contain `None`); there is no marker for "optional argument whose shape applies when present".
9. **Placement/dtype tags:** `HOST bool, static` (13, trailing, as documented), but also leading `HOST int, (d,)+C` (81, `backend/geometry.py:257`), `HOST bool, static -- the uniform ...` (`backend/common.py:781`), `HOST bool, static, shape = ranks.shape + (pad,)` (`backend/common.py:809`), `dtype=bool, (d,)+stack_shape+(rR,)` (22, fields), `dtype=int, shape=(d+1,) + stack_shape` (`backend/ranks.py:72`). So the documented order "shape then tag" is the minority; tags come first or interleaved.
10. **Algebraic-type prefix:** 233 comments. Forms: `P*⊗V_i, len=d, ...`, `X*, len=d`, `Y*, of the type of z`, `ℝ, shape=W+C`, `P_in_i⊗V_i`, `index^d`, `E*`. The role+alg combination `z: P⊗V_i*, ...` and `M r: Y, in r's form` exist (`sampling_*`, `fitting.py:199`).
11. **Scalar-per-stack idiom:** 50 comments say "scalar unstacked", "0-d when unstacked", "(per stack element; scalar/0-d when unstacked)" (`frame_variations_format.py:351,705,1104`) after `shape = stack_shape`; the formal statement is "shape is stack_shape, which may be ()".
12. **Wildcard axes:** `(...,N,M)` (`backend/linalg.py:90`), `(.., r)` (`linalg.py:244`), `(., xi, .)` (`fv_operations.py:319`), `(...)` in `stack_shape+(...)`: three different wildcard spellings (`...` zero-or-more, `..`, and `.` which means one unspecified axis).
13. **Legacy letters:** none of `V+C`, `G+C`, `F+C`, `V+W` remain in signature comments (0 hits); the old F/V/G block letters are gone from signatures. `F` is now the jet box (432 comments), `P` the jet group (51, mostly in `P` as an algebraic type: `Jp: P, shape=F+W+K+C`).
14. **Group vs size letters collide in one comment:** `F` (a shape = a tuple of ints, used as a GROUP when spliced: `F+W+C`), `F_in_i`, `X` (an unspecified-trailing-shape group, `jet_FX`, `shape=P+X`, `jets.py`), `M`/`G` in `G + W` (`sampling_definitions.py:249`), `i`/`j`/`a` appearing as top-level "groups" in my parse only because the comment says e.g. `[i]. shape=...`.
15. **Docs vs code on case:** the docs reserve UPPERCASE for groups and lowercase for single axes; in comments, `Ni`, `nDi`, `rLi` are single axes whose names start uppercase/mixed (`N`, `Ni`, `K` as sizes). Case therefore does NOT reliably distinguish group from axis in signature comments; position (top level vs inside the parenthesised tuple) does.

### Cross-argument statements written as prose (representative; auto list above)

The auto list in (c-auto) is the complete mechanical hit list (257 comments). Repeated, structurally distinct patterns:
- **"of the type of z"** (the shape of this argument depends on the kind/type of another argument): `backend/fitting.py:198`, `backend/fitting.py:548`, `backend/jets.py:275`, `backend/jets.py:279`, `backend/sampling_steps.py:924`, `backend/sampling_steps.py:1034`, `backend/sampling_definitions.py:664`.
- **"in r's form" / "in y's form"** (same structure as another argument): `backend/fitting.py:199`, `backend/jets.py:399`, `backend/jets.py:504`, `backend/jets.py:922` (`in r's form and rank: the mode, F and the edge exact, each other axis 1 or r's size`).
- **"same shapes" / "same structure and masks" / "as given"** (result mirrors an input): `backend/data_preparation.py:504,576-578`, `backend/jets.py:222`, `backend/jets.py:279` (`of the type of z, same shapes (probe: a tuple)`).
- **"lead agrees across the modes"** (a consistency constraint over the elements of one sequence): `backend/packing.py:205`.
- **"exactly"** (no broadcasting allowed): `backend/jets.py:552` `shape=(d,)+F exactly; None = ones`; versus **"broadcastable to"**: `backend/linalg.py:568` `shape=broadcastable to (...,N)`, `backend/linalg.py:728` `shape=C (broadcast over k)`, `backend/tv_operations.py:768` `broadcastable to K+C (trailing axes), >= 0`.
- **Dimensional equalities between args** are mostly implicit via shared letters (`Ni` in both `ww` and the cores) and never stated; explicit ones are rare: `xi=min(ni, Ni)` (`fv_operations.py:239`), `F=tuple(n+1 for n in order)` (`backend/apply.py:42`, 48 verbatim copies plus 13 near-variants: the jet-shape rule, restated per signature), `L->R recurrence`.

## (d) Could a formal grammar parse these AS WRITTEN?

Denominator: **1562** comments (params + returns + fields) that contain a recognisable shape expression (a `shape=`/`elm_shape=`/`stack_shape =` keyword or a bare `C+(...)`-style expression). (Comments with a shape stated only in prose, e.g. "same as x", are NOT in the denominator; see the cross-ref list in (c).)

| tier | comments | rate |
|---|---|---|
| A. whole comment matches `[role] [alg-type,] [len=..,] [shape=]expr [, tags]` with nothing left over (strict) | 345 | 22.1% |
| B. every shape expression parses AND is followed by a delimiter / end / prose (the expression itself is machine-readable; surrounding text is decoration) | 1423 | 91.1% |
| C. the first shape expression at least parses a prefix (weak) | 1546 | 99.0% |

So: the *shape expressions themselves* are overwhelmingly regular (tier B/C), but the *comments around them* are free prose mixed with them; fully clean parse of the whole comment (tier A) is the minority. A formal language would parse the expression and move everything else to an explicit `note`/free-text slot or tokens like `;` alternatives. Expressions that do not parse at all (16): 

- backend/common.py:807 `HOST int, any shape (e.g. (d,)+stack_shape, or a plain int tuple); the real extent`
- backend/linalg.py:244 `ss_x,    shape=(.., r)`
- backend/linalg.py:368 `ss,     shape=(.., r)`
- backend/linalg.py:414 `ss,     shape=(.., r)`
- backend/sampling_definitions.py:249 `G + W`
- backend/sampling_variables.py:1803 `(D, U, L, R) or (B, G); uniform: + (shape, masks) after the cores`
- backend/sharing.py:695 `per group mode: (U_M f(s_g) Vt_M Ddot) row block, (K+C)+(nUi, N)`
- backend/t3_linalg.py:141 `core -> KS + (S,) + core_own_axes`
- backend/t3_svd.py:435 `shape=(N1, N2, .., Nd)`
- manifold.py:767 `False: keep the sample stack W (W+K tangents)`
- manifold.py:946 `False: keep the sample stack W (W+K tangents)`
- manifold.py:994 `False: keep the sample stack W (W+K tangents)`
- uniform_frame_variations_format.py:710 `(tucker (d,)+stack+(nU,N), tt (d,)+stack+(rL,nD,rR)) -> stack`
- uniform_manifold.py:645 `False: keep the sample stack W (W+K tangents)`
- uniform_manifold.py:696 `False: keep the sample stack W (W+K tangents)`

### Leftover text after tier-A parse (what stops strict parsing), top 30

| leftover (first 50 chars) | count |
|---|---|
| `(d,)+F, apply F, entries (); None = ones` | 45 |
| `(input jets, F_in_i+W+(Ni,)) \| index (entries)` | 37 |
| `data, z's shape exactly: probe len=d, F+W+(Ni,)` | 37 |
| `joins the stack, W+K+C` | 18 |
| `array, shape = stack_shape (scalar unstacked)` | 14 |
| `ℝ, shape=W+C` | 13 |
| `turned` | 13 |
| `mode_sizes = self.shape` | 13 |
| `or packed (d,)+F_in+W+(N,)` | 12 |
| `ℝ, shape=W+K+C` | 8 |
| `ℝ, shape=W+[K]+C` | 8 |
| `[i]. shape=F+W+(rLi,)` | 8 |
| `array, shape = stack_shape (scalar/0-d when unstac` | 8 |
| `the shapes of B, G with K+C` | 6 |
| `-core blocks:     X*, len=d, elm_shape=[W]+[K]+C+(` | 6 |
| `exactly; None = ones` | 6 |
| `[i]. shape=F+W+(nDi,)` | 6 |
| `^d, shape=(d,)+W, int: the grid points` | 6 |
| `: supercores (d,)+K+C+(...), the point's sizes` | 6 |
| `array, shape = stack_shape` | 6 |
| `the sample stack W (W+K tangents)` | 6 |
| `^d, shape=(d,)+W, an integer dtype (not bool): one` | 6 |
| `supercores (d,)+K+C+(...): the point's sizes` | 6 |
| `(per stack element; scalar/0-d when unstacked)` | 5 |
| `shape=C` | 5 |
| `shape=stack_shape (0-d unstacked); reduce with .al` | 5 |
| `array, shape = frame stack C (scalar unstacked)` | 5 |
| `elm_shapes K+C+(nUi,Ni), K+C+(rLi,nDi,rR(i+1))` | 4 |
| `good` | 4 |
| `: the old completion in the new coordinates` | 4 |

### The 30 most awkward shape comments (verbatim; heuristic score = length + `;` alternatives + cross-refs + unicode + `or`/`|` + wildcards + None + per-element lists; max 3 per file)

1. backend/padded_frames.py:569 (`x`, param)
   `(H_P, L_P, R_P, U_P, A, o_L, Psi_L, o_R, Psi_R, PhiP, Xi, k1, on) at core i: C+(rLi, kDi, rR(i+1)); C+(rLi, kDi, kL(i+1)); C+(kRi, kDi, rR(i+1)); C+(rLi, kUi, rR(i+1)) ; C+(rL1i, nU0i, rR1(i+1)) ; C+(k1Li, kLi) ; C+(rL1i, kRi) ; C+(k1R(i+1), kR(i+1)) ; C+(rR1(i+1), kL(i+1)) ; C+(kUi, kDi) ; C+(kUi, z) ; int ; bool`
2. backend/uniform_padded_frames.py:408 (`x`, param)
   `(H_P, U_P, R_P, L_P, A, o_D, PsiD, PhiP, Xi, rows, pins, sel) at core i: C+(rT, nT, Kb) ; C+(rT, Ka, Kb) ; C+(Kb, nT, Kb) ; C+(rT, nT, Kb) ; C+(rT1, nT1, Rb) ; C+(Ka1, Ka) ; C+(nT1, Ka) ; C+(Kb, Kb) ; C+(Kb, Kb) ; bool C+(rT1 nT1,) ; bool C+(Rb,) ; bool C+(Rb + Kb1, Kb1)`
3. backend/uniform_padded_frames.py:453 (`x`, param)
   `(H_P, U_P, L_P, R_P, A, o_D, PsiD, PhiP, Xi, rows, pins, sel) at core i: C+(Kb, nT, rT) ; C+(Kb, Ka, rT) ; C+(Kb, nT, Kb) ; C+(Kb, nT, rT) ; C+(Rb, nT1, rT1) ; C+(Ka1, Ka) ; C+(nT1, Ka) ; C+(Kb, Kb) ; C+(Kb, Kb) ; bool C+(nT1 rT1,) ; bool C+(Rb,) ; bool C+(Rb + Kb1, Kb1)`
4. backend/padded_frames.py:515 (`x`, param)
   `(H_P, U_P, R_P, L_P, A, o_D, PsiD, PhiP, Xi, k1, on) at core i: C+(rLi, nDi, kR(i+1)); C+(rLi, kUi, kR(i+1)); C+(kRi, nDi, kR(i+1)) ; C+(rLi, nDi, kL(i+1)) ; C+(rL1i, nD1i, rL0(i+1)) ; C+(k1Di, kDi) ; C+(nD1i, kUi) ; C+(kL(i+1), kR(i+1)) ; C+(kL(i+1), z) ; int ; bool`
5. backend/padded_frames.py:543 (`x`, param)
   `(H_P, U_P, L_P, R_P, A, o_D, PsiD, PhiP, Xi, k1, on) at core i: C+(kLi, nDi, rR(i+1)); C+(kLi, kUi, rR(i+1)); C+(kLi, nDi, kL(i+1)) ; C+(kRi, nDi, rR(i+1)) ; C+(rR0i, nD1i, rR1(i+1)) ; C+(k1Di, kDi) ; C+(nD1i, kUi) ; C+(kRi, kLi) ; C+(kRi, z) ; int ; bool`
6. backend/linalg.py:730 (`rcond`, param)
   `relative clip vs s[..., :1]: a scalar, or broadcastable to C+(1,); None -> dtype eps * k`
7. backend/linalg.py:786 (`rcond`, param)
   `relative clip: a scalar, or broadcastable to C+(1,); None -> dtype eps * max(m, n)`
8. backend/sampling_steps.py:924 (`value`, param)
   `of the type of z: probe len=d (or packed (d,)+...), elm_shape=F+W+[K]+C+(Ni,); apply F+W+[K]+C; entries W+[K]+C`
9. backend/sharing.py:652 (`rcond`, param)
   `relative clip: a scalar, or broadcastable to C+(1,); None -> dtype eps * max(sum nU_i, n_g)`
10. backend/sharing.py:211 (`->`, return)
   `shape = stack_shape; max relative factor deviation per stack element (0 == exactly tied)`
11. backend/jets.py:1103 (`jets`, param)
   `Y* in derivative coordinates (or Y in Taylor ones: the contragredient): probe len=d, elm_shape=F+W+(Ni,); apply F+W; entries W`
12. backend/jets.py:1193 (`jets`, param)
   `Y* in Taylor coordinates (or Y in derivative ones: the contragredient): probe len=d, elm_shape=F+W+(Ni,); apply F+W; entries W`
13. backend/sampling_steps.py:926 (`block_weight`, param)
   `probe (d,)+F; apply F; entries (); None = ones`
14. backend/sampling_steps.py:1034 (`r`, param)
   `of the type of z: probe len=d (or packed), elm_shape=F+W+[K]+C+(Ni,); apply F+W+[K]+C`
15. backend/sampling_variables.py:1049 (`variations`, param)
   `(V, H), elm_shapes K+C+(nUi,Ni), K+C+(rLi,nDi,rR(i+1)); or None`
16. backend/sampling_variables.py:1901 (`block_weight`, param)
   `one per block, exact: probe (d,)+F; apply F; entries (); None = ones`
17. backend/tt_operations.py:207 (`data`, param)
   `(Z_i, A_i, B_i, Adot_i, Bdot_i): C ; C ; C ; K+C ; K+C`
18. backend/jets.py:275 (`jets`, param)
   `of the type of z: probe one array F+X per mode; apply F+X; entries X`
19. backend/linalg.py:568 (`row_mask`, param)
   `bool, shape=broadcastable to (...,N); True = REAL row, False = padded`
20. backend/sampling_variables.py:1082 (`sample`, param)
   `the input jets; or the entries kind's index, its members arrays: ragged len=d, elm_shape=W; uniform (d,)+W`
21. backend/tv_operations.py:768 (`scale`, param)
   `operand scale, broadcastable to K+C (trailing axes), >= 0; None = own norm`
22. backend/data_preparation.py:134 (`->`, return)
   `ℝ per block, the block shape: probe (d,)+F; apply F; entries ()`
23. backend/data_preparation.py:200 (`block_norms`, param)
   `ℝ per block, from data_block_norms: probe (d,)+F; apply F; entries ()`
24. backend/sampling_definitions.py:664 (`->`, return)
   `of the type of z, with X after W: probe len=d, elm_shape=F+W+X+(Ni,); else F+W+X`
25. backend/sampling_definitions.py:1051 (`->`, return)
   `w_tilde[i]. probe F+W+(Ni,); apply F+W; entries W`
26. backend/sampling_definitions.py:2640 (`->`, return)
   `z[i]. probe F+W+(Ni,); apply F+W; entries W`
27. backend/sharing.py:1181 (`->`, return)
   `shape = stack_shape; max relative MASKED Tucker-weight deviation per stack element`
28. backend/t3_orthogonalization.py:37 (`->`, return)
   `shape = stack_shape; max abs deviation from orthonormality per stack element (0 == exact)`
29. backend/tv_operations.py:769 (`->`, return)
   `shape = variation stack_shape (K+C); per stack element (scalar/0-d when unstacked)`
30. backend/uniform_padded_frames.py:620 (`tucker_ranks`, param)
   `len=d or HOST int (d,)+C; None = the frame's own`


## (e) The two sibling notations

### (e)(i) Body-local name suffixes

Sampled with an AST pass over `Store` names in `backend/{sampling_steps,jets,linalg,t3_orthogonalization,tv_operations,padded_frames,uniform_padded_frames,sharing,probing,ut3_svd,contractions}.py`, plus a regex sweep of the whole tree for `name_<letters>` containing `W/C/K/F/P`. Findings:

**Form 1 -- a contiguous letters suffix, `_PWCa`, `_Caib`, `_KCan` (grouped-einsum style).** UPPERCASE letters = groups, lowercase = single axes, listed in the memory/array layout order. Counts over the tree (suffix tokens that match the group scheme): `mu_PWCa` 54, `G_Caib` 50, `w_PWo` 42, `nu_PWCb` 41, `xi_PWCi` 37, `keep_W` 37, `len_P` 31, `n_K` 22, `B_Cio` 19, `index_W` 14, `nu_PWKCb` 13, `eta_WKCi` 10, `H_KCaib` 9, `finite_C` 9, `factors_F` 9, `carries_K` 8, `y_FWo` 6, `top_PWKCi` 6, `t_KCan` 4, `r_FWCo` 4. Examples with file:line:
- `backend/sampling_steps.py:349` `H_KCaib` (parameter name; its signature comment is prose, "the direction's TT core at site i: H[i]"); `:359` `contractions.jet_contract('PWCa,KCaib,PWCi->PWKCb', mu_PWCa, H_KCaib, xi_PWCi, ...)` -- the names and the subscripts string agree letter for letter.
- `backend/sampling_steps.py:1090` `z_FWCo`, `y_FWCo`; `:1127` `r_FWCo`; `:1147` `slots_F` (a group `F` with no other axes).
- `backend/jets.py:308` `factors_F`; `:537` `table_F`.
- `backend/padded_frames.py:202` `seeds_Cxk`; `:445` `PhiL_next = contract('Cxnb,Canb->Cxa', Vb, R)`; `:201` `seeds_xk`; `new_Cxk`, `new_CNk`, `emb_C_xyc`, `old_C_xyc` (mixing the contiguous form with `_`-separated `C_xyc`).
- `backend/sharing.py:702-704` `t_KCan`, `V_KCxn` with trailing comments `# Vt_M Ddot, (K+C)+(q, N)` giving the shape in the OTHER notation on the same line.
- `backend/probing.py:241` `w_bc` (letters `b`,`c` are not axis labels but "broadcast"); `n_W`, `n_C`, `has_W`: `_W` / `_C` mean "length of the group" / "has the group", not a shape.

**Form 2 -- an underscore-separated axis list, `B0_b_j_c`, `G_a_i_b`, `U_a_x_b`, `Vt_x_j_c` (one lowercase letter per axis, SVD/orthogonalization files).** `backend/t3_orthogonalization.py:196` `G_a_i_b = tt_cores[ii]`; `:197` `B_i_o`; `:234` `A0_a_i_b`; `:250` `A_a_i_x = einsum('...iax,...x,...xb->...iax', U_i_a_x, ss_x, Vt_x_b)` -- note the einsum letters order (`iax`) disagrees with the name `A_a_i_x` (`a,i,x`) on that line; `:276` `B0_b_j_c`; `:289-292` `U_a_x`, `Vt_x_j_c`; `backend/linalg.py:272-275` `Vt_x_j`, `U_i_a_x = U_ia_x.reshape(stack_shape + (ni, na, nx))` (`U_ia_x` fuses `i,a` with no separator = a merged axis); `linalg.py:311-314` `G0_j_a_i`, `Vt_j_a_x`, `U_x_i`; `linalg.py:350-352` `G0_i_j_a`, `U_i_j_x`, `U_i_x_j` (names track each `swapaxes`).
  Conventions inferred: lowercase letter = one axis (the same lowercase vocabulary as the contract strings: `a`,`b` = bond axes, `i`,`j` = Tucker/mode-size axes, `o` = the output (outer) axis of a Tucker core, `x` = a new SVD rank, `k`/`n`/`m` = free sizes), `_` separates axes (no group letters, the stack is implicit `...`), `ab` without a separator = fused/merged axis (`H_ab_i`, `U_ia_x`, `U_ab_x`, `G0_ia_j`), a digit/prefix = a variant (`B0`, `A0`: before transformation; `new_`, `old_`).

**Form 3 -- one or two letters after the name, no group letters, `A_nx`, `Q_Cnx`, `U_Cix`, `R_Cxx`, `Aperp_Cib`, `PtA_Cab`, `S_Cnk`, `diag_Ck`, `eps_C1`** (`backend/linalg.py` mostly): mixes forms 1 and 2: `C` is the stack group (here exactly `stack_shape`), lowercase letters are axes.

**Non-shape suffixes sharing the `name_x` surface (ambiguity for any parser):** `_P` in `H_P`, `L_P`, `U_P`, `R_P` (`backend/padded_frames.py:505`, `uniform_padded_frames.py`: a store/message name there, not the jet group `P`), `_sc` (supercore: `down_sc`, `tied_sc`, `sharing.py:1020`), `_tt`/`_tk` (`left_tt`, `new_tk`: tucker/tt, `t3_orthogonalization.py`), `_mask`, `_sq`, `_old`/`_new`/`_next`, `_ref`, `_end`, `_g` (group), `_M`, `_T` (`SS_T`, `S_T`: transpose), `_i`/`_j` as a MODE index (`N_i`, `V_i`, `p_i`, `w_i`, `n_i`, `d_i`: `tv_operations.py:731-820`, `jets.py`), `_X` (jets: the trailing free axes group `X`, `block_X`, `jet_FX`), `_bc`, `_flat`, `_exp`.
  So a name suffix is a shape only when (a) the stem is a known array family and (b) the suffix is entirely `[A-Za-z]` drawn from the axis vocabulary. A validator cannot derive shape from names in general; a deliberately opt-in marker would be required.

### (e)(ii) numpydoc docstrings

Of 1,532 function docstrings in `t3toolbox/`, only **64 (4%)** use a numpydoc `Parameters` section (all under frontend `tucker_tensor_train.py` and a few backend dense/probe helpers); 1,467 are prose-style / no sections. 151 docstrings mention shape vocabulary (`elm_shape`, `stack_shape`, `W+K`, `C+(`). There are 184 numpydoc parameter entries, 98 (53%) mention a shape. Style: `name : type` then indented description; shapes are written inline in the description with double-backtick code spans (``` ``shape=C+(N0,...,N(d-1))`` ```), as ` ``len(shape)=d`` ` / ` ``tt_cores[ii].shape=stack_shape+(ri, Ni, r(i+1))`` ` -- attribute-style assertions, not the `len=/elm_shape=` form.

Representative pairs (docstring entry vs signature comment for the same parameter):

| function (file:line) | docstring says | signature comment says | relation |
|---|---|---|---|
| `TuckerTensorTrain.from_tensor_train(tt_cores)` (`tucker_tensor_train.py:1694`) | `Sequence[NDArray]`; ``len(tt_cores)=d``, ``tt_cores[ii].shape=stack_shape+(ri, Ni, r(i+1))`` | `elm_shape=stack_shape+(ri, N, r(i+1))` | same content, different notation; `Ni` vs `N` for the mode size |
| `dense_ttsvd(T)` (`backend/t3_svd.py:545`) | `shape=(N1, ..., Nd)` | `shape=(N0,...,N(d-1))` | **disagree** on 0- vs 1-based indexing; `dense_tucker_svd` (`t3_svd.py:434`) doc `(N1, ..., Nd)` vs sig `(N1, N2, .., Nd)` |
| `dense_apply(T)` (`backend/apply.py:376`), `dense_probe(T)` (`backend/probing.py:526`) | `shape=C+(N0,...,N(d-1)); d is the number of vectors` | `E, shape=C+(N0,...,N(d-1))` | agree; the sig adds the algebraic type `E` |
| `affine_jet(ww)` (`backend/jets.py:1484`) | `RaggedOrPacked`: `len=d, elm_shape=W+(Ni,); or packed, shape=(d,)+W+(N,)` | `V_i, len=d, elm_shape=W+(Ni,); or packed (d,)+W+(N,)` | agree (doc has `shape=` keyword on the packed alternative, sig has a bare expression); doc invents a type name `RaggedOrPacked` for a union that the signature annotation spells inline |
| `prepare_probe_derivative_data(order)` (`backend/jets.py:1300`) and 5 siblings (`jets.py:549,740,812,1100,1396`) | `tuple of int`; `The jet shape. () for no jets.` | `the jet shape; F = tuple(n+1 for n in order)` | complementary: the sig carries the rule defining `F`, the doc does not |
| `TuckerTensorTrain.__add__(other)` (`tucker_tensor_train.py:1944`) | requires ``other.shape=self.shape`` and ``other.stack_shape=self.stack_shape`` | no comment | the cross-argument constraint exists only in the docstring |
| `TuckerTensorTrain.t3svd(rtol)` (`tucker_tensor_train.py:4291`), `left_svd_tt_core`, `up_svd_tt_core`, `down_svd_tucker_core` | "If this TuckerTensorTrain is stacked, requires ``rtol=None``"-style constraints | no comment | constraint `requires unstacked` only in docs (the signature_style doc says it belongs in the comment) |
| `TuckerTensorTrain.get_core_shapes(shape)` (`tucker_tensor_train.py:537`), `ones(shape)` (`:1525`) | ``len(shape)=d`` | no comment | doc only |
| `TuckerTensorTrain.t3svd_dense(T)` (`tucker_tensor_train.py:4805`) | ``shape = stack_shape + (N0, ..., N(d-1))`` | `shape=stack_shape+(N0, ..., N(d-1))` | agree (spacing differs) |

Observations: (1) the docstrings and comments are mostly consistent where both state a shape, but the numpydoc form puts the constraint as a Python-like assertion (``len(shape)=d``, ``other.shape=self.shape``) where the comment uses the micro-grammar; (2) frontend methods (the 64 numpydoc docstrings concentrate in `tucker_tensor_train.py`: 39 of 103 shape-bearing entries) frequently carry the shape ONLY in the docstring and nothing in the signature comment (cross-arg constraints, unstacked requirements, scalar sizes); (3) the docstring types (`float, optional`, `tuple of int`, `RaggedOrPacked`) duplicate or re-name what annotations already say; (4) 109 docstrings have a `Returns` section; sampled ones mix forms: `len=d, elm_shape=(ri, ni, r(i+1))` plain text (`backend/t3_svd.py:545`, `backend/jets.py:1592`), `shape=F+W+(rLi,)` after a prose sentence (`backend/sampling_definitions.py:1174`, `:1520`, `:1962`), or prose only (`jets.py:812` "with the shape of ``dual_jet``"; `sampling_definitions.py:2834` "blocks with the shapes of ``V`` and ``H``"). Note `t3_svd.py:545` doc `elm_shape=(ri, ni, r(i+1))` omits the `C+` stack that the signature carries.

## (f) Per-file table

"full" = function has >=1 NDArray-typed param and ALL of them carry a shape-bearing comment; "partial" = some; "zero" = has NDArray params and none carries a shape comment; "no NDArray" = no NDArray-annotated param (scalars, trees, objects). Functions: includes nested and methods; `self` excluded. (Functions that have no params at all are in the first column only.)

| file | functions | no NDArray params | full | partial | zero |
|---|---|---|---|---|---|
| backend/apply.py | 8 | 0 | 8 | 0 | 0 |
| backend/common.py | 42 | 34 | 1 | 0 | 7 |
| backend/contractions.py | 25 | 17 | 2 | 1 | 4 |
| backend/data_preparation.py | 11 | 6 | 3 | 2 | 0 |
| backend/entries.py | 8 | 0 | 0 | 5 | 3 |
| backend/fitting.py | 19 | 11 | 1 | 0 | 6 |
| backend/fv_conversions.py | 3 | 1 | 0 | 0 | 2 |
| backend/fv_operations.py | 36 | 13 | 9 | 1 | 13 |
| backend/geometry.py | 96 | 94 | 1 | 0 | 1 |
| backend/jets.py | 33 | 10 | 3 | 12 | 8 |
| backend/linalg.py | 17 | 2 | 15 | 0 | 0 |
| backend/optimizer_display.py | 21 | 16 | 0 | 1 | 4 |
| backend/optimizers.py | 99 | 93 | 0 | 0 | 1 |
| backend/packing.py | 27 | 10 | 8 | 2 | 7 |
| backend/padded_frames.py | 32 | 16 | 16 | 0 | 0 |
| backend/probing.py | 11 | 1 | 10 | 0 | 0 |
| backend/ranks.py | 11 | 5 | 3 | 0 | 3 |
| backend/regularization.py | 9 | 9 | 0 | 0 | 0 |
| backend/sampling_definitions.py | 103 | 86 | 11 | 0 | 6 |
| backend/sampling_steps.py | 51 | 7 | 21 | 11 | 12 |
| backend/sampling_variables.py | 60 | 49 | 2 | 4 | 4 |
| backend/sharing.py | 31 | 10 | 5 | 0 | 16 |
| backend/stacking.py | 19 | 17 | 0 | 0 | 2 |
| backend/t3_constructors.py | 3 | 3 | 0 | 0 | 0 |
| backend/t3_conversions.py | 7 | 0 | 3 | 0 | 4 |
| backend/t3_linalg.py | 23 | 4 | 1 | 0 | 18 |
| backend/t3_operations.py | 15 | 3 | 2 | 0 | 10 |
| backend/t3_orthogonalization.py | 14 | 0 | 2 | 0 | 12 |
| backend/t3_svd.py | 9 | 1 | 4 | 0 | 4 |
| backend/tt_operations.py | 13 | 2 | 9 | 0 | 2 |
| backend/tt_orthogonalization.py | 4 | 0 | 0 | 2 | 2 |
| backend/tv_operations.py | 20 | 10 | 0 | 2 | 8 |
| backend/ufv_conversions.py | 10 | 1 | 1 | 0 | 8 |
| backend/ufv_masking.py | 8 | 4 | 1 | 0 | 3 |
| backend/ufv_operations.py | 34 | 25 | 2 | 0 | 7 |
| backend/uniform_fitting.py | 3 | 3 | 0 | 0 | 0 |
| backend/uniform_padded_frames.py | 40 | 12 | 16 | 4 | 8 |
| backend/ut3_constructors.py | 7 | 7 | 0 | 0 | 0 |
| backend/ut3_conversions.py | 6 | 1 | 0 | 0 | 5 |
| backend/ut3_linalg.py | 25 | 21 | 4 | 0 | 0 |
| backend/ut3_masking.py | 2 | 0 | 1 | 0 | 1 |
| backend/ut3_operations.py | 20 | 19 | 0 | 0 | 1 |
| backend/ut3_orthogonalization.py | 10 | 7 | 3 | 0 | 0 |
| backend/ut3_sampling.py | 13 | 4 | 9 | 0 | 0 |
| backend/ut3_svd.py | 11 | 4 | 1 | 4 | 2 |
| backend/utv_operations.py | 32 | 27 | 2 | 0 | 0 |
| backend/utv_sampling.py | 8 | 5 | 3 | 0 | 0 |
| corewise.py | 18 | 18 | 0 | 0 | 0 |
| fitting.py | 54 | 43 | 1 | 0 | 4 |
| frame_variations_format.py | 104 | 97 | 0 | 0 | 0 |
| manifold.py | 87 | 73 | 4 | 1 | 3 |
| optimizers.py | 25 | 25 | 0 | 0 | 0 |
| safety.py | 14 | 11 | 0 | 0 | 0 |
| shared_geometry.py | 26 | 26 | 0 | 0 | 0 |
| tucker_tensor_train.py | 116 | 89 | 15 | 3 | 2 |
| uniform_frame_variations_format.py | 135 | 122 | 2 | 0 | 0 |
| uniform_manifold.py | 83 | 72 | 4 | 0 | 0 |
| uniform_tucker_tensor_train.py | 114 | 89 | 12 | 0 | 5 |
| **total** | 1885 | 1335 | 221 | 55 | 208 |
