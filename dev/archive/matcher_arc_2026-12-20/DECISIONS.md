# The validator plan: the maintainer's rulings and what they change

A record beside `PLAN.md`. Revision 2 of the plan carries rounds 1 and 2; where a later round differs from the
plan, this file is the later one. Entries are numbered in the order they were made.

## Round 1 (2026-12-03, the maintainer's notes on revision 1)

**Ruled.**

1. **The entry point: an explicit call in the body**, with the lint keeping it in step with the comment.
2. **Every backend function that is part of the public interface calls the checker** ("minor exceptions can be
   granted on a case-by-case basis"). This is wider than the plan's option B, which named only the algebra backend.
   The 2026-11-16 ruling ("no checking guarantees about backend functions") is revised for structural checks: "this
   checker obviates the main reasons against backend checking". Size: 440 functions are in a backend `__all__`, at
   least 337 of them with array or tuple arguments.
3. **Timing: its own arc between Part 1 and Part 2** of the graded-messages refactor ("Part 1b", or its own name).
   The `typ.Any` audit may move into it.
4. **Signature comments keep the shapes spelled out.** Named patterns are used in the code, not in the comments:
   "having to remember definitions or jump between files to find the definition adds considerable friction".
5. **`;` ends the pattern and starts the note** (spelling a). Tags before the shape (d): ok. The glued `Ni` (e): ok.
6. **`match_shapes`**: yes. **`Struct`**: no. `Bindings` and `Struct` are "too generic"; immutable objects are to be
   frozen dataclasses. Module `backend/shape_contracts.py` tentatively, with the worry that "contract" is too close
   to "contraction". The names of the named patterns (`T3`, `FRAME`, `VARIATIONS`, `INPUT_JETS`, `Z`): yes.
7. **The checker is public**, usable in a user's own code and in tests; the caller's name is optional
   ("message_prefix or something").
8. **Messages**: "The iron imperative is to make the messages helpful to the user who encounters them ... If the fix
   is clear, also consider mentioning the fix (but within reason). Messages that are already reviewed can be changed
   if better ones are available."
9. **Signature-check mode** (the plan's "contract mode"): CI if reasonably fast, else a release gate. Return comments
   are to be kept true by machine.
10. **Duality is to be linted where the typing is declared or clear** (frames and tangents: the frame cores have
    arrows by convention). Plain T3 cores have no arrow convention yet and are not checked.

**Asked, and answered from the code and the refactor's records** (`survey/G_ellipsis_and_broadcast.md`,
`survey/H_refactor_plans.md`, `survey/I_duality_lint.md`):

- **`'...'`.** The checker describes arguments, not how a body contracts. Of the 79 public functions that still use
  `'...'`-style machinery, 76 have a prefix that is one named group or two (40 one stack `C`; 19 linear-algebra
  helpers "over any leading axes", which is one free group with a name; 17 a frame `C` against variations `K+C`).
  So the checker needs no anonymous `...`, and dropping it loses nothing. Converting those bodies to `contract` is
  possible for their einsum lines and is independent of the checker.
- **Broadcasting.** After Part 1 the sampling and fitting layer accepts a size of 1 "exactly on stack axes ... never
  on structural axes" (the packing ruling of 2026-11-24/25): `y` on its `C` axes, the full weight on `W` and `C`;
  the block weight and everything else exact. That is two rules, and `~G` states each. Numpy-style broadcasting
  (axes absent) survives in 11 rules of the older backend, 6 of them with no check today; 6 public functions
  broadcast between prefixes, and the library's own callers rely on two of them (`tv_to_dense` on heterogeneous
  cores when `K` is not empty; weights of stack `()` over a stacked train).
- **Kinds.** K6 splits five helpers; 7 of the 124 kind-dependent comments dissolve. 117 stay: 87 in the dense
  reference `sampling_definitions.py`, 18 in the engine, 4 on the batch, 6 private, 2 on kind-free functions. The
  engine, the batch, the oracle and the optimizers stay kind-generic by design.
- **The metric rule** is built (the M arc): one explicit `M: Y* -> Y` per kind (`*_data_metric`, `None` = ones,
  returning `r` itself); the transposes take `c` in `Y` with no metric. Still implicit: the engine holds `c` in the
  `Jp` and `r` slots (12 slot mismatches, one design), the ambient transposes identify `E*` with `E`. Typed checking
  inside the engine is carried to Part 2.
- **The duality lint is feasible**, prototyped in `prototype/duality/`: the engine's 268 graph rows (519 terms)
  arrow-check with 0 violations and 11 of 12 seeded mistakes caught; 44 forward/transpose pairs of typed signatures
  check with 0 violations, 5 of 5 seeded caught. Frame and tangent signatures need no per-leg markers: the basis
  symbols (`nD`, `nU`, `rL`, `rR`) and the store give the signs.
- **Parts.** Part 2 "adds to Part 1's interface and does not change it"; the rest of Part 1 (K5 to K7, `from_t3`,
  P17 to P19) rewrites much of what the arc would annotate.

**Changes to the plan that follow** (to be made in revision 2, once the open points below are ruled):

- Scope: all public backend functions, the engine's entry included; the frontend's `validate()` methods as before.
- The language: no anonymous `...`; exact matching plus `~G`; `*G` and the `broadcast` tag pending (open point 2).
- Comments spell out tuples of parts; the grammar gains that form; the lint compares the spelled-out comment with
  the named pattern in the call; a tool prints a named pattern as comment text.
- Standalone variations are written `K+C` (prototype: `demo_variations_stack.py`): the stack is checked as one block
  and its split is read only when a frame or a `len_K` determines it. `stack_shape` in comments becomes `C` for a
  T3 or a frame and `K+C` for variations.
- The API: the prefix optional and positional-only; frozen dataclasses; the caches keyed by pattern text.
- Messages: a disagreement between two arguments shows both and presumes neither; after a refusal the matcher tries
  the parts of a tuple, and pairs of arguments, in other orders and says so if one fits (prototype:
  `demo_messages.py`).
- The duality lints at the contraction level (engine) and the signature level join the arc; the arrow convention
  is written down in `docs/` (it is in no shipped file today).
- Rollout: the arc sits after Part 1; the two signature-convention pages move from P19 to the arc.

**Open after round 1** (asked of the maintainer in the reply of 2026-12-03):

1. The vocabulary: "shape pattern" in place of "contract"; `TuplePattern` for `Struct`; `ShapeMatch` for `Bindings`;
   module `backend/shape_patterns.py`.
2. Numpy-style broadcasting: out of the language, with the 16 or so functions that accept it handled as exceptions
   (recommended), or `*G` in the language, or those functions made exact.
3. The spelling of a kind-dependent shape in the comments that keep one (about 30 outside the dense reference).
4. The spelling of a static argument that carries a variable's value (`# F = order+1`).
5. Whether the dense reference `sampling_definitions.py` is an exception to ruling 2 (it may not share a checker with
   the engine, KAD 99).
6. Whether the engine's holding of `c` in the `Jp` slot gets a name of its own, and in which part.

## Round 2 (2026-12-03, the maintainer's answers to the six open points)

**Ruled.**

11. **The vocabulary**: shape pattern, `TuplePattern`, `ShapeMatch`, `backend/shape_patterns.py`. And the tool is
    the **matcher**: "if I slip up and say 'checker' again, please read it as 'matcher'".
12. **Numpy-style broadcasting is out of the language**; the functions that accept it are exceptions, case by case.
    `~G` stays, for the two rules of the packing ruling.
13. **A kind-dependent shape in a comment**: `probe: ... | apply: ... | entries: ...`.
14. **A static argument that carries a variable's value**: `# F = order+1` ("no strong preference").
15. **The dense reference `sampling_definitions.py` is an exception to ruling 2.** The maintainer is reconsidering
    whether it should be public at all, "since it keeps coming up as an exception, and may cause drift".

**Asked, and answered** (in the reply of 2026-12-03 and in `PLAN.md` section 11):

- **Why the dense reference is public**: row 9.7 of the review, decided 2026-11-16, 16:03 ("Let's ship the
  definitions as a public reference module"), as the "definitions as code" layer of the sampling variables'
  documentation: "The tests, the page's doctests, the example and a user checking a modification of their own all
  call the same code. The library ships `dense_probe` in the same spirit." (`TARGET_DECISIONS.md` 2993 to 3029;
  `REVIEW_DECISIONS.md` entry 89.) No library module imports it; 13 test files do; no `docs/` page names it yet
  (the page is P19's).
- **The `c` held as `Jp`**: 18 sites, one design; pros and cons of a marker against a slot of its own in the reply.

`PLAN.md` was rewritten to rounds 1 and 2 as revision 2 the same day; the first revision is `PLAN_r1.md`.

**Open after round 2**: the tier of the dense reference (public as now, private, or public in a tier of its own);
the engine's `Y` slot (a marked cast in this arc, a slot in Part 2, or both).

## Round 3 (2026-12-03)

**Ruled.**

16. **The dense reference stays public, in its own "reference" tier.** "This tier also becomes a place where [we]
    may add other reference code later."

**The maintainer's reading of the transposes, checked.** "I think `tv_probe_transpose` types correctly as a
Banach-space transpose, without any dualizing and without even assuming the existence of a metric. I.e., if
`A: X -> Y*` then `A^T: Y** -> X*`, or `Y -> X*` under the canonical identification ... This should hold for the
other transposes as well, except for the ambient space transposes which require the ambient space Euclidean
metric."

- **In the code:** a transpose holds `c` as `Jp` and gives no weights; the seed step is then
  `jets._flipped(jets._metric(array, None, None, None))`, and `_metric` with no weight returns the array: no metric
  is applied. What remains is the turn, a flip of the jet axes, which is how the dual's slots are stored.
- **By experiment** (`experiments/transpose_covariance.py`, output beside it): mode spaces changed by invertible
  matrices with `||A^T A - I||` of 28 to 52, the jet variable rescaled by 1.7. `J p` moves as `P⊗V_i*` (4e-16).
  `J^T c` with `c` moved as `P*⊗V_i` gives the `V` blocks moved as `X*` and the `H` blocks unmoved (4e-16 to
  8e-16), for `tv_probe_transpose`, `t3_probe_corewise_transpose` and `tv_apply_transpose`, at orders `()` and
  `(2,)`. Controls: `c` moved as a covector of `V_i` misses by 0.9; `c`'s slots moved as a jet miss by 3. The plain
  slot-by-slot pairing satisfies `<c, J p> = <J^T c, p>` to 1e-14 for an arbitrary `c`.
- **The ambient transpose**: also covariant (5e-16), as a map into the dual of the space the tensor lives in, which
  is its declared `E*`. Read as a tensor of the kind `T` is, it misses by 1e3: that reading is where the Euclidean
  metric enters.

**So open point 2 of round 2 changes.** The public transposes are correctly typed. Proposed, awaiting
confirmation, in the wording corrected below.

**A correction, on the maintainer's objection** ("For probing I think `Jp` and `r` are of type `Y*`": `Jp` is the
partial evaluation of the form, which leaves a covector to pair with the held-out vector; `r = f(x) - y` and the
Taylor series `f(x + p) = f_0 + J p + ...` put `r` in the same space). He is right, and it is what the refactor's
own catalog says: `TYPE_CATALOG.md` section 2 has `z`, `y`, `r` and `Jp` as jets and covectors of the mode space,
and `w_tilde` (the seed) as a dual jet and a vector; section 5 has the data Riesz map, residual or `Jp` to seed, as
"the only Riesz map in the sampling layer", and the turn as not one; section 6 has a transpose's argument as a dual
jet and a vector, paired "slot by slot ... forward order, and no metric". The experiment agrees (`J p` moves as a
covector; the tensor moves with `inv(A)` on every mode, as a multilinear form does).

Claude's sentence in the reply before ("the slot is `Y*` only when weights come with it") was wrong. The slots are
`Y*` always. With no weights the seed step applies the unit data Riesz map, which changes the type from `Y*` to
`Y` and leaves the array as it is. The transposes pass a `c` in `Y` into a `Y*` slot: a mismatch as typed, harmless
because that unit map is the identity on arrays (`J^T M_1 M_1^{-1} c`). The proposal for the lint, restated: the
slots stay `Y*`; a `Y` passed into one is a recognized identification, allowed only where no weights are given.

## Round 4 (2026-12-03): what `c` is, and where it goes

The maintainer: "passing a `c` in `Y` into a slot typed `Y*` seems like a bug or oversight; exactly the kind of
oversight that we are trying to catch. Either we have a misunderstanding of `c`, or we should force it to be
dualized before passing it to a slot typed `Y*`."

**Where a value of type `Y` is made.** `probe_`/`apply_`/`entries_data_metric(order, r, block_weight, full_weight,
gamma)`: `Y* -> Y`, forward order (`jets.py:917`, 1010, 1069); `LeastSquaresBatch.data_metric(r)`
(`backend/fitting.py:196`); `<kind>_jet_to_dual_jet`: `Y* -> Y`, turned (`jets.py:549`), with its inverse; the
engine's seed `w_tilde` (`Y`, turned); and a user's own `c`.

**Where `c` is taken.** 45 functions have a parameter `c`; 42 are these, each declaring `c` in `Y` and its result
in `X*` (or `E*`), consistently:

| family | `c` | result | functions |
|---|---|---|---|
| tangent transposes | `P*⊗V_i` / `P*` / `ℝ`, with `[K]` | `V`, `H` blocks: `X*` | `tv_{probe,apply,entries}_transpose`, the three `utv_` twins, six frontend methods |
| corewise transposes | the same, with `[K]` | core blocks: `X*` | `t3_{probe,apply,entries}_corewise_transpose`, three `ut3_` twins, six frontend methods |
| corewise two-holes | the same, no `K` | core blocks: `X*` | `t3_{...}_corewise_hessian`, three `ut3_` twins, six frontend methods |
| ambient transposes | `V_i` / `ℝ`, no jets | CP factors: `E*` | `t3_{...}_ambient_transpose`, three frontend methods; not through the engine |

Inside the library only the frontend methods call them, as delegation. The fitting layer and the optimizers never
form a `c`: they hand the engine `r` and the weights and ask for `g`, `JtJp`, `Kp`, which is typed correctly (`M`
is applied in the seed step).

**Where the mismatch is.** In the 18 backend wrappers and nowhere else: twelve `HeldVariables(Jp=c)` wanting
`JtJp`, six `HeldVariables(r=c)` wanting `Kp`. `HeldVariables`' docstring records it as a contract: "holding any
vector `c` of `Jp`'s shape as `Jp` (with no direction) gives `J^T` of `M c` ...: this is how the transposes compute
`J^T c` (they pass no weight), `K` read off `c`." So it was chosen, not overlooked, and it is still a `Y` in a
`Y*` slot. With a weight the same call gives `J^T M c` (`experiments/c_typed_routes.py`: 4 times `J^T c` at a full
weight of 2).

**The typed route exists.** The seed slot `w_tilde` is of type `Y`, turned. Holding the turned `c` there and asking
for `g` equals `tv_probe_transpose` bit for bit; asking for `Kp` equals the corewise two-hole bit for bit; orders
`()` and `(2,)`. No metric step is on that path. It lacks `K`: a held `w_tilde` with a stack `K` is refused
("expected (7, 4)"), and `K` is what the `Jp` slot was supplying.

**The other remedy the maintainer names**, dualizing first, also exists: `probe_dual_jet_to_jet(order, turned c,
None, None)` is `Y -> Y*` under the unit metric and returns the same array. It makes the types line up by putting
a metric into a function that needs none.

**Proposed, awaiting the maintainer:** the six two-holes move to the seed slot now; the twelve transposes move
when the engine has a seed entry that carries `K`; the docstring's contract and the lint's exception go. In the
other direction, six doctests and two examples pass a `Jp` or a `z` (type `Y*`) where a `c` is due: under the same
rule those would pass it through the data metric with no weights.

**Ruled (the maintainer, after round 4).**

17. **The seed route**: "enter at the right type". A transpose's and a two-hole's `c` is handed to the engine as the
    seed, of type `Y`, and not held in a `Y*` slot. "No strong preference about whether to move together or
    separately; weak lean to move together." So: the engine gains a seed entry that carries `K`, then all 18
    wrappers move.

Not ruled, and following from the same rule: the six doctests and two examples that pass a `Jp` or a `z` where a
`c` is due.

**No point of the plan is open.** `FOR_THE_REFACTOR.md` lists what the rulings ask of the graded-messages refactor.

## Round 5 (2026-12-03): what the rest of Part 1 does

**Ruled.**

18. **P19 fixes what is stale in the two signature-convention pages and leaves their grammar to the matcher arc.**
    **The `typ.Any` audit goes to the beginning of the matcher arc** (it was planned in Part 1, after K7).

**Left open, by the maintainer:** the doctests and examples that pass a `Jp` or a `z` where a `c` is due: "I will
decide that with the orchestrator when we get to it."

**Deferred to the arc's own design note**, with no cost in waiting: the arc's name and slices; the exceptions for
the functions that accept numpy-style broadcasting; whether inputs newly refused (float or jax masks in eager
mode) become refusals; the reserved keyword names, where the public export lives, whether group names are
capitalised.

**On resuming after Part 1:** the survey counts and line numbers describe the tree at `b7f54141` and before; K5 to
K7 and P17 to P19 rewrite many of the signatures they describe. Regenerate the corpus and the lint counts first
(`tools/extract_signature_comments.py`, `prototype/lint_comments.py --write`).

## A note on the survey data

At 16:19 on 2026-12-03 `survey/signature_corpus.jsonl` was regenerated from the tree at `b7f54141` by an import side
effect of the extractor (since guarded). It differs from the corpus the A and F reports were built on in one way:
105 records of `t3toolbox/optimizers.py` have `line` one higher, the K4 commit having a line more there. The comment
texts are identical, so no count in A or F changes; their `optimizers.py` line numbers from 250 on are one low.
