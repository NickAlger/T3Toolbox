# U8. Boundary conventions across the library

**Status, 2026-12-22: decided and built, but for one step; see `START_HERE.md`.** What follows is the record from before.

**Purpose.** Decide the default environment of a boundary leg (closed with ones, or open) and how a boundary argument
is written, then apply that to the ~35 functions with `left_boundary=` / `right_boundary=` and to the sampling
functions. This is the first of the three units of the planned "graded boundary messages" (with U9 and U11): it is a
principle the engine must be given, and it reaches far outside the engine.

**Words.** A T3, frame or tangent is "a segment in an environment" (`CLAUDE.md`): the caller knows the rest of the
network. A boundary leg (the first or last TT rank) is **open** (left as an axis of the result), **closed with ones**,
or **closed with a vector** the caller gives. Today the default is `'ones'`.

**Kind of session.** Interactive decisions with the maintainer, then mostly mechanical independent work. **Size:**
medium, with a wide reach. **Depends on:** U2 (the annotations, since this changes many signatures). **Waiting on
it:** U9 (the engine at its boundaries).

**Standing word of the maintainer.** Never propose forcing boundary size 1: arbitrary boundary ranks stay ("a hard
no" on forcing them to 1). On preconditions (2026-12-20): "Boundary conditions are only enforced where necessary. If a
function needs legs of size one, we enforce it right there in that function, and we do not allow the requirement to
creep outwards to other functions or classes. The question of whether to squash and proceed or raise is made on a
case-by-case basis; we have not found a general rule."

## The framework, proposed 2026-12-22

**Read `framework_2026-12-22.html` first**: a chain as a matrix of tensors, an environment as what a neighbouring piece would send, the default, the sum, four frameworks compared, and six
decisions for the maintainer. Not decided, nothing built. The numerical checks are in `checks/` (the first three use numpy alone). U14 (rank 0, `d = 1`) is in its part 8; for U9, part 2: the four kinds
of engine message are the coefficients of one polynomial.

Found on the way, both on wide legs, both wrong without a word, **fixed 2026-12-22**: sampling on a stack read an array `(W, r)` as one vector per T3 when the sizes agreed (now
`(r,)` or `W + C + (r,)`, nothing between); and `x.resize(x.shape, *x.continuation_ranks())` changed the tensor (now refused on a closed wide leg). **Left:** a tangent's `to_dense` takes `(r,)`, `C + (r,)`
or `K + C + (r,)`, so `(K, r)` can be read as `C + (r,)` in the same way. A tangent's environment is its point's, so `C` is the natural stack, and the question is whether `K + C` has a meaning there.

**The maintainer's first reaction (2026-12-22):** the idea "seems about right", with one concern: what is said by nothing depends on the size of the leg, which "does not play nicely with rank-1 Tucker
tensor trains, which are a practically important case (starting point for rank continuation, one term in a canonical decomposition, etc). The ideal design would handle this kind of boundary, and maybe even
the rank-0 boundary, naturally without special cases."

The answer proposed: `true_and_cut_ends_2026-12-22.html`. An end is a true end (no leg) or a cut end (a leg of any size, 0 and 1 included), a fact the object records; then nothing depends on the size of a
leg and nothing needs stating. Prototype: `checks/ends_true_or_cut.py`. **Not adopted** (below).

**Decided by the maintainer, 2026-12-22, after reading both.** "Overall the design is excellent", "particularly the idea of the environment sending task-specific messages, and the polynomial interpretation".
- **No open/closed data on the objects**: "this doesn't help things at all in the backend, and the backend is very important". The objects "are intentionally oblivious to their environment, and the user
  supplies the environment information as needed". The architecture is that of B and C.
- **Defaults are local**: "if we were working in a programming language that did not allow default values for function arguments, the user would always provide the environment and B and C would collapse to
  a single item. I like this framing because it keeps choices local. If, later, one choice becomes better for unforeseen reasons, or in a new function, we just change the default in that function".
- **A default does not depend on the size of a leg.** "Raising if the meaning is unclear for size greater than one is acceptable but ideally would be avoided."
- Next, by his word: "inventory each function and decide what is the most useful default for it". That is `defaults_2026-12-22.html`, with five questions; `checks/defaults.py` runs what it claims.

## Items

Sources: `GBM` = `dev/units/engine_boundaries/graded_boundary_messages.md`; `SEG` =
`dev/units/engine_boundaries/SEGMENTS_AND_ENVIRONMENTS.md`; `LF` = `dev/archive/howdoi_pages_2026-12-05/LIBRARY_FINDINGS.md`;
`SR` = `dev/archive/simplification_surveys_2026-12-08/README.md`. The relevant parts of GBM are also in `carried_over.md`.

| # | What | Came from | Checked | Kind |
|---|---|---|---|---|
| 1 | The default environment, ones or open. The maintainer, 2026-12-14: "we need to do this eventually". And how a boundary argument is written: `None` / `'ones'` / a vector is "somewhat awkward" (2026-12-15, in his words in `carried_over.md`); one idea, not decided: `'ones'` / `'open'` and no `None`. The default is not to be changed before he decides | GBM "Open"; SEG §4 item 10 | read (defaults are `'ones'`) | D (wide reach) |
| 2 | `t3m` with a truncation closed its operands' legs with ones. Since 2026-12-22 `form_then_round` and `inplace_fused` keep wide legs, by the rule that nothing is squashed unasked. `swap` refuses them: agreed by the maintainer as a limitation, "even better if it is generalized to work with an arbitrary environment". Its chain joins the two right legs, so it would need more swaps to carry the legs. Boundary arguments: not added | GBM "Open"; U2 | ran | F |
| 3 | A second look at the redesign's boundary calls (the maintainer, 2026-12-13: they stand, and are worth revisiting): partial `sum`; `+`, `*`, `to_t3`, retract without boundary arguments; truncation squashing a closed leg first; metric members refusing an array; `squash_tails` on frames; optimizers closing a T3 start's wide legs; rank functions; uniform closing vectors | SEG §4 item 9 | no | D |
| 4 | Small boundary behaviours chosen with only vectors in view: `x + s` on an open leg; `concatenate` meaning two things; `allclose` / `to_vector` without boundary arguments; ambient transposes' open legs; uniform stacks with different real leg lengths; size-1 data on open legs; `has_minimal_ranks()` on a wide leg (table in `carried_over.md`) | GBM; SEG | no | D |
| 5 | `left_orthogonalize_tt_cores()`'s result is not `is_left_orthogonal()`; with boundary ranks above 1 the centre core does not hold the norm (1082.9 against 1531.4): what the two mean with wide legs (LF #73, S5) | LF | ran | D |
| 6 | No frontend left/right-form call; the uniform layer has no `orthogonalize_relative_to_*` (LF #74), after item 5 | LF | ran | F |
| 7 | The uniform `from_point` message on wide boundary legs speaks of minimal rank (LF S14) | LF | ran 2026-12-21: fixed, it names the boundary legs | done |
| 8 | T2, a rule for the boundary ranks of every result: closed as settled by `docs/boundary_legs.md` (the maintainer, 2026-12-20), "but these are subject to re-consideration in graded boundary messages units" | SR T2 | — | closed; may reopen |
| 9 | **FIXED 2026-12-22 (`6a97c5a8b`).** **The uniform `retract` fails when an open right leg is wider than the padded left width.** `utv_retract` pads the result to `rL` (`ut3_pad_ranks(..., frame_data[2].shape[-1])`), but at bond `d` the leg is `R`'s. `T3.randn((9,8,7),(3,3,2),(4,3,2,6))`, its base point with both legs open, `UT3BasePoint.from_t3basepoint(p)` with the default padding, then `retract`: `ValueError: ut3_pad_ranks: target dims ... must be >=`. Fine on the ragged layer, and from a uniform T3's own `base_point`, where `rL = rR` | U2, the uniform notation | ran | F |
| 10 | `allclose` of two T3s is "a kind of proxy for norm(x.to_dense()-y.to_dense()) being small" (the maintainer, 2026-12-22), so it closes the legs with ones, and says so. "When we work on the boundary legs, it may gain boundary arguments." With open legs the two must have legs of one size, and the difference identifies them slot by slot | U2 | ran | F |
| 11 | Two uniform T3s joined at a leg with different masks. `concatenate` refuses (the maintainer, 2026-12-22, firm: matching by order is one choice among the permutations). `inner` with an open leg (`ut3_zipper_boundary`, `None`) pairs the real slots by order, as `to_t3` does. Is that the same case, or is the order there the leg's own index? | U18 | read | D |

## Records not to plan from

- The order "this arc's place among the arcs is not set" (GBM's header): it is set now (`dev/HANDOFF.md`).

## Read first

`docs/boundary_legs.md`; `docs/contributor/boundary_internals.md` (what holds for every caller today without the code
relying on it); `dev/units/engine_boundaries/SEGMENTS_AND_ENVIRONMENTS.md` and `SEGMENT_VIEW.html`; `carried_over.md`.

## Questions for the maintainer

1. The default environment, and how a boundary argument is written (item 1).
2. Each of the redesign's boundary calls (item 3).
