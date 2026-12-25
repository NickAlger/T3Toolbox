# Idea for Part 2 planning: no recompile when the ranks of a uniform object change

Nick, 2026-12-04. **Pick this up when planning Part 2 (performance) of the graded-messages
refactor.** It is a note, not a plan: nothing here is designed or decided.

## The situation today

A jitted function of a uniform T3, frame, variations or tangent vector recompiles whenever the
ranks change, even when the padded sizes `N`, `n`, `r` stay the same. The rank masks are host
boolean arrays, static structure in the jit cache key (hashed by value); a traced mask is refused.
The facts, with trace counts under both supported jax versions, are in
`dev/units/performance_options/jit_recompile_scout.md`.

## The idea

Let the padded size `r` grow rarely and in big steps (20, 40, 60, ...) while the ranks grow often
and in small steps (5, 10, 15, 20, 25, ...), with no recompile between the big steps. That needs
the masks to be traced data, at least somewhere.

## Nick's thoughts on scope

- Look for a clean way that does not re-architect the whole uniform layer. If there is one,
  Part 2 is the time to do it.
- It could be done in a limited way, for the operations that matter to fitting only.
- **The backend sampling functions look like the easy case:** they mask only on input and on
  output, so making them work with traced masks may be straightforward. Then the CG loop inside
  Newton-CG could be jitted on traced masks, and would not recompile when the ranks change.
- **Retraction and orthogonalization are less clear.** Nick is not sure they can take traced
  masks.

## What already exists (from the scout, 2026-12-04)

- `backend/linalg.py::pad_safe_svd` accepts traced masks, and
  `tests/test_dispatch.py::test_jit_pad_safe_svd` shows one compile covering every mask pattern.
  Every caller passes host masks today, and no T3-level operation accepts traced ones.
- `dev/archive/graded_messages_2026-12-05/PACKING_PLAN.md` (about line 403) notes in passing that masking by `where`
  "would work with traced masks".
- The current plans keep today's behaviour on purpose: `dev/archive/graded_messages_2026-12-05/PART1_PLAN.md`
  (about line 2451) and `TARGET_DECISIONS.md` (about line 2826) both say "a rank change
  recompiles, as today".

## If it is done, the documentation to update

`docs/howdoi/numpy_jax.md` ("What recompiles", "Uniform objects under jit"), and the sentences in
`ragged_uniform.md`, `ranks.md` and `rounding.md` that say a change of ranks recompiles. The
numpy_jax page prints trace counts, so its drift guard will fail when the behaviour changes.

## When to grow the padded size (Nick, 2026-12-04, with a first analysis)

If recompiling is decoupled from the ranks, the remaining question is when to raise the padded
size `R`, and by how much.

**Nick's observation.** A fixed chunk schedule (`R = 20, 40, 60, ...`) is the obvious choice but
not the right shape. The compile costs about the same at every size, while an operation costs
more as the ranks grow. So at low ranks a compile is expensive relative to the work, and at high
ranks it is negligible. The ideal schedule recompiles more often at high ranks, something like
`R = 20, 30, 35, 37, 39, 40, 41, 42, ...`, and ends up recompiling at every rank change. He
suggests looking at the ski-rental problem: measure the compile time and the operation times, and
decide adaptively.

**A first analysis (Claude's, not checked by measurement, nothing decided).**

- *The offline problem is lot sizing.* A compile is a fixed setup cost `K`. Padding is a holding
  cost: an operation at padded size `R` with true rank `r` costs `c(R)`, of which `c(R) - c(r)` is
  wasted. Choosing the sizes `R_1 < R_2 < ...` to minimize compiles plus waste is the dynamic
  lot-sizing problem (Wagner-Whitin), solvable exactly by dynamic programming when the future is
  known.
- *The continuous approximation gives a square-root rule.* If `m` operations are done per unit of
  rank growth, a chunk of width `D` at rank `r` costs about `K / D + m c'(r) D / 2` per unit of
  rank, minimized at `D*(r) = sqrt(2 K / (m c'(r)))`: the economic-order-quantity formula. With
  `c(r) ~ r^p` this is `D* ~ r^(-(p-1)/2)`: chunks shrink like `r^(-1/2)` for quadratic work and
  like `1/r` for cubic work. Once `D*` falls below the rank increment of the continuation, every
  rank change recompiles. That is the shape Nick describes.
- *Contrast with a growing array.* A dynamic array grows geometrically because its fixed cost (the
  copy) grows with the size. Here the fixed cost is constant and the waste grows with the size, so
  the increments shrink instead.
- *At the optimum the two costs are equal:* `K / D* = m c'(r) D* / 2`. That suggests an online rule
  that needs no model of the future: keep the time wasted on padding so far about equal to the
  time spent compiling so far. Wasted more than compiled: take smaller steps. Compiled more than
  wasted: take larger ones. This is the break-even idea of ski rental (rent until the rent paid
  equals the price) applied to a repeated decision.
- *The cleanest ski-rental case is the end of a run.* When the ranks stop growing and a long
  polishing phase begins at an over-padded size, each operation pays the waste (rent); one compile
  at the tight size ends it (buy). Recompiling once the accumulated waste equals `K` costs at most
  twice the best choice in hindsight, without knowing how long the phase will last.

**Things that could change the answer.**

- `c(R)` may be nearly flat at small sizes on a GPU, where overhead dominates. Then padding is
  almost free there and big chunks are right; the power law only starts later. Measure `c`, or at
  least its slope, instead of assuming a power.
- The waste needs `c(r)` at a size that is never run. It has to come from a fitted model of `c`
  (two or more sizes), or from the known complexity.
- A persistent compilation cache makes a size that was compiled before nearly free. That favours
  a fixed lattice of sizes shared across runs over fully adaptive ones.
- Memory. Padding costs memory as well as time, and memory has been the binding limit before.
  The headroom needs a memory cap, whatever the time-optimal step is.
- There are three padded sizes (`N`, `n`, `r`), not one.
- Whether to make any of this automatic. The project's standing preference is to reason about
  performance analytically and to expose regime-dependent choices as documented options, so a
  schedule the user can set, with a model-based default, may be better than a hidden controller.
