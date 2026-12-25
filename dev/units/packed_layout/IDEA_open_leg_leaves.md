# For Part 2: how the input leaves meet an open leg

_A note to raise when Part 2 (performance) is planned (`08_ROADMAP.md`, section 4). Written 2026-12-14 at the
maintainer's request, in the redesign of frames, tangents and geometries; moved here when that work was closed out.
Related notes for Part 2: `dev/archive/performance_2026-12-25/IDEA_traced_masks_for_part2.md` (no recompile when uniform ranks change), and
the roadmap's item on sites scanned or vectorized._

## What is in the code

In the sampling engine an open boundary leg runs as extra sample axes: `W' = W + (open legs)`, the plain sweeps
starting from the identity on the leg (slice 9, commit `6a56f700`). The input leaves (`xi` and the dot leaves) do
not depend on the legs. The first build broadcast the sample out to `W'`, so the leaves were computed once per leg
value. The follow-up in the same commit instead gives the sample leg axes of size 1: the leaves are computed over
`W`, and the broadcasting of the contraction interpreter (`jet_contract`) spreads them into the sweeps. One line of
the entries kind's `V_scatter_step` broadcasts an index explicitly, because a scatter-add does not broadcast.

## Why this note exists

That follow-up was asked for by the orchestrating session on the strength of a reviewer's timing: shape `200^5`,
ranks 4, `W = 500`, both legs open, numpy on a laptop CPU (`xi`: 13.2 ms materialized against 1.2 ms; `apply`:
18.1 ms against 6.2 ms). **The maintainer's point: an architectural choice cannot rest on a small microbenchmark on
a CPU.** The library's standing rule is the same (reason analytically; a real study sweeps sizes, numpy against
jax, CPU against GPU). So the choice is recorded here as open, to be settled in Part 2, not as decided.

## What is known without measuring

| | Leaves computed over `W` and broadcast (as built) | Leaves computed over `W'` (materialized) |
|---|---|---|
| work on the leaves | `O(W · Σ N_i n_i)`, independent of the legs | times `r0 · rd` |
| memory held by the leaves | `W · Σ n_i` | times `r0 · rd` |
| work and memory of the sweeps | `W · r0 · rd · (…)` either way: the sweeps carry the legs | the same |
| what the code relies on | size-1 axes broadcasting inside `jet_contract`, and one explicit broadcast in a scatter step | nothing special: every operand has the full sample axes |

What is **not** known, and is the substance of the Part 2 discussion:

- Under compiled jax, a `broadcast_to` followed by a contraction may already be fused, so that the two forms
  compile to the same program; or the size-1 axes may get in the way of something else.
- How each form behaves on a GPU at realistic sizes, and with sharding.
- How each form sits with vectorization over sites, where the step for one site should be regular.
- Whether the leaves matter at all next to the sweeps once the legs are of realistic size: the sweeps carry the
  factor `r0 · rd` in any case.

## The larger question behind it

Running an open leg as extra sample axes multiplies every sweep by `r0 · rd`. The alternative is a leg letter in
each step's contraction string (about 92 strings): the left sweeps then carry only the left leg and the right
sweeps only the right one. That is a larger change to the engine's steps and was left for Part 2 when slice 9 was
planned. The treatment of the leaves should be decided together with it, not separately.

## Cost to change

The broadcast form is a few lines (the widening of the sample at the engine's entry; one line in
`V_scatter_step`). Default calls (no open leg) are bitwise the same either way.

## What else the redesign leaves for Part 2

Choices made for correctness or for plainness, each with a cost that was accepted and not measured at scale. The
maintainer's decision of 2026-12-14 on the leaves: leave the broadcast form in until Part 2.

| Choice | Its cost |
|---|---|
| The engine does not skip the end step of a sweep (`mu[d]`, `nu[0]`), though a closed chain does not read it | one step in `d` per sweep |
| The apply and entries value `z` runs `d + 1` `mu` steps | one more step |
| On a frame, the probe value always goes through the Tucker centers | the route through the frame's last left core is gone |
| The uniform engine reads the point's cores in the left padded width, and each uniform left width covers the right boundary leg | a wider left basis on tensors with a wide right leg |
| Newton-CG applies the projection twice per iteration (the maintainer's decision: stability before a saved projection) | one more projection per CG iteration |
| The rank members of frames and tensors keep no cache | `O(d)` integer arithmetic per call |

**No conclusion about cost was drawn from the redesign.** Everything in it was run on small problems, in numpy, on
a laptop CPU; jax and `jit` were covered by the dispatch tests only.

