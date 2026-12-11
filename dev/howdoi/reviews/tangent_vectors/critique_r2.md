# Critique, round 2: tangent_vectors.md

The guard prints "ok" on both exports (main and branch).

## Round-1 findings, checked by running code

- **1 (MUST FIX): resolved.** The stack-aware cells are right beyond the page's own example. I ran
  them with a frame stack `C = (2,)` and a tangent stack `K = (3,)` on `(5,6,7)/(2,3,2)/(1,2,2,1)`,
  seed 3, on both exports:
  - the ragged cell, `corewise_stack_scale(u, 1 / corewise_stack_norm(u, 2))`, gives all six dense
    norms equal to 1;
  - the uniform cell, `s = utv_corewise_inner(u, u, 2) ** 0.5` with `s` of shape `(3, 2)` and
    `u[0] / s[..., None, None]`, `u[1] / s[..., None, None, None]`, gives all six norms equal
    to 1.

  The broadcast is correct because the core index `d` leads the supercore. The sentence that
  explains why the plain `corewise_norm` fails on a stack is accurate.
- **2 (SHOULD FIX): resolved.** The table now has separate `MANIFOLD.inner` and `MANIFOLD.norm`
  rows, and they match `docs/numerical_contracts.md`.
- **3 (SHOULD FIX): resolved.**
  - Both backend programs build their points with `t3_corewise_randn` / `ut3_corewise_randn`.
  - `fv_variations_unit` is run.
  - The uniform point cell `(frame[0], frame[3], frame[4], (frame[5][0], frame[5][3]))` is run
    and checked against `X`.
- **4 (SHOULD FIX): resolved** (line 93).
- **CONSIDER items 5 to 12:** all taken.

New passages, re-tested on other inputs:

- **"Two frames of the same point are different tangent spaces."** I checked this on seeds 0 to 5
  and three structures, including a non-minimal one, `(6,6,6)/(4,4,4)/(1,2,2,1)`, where `t3svd`
  also changes the stored ranks. In every case `+` raises, and `transport` to the other frame
  leaves the dense tensor unchanged. Both exports agree.
- **The uniform corewise retraction** matches `UNIFORM_COREWISE.retract`.

## Length

The page is 995 lines; the exemplar is 931. The 58 added lines are what round 1 asked for:

- the stack-aware normalization in both backend programs;
- the same-point transport block;
- the run of the uniform corewise retraction;
- the `fv_variations_unit` line.

Each one closes either a silent wrong answer or a trap that a user doing this task will meet.
Cutting any of them would bring back a gap, so the length is justified. No section needs cutting.

## Findings

1. **CONSIDER: the See-also and Transport links misquote the checking page's title.** They say
   "How do I check a result and compare two objects?". The page's heading is currently "How do I
   check a result against the dense tensor, and compare two objects?". That page is still in
   progress, so match its title once it settles.

2. **CONSIDER: the create.md See-also line promises "build a tangent vector from your own
   cores".** `create.md#tangent-vectors` only re-pairs a loaded frame with loaded variations.
   "save and load one" alone would be accurate.

VERDICT: SIGN OFF
