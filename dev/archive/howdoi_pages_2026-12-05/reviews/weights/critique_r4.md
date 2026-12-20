# Critique r4: docs/howdoi/weights.md (after the maintainer's ruling to remove singular-value material)

Guard: "ok" in all four check runs (t3toolbox env and tttt env, each against the branch and the
released export). The six program files in `examples/howdoi/weights_*.py` are all linked from the
page, and the page links no others.

## Removal check

I searched the page and all six programs for `t3svd`, `svd`, `singular`, `Grasedyck`, `Kramer`,
`gk`, `sigma`, `σ`, `depends only`, `belong`, `sharing` and `orthogonal_representations`:

- `from_t3svd`, `from_ut3svd`, `t3svd_orthogonal_representations`, `t3svd`/`ut3svd`,
  `already_left_orthogonal`, Grasedyck–Kramer and `gk`: none left, in the prose, tables, programs,
  See also or API reference.
- "Belongs" survives once (line 538: the backend does not check "that the metric belongs to the
  frame"). That is about structural fit, not singular values, so it is correct and should stay.
- `t3_orthogonal_representations` / `ut3_orthogonal_representations` remain, without
  `already_left_orthogonal`, as the backend's way to build a frame. That is correct.
- Singular values are mentioned in two places: the intro sentence (line 12, the required one) and
  the See also entry for Edge weighting ("... and weights built from singular values"). See
  finding 1.

## Re-tested on other inputs (4 modes, stacks, both exports, both environments)

All of these held:

- **Depends on the representation, not only on the tensor.** I regauged a TT bond of a 4-mode T3
  (`G1 M`, `M⁻¹ G2`). The dense tensor was equal, and the weighted norm with hand-made weights was
  different (`atol=0`).
- **Reciprocal and square root.** With weights of the form `rand + 0.5` on a 4-mode T3 stacked
  `(2, 3)`, absorbing `w` and then `w.reciprocal()` gives back `xs`. Absorbing `w.sqrt()` twice
  equals absorbing `w` once.
- **`concatenate` and `kronecker`.** With a stack `(2, 3)` and 4 modes, and different ranks for `x`
  and `y`: `absorb(x + y, w.concatenate(wy))` equals `XW + YW`, and
  `absorb(x * y, w.kronecker(wy))` equals `XW * YW`.
- **"It fits tangent vectors at a point with minimal ranks"** (line 202). At a minimal 4-mode point
  the metric is consistent. At a point with non-minimal Tucker ranks (3, 4, 4, 3), it is not, and
  `weighted_norm` raises `(3, 4, 4, 3) = weights.up_ranks does not match (2, 4, 4, 2)`. The
  sentence is correct and useful.
- **Stack rule.** With `C = (2, 3)` and `K = (4,)`, the result has shape `(4, 2, 3)`, and an element
  matches its unstacked twin.
- **Uniform padding guard.** I padded a stacked 4-mode uniform T3 above its ranks (`n=5, r=4`).
  `reciprocal` gives finite supercores, and the uniform weighted norm equals the ragged one with
  the reciprocal weights (`rtol=1e-8, atol=0`).
- **Hand-made weights.** All are positive (`rand + 0.5`) and of the right lengths. The uniform
  backend's `random_weights` multiplies by the masks, so the padding is zero. Every printed output
  is a shape, a rank or a boolean, and every value comparison uses `atol=0`. The outputs do not
  depend on the machine.

## Tables and the landing-page entry

No leftovers in either table. The rows "Weights from the singular values" and "Frame and singular
values" are gone. The new "Make weights" row is right in all four columns, including
`UT3Weights(tucker, tt, masks)` and the backend uniform "two supercores and the T3's masks", which
the backend uniform section runs. Every column heading still links to a section that runs that
column. The proposed landing-page entry in writer_notes.md has no singular-value or frame links.
Its anchors (`#reciprocal-and-square-root` and the rest) match the headings.

## Findings

### 1. CONSIDER: cut the singular-value clause from the See also entry

The ruling asks for exactly one sentence on this. The See also item reads "[Edge weighting]: the
design of both kinds of weights, and weights built from singular values." Dropping ", and weights
built from singular values" leaves the intro sentence as the only mention. The clause is accurate
and harmless, so I am not making it a condition.

### 2. CONSIDER: two stale lines in writer_notes.md "Left out, and why"

These are in the review record, not on the page:

- "Sharing (`from_t3svd(x, sharing=...)`, ...): one sentence plus a link to `sharing.md`." The page
  no longer has that sentence.
- The converting-weights item refers to the table row "weights by hand", which is now "Make
  weights".

Update both so the record matches the page.

VERDICT: SIGN OFF
