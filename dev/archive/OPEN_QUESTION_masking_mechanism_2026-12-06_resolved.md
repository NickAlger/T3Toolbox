# OPEN QUESTION — how should the uniform layer mask: by multiplying, or by selecting?

> **RESOLVED 2026-12-06 (Nick): there is no rule.** Padding is don't-care junk, as in the released library. Some
> functions zero it on output, and no guarantee is made. Some functions are safe with `nan` or `inf` in the padding,
> many are not, and no guarantee is made. Padding may be zeroed by selection, by multiplication or any other way.
> The guidelines page on zeroing (`docs/contributor/padding_zeroing_guidelines.md`, 2026-12-05) was withdrawn the
> same day. This note is kept as the record of the question.

*Opened 2026-12-05, out of the packing sub-arc (slices K0 to K7) and the work on padding that followed. A standing
question, not a thread: per `CLAUDE.md` it is unresolved rather than superseded, and must not be archived until it
is answered. It is the maintainer's to decide. Until he does, nothing is converted from one mechanism to the other.*

## The question

A uniform object is padded arrays plus masks. To keep the padding out of a result, code can **multiply** by the
mask (`x * m`) or **select** with it (`where(m, x, 0)`). The library does both today, in different places, and the
two have different consequences. Which should it be, and where?

## Where things stand

- **Most of the uniform layer multiplies.** Three functions apply the masks and almost everything goes through
  them: `ut3_masking.ut3_apply_masks`, `ufv_masking.ufv_apply_frame_masks`, `ufv_masking.ufv_apply_variations_masks`.
  Because `0 * nan` is `nan`, this comes with a documented contract: the padding of a uniform tensor's cores must
  be finite (`docs/uniform_equivalence_contract.md`, "What the padding may hold").
- **The sampling layer selects**, since slice K5 (2026-12-04): the engine, the fitting oracle's own sums and
  `ut3_unscale_coordinates` select every input by its mask, so the padding of data may hold anything, `inf` and
  `nan` included. A few places added since (the masked corewise functions, the uniform tangent's inner product, the
  corewise geometry's `retract` / `project`, `utv_to_ut3`) also select.
- **The masks are host numpy booleans** (static structure, a jit cache key by value), a decision of 2026.

## The history, in the maintainer's words (2026-12-05)

Masking by multiplication is how it was done for a long time, and selection was avoided. "This derives from an
ancient research version of this code, from years ago, where the masks were float arrays. The advantage of that
was it provided a unified mechanism for masking and weighting, and that it allowed for masks to be traced device
arrays so rank changes could happen without recompiling, as long as the supercore shapes remained constant. This
went back and forth with different approaches. Finally this summer or maybe late this spring, as I was taking my
old code and turning it into a proper library, we went with host boolean masks, for a variety of reasons. We are
considering resurrecting the idea of rank changes without recompiles in the performance arc Part 2, perhaps in a
limited sense. The selection rule from K5 cuts against the main way masking has been done for a long time. That
said, it does deal with nans correctly."

## What is known

- **With finite padding the two give the same real values.** They can differ in the sign of a zero (`-3.0 * 0` is
  `-0.0`; a selection gives `+0.0`); K5 measured that when it changed the sampling engine.
- **With `nan` or `inf` in a core's padding, the multiplying code fails.** A survey measured it
  (`dev/zeroing_validation/LIBRARY_SURVEY.md`, findings R3 to R6): about forty public calls return `nan`, raise
  `LinAlgError` or flip a verdict; that includes `x.allclose(x)` and the same-frame guards. A scratch patch of
  about sixteen lines that switched the three functions to selection fixed all but two of the measured cases. It
  was not run against the test suite. Objects the library makes have zero padding, so this only concerns arrays a
  caller built by hand, or a bug upstream.
- **Selection does not require host masks.** A `where` takes a traced boolean or a float mask as its condition. So
  selection by itself does not rule out masks that change without recompiling; what rules that out today is the
  choice of host boolean masks.
- **Multiplication unifies masking with weighting**, which selection alone does not. Both at once would be
  something like `where(m != 0, x * m, 0)`.
- **Under automatic differentiation a selection has a trap:** selecting a product (`where(m, x * y, 0)`) gives
  right values but a `nan` gradient when the unselected slots hold `nan`; selecting each operand first does not.
- **Cost** is one elementwise pass either way.

## What it touches

- Part 2 (performance): whether ranks can change without a recompile, and so whether masks stay host constants.
- The weighted layer, if masks and weights were ever unified again.
- The contract in `docs/uniform_equivalence_contract.md` (finite padding in cores) and whether it stays.
- `docs/contributor/padding_zeroing_guidelines.md` is deliberately silent on the mechanism: it says the padding
  must be masked out before it is read, not how.

## Until it is answered

- New code uses the mechanism its module already uses. Do not convert product masks to selections, or the
  reverse, as a side effect of other work.
- Fixes for results that depend on finite junk go through the existing mask functions (as the fixes of
  2026-12-05 did).
