# Critique r1: docs/howdoi/weights.md

Guard: "ok" in all four check runs (t3toolbox env and tttt env, each against the branch and the
released export). Experiments below were run against both exports, with identical results.

## Findings

### 1. MUST FIX: "Use the frame the singular values belong to" shows the opposite of what it says

The prose (lines 336-339) says the same vector gets a different weighted norm on `MANIFOLD.frame(x)`.
The code prints `True` for `np.isclose(u2.weighted_norm(gk), u.weighted_norm(gk))` (line 350): the
page shows the norms are equal.

What is true: `MANIFOLD.frame(x)` and the `t3svd` frame agree on the up and right coordinates and
differ on the down and left ones. With the plain singular values as the metric, the weighted norms
differ by 7-40% (3- and 4-mode inputs, seeds 0-2). With the reciprocal (the page's `gk`), the
difference is small, because the small singular values dominate: 7.8e-9 relative on the page's
example, 1e-12 to 1e-6 on the others, but up to 2e-2 when only the down family is weighted. Exact call
on the page's setup:

```
sw = t3t.T3FrameWeights.from_t3weights(s)
np.isclose(u2.weighted_norm(sw), u.weighted_norm(sw))     # False
float(u2.weighted_norm(gk) / u.weighted_norm(gk) - 1)     # 7.8e-09
```

Suggestion: show the difference with `sw` (prints `False`). Keep the advice to use the `t3svd` frame.
Do not imply the reciprocal is safe on another frame; if you mention it, say the gap is small but
not zero.

### 2. MUST FIX: the frontend T3 sections put the singular values on cores in the wrong gauge

`T3Weights` multiply the cores, so a weighted norm depends on the representation, not only on the
tensor. The singular values weight the cores of the `t3svd` result (the `from_t3svd` docstring:
"The σ's are per-coordinate **in the T3-SVD gauge**"). The backend section does this right (line 573:
`x, tucker_sv, tt_sv = t3_svd.t3svd(x)  # ... in the t3svd gauge`). The frontend sections ("Singular
values as weights", "Weights for sums and products", "Uniform Tucker tensor trains") absorb
`from_t3svd(x)` into the random-gauge `x` itself. Page setup:

```
s = t3t.T3Weights.from_t3svd(x); xs, _, _ = x.t3svd()
np.allclose(xs.to_dense(), x.to_dense())                                     # True
np.isclose(t3t.t3_weighted_norm(x, s), t3t.t3_weighted_norm(xs, s))          # False
t3_weighted_norm(x, s.reciprocal()), t3_weighted_norm(xs, s.reciprocal())    # 1.86e-13, 8.17e-14
```

Over three seeds the ratio was 2 to 100 for `s` and 2 to 44 for the reciprocal. The intro's "weights a
T3 as a tensor" and line 137 ("returns the singular values ... as weights") will lead a reader to
`t3_weighted_norm(x, T3Weights.from_t3svd(x))` and a meaningless number.

Suggestion: in "Singular values as weights", take `x` from `t3svd` first and say in one sentence why:
a weighted norm depends on the cores, and the singular values belong to the cores `t3svd` returns.
Show the `False` above. Then the paragraph "Pair them with the `t3svd` result instead" becomes the
main recipe rather than the fix for non-minimal ranks; `from_t3svd(x)` is a shortcut for when `x`
already came from `t3svd`. Do the same in the uniform section (`ux.t3svd()` exists in both exports)
and in the intro sentence. Note for writer_notes: `docs/weighting.md`'s first example and the scope
line "use that or a minimal-rank `x`" pair `from_t3svd(x)` with an unrounded `x` in the same way.

### 3. MUST FIX: two uniform checks are vacuous

Lines 461 and 518 compare GK-weighted T3 norms of size 1.9e-13 with `np.isclose`, whose default
`atol=1e-8` makes any two numbers that small "close". With the page's setup,
`np.isclose(t3t.ut3_weighted_norm(ux, uw.reciprocal()), 0.0)` is `True`, and so is the same call at
line 518. The values do agree (`atol=0` also gives `True`), but the checks prove nothing as written.
Suggestion: pass `atol=0` (or compare a ratio). Check any other `isclose` you add under finding 2 the
same way.

### 4. SHOULD FIX: lossless `t3svd` keeps zero singular values, and their reciprocal blows up

The page tells the reader to pair the weights with the `t3svd` result of a sum (lines 196-203) and
then use the reciprocal. When the sum has lower rank than its representation, the lossless call
keeps exact zeros, as `rounding.md` says:

```
z = x + x; zm, ts, tts = z.t3svd()
zm.ranks                                                        # ((6, 10, 4), (1, 6, 4, 1))
[max(a) for a in T3Weights(ts, tts).reciprocal().tucker_weights] # 1.3e30, 7.6e30, 8.0e14
z.t3svd(rtol=1e-10)[0].ranks                                    # ((3, 5, 2), (1, 3, 2, 1))
```

"Absorbing the reciprocal undoes absorbing the weights" (line 161) also fails there. Suggestion: one
sentence and the `rtol` call: round with a tolerance before taking the reciprocal; link
`rounding.md#choose-ranks-from-the-singular-values`.

### 5. SHOULD FIX: say "matricization" for Tucker edges, and name the unfolding at each TT edge

The claim is correct. I checked every Tucker and TT edge, plus both boundary weights, against dense
SVDs: 4 modes (minimal, non-minimal Tucker ranks, `x + x`, `x + y`) and 5 modes (`x + y`), seeds 0-2,
both exports. Extra zero singular values are kept as in finding 4. But the glossary and
`orthogonalize.md` call the Tucker-edge matrix the mode-`i` **matricization** and keep **unfolding**
for TT edges. The page says "mode unfoldings" (line 139) and `# mode-1 unfolding` (line 146).
"Sequential unfoldings" does not say which one belongs to edge `i`. Suggestion: "the Tucker weights
are the singular values of the mode-`i` matricizations, and TT weight `i` those of the unfolding that
separates modes `0..i-1` from the rest", linking the glossary entries or `orthogonalize.md`.

### 6. SHOULD FIX: the uniform Kronecker cells say "none" where a function exists

`UT3Weights.kronecker` and `backend.ut3_operations.ut3_kronecker_weights` exist in both exports.
`ut3_kronecker_weights` is in the API reference ("Everything used on this page") but is not used
anywhere on the page. There is no uniform elementwise product, so the weights have nothing on the
uniform layer to fit. Suggestion: name both in the cells with "(no uniform product to absorb
into)", and either use `ut3_kronecker_weights` or drop it from the API reference.

### 7. CONSIDER: the ragged backend "Reciprocal, square root" cell gives only the reciprocal

Add `tuple(tuple(np.sqrt(a) for a in f) for f in w)`, so the backend columns cover the whole row.
The same applies to the tangent table.

### 8. CONSIDER: drop `eval` from the stacked `K + C` block, and say what bare variations do

Copy-pasting the `for call in [...]: eval(call)` loop (lines 421-425) gives a reader nothing usable.
Two plain `try`/`except` blocks, or just the `u.weighted_norm(gk_kc)` one (the table already names
`check_fw_pair`), are shorter and copyable. Also, `t3t.fv_absorb_weights(u.variations, gk_kc)` runs
without error, because bare variations have no frame. The page offers it for bare variations at line
280. One clause here ("on bare variations nothing can check this") would warn the reader.

### 9. CONSIDER: an unstacked metric on a `C`-stacked tangent raises

Lines 377-388 show that unstacked `T3Weights` broadcast over a stacked T3. The obvious next guess, an
unstacked `T3FrameWeights` on a tangent at a stacked frame, raises:
`u.weighted_norm(gk.unstack()[0][0])` with `C = (2, 3)` gives
`ValueError ... () = weights.stack_shape != (2, 3) = frame.stack_shape`. One sentence would stop the
reader from expecting the two kinds to behave alike.

### 10. CONSIDER: length

Each section serves this task, which exists in all eight cells, so I would not cut a section. To make
room for findings 2 and 4:

- the `eval` block (finding 8);
- in "Uniform tangent vectors", the `weighted_inner` line (line 541), which repeats the ragged check;
- the "Weights of a sum" frontend-uniform cell's "[backend sum only]" link: use the clearer words
  "fits `ut3_add`, not `+`".

Keep the "Written out" loop (lines 295-307). It is the only place that shows which weight goes on
which leg.

### Checked and correct

- The stacking rule holds for `C = (2, 3)` and `K = (4,)`, ragged and uniform: the metric carries `C`,
  `weighted_norm` gives `K + C`, and each element matches its unstacked twin.
  `fv_weighted_norm(..., 3)` gives `(4, 2, 3)`. `absorb_weights` and `weighted_inner` raise on a
  `K + C` metric, like `weighted_norm`.
- The uniform `reciprocal` on padded weights (`n=5, r=4`, stacked): the padding stays zero, the real
  slots equal `1/σ`, and the result is finite. The frame-weight `reciprocal` is also finite. The
  uniform `t3svd` frame gives the same weighted norms as the ragged one, with both `σ` and `1/σ`.
- Every column heading links to a section that runs that column. Every API target imports (guard).
  The landing-page anchors in `writer_notes.md` match the headings. `from_t3svd(x, sharing=...)` gives
  equal weights within a group on a tied `x`.

VERDICT: REVISE
