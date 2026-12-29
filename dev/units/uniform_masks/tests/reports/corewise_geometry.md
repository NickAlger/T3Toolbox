# `COREWISE`, plain and shared: report

Tests: `tests/uniform/test_corewise_geometry.py` (23) and `tests/uniform/test_backend_corewise_geometry.py` (6). Together they take 2 to 3 s.
They also pass at five other seeds.

No wrong number was found that was not known.

## Findings

**A. `norm` is `inf` or 0 where the square of the norm cannot be represented.** This is row 54 of `findings.md`: `COREWISE.norm` is `coordinate_norm`. It is held by the
expected failure for `coordinate_norm` in `test_core_space_vectors.py`, and not a second time here.

    ut3.COREWISE.norm(1e200 * v, masks)     # inf
    ut3.COREWISE.norm(1e-200 * v, masks)    # 0.0

**B. CI's signature mode will report one new finding on the frontend file, and the fault is the tool's.** A call of `retract` with `masks=None` and a vector with a stack `K` triggers
it, plain or shared. With masks given, or without `K`, it does not (the eight combinations were run one by one).

    ut3.COREWISE.retract(x, v, None)     # v with K = (3,), x with C = (2,)
    # returns not checkable: ... UT3CorewiseGeometry.retract | the tool cannot ask a stated property: ValueError: input operand has more dimensions than allowed by the axis remapping

The call itself is right. The traceback ends in `taken_apart` of `tests/_properties.py`, which puts masks over `K + C` on the point `x`, whose stack is `C`. My reading, not checked: with
`None` given, the only masks it finds in the call are those returned, which are over `K + C`. Until it is repaired, the key has to go on `tests/comment_test_mode_findings.json`, or the
run fails. I changed neither file. There are no other new findings.

**C. A sharing that does not fit is refused without the name of the member called.** Examples, the same from all five members:

    ut3.shared(ut3.COREWISE, 'ab').inner(v, v, masks)    # validate_sharing: shape and sharing disagree on d.
    ut3.shared(ut3.COREWISE, 'aba').inner(v, v, masks)   # (unequal masks) Tucker rank masks must be equal within a sharing group ...

The tests ask for a `ValueError` only, on inputs that are wrong in this one respect. `retract` with a label too few names `ut3_sharing_residual` in safe mode.

**D. Docstrings.**

- `retract`, shared, does not say what unsafe mode returns for a point or a vector that is not tied. The code returns the tied point nearest to `x + v` (the group means of the sum),
  and the older test calls that intended.
- `ufv_share_tucker_coordinates_corewise` is described by its steps and as the twin of the ragged function. What it computes is one line: the orthogonal projection onto the vectors whose
  Tucker cores are equal within each group, which is the mean of each group. The ragged docstring promises a "bitwise fixed point" (row 36).

## Results that stand only in the tests

One, with its argument in the module docstring: the shared `riesz(g)` is the group mean. A tied `v` lies in a subspace, so `g(v)` is the dot of `v` with the orthogonal projection of `g`
onto it, and that projection takes the mean over each group. `test_shared` checks the mean and `test_shared_represents_the_covector` the identity.

## What the older tests check that these do not

| Older check | Why not here |
|---|---|
| `base_point(x)` is the very object `x`; `riesz(g)` holds the very arrays of `g`, padding included | identity of objects, bits and padding. The real entries and the masks are compared |
| the ragged classes, and agreement of the two layers | the uniform layer is defined on its own |
| `randn`: the keyword `zero_padding`, the raw draw, tied when shared | not one of these functions: the family of the random draws |
| `base_point` of a tied point is a fixed point | the mean of equal cores is that core: the definition has it |
| the tensor of a retracted point | the point is its cores, and those are compared |
| the shared result passes `has_shared_tucker_factors` | the real entries are compared with `x + v`, which is tied |
| unsafe mode: which tied point comes back where `x + v` is far from tied (the group means) | the docstring does not state which (D). That the result is tied, and near `x + v` for operands off by 1e-6, is tested |
| `TestTheSharedStart`, `TestValueAndGradient`: optimizers and the gradient of a fit against difference quotients | tests of fitting. What they need of the geometry, that the shared gradient is the mean and not the sum, is `test_shared_represents_the_covector` |

Nothing had to be added after reading them.

## The guidance page, the brief and the reference module

- The brief points to `tests/uniform/test_shared_tied.py`; it is not in this working tree.
- The reference module has no tied vector of the core space, and no way to draw a T3 whose masks are equal within groups and whose factors are not. `tied_vector` and `shared_inputs` here
  do that. `findings.md` row 93 lists the first as asked for already.
- `real_slots` gives the slots over `C`. A vector with a stack `K` needs them over `K + C`, for which the module has the private `_over_K`; the tests have two lines of their own.

## The fault script

Every fault was seen, and no allowed change turned a test red. "Nothing to change": the function returns text or booleans, or (for `junk`) no `UT3Supercores` before its masks. The script
plants nothing in `__repr__`, and only allowed changes in `ut3_corewise_add`, which has no masks and no defaults.

```
target: t3toolbox.uniform.manifold.UT3CorewiseGeometry.__repr__
tests:  tests/uniform/test_corewise_geometry.py
  unchanged                            green    4.0 s
  nudge                                green    3.4 s   wanted green  nothing to change
  junk                                 green    3.1 s   wanted green  nothing to change
target: t3toolbox.uniform.manifold.UT3CorewiseGeometry.base_point
tests:  tests/uniform/test_corewise_geometry.py
  unchanged                            green    3.0 s
  forget:masks                         red      4.6 s   wanted red    seen
  nudge                                green    3.7 s   wanted green  ok
  junk                                 green    3.6 s   wanted green  ok
target: t3toolbox.uniform.manifold.UT3CorewiseGeometry.riesz
tests:  tests/uniform/test_corewise_geometry.py
  unchanged                            green    3.5 s
  forget:masks                         red      4.1 s   wanted red    seen
  nudge                                green    3.3 s   wanted green  ok
  junk                                 green    3.2 s   wanted green  nothing to change
target: t3toolbox.uniform.manifold.UT3CorewiseGeometry.inner
tests:  tests/uniform/test_corewise_geometry.py
  unchanged                            green    3.1 s
  forget:masks                         red      3.6 s   wanted red    seen
  nudge                                green    3.9 s   wanted green  ok
  junk                                 green    3.3 s   wanted green  nothing to change
target: t3toolbox.uniform.manifold.UT3CorewiseGeometry.norm
tests:  tests/uniform/test_corewise_geometry.py
  unchanged                            green    3.8 s
  forget:masks                         red      3.9 s   wanted red    seen
  nudge                                green    2.8 s   wanted green  ok
  junk                                 green    3.8 s   wanted green  nothing to change
target: t3toolbox.uniform.manifold.UT3CorewiseGeometry.retract
tests:  tests/uniform/test_corewise_geometry.py
  unchanged                            green    3.0 s
  forget:masks                         red      4.6 s   wanted red    seen
  nudge                                green    3.0 s   wanted green  ok
  junk                                 green    3.7 s   wanted green  ok
target: t3toolbox.backend.algebra.ut3_operations.ut3_corewise_add
tests:  tests/uniform/test_backend_corewise_geometry.py
  unchanged                            green    3.2 s
  nudge                                green    2.6 s   wanted green  ok
  junk                                 green    2.3 s   wanted green  nothing to change
target: t3toolbox.backend.algebra.ut3_masking.ut3_corewise_add_masks
tests:  tests/uniform/test_backend_corewise_geometry.py
  unchanged                            green    3.4 s
  forget:masks                         red      6.2 s   wanted red    seen
  nudge                                green    2.9 s   wanted green  nothing to change
  junk                                 green    2.2 s   wanted green  nothing to change
target: t3toolbox.backend.algebra.sharing.ufv_share_tucker_coordinates_corewise
tests:  tests/uniform/test_backend_corewise_geometry.py
  unchanged                            green    3.0 s
  forget:masks                         red      5.2 s   wanted red    seen
  nudge                                green    2.8 s   wanted green  ok
  junk                                 green    2.4 s   wanted green  nothing to change
```

## After the check

`corewise_geometry_check.md` planted 47 faults, 5 of them seen by neither file, and one more while reading. All six, planted again in a copy of the library, are now seen.

| Item | What changed |
|---|---|
| `masks_counts_only`, `masks_third_mode`, `masks_first_group`; C1, G3 | in both files the sharing is `aabab`, and the slots of one stack element are rolled by one, at the third mode of a group and in the second group. The ranks stay equal |
| `add_any_width`, C2 | `n` of `dB`, `n` of `dG`, and the left and the right bond of `dG` are each narrowed alone |
| `repr_nothing_shared`, G1 | labels that all differ in `TestRepr`, and `'abc'` among the shared inputs, so `base_point`, `riesz`, `inner`, `norm` and `retract` have it too |
| G2 | in unsafe mode the shared `retract` of operands that are not tied gives a tied point |
| A1 | the third claim, about the plain geometry, is gone |
| B1, F2 | the expected failure for very large and very small norms is gone: `test_core_space_vectors.py` holds it |
| B2, C4 | the two mode sizes now come with equal masks, so each input is wrong in one respect, and the words are no longer asked for |
| C3 | `retract` without a stack `K` among the read-only calls |
| D2, E1 | the tolerance is explained beside it, and a comment says what the zero vector is for |

Not taken:

- **G2, in part: that the tied point is the mean of the sum.** The signature and the docstring promise a tied point and not which one, for operands that break the precondition.
- **E2, the helpers `calls` and `assert_refused`.** The reader finds them fine once learnt; without them five members would be written out in three tests.
- **F1, the identity for the shared `riesz`.** It follows from `test_shared`, but it is the definition of `riesz`, and the mean is a consequence.
- **D1** asks for nothing.
