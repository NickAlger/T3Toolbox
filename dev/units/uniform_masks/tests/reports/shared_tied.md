# Shared factors, one: report of the writer (w43)

`tests/uniform/test_shared_tied.py` (37 tests, 2 of them expected failures) and `tests/uniform/test_backend_shared_tied.py` (19, 4 expected failures). About 5 s together. They pass at four other sets of seeds. In the signature test mode the run gives 5 findings, all on the committed list.

## Findings

**1. A nan can count as "shared" or "tied".** Reproduced. `ut3_sharing_residual` is 0 when the *first* factor of a group has a nan: `denom > 0` and `num > 0` are both false, which is read as "both are zero". With the nan in another factor the residual is nan and the answer is right. `ufv_tied_coordinates_residual` is 0 for coordinates `V` with a nan, for the same reason. By the code the ragged `tucker_sharing_residual` and `fv_tied_coordinates_residual` do the same (not run). Held by three expected failures.

**2. The two residuals square their numbers, so they fail at extreme sizes.** Reproduced. The same cause as rows 6, 20, 32 and 54 of `findings.md`. At size 1e-200 the residual is 0, so unrelated factors are "shared", and `retract` of the shared manifold accepts an untied vector in safe mode. At 1e200 the residual is nan with a warning: `has_shared_tucker_factors` then answers False for unrelated factors, which is right, and True for tied ones. Held by three expected failures.

```python
import dataclasses, numpy as np, t3toolbox.uniform as ut3
np.random.seed(0)
sharing = (0, 0, 1)
x, masks = ut3.randn((5, 5, 6), 2, (1, 2, 2, 1))
shared = lambda B: bool(ut3.has_shared_tucker_factors(dataclasses.replace(x, tucker_supercore=B), masks, sharing))
B = x.tucker_supercore.copy()                    # factors that are unrelated
print(shared(B), shared(1e-200 * B))             # False True:  the second is finding 2
B[0] = np.nan
print(shared(B), shared(B[[1, 0, 2]]))           # True False:  the first is finding 1
geom = ut3.shared(ut3.MANIFOLD, sharing)
p, m = geom.base_point(x, masks)
v = ut3.MANIFOLD.randn(p.frame, m)               # not tied
geom.retract(p, 1e-200 * v, m)                   # accepted; geom.retract(p, v, m) is refused
```

**3. Small things in names and docstrings.**

- `inner` and `norm` of a shared geometry name `UT3ManifoldGeometry.inner` and `.norm` in their errors, since they only call them.
- `ut3_tie_tucker_factors` promises a "bitwise fixed point" and shows it with `array_equal` (row 36), and says what the padding becomes. The tests ask for the mean, to a tolerance.
- The comment on `rcond` is "dtype eps * max dim" in `ufv_share_tucker_coordinates` and "dtype eps" in `ufv_tied_coordinates_residual`. The first is right.
- The docstrings of the backend functions define them as twins of the ragged ones and run their examples on the old bundled classes.

**4. Width 0.** `base_point` of the shared geometry fails with a bare numpy error on a T3 whose Tucker edges are stored at width 0; at width 3 and rank 0 it works, and `shared_frame_data` and `project_tied` do too. It belongs to row 42, and there is no test of it here.

## Results that stand only in these tests

- **What defines `project_tied` and `riesz`.** The result is checked to be gauged and tied by the definition, and then `<v - w, u> = 0`, or `<w, u> = g(u)`, for one random tied `u`. One draw is enough: a part left along the tied vectors is orthogonal to a normal draw with probability zero. The draw is made in the range of `M_g`, and not as `S[i] D_g` with a random `D_g`: where `M_g` has a small singular value, such a `u` hardly has the direction that matters.
- **Gauged `u` are enough.** The argument is in the docstring of `random_tied`. It holds at any orthonormal frame with tied `D`, whatever the centers, and most tests use such points and not those of a T3.
- **The tied vectors are the derivatives of tied T3s.** At the point of a T3 one test compares `w` with the projection of the tensor of `v` onto the span of all derivatives along changes of the cores that keep the factors tied. So it holds both ways.

## The older tests: what is left out, and why

| Older check | Why it is not here |
|---|---|
| agreement with the ragged layer, and through converted frames (`TestUniformSharedTangent`, `...Stacked`, `TestCompanionAcrossLayers`, `TestSharedGeometry`) | the uniform layer is tested by its own definition |
| a tied vector is a fixed point; projecting twice changes nothing | follows from the definition that is tested |
| `retract`, `project_ambient`, `transport`, `randn` with sharing; the refusal of an untied vector by `retract` | not in this family |
| `t3svd`, `rank_adjustment_sweep` with sharing (`TestUniformShared`) | other families |
| the corewise mean, `ufv_share_tucker_coordinates_corewise` | not in this family |
| `utv_orthogonal_gauge_projection(shared_data=)` equals gauge, then tie | not in this family; `riesz` runs it and is tested by its definition |
| a companion of one point given for a stack of points | tested in the frontend, which refuses it. `ufv_share_tucker_coordinates` cannot tell it from a stack `K` of vectors at one point |
| a geometry passes through `jit`, equal ones share a program (`TestSharing`) | for the table of functions under jax |

Taken over from them: a companion made by the ragged layer, and the ragged `MANIFOLD` given to `ut3.shared`.

## The guidance page and the reference module

- The reference module has no point with tied down cores and gaps in its masks, nor a tied vector; both files make their own (`random_point`, `random_tied`). `tied` there is for T3s only. The next family on shared factors will want both.
- The masks of the coordinates over a stack `K`, which three backend functions take, are built in the backend file by hand.
- The brief names the folder `test_reports`; the reports of the earlier families are in `tests/reports`.

## After the check (`shared_tied_check.md`)

All five faults that no test saw are now seen; I planted each again in a copy, with the clip removed and the check of the sizes removed.

Changed:

- **G1, `masks_second_mode`, `masks_first_group`.** The refusals of a T3 use the groups (0, 2, 4) and (1, 3), with real slots that differ at mode 4 or at mode 3. So does the refusal of `ufv_shared_frame_data`.
- **G2, `groups_nontrivial`.** One line: `groups` where every mode is alone.
- **C1.** A singular value of `M_g` is lost along a direction that is not a slot, so it comes out at rounding level. With the clip removed the result was wrong at all eight seeds I tried.
- **G3, `proj_coarse_clip`, `proj_absolute_clip`.** A case where `M_g` is small, 1e-7, and one singular value is 1e-7 times the others. Its tolerance is 1e-7, since that direction is known only to rounding over 1e-7. The frontend saw the two faults only once `u` was drawn in the range of `M_g`.
- **C2.** The modes that differ in size have the same real slots.
- **D1, D2.** The reason why gauged `u` are enough is in the docstring. The test of the derivatives holds both ways.
- **B1.** With `rtol=0.0` only the refusal of unequal factors is asserted.
- **B4.** The frame of the result is compared at its real slots, not by identity.
- **B3, in part.** The expected value of `test_very_large_and_very_small` comes from the definition.
- **E1, E2.** `members()` is now `calls(...)`, which gives the two calls ready to make, and the geometry is an argument.
- **F1, F2.** `test_a_tied_t3_stays_as_it_is` and the case "one of them tied" are gone, and so is `every_slot`.

Not taken:

- **A1, A2, A3.** Each is one claim on a few inputs: "at most `rtol`, relative to the size", what a point is, and the residual at zero.
- **B2.** `ufv_companion_centers` exists to be compared as a whole array, and the companion check does compare it so. If its padding followed that of the point, a right companion would be refused.
- **B3, the sizes 1e200 and 1e-200.** They stay as expected failures beside those of the earlier families, until it is decided what the library promises there.
- **G4.** With one mode nothing is shared. Every mode shared adds nothing to a group of three modes. At an orthonormal frame a Tucker edge of rank zero makes all the bonds on one side of each mode zero, so there are no tangent vectors but zero. The reader ran `project_tied` on each and found it right.
- **Seen by one file only** (`res_consecutive` and the others): each is seen in the file whose function computes it.
- **`RANKS`, `FIVE`, `random_point`, `points` in both files.** They could go to the reference module, which is not mine to change.

## The fault script, after the changes

No fault stayed green and no allowed change turned red, so no line needs an answer. `ignore:shared_data` is no wrong number, since the companion is then computed: it is seen by the refusals. The script has no fault to plant in `==`, `hash`, `repr`, `groups` and `shared`. `_Sharing` is where `==` and `hash` are defined.

```
## tucker_tensor_train.has_shared_tucker_factors
  unchanged                            green    5.2 s
  forget:masks                         red      5.3 s   wanted red    seen
  ignore:rtol                          red      5.3 s   wanted red    seen
  nudge                                green    5.3 s   wanted green  nothing to change
  junk                                 green    5.1 s   wanted green  nothing to change
## manifold._Sharing.__eq__
  unchanged                            green    5.4 s
  nudge                                green    4.7 s   wanted green  nothing to change
  junk                                 green    4.8 s   wanted green  nothing to change
## manifold._Sharing.__hash__
  unchanged                            green    5.4 s
  nudge                                green    5.0 s   wanted green  nothing to change
  junk                                 green    4.6 s   wanted green  nothing to change
## manifold.shared
  unchanged                            green    5.6 s
  nudge                                green    4.7 s   wanted green  nothing to change
  junk                                 green    4.8 s   wanted green  nothing to change
## manifold.UT3SharedManifoldGeometry.__repr__
  unchanged                            green    4.4 s
  nudge                                green    5.0 s   wanted green  nothing to change
  junk                                 green    4.9 s   wanted green  nothing to change
## manifold.UT3SharedManifoldGeometry.groups
  unchanged                            green    4.6 s
  nudge                                green    5.1 s   wanted green  nothing to change
  junk                                 green    5.4 s   wanted green  nothing to change
## manifold.UT3SharedManifoldGeometry.base_point
  unchanged                            green    5.7 s
  forget:masks                         red      5.3 s   wanted red    seen
  nudge                                green    4.6 s   wanted green  ok
  junk                                 green    4.9 s   wanted green  nothing to change
## manifold.UT3SharedManifoldGeometry.shared_frame_data
  unchanged                            green    5.5 s
  forget:masks                         red      5.4 s   wanted red    seen
  nudge                                green    5.0 s   wanted green  ok
  junk                                 green    5.5 s   wanted green  nothing to change
## manifold.UT3SharedManifoldGeometry.project_tied
  unchanged                            green    5.7 s
  forget:masks                         red      6.3 s   wanted red    seen
  ignore:shared_data                   red      5.2 s   wanted red    seen
  nudge                                green    4.9 s   wanted green  ok
  junk                                 green    4.8 s   wanted green  nothing to change
## manifold.UT3SharedManifoldGeometry.riesz
  unchanged                            green    4.8 s
  forget:masks                         red      5.7 s   wanted red    seen
  ignore:shared_data                   red      4.4 s   wanted red    seen
  nudge                                green    4.7 s   wanted green  ok
  junk                                 green    4.9 s   wanted green  nothing to change
## manifold.UT3SharedManifoldGeometry.inner
  unchanged                            green    4.4 s
  forget:masks                         red      5.4 s   wanted red    seen
  nudge                                green    4.4 s   wanted green  ok
  junk                                 green    4.5 s   wanted green  nothing to change
## manifold.UT3SharedManifoldGeometry.norm
  unchanged                            green    4.4 s
  forget:masks                         red      4.6 s   wanted red    seen
  nudge                                green    4.2 s   wanted green  ok
  junk                                 green    4.0 s   wanted green  nothing to change
## ut3_tie_tucker_factors
  unchanged                            green    2.4 s
  forget:masks                         red      3.2 s   wanted red    seen
  nudge                                green    2.3 s   wanted green  ok
  junk                                 green    2.2 s   wanted green  nothing to change
## ut3_sharing_residual
  unchanged                            green    2.5 s
  forget:masks                         red      5.0 s   wanted red    seen
  nudge                                green    2.3 s   wanted green  ok
  junk                                 green    2.3 s   wanted green  nothing to change
## ut3_tucker_factors_shared
  unchanged                            green    2.6 s
  forget:masks                         red      3.7 s   wanted red    seen
  ignore:rtol                          red      2.5 s   wanted red    seen
  nudge                                green    2.4 s   wanted green  nothing to change
  junk                                 green    2.3 s   wanted green  nothing to change
## ufv_shared_frame_data
  unchanged                            green    2.7 s
  forget:frame_masks                   red      5.5 s   wanted red    seen
  nudge                                green    2.4 s   wanted green  ok
  junk                                 green    2.4 s   wanted green  nothing to change
## ufv_companion_centers
  unchanged                            green    2.6 s
  forget:frame_masks                   red      2.3 s   wanted red    seen
  nudge                                green    2.3 s   wanted green  ok
  junk                                 green    2.2 s   wanted green  nothing to change
## ufv_share_tucker_coordinates
  unchanged                            green    2.3 s
  forget:masks                         red      4.6 s   wanted red    seen
  ignore:rcond                         red      2.4 s   wanted red    seen
  nudge                                green    2.3 s   wanted green  ok
  junk                                 green    2.4 s   wanted green  nothing to change
## ufv_tied_coordinates_residual
  unchanged                            green    2.6 s
  forget:masks                         red      4.9 s   wanted red    seen
  ignore:rcond                         red      2.5 s   wanted red    seen
  nudge                                green    2.5 s   wanted green  ok
  junk                                 green    2.6 s   wanted green  nothing to change
```
