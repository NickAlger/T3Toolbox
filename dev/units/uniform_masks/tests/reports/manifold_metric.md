# Tests of the metric and the pairing: report

`tests/uniform/test_manifold_metric.py` has 28 tests, one of them an expected failure, for finding 1. `tests/uniform/test_backend_manifold_metric.py`
has 3. Together they run in 5 to 8 seconds, imports included. They also pass at six other seeds, and the type test mode has no new finding on them.

## Findings about the library

### 1. `normalized` of a very small vector is not finite

```python
rng = np.random.default_rng(0)
frame, masks = ref.random_frame(rng, orthonormal=True)
v = 1e-310 * ref.random_tangent(rng, frame, masks, junk=1.0)
ut3.MANIFOLD.norm(v, masks)                                   # 6.8e-310, right
ut3.MANIFOLD.norm(ut3.normalized(v, masks), masks)            # nan; should be 1
```

It is computed as `v * (1 / |V|)`, and `1 / |V|` overflows for a norm below about 6e-309. The same cause as rows 25, 63 and 74 of `tests/findings.md`
(`x / s`). Small in practice. The test is `test_a_tiny_vector`.

### 2. The docstring of `UT3TangentSupercores` says something false of gauged coordinates

"`gauged` picks the coordinates orthogonal to those directions", the gauge directions. It does not. Moving `V_i` by `A D_i` moves `H_i` by `-U_i A`, and
gauged coordinates only have `V_i D_i^T = 0` and `L_i^T H_i = 0`, so their dot with the move is `-<H_i, U_i A>`, which need not be zero. Run, with `w` the
gauged coordinates of a random `v` and `d = v - w`, a gauge direction whose tensor is zero:

```python
w = ut3.gauged(v, masks)
d = ut3.tangent_add(v, -w, masks)
ut3.tangent_coordinate_dot(w, d, masks) / (ut3.tangent_coordinate_norm(w, masks) * ut3.tangent_coordinate_norm(d, masks))        # -0.58
```

This is why the projection in `gauged` is oblique. The docstring of `gauged` itself is right.

### 3. The docstring of `norm` does not state what it does at extreme sizes

It says `inner(v, v) ** 0.5`. The function is right also where `inner(v, v)` overflows or underflows, and a test holds it to that
(`TestNorm.test_zero_very_large_and_very_small`). A line in the docstring would state it. Found by the checker (B1).

### 4. The docstring of `utv_orthogonal_gauge_projection`

It is described as "the uniform mirror of" the ragged function, and it says how the padding is treated. The signature and the numbers are right.

## Results that stand only in the tests

`g(v) = <P g, V>`: the value of a covector `g` at `v` is the inner product of two tensors, that of `v` and that of the vector `P g`, whose coordinates are
those of `g` projected orthogonally onto the gauged ones. Proof: `g(v)` is the dot of `g` with the gauged coordinates `w` of `v`. `P` is an orthogonal projection
and `P w = w`, so the dot of `g` with `w` is that of `P g` with `w`. Both are gauged, and at an orthonormal frame the dot of gauged coordinates is the inner
product of the tensors (shown in `test_gauge.py`). The tests of `tangent_pair` and `cotangent_allclose` rest on it. That of `riesz` does not: it takes `g(w)` for a
gauged `w` straight from the definition.

`P` stands in the test file in plain numpy, by its formula. The formula is also what the function under test computes, since it is the definition of the
projection. A mistake common to both would be seen by the test of `riesz`, which compares with tensors.

## The older tests

Added after reading them: closeness at sizes whose squares overflow (`test_zero_very_large_and_very_small` of the two `allclose`), and two operands of
different shapes.

Left out:

| What they check | Why |
|---|---|
| agreement with the ragged layer, element by element | the definition is tested with dense tensors |
| `pair` and `riesz` of the transpose of a sampling, against the dense functional | such a covector is a special case, for which gauging `v` changes nothing; the transposes have their own tests |
| `inner(v, v) = norm(v)^2`; `inner(riesz(g), v) = tangent_pair(g, v)` | each side is tested against the tensors |
| the coordinate dots and norms, `utv_corewise_inner`, `gauged`, `gauge_residual`, `retract`, `project_ambient`, `transport`, `randn` | other families |
| single precision, dtypes, `jit` | not a subject here |
| saving and loading, conversions | other families |
| two tangents with different masks (`test_other_masks_are_another_frame_in_every_mode`) | cannot arise: the two are read through one `masks` |
| the geometries that share factors, and the corewise one | other families |

## The fault script

| Change | `inner` | `norm` | `riesz` | `repr` | `tangent_pair` | `normalized` | `tangent_allclose` | `cotangent_allclose` | `utv_orthogonal_gauge_projection` |
|---|---|---|---|---|---|---|---|---|---|
| forget the masks (wanted red) | red | red | red | | red | red | red | red | red |
| ignore `rtol`, `atol` | | | | | | | red, red | red, red | |
| ignore `shared_data`, `who` | | | | | | | | | red, red |
| nudge (wanted green) | green | green | green | nothing to change | green | green | nothing to change | nothing to change | green |
| junk (wanted green) | nothing to change | the same | the same | the same | the same | the same | the same | the same | the same |

No line is left to answer. "Nothing to change" for junk: the script fills only the padding of a T3 returned with its masks. The tests read results at the
real slots only.

Planted by hand, in memory, and all seen by the frontend file: the oblique projection in place of the orthogonal one and the reverse; the last mode projected
too; the first mode not projected; no gauging in `inner`, `norm`, `tangent_pair` and `normalized`; closeness from plain squares, and relative to the first
operand only; no numerical checks.

## The guidance page and the reference module

- Both were clear. `random_frame(orthonormal=True, legs=, stack=)` gave nearly every input directly.
- `real_part`, the coordinates with zeros at the padding, is now written out in this file and in `test_frame_linear_algebra.py`. Together with the same for the frame's cores, it could
  move to the reference module.
- The tied point is a shorter form of the one in `test_backend_project_ambient_transport.py`. If the shared geometry's families need it as well, it belongs in
  the reference module.
- The brief names the report's folder as `test_reports/`; the reports of the earlier families are in `tests/reports/`.

## After the check

The check is `manifold_metric_check.md`; its marks are named below. The frontend file has 28 tests in 446 lines, before 26 in 426; the backend file has 3 in 117,
before 3 in 115. The files also pass at six other seeds, and the type test mode has no new finding. The fault script was run again on the nine functions, with the same outcome in
every line of the table above.

The four faults that were not seen, planted again by hand, are now each seen: r1, r2 and r3 by the frontend file, r4 by both.

**Changed**

| Item | What changed |
|---|---|
| r1, C1 | `test_a_frame_that_is_not_orthonormal` alters another element of the stack for each mode |
| r2, C2 | `test_two_frames` alters another element of the stack for each family of cores |
| r3, r4, H1 | new: `test_the_operands_are_left_alone`, one test for the seven functions, on read-only arrays. The backend's `test_definition` has read-only coordinates |
| A1 | split into `test_other_coordinates` and `test_default_rtol` |
| C3 | the second operand of the two `allclose` is close to the first in half of the stack and its double in the other half, so that both answers occur |
| H2 | a row for frames that differ in the width of the up edges |
| H3 | the input with rank 0 is now a stack of two frames: an up edge of rank 0 in one, and a down edge, a bond and up edges in the other |

**Not taken**

| Item | Why not |
|---|---|
| A2 | the two halves are one statement: unsafe mode skips the check and changes nothing else |
| B1 | the test stays, since the norm is a number that can be represented; the docstring is finding 3 |
| B2 | the expected failure stays, as in the families that hold the same fault of `x / s`. It goes if the maintainer decides that such sizes are not asked for |
| D5 | the factor of 100 is room and not a bound: each core enters a result a few times, and cancellation in `inner` can cost the rest. The test asks whether unsafe mode computes the right number, not how accurately |
| F1, F3 | other coordinates of one vector, and a tied point, are what those tests are about; I found nothing shorter |
| F2 | the answer of a yes or no question shows a mistake only where it turns. The same idea as in `test_allclose.py` |
| G1 | the formula is the definition of the projection, and the two files import nothing from each other. `riesz` is compared with tensors, which would show a mistake in it |
| H2, the other widths | one width shows that the two frames are compared; `test_frame_linear_algebra.py` tries each |
| H3, a boundary leg of rank 0, and rank 0 in the backend file | with such a leg the tensors are empty. `riesz` and `cotangent_allclose` run the backend function at the other ranks of 0 |
| f37, f38 | not faults that the file in question should see, as the check says |
