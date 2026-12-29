# Check of the tests of the metric and the pairing

Files: `tests/uniform/test_manifold_metric.py` (frontend, 26 tests, one of them an expected failure) and `tests/uniform/test_backend_manifold_metric.py`
(backend, 3 tests). On the library as it is, both pass, also at 8 other sets of seeds.

**In short.** 38 faults were planted before the test files were opened, and all 38 were seen. Reading the tests suggested 5 more, and 4 of those are not seen: two
numerical checks that look only at the last element of a stack, and two functions that overwrite their operand. The first two come from one choice in the
inputs and are a change of two lines.

## 1. The faults

Each was first shown to change a result or a refusal on a valid input. The number beside "yes" is how many tests and subtests fail. `-`: the backend file does not
call the changed code. The import was confirmed: the copy is what the tests ran on.

| | What | Where | Seen by the frontend file | Seen by the backend file |
|---|---|---|---|---|
| f01 | `inner`: only `u` is gauged | `manifold.py` | yes, 20 | - |
| f02 | `inner`: `v` is gauged by the orthogonal projection, not the oblique one | `manifold.py` | yes, 20 | - |
| f03 | `inner`: vectors at two frames are taken | `manifold.py` | yes, 4 | - |
| f04 | `inner`: one frame in two objects is refused | `manifold.py` | yes, 5 | - |
| f05 | `norm`: the norm of the coordinates, not gauged | `manifold.py` | yes, 8 | - |
| f06 | `riesz`: the oblique projection | `manifold.py` | yes, 7 | - |
| f07 | `riesz`: a frame that is not orthonormal is taken | `manifold.py` | yes, 13 | - |
| f08 | `repr`: `UT3ManifoldGeometry()` | `manifold.py` | yes, 1 | - |
| f09 | `normalized`: divides by the norm of the coordinates, not gauged | `tangent_vectors.py` | yes, 9 | - |
| f10 | `normalized`: returns gauged coordinates (the same vector, other coordinates) | `tangent_vectors.py` | yes, 9 | - |
| f11 | `normalized`: one norm for all of the stack `K` | `tangent_vectors.py` | yes, 6 | - |
| f12 | `normalized`: a zero vector gives zero, not nan | `tangent_vectors.py` | yes, 1 | - |
| f13 | `tangent_pair`: `v` is not gauged | `tangent_vectors.py` | yes, 7 | - |
| f14 | `tangent_pair`: `g` is projected, and `v` is not gauged | `tangent_vectors.py` | yes, 7 | - |
| f15 | `tangent_pair`: a covector and a vector at two frames are taken | `tangent_vectors.py` | yes, 4 | - |
| f16 | `tangent_allclose`: compares coordinates that are not gauged | `tangent_vectors.py` | yes, 8 | - |
| f17 | `tangent_allclose`: the orthogonal projection | `tangent_vectors.py` | yes, 8 | - |
| f18 | `tangent_allclose`: vectors at two frames are taken | `tangent_vectors.py` | yes, 4 | - |
| f19 | `tangent_allclose`: a frame that is not orthonormal is taken | `tangent_vectors.py` | yes, 13 | - |
| f20 | `cotangent_allclose`: the oblique projection | `tangent_vectors.py` | yes, 8 | - |
| f21 | `cotangent_allclose`: covectors at two frames are taken | `tangent_vectors.py` | yes, 4 | - |
| f22 | `cotangent_allclose`: a frame that is not orthonormal is taken | `tangent_vectors.py` | yes, 13 | - |
| f23 | both `allclose`: the default rtol is 1e-5 | `tangent_vectors.py` | yes, 2 | - |
| f24 | both `allclose`: relative to the second operand, not to the larger | `ufv_operations.py` | yes, 14 | - |
| f25 | both `allclose`: relative to the largest of the whole stack | `ufv_operations.py` | yes, 12 | - |
| f26 | both `allclose`: the larger of the two tolerances, not their sum | `ufv_operations.py` | yes, 14 | - |
| f27 | both `allclose`: `<` for `<=`, so zero is not close to zero | `ufv_operations.py` | yes, 2 | - |
| f28 | the dot and the norm read every frame of `C` through the masks of the first | `tangent_vectors.py` | yes, 12 | - |
| f29 | `masks=None`: only slot 0 of a boundary leg is real | `tangent_vectors.py` | yes, 7 | - |
| f30 | the check of the frame passes if any element of `C` is orthonormal | `tangent_vectors.py` | yes, 84 | - |
| f31 | the check of the frame does not look at `R` | `ufv_operations.py` | yes, 21 | - |
| f32 | the check of the frame runs in unsafe mode too | `tangent_vectors.py` | yes, 84 | - |
| f33 | the check of two frames does not look at `R` | `tangent_vectors.py` | yes, 4 | - |
| f34 | the projection: the last `H` is projected too | `utv_operations.py` | yes, 14 | yes, 6 |
| f35 | the projection: the last `H` is projected too when `d = 1` | `utv_operations.py` | yes, 2 | yes, 1 |
| f36 | the projection reads the padding of `L` | `utv_operations.py` | yes, 12 | yes, 5 |
| f37 | the projection returns the padding of the coordinates as it came (allowed there; `cotangent_allclose` then compares padding) | `utv_operations.py` | yes, 8 | no |
| f38 | the projection with `shared_data`: `V` is tied and not gauged first | `utv_operations.py` | no | yes, 1 |

f37 is not a fault of the backend function, which promises nothing about padding, so "no" is right there. f38 is not reachable from the functions of the frontend file.

### Faults suggested by reading the tests

These were planted after the tests were read, so they are not counted with the others: they aim at what looked weak.

| | What | Where | Frontend file | Backend file |
|---|---|---|---|---|
| r1 | the check of the frame looks at the last element of `C` only | `tangent_vectors.py` | **no** | - |
| r2 | the check of two frames looks at the last element of `C` only | `tangent_vectors.py` | **no** | - |
| r3 | `normalized` writes its result into `v` | `tangent_vectors.py` | **no** | - |
| r4 | the projection writes its result into the coordinates, so `riesz(g)` changes `g` | `utv_operations.py` | **no** | **no** |
| r5 | the dot and the norm read a vector through the masks of frame `k`, not `c`, where `K` and `C` have one shape | `tangent_vectors.py` | yes, 4 | - |

**r1 and r2.** The stack is `C = (2, 3)`, and both tests change element `(1, 2)`, its last.

    rng = np.random.default_rng(0)
    frame, masks = ref.random_frame(rng, stack=(2, 3), orthonormal=True)
    v = ref.random_tangent(rng, frame, masks, (4,))
    cores = [A.copy() for A in frame.supercores]
    cores[0][:, 0, 0] *= 2                                   # r2: *= -1
    bad = ut3.UT3FrameSupercores(*cores, frame.shape)
    ut3.MANIFOLD.norm(ut3.UT3TangentSupercores(bad, v.coordinates), masks)        # r1: a number; right: ValueError
    ut3.MANIFOLD.inner(v, ut3.UT3TangentSupercores(bad, v.coordinates), masks)    # r2: a number; right: ValueError

With another element for each mode in `test_a_frame_that_is_not_orthonormal` (`[(0, 0), (1, 2), (0, 2)][i]`), and element `(0, 1)` in `test_two_frames`, the file
passes on the library, and 56 (r1) and 16 (r2) tests and subtests fail. The guidance page asks for each element of the stack in turn. The files of the
neighbouring families do not see r1 either (`test_frame_checks`, `test_frame_linear_algebra`, `test_gauge`, `test_backend_gauge`,
`test_project_ambient_transport`). r2 is noticed in `test_frame_linear_algebra` only because an expected failure there passes.

**r3 and r4.** No test compares an operand with what it was.

    ut3.normalized(v, masks)          # r3: v is now the normalized vector; right: v is as before
    ut3.MANIFOLD.riesz(g, masks)      # r4: g now has the coordinates of its projection; right: g is as before

The tests cannot notice it by the way: the expected value is computed after the call, from the changed operand, and dividing by the norm or projecting a second
time changes nothing. One test for the seven functions sees both: copy the real slots of the operands, call, compare. It was run: it passes on the library and
fails on r3 and on r4.

## 2. The reading

`X` is the tensor of a vector `x` with open legs, `P g` the vector whose coordinates are those of `g` projected orthogonally onto the gauged ones. "Every slot" is `None`
for masks that are true everywhere.

### Frontend

| Test | Its claim | Marks |
|---|---|---|
| `TestInner.test_definition` | `inner(u, v) = <U, V>`, also for `v = u` | |
| `TestInner.test_without_masks...` | the same, every slot | |
| `TestNorm.test_definition` | `norm(v) = \|V\|` | |
| `TestNorm.test_without_masks...` | the same, every slot | |
| `TestNorm.test_zero_very_large_and_very_small` | `norm(s v) = \|s\| norm(v)` for `s = 0, 1e200, 1e-200` | B1 |
| `TestRiesz.test_definition` | `r = riesz(g)` is gauged, and `<R, W> = g . w` for gauged `w` | D2 |
| `TestRiesz.test_without_masks...` | the same, every slot | |
| `TestRepr.test_is_the_name_of_the_instance` | `eval(repr(MANIFOLD)) is MANIFOLD` | |
| `TestTangentPair.test_definition` | `tangent_pair(g, v) = <P g, V>` | D1 |
| `TestTangentPair.test_without_masks...` | the same, every slot | |
| `TestNormalized.test_definition` | `normalized(v) = v / \|V\|` in the coordinates | |
| `TestNormalized.test_without_masks...` | the same, every slot | |
| `TestNormalized.test_very_large_and_very_small` | `normalized(s v) = normalized(v)` for `s = 1e200, 1e-200` | |
| `TestNormalized.test_a_tiny_vector` (expected failure) | the same for `s = 1e-310` | B2 |
| `TestNormalized.test_zero` | `normalized(0)` is nan, and the other vectors of the stack are right | |
| `TestAllclose.test_definition` | the answer is `\|X - Y\| <= atol + rtol max(\|X\|, \|Y\|)`, for `P g` and `P h` in the case of covectors | F2 |
| `TestAllclose.test_without_masks...` | the same, every slot | |
| `TestAllclose.test_other_coordinates_and_the_default_tolerances` | one vector in two coordinates is close; the default rtol is `safety`'s; `rtol=0` is not the default | A1, D3, F1 |
| `TestAllclose.test_zero_very_large_and_very_small` | 0 is close to 0; `v` and `2 v`, and 0 and `v`, are not, at sizes 1e200 and 1e-200 | |
| `Refuse.test_a_frame_that_is_not_orthonormal` | one core off by 1e-6 is refused; unsafe mode computes to 1e-4 | A2, C1, C3, D5 |
| `Refuse.test_orthonormal_at_the_slots_that_are_real` | with `None` the same frame is not orthonormal | |
| `Refuse.test_two_frames` | operands at two frames are refused; unsafe mode does not look | C2 |
| `Refuse.test_one_frame_in_other_arrays` | frames equal at the real slots are one frame | |
| `Refuse.test_masks_that_do_not_fit` | masks of another width, `d` or stack are refused, and bare or missing ones | |
| `Refuse.test_the_wrong_kind` | a vector, a covector and a point do not stand for one another | |
| `Refuse.test_two_that_do_not_fit` | the operands have one `K` and one shape | |

### Backend

| Test | Its claim | Marks |
|---|---|---|
| `test_definition` | `V_i - V_i D_i^T D_i`; `H_i - L_i L_i^T H_i` for `i < d - 1`; the last `H` as it is | G1 |
| `test_tied` | with `shared_data`, `w` is the orthogonal projection of `v` onto the vectors that are tied and gauged | D4, F3 |
| `test_refuses_masks_that_do_not_fit` | masks of another width, `d` or stack are refused, in the name of `who` | |

### The marks

**A. Several claims (2).**

- A1. Five things in one test: other coordinates, the default of 1e-9, the default in unsafe mode, that under `safety.safe`, and `rtol=0.0`. A failure of the default reads
  as a failure of closeness. Other coordinates could be a test of its own.
- A2. The refusal in safe mode, and the accuracy of what unsafe mode computes.

**B. A correct implementation could fail (2).**

- B1. The docstring of `norm` says `inner(v, v) ** 0.5`. Computed as written, that is inf at `1e200 v`, where the library gives 6.8e200. The behaviour is a good one, but only
  backend functions state it. A line in the docstring of `norm` would settle it.
- B2. A vector of size 1e-310 is made of subnormal numbers, and no text promises anything there. The diagnosis in the test is right: with the coordinates divided by the norm
  instead of multiplied by its inverse, the test passes. Whether it should be asked for is the maintainer's call.

**C. An input that cannot show the mistake (3).**

- C1, C2. The altered element is always the last of the stack: r1 and r2 above.
- C3. In unsafe mode the two `allclose` compare a vector with itself, so the answer is True whatever they compute.

**D. Results the tests prove for themselves (5): four hold, one has no argument.**

- D1. `g(v) = <P g, V>`. Holds: `g(v) = g . w` with `w` the gauged coordinates of `v`; `P` is an orthogonal projection with `P w = w`, so this is `P g . w`; both are gauged, and at an
  orthonormal frame the dot of gauged coordinates is the inner product.
- D2. One random `w` is enough. Holds: `r` is chosen before `w`, and a wrong gauged `r` agrees with `g` only on a hyperplane of the gauged `w`.
- D3. `along_the_gauge` gives the same vector. Holds: the two changes cancel in the sum of chains, and the test asserts it on the dense tensors.
- D4. `w` is tied and gauged, and `v - w` is orthogonal to a random `u` that is. Holds, as in D2. The input does its work: the stacked `S^T` has 5 rows and 2 columns at one
  point, and 7 and 3 at the other, so not every vector is tied.
- D5. "1e-6, with room": the factor of 100 is not argued. It held at 9 sets of seeds.

**F. Helpers I had to study (3).** F1 `along_the_gauge` (10 lines, for one test); F2 `assert_turns_at`, with `distance_and_size`; F3 `tied_point` (13 lines, for one test).

**G. Made twice (1).** G1. The formula of the projection is written out in `P` of the frontend file and in `projected_blocks` of the backend file. `P` is also the formula the library
uses, so `tangent_pair` and `cotangent_allclose` are compared with a second implementation of it. `TestRiesz` is not, except for "gauged".

**H. Expected and not found (3).**

- H1. The operands are left alone: r3 and r4.
- H2. Two operands whose frames have different widths. `inner`, `tangent_pair` and `tangent_allclose` refuse them with a `ValueError` (tried); no test says so.
- H3. Rank 0 at an edge other than an up edge, and any rank 0 in the backend file. The frontend functions are right with a bond, a leg or a down edge of rank 0 (tried).

### Lines

Functions with their docstrings, without `setUp`, imports and blank lines between them.

| File | Helpers | Tests |
|---|---|---|
| frontend | 90 | 206 |
| backend | 19 | 53 |
