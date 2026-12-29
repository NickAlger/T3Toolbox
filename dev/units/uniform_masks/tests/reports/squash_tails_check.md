# A check of the tests of closing the legs: `squash_tails` of a T3, a frame, a point, a tangent

Tests: `tests/uniform/test_squash_tails.py` (frontend, 20) and `tests/uniform/test_backend_squash_tails.py` (backend, 13).

32 faults were written before the test files were opened. 30 were seen, 2 were not: a closed right leg of a frame that keeps rank zero (`f05`), and a covector that is accepted (`v07`). Three more in the two functions of the masks were seen by the frontend file only, though the backend file tests those functions (`a01`, `a05`, `f06`). Reading the tests then led to two further faults that no test sees (`x1`, `x5`).

The tests pass on the library at the seeds they have and at twelve other sets of seeds. The frontend tests also pass on an allowed variant, in which the padding of every result holds `7e3` times random numbers and every number moves by about `1e-14` of itself. Seven faults in the masks and the masking (`a01`, `a02`, `a10`, `a12`, `f04`, `f07`, `f08`) were run at six other sets of seeds, and the same files saw them each time.

## 1. The faults

Each was planted in a copy of the package of its own, and changes a result or a refusal on a valid input (a probe of 1130 calls, compared with the unchanged package). In the probe the unchanged `tangent_squash_tails` agreed with the dense definition everywhere. That the copy is what the tests import was checked.

| Fault | What | Where | Frontend file | Backend file |
|---|---|---|---|---|
| `t01` | with one mode, `b` is contracted into the core as it was before `a` | `_tt_squash_tails_uniform` | yes | yes |
| `t02` | the other slots of a closed left leg keep their numbers | `_tt_squash_tails_uniform` | no, rightly: padding there | yes |
| `t03` | the right slot 0 is made with the width of the left leg: an error where `rL != rR` | `_tt_squash_tails_uniform` | yes | yes |
| `a01` | a leg of rank 0 still has rank 0 when closed | `ut3_squash_tails_masks` | yes | **no** |
| `a02` | the first real slot stays real, not slot 0 | `ut3_squash_tails_masks` | yes | yes |
| `a03` | the right mask is left as it was when the leg is closed with a vector | `ut3_squash_tails_masks` | yes | yes |
| `a04` | the two ends exchanged in the masks | `ut3_squash_tails_masks` | yes | yes |
| `a05` | the caller's masks are changed in place | `ut3_squash_tails_masks` | yes | **no** |
| `a06` | a stacked left vector is read in the wrong order when the stack has two axes | `ut3_squash_tails` | yes | yes |
| `a07` | not masked first when the right leg is closed with a vector | `squash_tails` | yes | cannot (frontend code) |
| `a08` | with `masks=None`, the masks returned still have the legs | `squash_tails` | yes | cannot |
| `a09` | a vector that is too short is filled up with zeros | `squash_tails` | yes | cannot |
| `a10` | the width `r` is trimmed when both legs are closed | `squash_tails` | yes | cannot |
| `a11` | a vector of another stack is broadcast | `squash_tails` | yes, by the message only (mark W2) | cannot |
| `a12` | the slots of an open left leg are renumbered in the masks when the right one is closed | `ut3_squash_tails_masks` | yes | yes |
| `f01` | with one mode, `L` is not closed | `ufv_squash_tails` | yes | yes |
| `f02` | `L` is closed at its inner bond too, where the right leg is closed with ones | `ufv_squash_tails` | yes | yes |
| `f03` | `U` is closed on the right with ones where a vector is given | `ufv_squash_tails` | yes | yes |
| `f04` | the left mask is closed only in the first element along the first stack axis | `ufv_squash_tails_masks` | yes | yes |
| `f05` | a right leg of rank 0 still has rank 0 when closed | `ufv_squash_tails_masks` | **no** | **no** |
| `f06` | the caller's right mask is changed in place | `ufv_squash_tails_masks` | yes | **no** |
| `f07` | the slots of an open right leg are renumbered in the masks | `ufv_squash_tails_masks` | yes | yes |
| `f08` | not masked first when the right leg is open | `frame_squash_tails` | yes | cannot |
| `f09` | a stacked right vector is read in the wrong order when the stack has two axes | `ufv_squash_tails` | yes | yes |
| `v01` | with one mode, `H` is not closed on the right | `utv_squash_tails` | yes | yes |
| `v02` | the elements of `K` are permuted in `H` when `K` has two axes | `utv_squash_tails` | yes | yes |
| `v03` | the coordinates or centers are not masked first | `_squashed` | yes | cannot |
| `v04` | the centers are closed on the right with ones where a vector is given | `_squashed` | yes | cannot |
| `v05` | a vector that is too long is cut off | `tangent_squash_tails` | yes | cannot |
| `v06` | a point at a frame that is not orthonormal is refused | `base_point_squash_tails` | yes | cannot |
| `v07` | the type check is dropped: a covector is accepted | `tangent_squash_tails` | **no** | cannot |
| `v08` | with a stack `K`, every frame along the first axis of `C` gets the vector of the first | `utv_squash_tails` | yes | yes |

### Not seen by any test

**`f05`, a right leg of rank 0 on a frame.** The T3 table has a leg of rank 0; the frame table has none, and `random_masks` in the backend file draws ranks of at least 1.

```python
masks = ut3.UT3FrameMasks(np.ones((2, 2), bool), np.ones((2, 3), bool), np.array([[1, 0], [1, 1], [1, 1]], bool),
                          np.array([[1, 0], [1, 1], [0, 0]], bool))                     # the right leg has no real slot
frame, masks = ref.random_frame(np.random.default_rng(0), shape=(3, 4), masks=masks)
ut3.frame_squash_tails(frame, masks)[1].frame_right_mask[-1]
# faulty: [0 0].   Right, and what the library does: [1 0], the one real slot 0 (it holds zeros)
```

**`v07`, a covector.** `docs/boundary_legs.md`: "A cotangent has no squash: closing maps vectors, and covectors go the other way."

```python
cv = ref.random_tangent(rng, frame, masks, cls=ut3.UT3CotangentSupercores)
ut3.tangent_squash_tails(cv, masks)
# faulty: a UT3CotangentSupercores.   Right, and what the library does: TypeError, "v must be a UT3TangentSupercores"
```

### Not seen by the backend file

**`a05`, `f06`, masks changed in place.** The backend tests compare with `mr` after the call, when it already holds the changed row. Later cases of the loop then start from it. The frontend file sees the fault because it computes the dense tensor of the input after the call, or because the masks are read-only.

```python
mr = np.array([[1, 1, 0], [1, 1, 1], [0, 1, 1]], bool)
ut3_squash_tails_masks((np.ones((2, 2), bool), mr))
mr      # faulty: [[1 0 0], [1 1 1], [1 0 0]].   Right: as it was
```

**`a01`**: `ut3_squash_tails_masks` with `mr[0]` all `False` returns row 0 all `False`; right is slot 0 alone.

### Five more, planted after reading the tests

Not counted above, since they were made to confirm a mark.

| Fault | What | Frontend file |
|---|---|---|
| `x1` | the default of `left_boundary` in `squash_tails` is `'open'` | **no** |
| `x2` | the same for `right_boundary` | yes, `test_without_masks` only |
| `x3` | both defaults of `tangent_squash_tails` are `'open'` | yes, `test_without_masks` only |
| `x4` | both defaults of `base_point_squash_tails` are `'open'` | yes, `test_without_masks` only |
| `x5` | `squash_tails` accepts a vector of shape `(1, r)` at a stack of 2 and uses it for all | **no** |

```python
x, masks = ut3.randn((4, 5), (2, 2), (2, 2, 1), stack_shape=(2,))
ut3.squash_tails(x, masks)[1].tt_ranks                  # x1: [[2 2], [2 2], [1 1]].   Right: [[1 1], [2 2], [1 1]]
ut3.squash_tails(x, masks, np.ones((1, x.r)))           # x5: accepted.                Right: ValueError
```

## 2. The reading

`X(a, b)` is the tensor with its legs closed with `a` and `b`. Letters refer to the marks below.

| Test | Its claim in one line | Marks |
|---|---|---|
| **Frontend** `SquashTails::test_closed` | `dense(squash(x, a, b)) = X(a, b)`, for every form of `a`, `b`; two stack axes, one mode, a leg of rank 0 | D1 |
| `test_open` | the same, element by element, with an open leg an axis on both sides | D1 |
| `test_default_is_ones` | `dense(squash(x)) = X(1, 1)` | W1 |
| `test_masks_and_widths` | the bond masks are the old ones but `{0}` at a closed leg; Tucker masks, `shape` and widths stay | |
| `test_without_masks` | `masks=None` is all slots real: tensor and ranks | |
| `test_refuses_what_does_not_fit` | a vector of another width or stack, and another word, raise and name the side | W2, C |
| `FrameSquashTails::test_definition` | `a` goes into `L_0`, `U_0` and `b` into `R_{d-1}`, `U_{d-1}`; every other core stays | H1 |
| `test_default_is_ones` | the same with no vectors is that with ones | |
| `test_masks_and_widths` | as for a T3, for the four masks | W3 |
| `test_without_masks` | `None` is all slots real: cores and masks | |
| `test_refuses_what_does_not_fit` | as for a T3, each side with its own width | W2, C |
| `BasePointSquashTails::test_definition` | class, masks, the frame's cores, and the centers `Vc`, `Hc` closed | S1, H1 |
| `test_every_center_gives_the_closed_tensor` | if each of the `2d` chains is `X`, each chain of the closed point is `X(a, b)` | P, D2 |
| `test_default_is_ones` | the sum of the `2d` chains is closed with ones | W1 |
| `test_without_masks` | `None` is all slots real: masks and that sum | |
| `test_refuses_what_does_not_fit` | as for a frame | W2, C |
| `TangentSquashTails::test_definition` | class, masks, the frame's cores, and `dense(w_k) = V_k(a, b)` for each of `K` | S2, H1 |
| `test_default_is_ones` | `dense(squash(v)) = V(1, 1)` | W1 |
| `test_without_masks` | `None` is all slots real: masks and tensor | |
| `test_refuses_what_does_not_fit` | as for a frame, and a vector for each of `K` is refused | W2, C |
| **Backend** `Ut3SquashTails::test_definition` | `G_0 <- e_0 (a . G_0)`, `G_{d-1} <- (G_{d-1} . b) e_0`, the rest stays; also one mode | H2 |
| `test_default_is_ones` | the same with `a = b = 1` | |
| `test_refuses_what_does_not_fit` | another width, stack or word raises and names the side | W2, C |
| `Ut3SquashTailsMasks::test_definition` | row 0 and row `d` are `{0}` where closed, the rest stays | W3, W4 |
| `test_default_is_closed` | by default both are closed | |
| `UfvSquashTails::test_definition` | `U` closed at both ends, `L` on the left, `R` on the right, `D` stays | H2 |
| `test_default_is_ones` | the same with ones | |
| `test_refuses_what_does_not_fit` | as for a T3, each side with its own width | W2, C |
| `UfvSquashTailsMasks::test_definition` | `left[0]` and `right[d]` are `{0}` where closed, the rest stays | W3, W4 |
| `test_default_is_closed` | by default both are closed | |
| `UtvSquashTails::test_definition` | the frame closed, `H` closed for each of `K` with the vectors of its frame, `V` stays | H2 |
| `test_default_is_ones` | the same with ones | |
| `test_refuses_what_does_not_fit` | as for a frame, and a vector for each of `K` is refused | W2, C |

### The marks

**S, several claims (2).** `S1` and `S2`: the two `test_definition` of what stands at a frame check the class, the masks, the frame's cores and the centers or the tensor. It can be said as "everything is closed", but a red test does not say which. The masks could be a test of their own, as for the frame.

**W, an input that cannot show the mistake (4).**

- `W1`, the default of a T3, a point and a tangent. The result is read with its legs closed with ones, so a leg left open gives the same tensor. The test is there for the default and cannot tell `'ones'` from `'open'`. `x2` to `x4` are caught by `test_without_masks`; `x1` by nothing, since that test gives `a`. Comparing the ranks of the legs with 1 as well would do it. The frame's test and the backend's are not affected.
- `W2`, a vector of another stack, in all seven refusal tests. `misfits` uses a stack of 3 at a stack of 2, which numpy cannot broadcast either. So a dropped check still raises, and `a11` turns the test red only because numpy's message lacks the word "left". A stack of 1, which does broadcast, is not tried (`x5`).
- `W3`, no leg of rank 0 in the frame tests or in the backend tests of the masks (`f05`, `a01`).
- `W4`, the backend tests of the masks compare with the arrays they passed in, after the call (`a05`, `f06`). A copy taken before the call would do.

**C, a claim that a correct implementation could fail (1).** The word `'closed'` is expected to raise `TypeError`, in all seven refusal tests. That is what `match_types` raises. The docstring of `tt_boundary_is_open`, which the same argument reaches next, says "Raises `ValueError` for another string", and its code does. The sources disagree. `docs/boundary_legs.md` gives `ValueError` for a wrong size and says nothing of a wrong word. Either the docstring or the test follows a decision that is not written down.

**P, an identity the test proves for itself (1).** `test_every_center_gives_the_closed_tensor`. The argument holds: with `D = Vc = B` and `U = L = R = Hc = G` each of the `2d` chains is the chain of the T3. After closing, the first core of each chain is one of `L_0`, `U_0`, `H_0`, all closed with `a`, and the last one of `R_{d-1}`, `U_{d-1}`, `H_{d-1}`, all closed with `b`.

**D, a claim made twice (2).**

- `D1`: every closed pair of `test_open` is also a case of `test_closed`, at the same stack `(2, 3)`. `test_open` needs only the pairs with an open leg.
- `D2`: that the centers agree after closing follows from `test_definition` just above, which compares every core. It is still the only test that says why a point is closed in this way, so this is an observation more than an objection.

**H, a helper that had to be studied (2).**

- `H1`: `closed_frame_blocks`, with `closed_left`, `closed_right` and `at` under it. Four short functions, read together before the frame tests can be followed.
- `H2`: `closed` in the backend file, 15 lines, the longest helper. That a vector `C + (r,)` meets `K + C` correctly rests on how `...` lines up in `einsum`. The docstring says so, and it is right.

**M, a claim expected and not found (2).**

- `M1`: a covector is refused by `tangent_squash_tails` (`v07`).
- `M2`: the two functions of the masks have no test of a refusal. Another stack and another word raise there; a wrong width does not, which the writer's report lists as its finding 2.

Nothing asserts equal bits, reads padding, or compares with the ragged layer. The backend tests compare the other slots of a closed leg with zero; those functions take no masks and state it, so it is part of their result. The frame tests compare cores and not a tensor, which is right: a frame has no tensor of its own, and what stands at it reads each core.

### Lines

| File | Tests | Lines of tests | Lines of helpers |
|---|---|---|---|
| `test_squash_tails.py` | 20 | 173 | 57 (12 functions) |
| `test_backend_squash_tails.py` | 13 | 95 | 44 (10 functions) |

`setUp` and the tables of cases are counted in neither. `closings`, `is_open`, `form` and `misfits` stand in both files.

The faults and the scripts are in the scratch folder `x39_check`: `plant.py`, `extra.py` (the five after reading), `battery.py` and `compare.py` (the probe), `runall.py` with its output `runall.out`, and `allowed.py` (the allowed variant).
