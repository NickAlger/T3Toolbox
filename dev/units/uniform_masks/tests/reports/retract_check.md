# Check of the tests of `MANIFOLD.retract` and `utv_retract`

`tests/uniform/test_retract.py` (9 tests) and `tests/uniform/test_backend_retract.py` (8 tests). Both pass on the unchanged
library, at seed 0 and at seeds 1 to 8.

33 faults were planted, chosen before the test files were opened. **9 are seen by neither file.** Two more edits were tried and
dropped, because they change no result: gauging `v` by the oblique projection first (it keeps the tensor at any frame), and
leaving out the frontend's `match_types` (the input tried was still refused, further in).

## The faults

`utv` is `backend/algebra/utv_operations.py`, `ops` `ut3_operations.py`, `msk` `ut3_masking.py`, `svd` `ut3_svd.py`, `man`
`uniform/manifold.py`. A fault in `man` is out of reach of the backend file: "-".

| Fault | Where | Frontend file | Backend file |
|---|---|---|---|
| Tucker caps are the largest over the stack `C` | utv | yes | yes |
| bond caps are the largest over the stack `C` | utv | yes | yes |
| **bond caps are the ranks of the right chain** | utv | **no** | **no** |
| **Tucker caps are the up ranks** | utv | **no** | **no** |
| **bond caps are at most the width `nD`** | utv | **no** | **no** |
| Tucker caps are the last real slot, not the number of slots | utv | yes | yes |
| **a cap of zero is raised to one** | utv | **no** | **no** |
| with a stack `K`, all caps are those of the first frame | utv | yes | yes |
| `K` of two axes counted as one | utv | yes | yes |
| `C` of two axes: caps of the first element of the second axis | utv | yes | yes |
| the point is added to the first vector of `K` only | utv | yes | yes |
| the power of 2 multiplied back is that of the first element | utv | yes | yes |
| one mode: a chain of two cores | utv | yes | yes |
| the right leg is cut out at the wrong block when `rL != rR` | ops, msk | yes | yes |
| the masks of the legs made prefixes, the cores left | msk | yes | yes |
| the slots of the legs moved to the front, cores and masks | utv | yes | yes |
| the legs closed with ones | utv | yes | yes |
| the width of the result is `rL` | utv | yes | yes |
| a vector larger than the point is shortened | utv | yes | yes |
| `v (1 + norm(v))` in place of `v`: right to first order only | utv | yes | yes |
| the result is not left-orthogonal | utv | yes | yes |
| the real slots of the inner bonds do not come first | utv | yes | yes |
| **the masks claim the ranks of `p` where the result has lower ones** | utv | **no** (seeds 1, 3, 4: yes) | **no** (seeds 1, 3, 4: yes) |
| **the SVD of a deficient matrix puts basis vectors on padded slots** | svd | **no** | **no** |
| `v` projected orthogonally onto the gauged vectors first | man | yes | - |
| **`masks=None` takes one width for the left and the right chain** | man | **no** | - |
| the mode sizes of the result are the stored width `N` | man | yes | - |
| the two frames are not compared | man | yes | - |
| the frames are compared at the first stack element only | man | yes | - |
| the frames are compared by their down cores only | man | yes | - |
| **the frames are compared with their padding** | man | **no** | - |
| an orthonormal frame is asked for | man | yes | - |
| **`masks` may be left out** | man | **no** | - |

The five other than "the masks claim the ranks of `p`" that sit in the backend were also run at seeds 1 to 4, and stay unseen.

### What shows the nine

Ranks are listed over the edges; the error is `|y - (x + v)|` and the bound is that of `assert_truncation`.

| Fault | Input | Returned | Right |
|---|---|---|---|
| bond caps from the right chain | `random_frame`, seed 1: left ranks `[3,4,4,1]`, right `[1,5,5,2]` | bond ranks `[3,3,5,2]` | at most the left rank inside: `[3,3,4,2]` |
| Tucker caps from up | the same frame: down `[1,3,2]`, up `[2,2,2]` | Tucker ranks `[2,2,2]` | at most down: `[1,3,2]` |
| bond caps at most `nD` | `random_point(rng, n=2, r=5, tucker_ranks=2, tt_ranks=[2,4,4,3])` | bonds `[2,2,2,3]`, error 230 | bonds `[2,4,4,3]`, error 160; bound 190 |
| zero cap raised to one | `random_frame`, down `[3,0,3]`, up `[2,2,1]` | ranks `[3,1,3]`, a tensor of size 35 | ranks `[3,0,0]`, the zero tensor |
| the masks claim the ranks of `p` | `random_point(rng, tucker_ranks=3, tt_ranks=[1,4,4,2])` | bonds `[1,4,4,2]`, not left-orthogonal | bonds `[1,3,4,2]`, left-orthogonal |
| basis vectors on padded slots | `base_point` of a zero T3, ranks `[2,3,2]`, `[2,3,3,2]`, with `v = 0` | the right ranks, not left-orthogonal | left-orthogonal |
| `None` with one width | every slot real, `rL = 5`, `rR = 6` | `ValueError`: disagree on `rR` | ranks `[4,4,4]`, `[5,5,5,6]` |
| frames compared with padding | `v` at a copy of `p.frame` with 7.0 in the padding | `ValueError`: at different frames | the retraction |
| `masks` left out | `ut3.MANIFOLD.retract(p, v)` | a T3 with every slot read as real | `TypeError` |

In the first two rows the frame is that of no T3: `x` is the chain `L ... L Hc[d-1]`. At a point from `base_point` I found no
input where these two faults break the bound: there the chains differ only where the ranks are redundant.

Three changes to inputs would show most of them:

- in `random_point`, ranks that differ between the left and the right chain, and between down and up. A real slot of a left bond
  that nothing enters (a zero column in the `L` before it) keeps the point consistent and raises the left rank by one;
- one case of `test_truncation` with `n=2, tucker_ranks=2` and bonds of rank 4;
- `test_left_orthogonal` with ranks that must drop, such as `tucker_ranks=3, tt_ranks=[1,4,4,2]`, and at a zero point.

## The reading

Marks: **S** several claims; **I** an input that cannot show a mistake it is there for; **B** a bound whose argument has a gap;
**H** a helper to study.

| Test | Claim | Marks |
|---|---|---|
| *frontend* | | |
| `test_truncation` | ranks of `y` within down and left; `|y - (x+v)|^2 <=` sum of the squared tails those ranks force | I1, I2, H1 |
| `test_exact_where_the_ranks_suffice` | `y = x + v` if `v` has one nonzero coordinate, for sizes of `x` 1e-17..1e17 and of `v` 1e-8..1e8 times `x` | |
| `test_second_order` | `y(t) - (x + tv)` is `O(t^2)`, its products with 20 tangent vectors `O(t^3)` | |
| `test_masks` | legs of `y` = legs of `p`; prefixes inside; widths `nD`, `max(rL, rR)` | S1 |
| `test_left_orthogonal` | cores `0..d-2` of `y` left-orthogonal, Tucker cores orthonormal | I3 |
| `test_every_slot_real` | `masks=None` is a mask of ones | I4 |
| `test_zero` | `v = 0` gives `x`; `v = -x` gives 0; an edge of rank 0 gives 0 | S2, I5 |
| `test_refuses_a_vector_at_another_frame` | one core of one element changed: `ValueError` in safe mode, none in unsafe | |
| `test_refuses_what_does_not_fit` | another stack, width, mode size, or a covector: refused in both modes | I6 |
| *backend* | | |
| `test_truncation` | as above | I1, I2, H1 |
| `test_exact_where_the_ranks_suffice` | as above | |
| `test_masks` | as above | S1 |
| `test_left_orthogonal` | as above | I3 |
| `test_zero` | as above | S2, I5 |
| `test_tied` | tied `p`, `v`: the truncation bound with one tail for a group; factors and masks equal in the group | B1, H2 |
| `test_tied_exact_where_the_ranks_suffice` | tied `p`, one TT coordinate: `y = x + v`, for three sizes | |
| `test_refuses_what_does_not_fit` | coordinates, centers or masks of another stack or width: `ValueError` | |

### The marks

- **S1, `test_masks`.** Three claims: the slots of the legs, prefixes elsewhere, the widths. All are read off one result, and the
  docstring lists them.
- **S2, `test_zero`.** Three claims that share only the word zero. A failure does not say which: the first two are not subtests.
- **I1, `test_truncation`.** In `random_point` the right chain is the left one up to scaling, and up is down, so their ranks are
  always equal. The orthonormal case does have different ones (at seeds 0 and 1), but only where they are redundant. Two of the
  nine faults.
- **I2, `test_truncation`.** `random_t3` draws bond ranks up to `r - 1 = 4`, and `nD` is 4, so no bond is wider than the Tucker
  store. One of the nine.
- **I3, `test_left_orthogonal`.** At seed 0 no rank of the result is below that of the point, so masks that claim too much pass.
  At seeds 1, 3, 4 and 5 one is. The point is never deficient either. Two of the nine.
- **I4, `test_every_slot_real`.** `nD = nU = rL = rR = 3`: widths that are mixed up do not show. One of the nine.
- **I5, `test_zero`.** The edge has rank 0 in both chains, or in both down and up, so nothing passes it whatever the cap. The cap
  matters where down is 0 and up is not. One of the nine.
- **I6, `test_refuses_what_does_not_fit`, frontend.** Two inputs are wrong in two respects at seed 0. "Width of v" also has
  another stored width `N` (6 against 7), which is drawn; "mode sizes of v" has `N` 8 against 7, on purpose. Each misfit alone is
  refused by the library; I tried both. Giving `N=7` to all would make the cases clean.
- **B1, `test_tied`.** The docstring argues that projecting all modes of a group costs at most the sum of the squares for each.
  That is right for one projection of `x + v`. But the shared T3-SVD truncates the bonds first and the group after, and the two
  errors need not be orthogonal, so their squares need not add to at most the bound. For the T3-SVD itself the bound is false:

  ```python
  A = [[.681, .156, -.302, .81], [1, .472, .673, -.46], [-.615, -.55, .188, -.707], [-.733, .709, -.029, -.207]]
  # as a T3 of two modes with one factor, the identity, and legs of size 1:
  ut3.t3svd(x, masks, max_tucker_ranks=3, max_tt_ranks=2, sharing=('a', 'a'))    # error 1.5297, bound 1.5145
  ```

  For retractions I found no violation: the largest error over bound was 0.95 in 150 draws of the test's kind with random sizes
  of `V` and `H`, and 1.0000 in a search over two tied modes. So the test is unlikely to fail, but its bound is not a theorem.
  `test_sharing_truncation_bounds` in `test_t3svd.py` rests on the same argument, for general tensors. The sum of the two tails
  in place of the root of their squares is safe, by the triangle inequality.
- **H1, `random_point`** (22 lines, in both files). The diagonal scalings, the permutation and the extra slots take a while, and
  the test depends on them. It is good at what it does. It is written out twice, as are `dense_point` and `dense_sum`.
- **H2, `tied_vector`.** Why `V_i = S_i^T E` is a tied vector is stated and not explained.

### Bounds that hold

- **The bound without groups.** Section 1 of `t3svd_verification.md` proves it for the ranks *returned*; the tests use the ranks
  of the *point*, which is stronger. It holds: a rank below the cap comes from the sizes of the matrix, so nothing is dropped
  there. The inputs do truncate: the bound is at least 0.1 of the tensor in the `random_point` cases (0.001 in the orthonormal
  one), at three seeds.
- **The orders in `test_second_order`.** Over 300 other seeds the least ratios were 99.9 and 950, against 50 and 500 asked.

### Expected and not found

1. A vector at an equal frame held in other arrays, with other padding, is accepted. `test_frame_linear_algebra.py` has this for
   the linear algebra, not for `retract`.
2. `masks` is required. That file has a table for its own functions; `retract` is in no such table that I found in `tests/uniform`.
3. In the backend refusals only `mrR` has a wrong width; the guidelines ask for each of the four masks.
4. With groups, down masks that differ within a group are refused, by a check in `utv_to_ut3_masks`. No test here tries it.

No claim is made twice within a file. No test asserts bits, padding, the ragged layer or the wording of an error.

### One line of the brief that is out of date

The brief says that no test holds what the power of 2 is for (finding 83). `test_exact_where_the_ranks_suffice` does. With the
scale set to 1, 27 of its 54 subtests fail in each file, and 4 of the 12 of `test_tied_exact_where_the_ranks_suffice`. (This
edit was made after reading the tests and is not among the 33.)

### Lines

Without blank lines: helpers are the functions before the class.

| File | Helpers | Tests |
|---|---|---|
| `test_retract.py` | 40 | 119 |
| `test_backend_retract.py` | 60 | 102 |

The faulty copies, the script that plants them (`plant.py`) and those behind the numbers above (`probe.py`, `evidence.py`,
`ev2.py`, `inputs.py`, `tiedbound.py`) are in the scratch folder `m18_check`.
