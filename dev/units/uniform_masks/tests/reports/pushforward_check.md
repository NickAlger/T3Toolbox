# A check of the tests of `pushforward`, `pushforward_boundaries`

Files read: `tests/uniform/test_pushforward.py` (8 tests), `tests/uniform/test_backend_pushforward.py` (7 tests). Both pass on the library as it is, and at 8 other seeds each.

## The faults

36 faults, one edit (or one matching pair of edits) each in a copy of the package. 34 were planted before the test files were opened; the last two came from reading them. Each was first
seen to change a result or a refusal on a valid input, against a sum of `2 d` chains written for this check. **Two were seen by neither file:** `mask_rank_zero` and `mask_in_place`.

`ops` is `backend/algebra/ut3_operations.py`, `masking` is `backend/algebra/ut3_masking.py`, `front` is `uniform/corewise_vectors.py`. A dash: the fault is in a function that the file does not call.

| Fault | What | Where | Frontend file | Backend file |
|---|---|---|---|---|
| `core_K_two_axes` | the cores get one new axis for `K`, however many it has | ops `ut3_pushforward` | seen | seen |
| `core_K_first_dB` | every vector of a stack `K` takes the `dB` of the first | ops `ut3_pushforward` | seen | seen |
| `core_C_two_axes` | with a two-axis `C`, `G` is that of the first element of the second axis | ops `ut3_pushforward` | seen | seen |
| `core_one_mode` | `d = 1`: the `dB` term is lost | ops `ut3_pushforward` | seen | seen |
| `core_rows_of_ends` | the left end core keeps slot 0 of its leg only | ops `ut3_pushforward` | seen | seen |
| `core_check_dropped` | the arguments are not matched; an `x` of stack 1 broadcasts | ops `ut3_pushforward` | not seen (the frontend's own check stands) | seen |
| `mask_prefix` | the real slots are taken to be the first ones | masking `ut3_pushforward_masks` | seen | seen |
| `mask_tucker_all` | the second half of each Tucker edge is all real | masking `ut3_pushforward_masks` | seen | seen |
| `mask_rank_zero` | a Tucker edge of rank 0 gets one real slot in each half | masking `ut3_pushforward_masks` | **not seen** | **not seen** |
| `mask_C_two_axes` | with a two-axis `C`, the bond mask is that of the first element of the second axis | masking `ut3_pushforward_masks` | seen | seen |
| `mask_K_two_axes` | a two-axis `K` comes out turned | masking `ut3_pushforward_masks` | seen | seen |
| `mask_leg_first_elem` | with a stack, the right leg is cleared in its first half for the first element only | masking `ut3_pushforward_masks` | seen | seen |
| `mask_in_place` | without `K`, the left leg of the caller's own mask is cleared | masking `ut3_pushforward_masks` | **not seen** (its masks are read-only copies) | **not seen** |
| `mask_check_dropped` | the masks are not matched | masking, also `ut3_corewise_add_masks` | not seen (the frontend's own check stands) | seen |
| `bnd_width_n` | the leg width is read from the Tucker axis | ops `ut3_pushforward_boundaries` | seen | seen |
| `bnd_ones_first_slot` | `'ones'` closes slot 0 only | ops `_two_block_boundaries` | seen | seen |
| `bnd_open_row_axis` | the row axis of an open leg stands before the stack | ops `_two_block_boundaries` | seen | seen |
| `bnd_open_right_only` | right `'open'` beside a left vector is taken as `'ones'` | ops `ut3_pushforward_boundaries` | seen | seen |
| `bnd_C_and_K` | with `K`, one vector for each point is read as that of the first point | ops `_two_block_boundaries` | seen | seen |
| `bnd_C_two_axes` | with a two-axis `C`, the vectors of the first row are used for all | ops `_two_block_boundaries` | seen | seen |
| `bnd_K_dropped` | without `C`, the result has no axes for `K` | ops `ut3_pushforward_boundaries` | seen | seen |
| `bnd_K_C_order` | the stack is `C + K` | ops `ut3_pushforward_boundaries` | seen | seen |
| `bnd_right_width` | the width of the right vector is not checked | ops and front | seen | seen |
| `bnd_any_string` | another word is taken as `'ones'` | ops, masking and front | seen | seen |
| `bnd_check_dropped` | the arguments are not matched | ops `ut3_pushforward_boundaries` | not seen (the frontend's own check stands) | seen |
| `fe_K_minus_zero` | `K = v.stack_shape[:-len(C)]`, empty where `C` is | front `pushforward` | seen | - |
| `fe_none_unstacked` | `masks=None` makes masks without the stack `C` | front `pushforward` | seen | - |
| `fe_none_K` | `masks=None` loses `K` | front `pushforward` | seen | - |
| `fe_masks_unchecked` | the masks are not matched with `x` | front `pushforward` | seen | - |
| `fe_cotangent` | a covector is accepted | front `pushforward` | seen | - |
| `fe_v_shape` | the mode sizes of `v` are not compared with those of `x` | front `pushforward` | seen | - |
| `fe_bnd_cotangent` | a covector is accepted | front `pushforward_boundaries` | seen | - |
| `fe_bnd_v_unchecked` | the mode sizes of `v` are not compared with those of `x` | front `pushforward_boundaries` | seen | - |
| `fe_bnd_swapped` | the left and the right vector are swapped | front `pushforward_boundaries` | seen | - |
| `late_slots_reversed` (after reading) | the slots of the second half of each Tucker edge are in reverse order, in both cores: the unmasked tensor is right, but the slots are not those the masks name | ops `ut3_pushforward` | seen | not seen |
| `late_bond_rank_zero` (after reading) | an interior bond of rank 0 gets one real slot | masking `ut3_pushforward_masks` | seen | not seen |

### `mask_rank_zero`

```python
rng = np.random.default_rng(0)
x, masks = ref.random_t3(rng, tucker_ranks=[2, 0, 3])                          # the middle Tucker edge has rank 0
v = ut3.UT3CorewiseTangentSupercores(tuple(rng.standard_normal(A.shape) for A in x.supercores), x.shape)
z, z_masks = ut3.pushforward(x, v, masks)
print(z_masks.tucker_ranks, np.abs(ref.dense(z, z_masks)).max())
```

Returned: ranks `[4 2 6]` and a largest entry of `1.1e8`, which is the padding of `x`. Right: ranks `[4 0 6]` and the tensor `0`. The input of the frontend's `test_definition` with a rank of 0 has it
at a bond. No test of either file has a Tucker edge of rank 0. One more row in `INPUTS`, `tucker_ranks=[2, 0, 3]` on a stack, or 0 in one element of it so that the expected value is not all zero, would see it.

### `mask_in_place`

```python
mn, mr = (np.array(m) for m in ref.random_t3(np.random.default_rng(0))[1].data)   # writable arrays, as a backend caller has them
before = mr.copy()
ut3_pushforward_masks((mn, mr))
print(before[0].astype(int), mr[0].astype(int))
```

Returned: the right masks, but `mr[0]` is now all `False`: a second call with the same masks gives a result whose left leg has rank 0. Right: `mr` is as it was. The backend's `test_definition` works out what it
expects before the call and does not look at `mn`, `mr` again. Whether this deserves a line is a judgement; it holds for every function of the backend, so it may belong in a table of its own.

## The reading

| Test | Its claim in one line | Marks |
|---|---|---|
| **frontend** `TestPushforward.test_definition` | `<T(z), l ⊗ r> = Σ_i <T(x; B_i → dB_i) + T(x; G_i → dG_i), l[:r] ⊗ r[r:]>` for random `l`, `r`, for each vector at each point | identity (holds) |
| `TestPushforward.test_every_slot_real` | the same with `masks=None`, all slots real | |
| `TestPushforward.test_masks` | `mn ⊕ mn` and `mr ⊕ mr`, but `mr[0] ⊕ 0` and `0 ⊕ mr[d]`, for each `k` in `K` | |
| `TestPushforward.test_refuses_what_does_not_fit` | what is not a vector in the layout of `x`, or not masks of `x`, raises | several claims |
| `TestPushforwardBoundaries.test_definition` | the results are `(a, 0)` and `(0, b)`, or `(I, 0)` and `(0, I)`, with stack `K + C` | reads padding; helper |
| `TestPushforwardBoundaries.test_default` | the defaults are `a = b = 1` | reads padding |
| `TestPushforwardBoundaries.test_they_close_the_pushforward` | `T(z)` closed with them is `d/dt T(x + t v)` closed with `a`, `b` | made twice |
| `TestPushforwardBoundaries.test_refuses_what_does_not_fit` | a closing vector not `(r,)` or `C + (r,)`, another word, or a `v` not at `x`, raises | several claims |
| **backend** `TestUt3Pushforward.test_definition` | `T(z)` closed with `(a, 0)`, `(0, b)` is `Σ_i` of the tensors with one core replaced, closed with `a`, `b` | identity (holds) |
| `TestUt3Pushforward.test_refuses_what_does_not_fit` | directions not in the layout of the cores raise | |
| `TestUt3PushforwardBoundaries.test_definition` | the results are `(a, 0)` and `(0, b)`, or `(I, 0)` and `(0, I)`, with stack `K + C` | helper |
| `TestUt3PushforwardBoundaries.test_default` | the defaults are `a = b = 1` | |
| `TestUt3PushforwardBoundaries.test_refuses_what_does_not_fit` | a closing vector not `(r,)` or `C + (r,)`, another word, or directions without the stack of the cores, raises | several claims |
| `TestUt3PushforwardMasks.test_definition` | `mn ⊕ mn` and `mr ⊕ mr`, but `mr[0] ⊕ 0` and `0 ⊕ mr[d]`, for each `k` in `K` | |
| `TestUt3PushforwardMasks.test_refuses_masks_that_do_not_fit` | `d` bonds in place of `d + 1`, or two stacks, raise | |

### The marks

**Several claims (3).** Each of the three is a table of misfits of two arguments: `v` and the masks, or the closing vector and `v`. The rows are named, and a red row says which it is. A light mark.

**A claim that a correct implementation could fail (2).** The frontend's `TestPushforwardBoundaries.test_definition` and `test_default` compare the second half of the left closing vector, and the first half of
the right one, with zero. The masks that `pushforward` returns say that no slot there is real, for any `x`, so what stands there closes nothing. A copy of the library that puts 777 there closes every
chain rightly and fails 65 subtests and tests. Against the mark: the signature and the docstring do state `(a, 0)`. So either the zeros are a stated result, and the tests are right, or the statement says more than is meant.
The maintainer's to say. On the backend the zeros matter, since there the chain is read without masks, and its file says so.

**An input that cannot show its mistake (0).** The inputs do what they are there for, at the other seeds as well. Every refused input that I followed is wrong in one respect.

**An identity that the test proves for itself (2, both hold).** The product rule: the tensor is linear in each of the `2 d` cores. And the random closings: both sides are linear in each closing vector, so
if they differ at some slot, the vectors for which they agree are a set of measure zero. The module docstrings give both arguments.

**A helper to study (2).** In both files the `test_definition` of the boundaries: `closings` returns pairs (what is passed, what it stands for), and the test then needs `leg`, `a_KC` and `b_KC` to bring four forms to one
shape. I had to work out why an open leg adds an axis, and where. The other helpers read at once.

**A claim made twice (1).** `test_they_close_the_pushforward` follows from the two frontend definitions together. It is also the one test that uses the two functions as a caller does, and
the one that would stay if the zeros above were not asserted; it has one form of closing vector only, one for each point.

**Expected and not found (4).**

- A Tucker edge of rank 0, in either file: see `mask_rank_zero`. In the backend file no edge of any kind has rank 0 (`late_bond_rank_zero`).
- That the caller's masks are left as they were, in the backend file: see `mask_in_place`.
- That the backend's cores and the backend's masks belong together. The cores are tested with every slot real and the masks by their layout, and nothing reads the one through the other, so the backend file
  passes on `late_slots_reversed`. The frontend's definition sees it.
- Three refusals that the library makes and no test asks for: masks of another number of modes, masks that are numbers and not booleans (backend), and `masks` left out (frontend).

A copy with junk in all the padding of the cores that `pushforward` returns passes both files, as it should.

### Lines

Lines that are not blank. The table of inputs is counted apart; `setUp` is not counted.

| File | Helpers | Tests | Table of inputs |
|---|---|---|---|
| `test_pushforward.py` | 20 | 98 | 9 |
| `test_backend_pushforward.py` | 22 | 64 | 7 |
