# A reading of the tests of `t3svd`, `ut3svd`, `ut3svd_supercores`

`tests/uniform/test_t3svd.py` (15 tests, "F" below) and `tests/uniform/test_backend_t3svd.py` (8 tests, "B"). All 23 pass at their own seeds, in under 2 s.

**The one thing to act on: `test_all_ranks_kept` (B) passes by the luck of its seed.** With other seeds it fails 174 times in 200, because
`ut3svd_supercores` returns a wrong tensor for an input the test means to give it (mark 1). `ut3svd` and `t3svd` are not affected. The other 22 tests
also passed at 30 other seeds, but for one setup `assert` (mark 8).

Notation. `T`: the tensor of one stack element, legs open. `S`: that of the result. `s_e(T)`: the singular values of `T` unfolded at edge `e`.
`tail_e`: the norm of `s_e(T)` beyond the cap at `e`. `T_(i)`: the unfolding at mode `i`. `s_g = s([T_(0) | T_(2)])`, for modes 0 and 2 tied.
"Exact" stands for one statement, made by `assert_exact`: `S = T`; the cores are left-orthogonal; at each edge stand the `rank T_e` nonzero values of
`s_e(T)`, the largest first.

## What each test claims

| Test | Its claim in one line | Marks |
|---|---|---|
| **F** `test_without_caps` | no caps: the result is exact (a stack; `d = 1`; `masks=None`) | 5, 14 |
| `test_assume_orthogonal` | `x` right-orthogonal, first sweep skipped: the result is exact | 14 |
| `test_tensor_of_lower_rank_than_its_cores` | `rank T_e` below the number of slots, or `T = 0`: `S = T`, and the cores are still orthonormal in every slot called real | |
| `test_rank_zero` | a rank or a cap of 0 at an inner edge gives `S = 0`, of the shape of `T` | 6 |
| `test_at_any_size` | `S(cT) = c S(T)` and `s_1(cT) = c s_1(T)`, with `c²` out of range, shared or not | 4 |
| `test_masks_and_widths` | the new masks are prefixes at the inner edges and the old ones at the legs; widths, shape and dtype stay | 9 |
| `test_one_cap_is_optimal` | a cap of 1 at one edge `e`: `‖S − T‖ = tail_e` | 13, 14 |
| `test_truncation_bounds` | `max tail_e ≤ ‖S − T‖ ≤ (Σ tail_e²)^½`, ranks at most `min(cap, rank T_e)`, cores left-orthogonal | 7, 14, 17 |
| `test_a_cap_on_a_boundary_leg_changes_nothing` | caps of 1 on legs of rank 2 and 3: `S = T` | |
| `test_singular_values_under_truncation` | `s_e(S) ≤ reported ≤ s_e(T)`, value by value | 16 |
| `test_sharing_without_caps` | exact, the factors of modes 0 and 2 equal, and `s_g` reported at both | 14 |
| `test_sharing_truncation_bounds` | `max(tail_g/√2, tail_bonds) ≤ ‖S − T‖ ≤ (tail_g² + Σ tail_bonds²)^½` | 9, 14 |
| `test_sharing_factors_tied_to_rounding` | `‖B_0 − B_2‖ ~ 1e-13`, both orthonormal: `S = T` | |
| `test_numerical_preconditions` | broken preconditions raise in safe mode; in unsafe mode `S = T` without the first sweep | 3, 8, 9, 15 |
| `test_structural_refusals` | seven misfits raise `ValueError` in both modes | 8 |
| **B** `test_without_caps` | exact; the leg masks are the input's | 14 |
| `test_assume_orthogonal` | exact on right-orthogonal cores; on other cores `S = T` only | 3, 9, 14, 15 |
| `test_one_cap_is_optimal` | caps 2 and 1 on the two elements, at one edge: `‖S − T‖ = tail_e`, and the rank is the cap | 13, 14 |
| `test_truncation_bounds` | as in F, caps on all edges | 7, 14, 17 |
| `test_sharing` | group alone capped at `k` (or not): `tail_g/√2 ≤ ‖S − T‖ ≤ tail_g`, factors equal, `s_g[:k]` reported | 2, 9, 11, 14 |
| `test_all_ranks_kept` | the sweep at the ranks of `T`: exact, read through the kept masks, with `content` and without | **1**, 10 |
| `test_truncation_bounds` (sweep) | the bounds of `test_truncation_bounds`, with `content` and without | 7, 10 |
| `test_content_keeps_zero_directions_real` | `rank T_1 = 3` in 4 slots, `content` given: `S = T` and the cores are orthonormal in all 4 | 10 |

Not found: a comparison of bits, a value read from padding, a comparison with the ragged layer, the wording of an error. One representation in place of
the tensor appears only where the representation is the promise (orthogonal cores, tied factors, prefix masks).

## The marks

### An input that cannot show the mistake

**1. `test_all_ranks_kept`: its input hides a wrong answer.** The case "orthogonal already" draws masks at random, and means to have gaps. At seed 2 both
inner bonds happen to have none (`111100`, `111110`). With `skip_orthogonalization=True` and `content` given, 200 other draws of `right_orthogonal_t3` give:

| input | wrong tensor |
|---|---|
| as drawn, `content` given | 171 of 200, relative error about 0.4 to 0.9 in those printed |
| as drawn, `content=None` | 0 |
| gaps on the three Tucker edges only, `content` given | 0 |
| gaps on bond 1 only / on bond 2 only, `content` given | 160 / 85 |
| no gaps but on the legs, `content` given | 0 |
| `ut3svd(..., assume_orthogonal=True)` as drawn | 0: it moves the real slots first before it calls the sweep |

(In the setting of the test, where a `stacked_t3` is drawn first, 174 of 200.) The cause: `_raw_sweep_step_masks` takes the mask of an inner bond to be
`prefix_mask(rr[i])`. That is right after the first sweep, which moves the slots, and wrong without it. The docstring says of the legs that "with
`content`, their masks may have gaps", and neither it nor the signature says that inner bonds may not. So this is a bug or an unwritten precondition.
To see it: draw `right_orthogonal_t3(np.random.default_rng(0), junk=0.0)` in B and call the sweep as the test does; the error is 0.76.

**7. Caps that truncate nothing.** Every test of bounds does truncate, and every capped edge does in at least one element, so no claim is empty. But many
single caps are idle: in F "one for each edge", element 1, two of the four caps; in F "one for all edges", element 1, two of five; in B, mode 1 of element 0
and two edges of element 1. F asserts that the largest tail is not zero; the two tests in B do not.

**8. Refusals that something else would also refuse.** "A group of modes of different sizes" uses modes 0 and 1 of `tied_t3`, which also have different
ranks. With the check of the sizes taken out, the call still raises, for the ranks. All cases ask only for `ValueError` and not for what is named, so the
test cannot tell. (Today each case does raise for its own reason; I read the messages.) Also, "real slots in different places" mirrors a mask, which gives
the same mask in 14 draws of 500; a bare `assert` guards it, and fails at such a seed. In `test_numerical_preconditions` the comparison closes the legs
with ones: with two slots of a leg swapped the closed tensors still agree, while the open ones differ by 113%. Every other test leaves the legs open.

### A claim that a correct implementation could fail

**2. `test_sharing` (B)** asks, with the group capped, that the reported values are `s_g(T)[:2]`. This is a promise, but only `docs/sharing.md` makes it: under
truncation all reported Tucker values are those of the tensor after the bond rounding. The docstrings do not say what is reported under a cap, so someone who
has only them could report the values of `S`, and fail. F asserts only the interval between `S` and `T`, which is less than the page promises.

**3. The tensor is kept where the promise is broken** (F `test_numerical_preconditions`, B `test_assume_orthogonal`). The caller says "right-orthogonal" and it
is not true. That `S = T` all the same belongs to this algorithm and not to the contract. It does hold, also for a Tucker rank above its mode size.

**4. `test_at_any_size`.** A sound algorithm that forms Gram matrices fails it. A good promise, but no signature or docstring makes it.

**5. The values at a leg.** `assert_exact` needs the largest on the first real slot of the leg. Only the docstring of `ut3svd` says so, not that of `t3svd`.

**6. `test_rank_zero`: a cap of 0.** That it is a cap and not an error is said nowhere.

### Several claims, or none that fits a line

**9.** Five tests make several claims, which can fail for unrelated reasons.
F `test_masks_and_widths`: prefix masks, leg masks, widths, shape, dtype.
F `test_numerical_preconditions`: two refusals and one identity; its last call (untied factors, unsafe) asserts nothing about the result.
F `test_sharing_truncation_bounds`: ranks, orthogonality, tied factors, the bounds, and the interval of the reported values.
B `test_sharing`: orthogonality, tied factors, the reported values and the bounds, with and without a cap in one loop.
B `test_assume_orthogonal`: exact on one input, the tensor alone on another. Its docstring also says that the first sweep "is needed for the
singular values"; that is true (I looked) and not asserted.

### A helper I had to study

**10. `kept` (B).** Six lines that return four masks in two pairs: those to truncate by, whose leg rows are prefixes, and those to read by, whose leg rows are
the input's. The nested comprehension for `ranks` in `test_all_ranks_kept` is as hard. Part of this is the function: its docstring does not say how to read
its result.

**11. The input of `test_sharing` (B).** Built in the test: zero junk, then a new `G` with no padding zeroed, "no slot of it is padding under another
mask". It took a while to see that the mask of mode 2 is replaced, so that slots change from padding to real.

**12. `tied_t3` (F).** The same construction, then all the junk drawn again at another size. Correct, and the hardest helper of the file.

### A claim made twice

**13. One cap is a case of many.** With one cap the two bounds of `test_truncation_bounds` meet. The separate test is the clearest of all and names the edge, so
I would keep it, and not in both files at this length.

**14. The two files.** All five tests of `TestUt3svd` repeat a claim of F on nearly the same inputs. The guidelines want both layers tested. What only the
backend has (the leg masks, nothing checked) is a small part of it.

**15.** That the tensor is kept on cores that are not right-orthogonal stands in F and in B (mark 3).

### The reasons given

**16. `test_singular_values_under_truncation`: the theorem is right, its reason is not enough.** "An orthogonal projection, which raises no singular value"
holds for a projection on one side of the edge. The projection at a later bond acts on both sides of an earlier one, and in general such a projection
can raise a value: `diag(1, 0)` projected onto the multiples of `diag(1, 1)` is `diag(½, ½)`. What saves it is that a truncated SVD is also a
projection of the other side, `U_k U_k^T M = M V_k V_k^T`, and one of the two forms always acts on one side only.

**17. The bounds tests cite `t3svd_verification.md`, section 1, which proves less.** The page takes the tails beyond the ranks returned, the tests those beyond the caps,
which is stronger. F gives the missing step in brackets; B only cites the page.

### Expected and not found

I ran the first six by hand; all are right today.

| | Claim | Result |
|---|---|---|
| **18** | a stack of two axes, without caps and with one cap per element (every test has none or one) | exact; within the caps |
| **19** | caps above the ranks and widths change nothing | exact |
| **20** | other partitions: all modes in one group, two groups, all singletons | exact |
| **21** | sharing where the group's rank exceeds what one of its modes can have alone (`rank T_(0) = 2`, group 4); in both files these ranks are equal, so clipping to one mode's rank would not show | exact |
| **22** | sharing with `assume_orthogonal`; with zero singular values | exact |
| **23** | sharing in single precision keeps the dtype | float32 |
| **24** | the structural refusals of `ut3svd` itself (caps that do not fit, unequal caps in a group): B has none | not run |

## Lines

| File | Tests | Helpers | Of these |
|---|---|---|---|
| `test_t3svd.py` (330) | 211 | 56 | `assert_exact` 11, `right_orthogonal_t3` 10, `tied_t3` 8 |
| `test_backend_t3svd.py` (217) | 109 | 55 | `assert_exact` 10, `right_orthogonal_t3` 10, `kept` 6 |

Helpers include the methods that are not tests, `setUp` among them. The rest is imports, docstrings of modules and classes, and blank lines. Seven helpers stand in both files, nearly alike:
`singular_values`, `rank`, `tail`, `assert_left_orthogonal`, `stacked_t3`, `right_orthogonal_t3`, `assert_exact`. Both files also use `tests/_uniform_reference.py` (145).
