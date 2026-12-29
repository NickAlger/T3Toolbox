# Planted faults for the tests of `t3svd`

50 faults were planted, one at a time, in copies of the package. **32 were seen by at least one of the two test files, and 18 by neither.**

- `tests/uniform/test_t3svd.py` missed 17 of the 48 faults it could reach.
- `tests/uniform/test_backend_t3svd.py` missed 24 of the 45 it could reach. Eleven of these the frontend file sees.

The faults were written down from the library code before the test files were opened. Two of that first list were changed, also before: one that capped the
right leg only dropped zeros and was replaced (`right_leg_capped`), and dropping `match_types` from `ut3svd` was taken out, because the functions it
calls refused every misfit I tried.

Each fault was first shown to give a wrong result, or a wrong refusal, on a valid input, by a probe of my own in plain numpy. The unmodified package
passes the whole probe, more than 200 runs, so no error in the library turned up.

## The faults

Bold: seen by neither file. "cannot": the function that file tests does not run the changed code. The test named is the first to fail.

| fault | what is wrong | where | seen by the frontend file | seen by the backend file |
|---|---|---|---|---|
| cap_first_element | a cap for each stack element: the cap of the first element is used for all | `_cap_ranks`, ut3_svd.py | yes, `test_truncation_bounds` | yes, `test_one_cap_is_optimal` |
| **cap_last_stack_axis** | a cap for each element of a stack with two axes: only its last axis is read | `_cap_ranks`, ut3_svd.py | no | no |
| cap_none_entry | one None among the caps of a sequence drops all of them | `_cap_ranks`, ut3_svd.py | yes, `test_one_cap_is_optimal` | yes, `test_one_cap_is_optimal` |
| cap_tt_reversed | a TT cap for each bond is read from the other end of the chain | `ut3svd`, ut3_svd.py | yes, `test_one_cap_is_optimal` | yes, `test_one_cap_is_optimal` |
| cap_zero_is_one | a cap of 0 is read as 1 | `_cap_ranks`, ut3_svd.py | yes, `test_rank_zero` | no |
| **cap_not_clipped** | a cap above the rank is not lowered to it | `_cap_ranks`, ut3_svd.py | no | no |
| **cap_shape_unchecked** | the check of the shape of a cap array is dropped | `_cap_ranks`, ut3_svd.py | no | no |
| **caps_swapped** | the two caps are exchanged when both are single numbers | `t3svd` (uniform) | no | cannot |
| right_leg_capped | without sharing, a cap reaches the right boundary leg | `ut3svd`, ut3_svd.py | yes, `test_a_cap_on_a_boundary_leg_changes_nothing` | no |
| shared_leg_capped | with sharing, a cap reaches the boundary legs | `ut3svd`, ut3_svd.py | yes, `test_a_cap_on_a_boundary_leg_changes_nothing` | no |
| **tucker_gaps** | gaps in the Tucker masks are overlooked when the bonds have none | `_real_slots_first`, ut3_masking.py | no | no |
| leg_mask_prefix | the masks returned have a prefix at the boundary legs too | `ut3svd`, ut3_svd.py | yes, `test_a_cap_on_a_boundary_leg_changes_nothing` | yes, `test_assume_orthogonal` |
| leg_ss_unmoved | the singular values of a leg stay in the first slots, not on its real ones | `ut3svd`, ut3_svd.py | yes, `test_assume_orthogonal` | yes, `test_assume_orthogonal` |
| left_leg_content | the sweep reads the left leg as a prefix | `_raw_sweep_step_masks`, ut3_svd.py | yes, `test_assume_orthogonal` | yes, `test_assume_orthogonal` |
| right_leg_content | the sweep reads the right leg as a prefix | `_raw_sweep_step_masks`, ut3_svd.py | yes, `test_a_cap_on_a_boundary_leg_changes_nothing` | yes, `test_assume_orthogonal` |
| shared_leg_content | with sharing, the sweeps read both legs as prefixes | `_ut3svd_shared_supercores`, ut3_svd.py | yes, `test_a_cap_on_a_boundary_leg_changes_nothing` | yes, `test_sharing` |
| mode_junk | what is stored past the size of a smaller mode is not masked | `_read_through_shape`, ut3_masking.py | yes, `test_without_caps` | no |
| orthogonal_unmasked | with assume_orthogonal the padding is not zeroed | `ut3svd`, ut3_svd.py | yes, `test_assume_orthogonal` | yes, `test_assume_orthogonal` |
| ranks_max_of_stack | the new ranks are the largest over the stack | `ut3svd`, ut3_svd.py | yes, `test_at_any_size` | yes, `test_one_cap_is_optimal` |
| **rank_zero_floor** | a Tucker edge of rank 0 comes back with rank 1 | `ut3svd`, ut3_svd.py | no | no |
| rank_above_mode | a Tucker rank above its mode size is lowered to the largest mode size only | `compute_raw_sweep_ranks`, ranks.py | yes, `test_tensor_of_lower_rank_than_its_cores` | yes, `test_without_caps` |
| **rank_surplus_bond** | a bond above n[i] r[i+1] is not lowered in the ranks | `compute_raw_sweep_ranks`, ranks.py | no | no |
| not_pad_safe | the masks of the content are ignored: plain SVDs | `ut3svd_supercores`, ut3_svd.py | yes, `test_tensor_of_lower_rank_than_its_cores` | yes, `test_content_keeps_zero_directions_real` |
| **shared_not_pad_safe** | with sharing, the masks of the content are ignored: plain SVDs | `ut3svd`, ut3_svd.py | no | no |
| lossless_shortcut | assume_orthogonal without caps: the input comes back, not left-orthogonal | `ut3svd`, ut3_svd.py | yes, `test_assume_orthogonal` | yes, `test_assume_orthogonal` |
| **no_right_sweep** | the right orthogonalization is skipped when Tucker ranks are cut and no bond rank drops | `ut3svd_supercores`, ut3_svd.py | no | no |
| one_mode | for one mode, what is left of the sweep is not multiplied into the core | `ut3svd_supercores`, ut3_svd.py | yes, `test_without_caps` | no |
| left_leg_spectrum | at the left leg the norm is reported, right only for a leg of size 1 | `ut3svd_supercores`, ut3_svd.py | yes, `test_assume_orthogonal` | yes, `test_assume_orthogonal` |
| single_to_double | single precision in, double precision out | `ut3svd_supercores`, ut3_svd.py | yes, `test_masks_and_widths` | no |
| absolute_cutoff | singular values below 1e-12 are dropped, whatever the norm of the tensor | `_ut3svd_step_pad_safe`, ut3_svd.py | yes, `test_at_any_size` | no |
| norm_squares | the pad-safe SVD squares the entries: overflow and underflow | `pad_safe_svd`, linalg.py | yes, `test_at_any_size` | no |
| zero_tensor | the pad-safe SVD without its guard for a zero matrix | `pad_safe_svd`, linalg.py | yes, `test_tensor_of_lower_rank_than_its_cores` | no |
| **separation_constant** | the pad-safe SVD with 2 for the separation constant 4 | `pad_safe_svd`, linalg.py | no | no |
| **bare_bond_masks** | ut3svd_supercores without content: the cut at a bond is not carried to the next step | `_ut3svd_step`, ut3_svd.py | cannot | no |
| bare_no_right_sweep | ut3svd_supercores without content: no right orthogonalization | `ut3svd_supercores`, ut3_svd.py | cannot | yes, `test_all_ranks_kept` |
| share_adjacent_only | equal labels make a group only on neighbouring modes | `_groups_from_labels`, sharing.py | yes, `test_numerical_preconditions` | yes, `test_sharing` |
| share_first_basis | the common basis is that of the first mode of the group | `_ut3svd_shared_supercores`, ut3_svd.py | yes, `test_sharing_truncation_bounds` | yes, `test_sharing` |
| **share_third_mode** | the third mode of a group and later ones do not enter the common basis | `_ut3svd_shared_supercores`, ut3_svd.py | no | no |
| **share_rank_ceiling** | the rank of a group is bounded by what its first mode needs alone | `compute_raw_sweep_ranks`, ranks.py | no | no |
| share_mask_of_first | every group is cut to the rank of the first | `_ut3svd_shared_supercores`, ut3_svd.py | yes, `test_at_any_size` | yes, `test_sharing` |
| share_not_left_orthogonal | with sharing, the last sweep is dropped: the result is not left-orthogonal | `_ut3svd_shared_supercores`, ut3_svd.py | yes, `test_sharing_truncation_bounds` | yes, `test_sharing` |
| share_skips_orthogonalization | with sharing, the input is not orthogonalized first | `ut3svd`, ut3_svd.py | yes, `test_at_any_size` | yes, `test_sharing` |
| share_spectrum_scaled | the singular values of a group are divided by the root of its size | `_ut3svd_shared_supercores`, ut3_svd.py | yes, `test_sharing_truncation_bounds` | yes, `test_sharing` |
| share_unequal_caps | unequal caps within a group are accepted | `compute_raw_sweep_ranks`, ranks.py | yes, `test_structural_refusals` | no |
| share_unequal_slots | unequal real slots within a group are accepted | `_validate_group_tucker_rank_masks`, sharing.py | yes, `test_structural_refusals` | no |
| **share_unequal_sizes** | unequal mode sizes within a group are accepted | `validate_sharing`, sharing.py | no | no |
| **orthogonal_any** | the check of assume_orthogonal passes if one stack element is right-orthogonal | `_require_canonical`, safety.py | no | cannot |
| **orthogonal_either** | the check of assume_orthogonal also accepts a left-orthogonal input | `_require_canonical`, safety.py | no | cannot |
| **orthogonal_double_rtol** | the check of assume_orthogonal uses the tolerance of double precision in single | `_require_canonical`, safety.py | no | cannot |
| **tied_any** | the check of sharing passes if one stack element is tied | `_require_tied`, safety.py | no | cannot |

## What would show the 18

| add | shows |
|---|---|
| a group of three modes, `sharing=(0, 0, 0)`, with bonds so small that one mode alone needs less than the group's rank | `share_third_mode`, `share_rank_ceiling` |
| sharing on a tensor of lower rank than its cores | `shared_not_pad_safe` |
| all ranks 1, over a few seeds | `separation_constant` |
| a Tucker cap alone, on a chain where no bond rank drops | `no_right_sweep` |
| two different numbers as the two caps | `caps_swapped` |
| a stack with two axes, a cap for each element | `cap_last_stack_axis` |
| a cap above the padded width, with sharing | `cap_not_clipped` |
| a cap array of shape `(d+1, 1)` for a stack of 2 | `cap_shape_unchecked` |
| a group of modes of different sizes whose real slots agree, in unsafe mode or in the backend | `share_unequal_sizes` |
| a stack in which one element breaks the precondition and the other does not | `orthogonal_any`, `tied_any` |
| a left-orthogonal T3 given with `assume_orthogonal=True` | `orthogonal_either` |
| a right-orthogonal T3 in single precision with `assume_orthogonal=True` | `orthogonal_double_rtol` |
| Tucker rank 0 in the input, with left-orthogonality and the ranks asserted | `rank_zero_floor`, `rank_surplus_bond` |
| `r[i] > n[i] r[i+1]` at a bond, with the rank asserted | `rank_surplus_bond` |
| left-orthogonality in the truncation test of `ut3svd_supercores`, without `content` | `bare_bond_masks` |
| a right-orthogonal T3 of lower rank than its cores, gaps in the Tucker masks alone | `tucker_gaps` |

The first five rows are of ordinary inputs on which the result itself is wrong: the tensor, the singular values, the ranks, or the orthonormality of the
cores. They seem worth the most.

**Two rows of `test_structural_refusals` do not test what they are named for.** Another check refuses their input first, so they stay green without the
check in their name:

- "a group of modes of different sizes": modes 0 and 1 of `tied_t3` also differ in their Tucker masks, and the check of the masks refuses them.
- "caps for a stack that x does not have": the shape `(4, 3)` does not broadcast with a stack of 2, so numpy raises the `ValueError`. `(4, 1)` does
  broadcast, and is accepted without the check.

**One statement in `t3svd.md` does not hold.** It leaves out groups that cover all modes, since "one group and one single mode exercise the same loop".
They do not exercise the sum over a third mode, nor a group rank above what one mode needs: with `share_rank_ceiling` the tensor is wrong by 28%.

In `test_one_cap_is_optimal` the Tucker caps are 1, on a chain with surplus bonds, so a bond rank always drops with the Tucker rank. That is why
`no_right_sweep` stays green there.

## The faults that no test saw

In all of them, `random_t3`, `dense_element` and `real_blocks` are those of `tests/_uniform_reference.py`, `rng = np.random.default_rng(0)`, and
`N3 = np.array([3, 4, 3])`, `R4 = np.array([2, 3, 4, 3])`. "Orthonormality" is the largest entry of `B B^T - I` and `G^T G - I` over the real blocks,
all TT cores but the last. `tie(x, masks, i, j)` copies the Tucker factor and mask of mode `i` to mode `j`; `right_orth(x, masks)` orthogonalizes the Tucker
cores and all TT cores but the first by QR, as `right_orthogonal_t3` in the test file. They run as `demos.py <fault>` in the scratch folder.

**share_rank_ceiling**

    x, m = random_t3(rng, (6, 6, 6), n=6, tucker_ranks=5, tt_ranks=np.array([1, 2, 2, 1]))
    x, m = tie(*tie(x, m, 0, 1), 0, 2)
    y, ym, _, _ = ut3.t3svd(x, m, sharing=(0, 0, 0))                # no caps

Returns Tucker ranks `[2, 2, 2]` and a tensor with relative error 0.28. Right: `[5, 5, 5]` and error 9e-16.

**share_third_mode**

    x, m = random_t3(rng, (5, 5, 5), n=4, tucker_ranks=3, tt_ranks=np.array([1, 2, 2, 1]))
    x, m = tie(*tie(x, m, 0, 1), 0, 2)
    _, ym, ss_tucker, _ = ut3.t3svd(x, m, sharing=(0, 0, 0))

Returns `ss_tucker[0] = [36607.95, 24849.32, 232.12]`. Right, the singular values of `[T_(0) | T_(1) | T_(2)]`: `[46757.08, 25815.36, 9158.03]`.

**shared_not_pad_safe**

    x, m = tie(*random_t3(rng, (5, 6, 5), n=5, r=6, tucker_ranks=N3, tt_ranks=np.array([2, 4, 5, 3])), 0, 2)
    G = x.tt_supercore.copy()
    for i in (1, 2): G[i][np.flatnonzero(m.tt_edge_mask[i])[-1]] = 0             # one real slot of each bond carries nothing
    for i in (0, 2): G[i][:, np.flatnonzero(m.tucker_edge_mask[i])[-1]] = 0      # nor does one of the shared factor
    y, ym, _, _ = ut3.t3svd(dataclasses.replace(x, tt_supercore=G), m, sharing=(0, 1, 0))

Returns the right tensor in cores whose orthonormality is off by 1.0. Right: 1e-15.

**separation_constant**

    for seed in range(20):
        x, m = random_t3(np.random.default_rng(seed), tucker_ranks=1, tt_ranks=1)
        y, ym, _, _ = ut3.t3svd(x, m)

Returns a tensor with relative error 1 for 17 of the 20 seeds: the only singular value is dropped. Right: error at rounding for all 20.

**no_right_sweep**

    x, m = random_t3(rng, n=5, tucker_ranks=N3, tt_ranks=R4)
    y, ym, _, _ = ut3.t3svd(x, m, max_tucker_ranks=[None, 2, None])

The error of the tensor is 193.38. Right, the tail of the singular values at mode 1 beyond the second: 189.06.

**caps_swapped**

    x, m = random_t3(rng, tucker_ranks=N3, tt_ranks=R4)
    ym = ut3.t3svd(x, m, max_tt_ranks=3, max_tucker_ranks=2)[1]

Returns Tucker ranks `[3, 3, 3]` and TT ranks `[2, 2, 2, 3]`, above the Tucker cap. Right: `[2, 2, 2]` and `[2, 3, 3, 3]`.

**cap_last_stack_axis**

    x, m = random_t3(rng, stack=(2, 2), tucker_ranks=3, tt_ranks=np.broadcast_to(np.array([2, 3, 3, 3])[:, None, None], (4, 2, 2)))
    ym = ut3.t3svd(x, m, max_tt_ranks=[None, np.array([[1, 2], [3, 1]]), None, None])[1]

Returns the ranks `[[1, 2], [1, 2]]` at bond 1. Right: `[[1, 2], [3, 1]]`.

**cap_not_clipped**

    x, m = tie(*random_t3(rng, (5, 6, 5), tucker_ranks=3), 0, 2)
    ut3.t3svd(x, m, max_tt_ranks=50, sharing=(0, 1, 0))

Raises `ValueError: padded size r=5 is too small: this object needs r >= 50`. Right: a cap above the rank is no cap, and the call succeeds.

**cap_shape_unchecked**

    x, m = random_t3(rng, stack=(2, 3))
    ut3.t3svd(x, m, max_tt_ranks=np.full((4, 3), 2))                 # the signature: (d+1,) + C = (4, 2, 3)

Is accepted, and the array is broadcast over the first stack axis. Right: `ValueError`, one number or one per element of the stack.

**share_unequal_sizes**

    x, m = random_t3(rng, (5, 4, 6), tucker_ranks=4)                 # width n=4, so all Tucker slots are real
    with safety.unsafe(): ut3.t3svd(x, m, sharing=(0, 0, 1))
    ut3svd(x.supercores, x.shape, m.data, sharing=(0, 0, 1))

Both are accepted. Right: `ValueError` in every mode, modes of a group have one size. (In safe mode `t3svd` still refuses, as not tied.)

**orthogonal_any**

    x, m = random_t3(rng, stack=(2,), n=5, tucker_ranks=N3[:, None] * [1, 1], tt_ranks=R4[:, None] * [1, 1])
    ut3.t3svd(right_orth(x, m, (0,)), m, assume_orthogonal=True)     # element 0 is right-orthogonal, element 1 is not

Is accepted. Right: `ValueError`.

**tied_any**

    x, m = tie(*random_t3(rng, (5, 6, 5), (2,), tucker_ranks=3), 0, 2)
    B = x.tucker_supercore.copy(); B[2, 1] *= 2.                     # element 1 is no longer tied
    ut3.t3svd(dataclasses.replace(x, tucker_supercore=B), m, sharing=(0, 1, 0))

Is accepted. Right: `ValueError`.

**orthogonal_either**

    y, ym, _, _ = ut3.t3svd(*random_t3(rng, n=5, tucker_ranks=N3, tt_ranks=R4))     # left-orthogonal
    ut3.t3svd(y, ym, assume_orthogonal=True, max_tt_ranks=2)

Is accepted. Right: `ValueError`, the input must be right-orthogonal. This is an easy mistake to make, a second `t3svd` on the result of a first.

**orthogonal_double_rtol**

    x, m = random_t3(rng, n=5, tucker_ranks=N3, tt_ranks=R4)
    x = right_orth(x, m)
    x = ut3.UT3Supercores(*(A.astype(np.float32) for A in x.supercores), x.shape)
    ut3.t3svd(x, m, assume_orthogonal=True)

Raises `ValueError`, not right-orthogonal. Right: it is, to single precision, and the call succeeds.

**rank_zero_floor**

    y, ym, _, _ = ut3.t3svd(*random_t3(rng, tucker_ranks=np.array([3, 0, 3]), tt_ranks=R4))

Returns Tucker ranks `[0, 1, 0]`, and a zero row in the Tucker core of mode 1: orthonormality off by 1. Right: `[0, 0, 0]`.

**rank_surplus_bond**

    x, m = random_t3(rng, r=8, tucker_ranks=np.array([3, 4, 2]), tt_ranks=np.array([2, 5, 7, 2]))
    _, ym, _, ss_tt = ut3.t3svd(x, m)

Returns TT ranks `[2, 5, 7, 2]`, with the singular values 217.98, 96.33, 65.76, 49.73, 0, 0, 0 at bond 2. Right: `[2, 5, 4, 2]`, since
`n[2] r[3] = 4`. Only the rank is wrong here. On the input of `rank_zero_floor` the cores are wrong too: TT ranks `[2, 3, 0, 3]` for `[2, 0, 0, 3]`, and
orthonormality off by 1.

**bare_bond_masks**

    # x: zero padding, content the first slots of each edge, Tucker ranks N3, TT ranks R4, widths 5
    keep = np.arange(5) < N3[:, None], np.arange(5) < np.array([2, 2, 2, 3])[:, None]
    y, _, _ = ut3svd_supercores(x.supercores, keep)

Returns cores whose orthonormality is off by 1.3e-2. Right: 2e-15. Asserting it for element 0 in the existing `test_truncation_bounds` of
`TestUt3svdSupercores` shows the fault (0.19). For element 1 it cannot be asserted: there the masks keep more slots than the sweep has ranks, as finding B
of `t3svd.md` says.

**tucker_gaps**

    m = ut3.UT3Masks(np.array([[1, 0, 1, 0, 1], [1, 1, 0, 1, 1], [0, 1, 1, 0, 1]], bool), <TT ranks 5, 5, 5, 3>)
    x = right_orth(ut3.UT3Supercores(rng.standard_normal((3, 5, 7)), rng.standard_normal((3, 5, 5, 5)), (4, 5, 6)), m)
    G = x.tt_supercore.copy(); G[0][:, 0] = 0.                       # one real Tucker slot of the first core carries nothing
    y, ym, _, _ = ut3.t3svd(dataclasses.replace(x, tt_supercore=G), m, assume_orthogonal=True)

Returns the right tensor in cores whose orthonormality is off by 1.1e-2. Right: 1e-15. It takes both the lower rank and bonds without gaps. The
right-orthogonal input of the test files has full rank, and gaps at the bonds, which set off the reordering of the Tucker edges too.

## How it was run

Scratch folder: `/media/nick/Expansion/t3toolbox_work/scratch/k52_faults`. `faults.py` holds the 50 edits and makes the copies, `probe.py` and `extra.py`
are my check of each fault, `runtests.sh` runs the two test files on a copy, `demos.py` holds the inputs above. A pytest plugin printed the path of the
imported package at the end of every run, and it was the copy each time. On the unmodified package both files pass (15 and 8 tests, 1.8 s and 1.3 s).
numpy only.
