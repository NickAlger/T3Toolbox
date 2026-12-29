# Random draws: a check of the tests

Checked: `tests/uniform/test_random_draws.py` (28 tests, about 7 s) and `tests/uniform/test_backend_random_draws.py` (11 tests, about 3 s). On the unchanged library both pass, at their own seeds and at 14 others (seeds 2 to 15 in place of every `0`).

45 faults were planted before the test files were opened; **38 were seen, 7 were not**. Two of the 45 (`rf_rank_zero_to_one`, `s_first_group_only`) were seen in their first form only by accident: one also turned a negative rank into 1, the other also dropped the check of a companion. They were narrowed to the fault that was meant, and then neither was seen. A third (`z_group_ranks_unchecked`) and the input that shows `like_none_minimal` were corrected before any test was run on them.

The runs left out `test_numpy_or_jax_as_the_frame` (numpy only); it passed once on the unchanged code it covers.

## 1. The faults

`rf`: `random_orthogonal_frame`; `like`: `random_orthogonal_frame_like`; `m`, `s`, `c`: `randn` of the manifold, the shared manifold and the core space; `b`: `ufv_coordinates_randn`; `z`: `ufv_zero_point_frame`. Where the fault is in what these call, the place is named. "-": not seen by that file.

| Fault | What | Seen by the frontend file | Seen by the backend file |
|---|---|---|---|
| `rf_int_legs_one` | one number for the TT ranks gives legs of size 1 | `test_orthonormal_with_the_ranks_given` | - |
| `rf_ranks_max_over_stack` | Tucker ranks given for each element: the largest is used for all | the same, `test_ranks_of_the_frame_of_a_t3` | - |
| `rf_stack_copies` | the elements of a stack are copies of one draw | `test_law`, twice | - |
| `rf_positive_draw` | the Tucker cores are drawn positive | `test_law`, twice | - |
| `rf_own_stream` | a fixed stream, not numpy's global state | `test_draws_from_numpys_global_state` | - |
| **`rf_rank_zero_to_one`** | a rank 0 becomes 1 | **-** | **-** |
| `like_right_leg_from_left` | the last leg has the rank of the left chain | three tests of the ranks | - |
| `like_left_leg_from_right` | the bonds have the ranks of the right chain | three tests of the ranks | - |
| `like_up_for_down` | Tucker ranks from the up edges | `test_ranks_of_any_frame`, `test_every_slot_real` | - |
| `like_one_rank_for_stack` | the largest rank for all elements | `test_ranks_of_the_frame_of_a_t3` | - |
| **`like_none_minimal`** | with `masks=None`, the minimal ranks instead of the widths | **-** | **-** |
| `m_stack_not_gauged` | not projected if `K` has two axes | `test_law` | - |
| `m_last_H_gauged` | the last TT coordinate is projected too: gauged, not the standard Gaussian | `test_law` | - |
| `m_uniform_noise` | uniform numbers of variance 1 | `test_entrywise` | - |
| **`m_V_scale`** | the Tucker coordinates 0.9 times too small | **-** | **-** |
| `m_junk_unprojected` | `zero_padding=False` returns the vector not gauged | `test_zero_padding` | - |
| `m_mode_padding_left` | entrywise: numbers stay past the mode sizes | `test_zero_padding` | - |
| `m_legs_prefix` | real slots of the legs taken as the first ones | `test_law`, `test_entrywise`, `test_zero_padding` | - |
| `m_check_first_element` | orthonormality checked on the first element only | `test_refuses_a_frame_that_is_not_orthonormal` | - |
| `m_check_not_up` | the up cores are not checked | the same | - |
| `m_entrywise_checked` | an orthonormal frame asked for with `entrywise=True` too | `test_entrywise` | - |
| `s_given_companion_unused` | with `shared_data=` the vector is not tied | `test_companion` | - |
| **`s_first_group_only`** | only the first group is tied | **-** | **-** |
| `s_tied_not_projected` | tied and gauged, but by the first mode of the group: not the standard Gaussian | `test_law` | - |
| `s_check_dropped` | no numerical check | `test_refuses_a_point_without_the_properties` | - |
| `s_junk_unprojected` | `zero_padding=False` returns the raw draw | `test_zero_padding` | - |
| `c_first_copied` | the draw of the first mode copied over the group: variance 1, not 1/g | `test_law_with_tied_factors` | - |
| `c_prefix` | real slots taken as the first ones | `test_law`, `test_law_with_tied_factors`, `test_zero_padding` | - |
| `c_masks_of_first_C` | the masks of element 0 for the whole stack | the same three | - |
| `c_C_shares_noise` | the elements of `C` share their numbers | both laws | - |
| `c_junk_not_tied` | `zero_padding=False` returns the raw draw | `test_zero_padding` | - |
| `b_K_shares_noise` | all vectors of `K` are one | the manifold's laws | `test_law` |
| **`b_V_H_correlated`** | `V` and `H` are drawn from one state: the numbers of one appear again in the other | **-** | **-** |
| `b_C_before_K` | the stack is `C + K` | `test_law`, `test_entrywise`, `test_zero_padding` | `test_law` |
| `b_one_bond_width` | `rL` for `rR` | the same, and a refusal | `test_law`, `test_one_vector_by_default` |
| `z_right_leg_prefix` | the right leg filled at the first slots | - | `test_orthonormal` |
| `z_up_left_leg_prefix` | the left leg of the up core likewise | - | `test_orthonormal`, `test_one_frame_for_given_ranks` |
| `z_one_mode` | with one mode, the up core loses its left leg | - | `test_orthonormal` (one mode) |
| `z_padded_modes` | drawn at the padded mode size and cut | - | four tests |
| **`z_first_group_only`** | only the first group is tied | **-** | **-** |
| `z_one_stream` | one stream for all modes (`fv_zero_point_frame`) | - | `test_down_cores_are_nested` |
| `z_not_nested` | the draw is filled column by column (`_haar_rows`) | - | `test_down_cores_are_nested` |
| **`z_global_state`** | the draw reseeds numpy's global state (`_haar_rows`) | **-** | **-** |
| `z_group_ranks_unchecked` | a group of different ranks is not refused, and is not tied | - | `test_refuses_a_group_that_does_not_fit` |
| `z_ranks_unchecked` | ranks without an orthonormal frame are not refused | - | `test_refuses_ranks_without_an_orthonormal_frame` |

### The seven that were not seen

**`b_V_H_correlated`.** This is what a reused random key would do.

    np.random.seed(3); frame, _ = ref.random_frame(rng, orthonormal=True)
    V, H = ut3.MANIFOLD.randn(frame, masks, entrywise=True, zero_padding=False).coordinates
    V.ravel()[:4], H.ravel()[:4]      # returns [1.789 0.437 0.096 -1.863] twice; right: numbers that are independent

The laws take all their samples from one call, as a stack `K`. There the same number stands at another sample of `H` than of `V`, so no second moment shows it. In a call for one vector, `V` and `H` are strongly dependent. One line would see it: all numbers of `(V, H)` are different, `np.unique(numbers).size == numbers.size`.

**`m_V_scale`.** `noise = (0.9 * V, H)`: the second moments of `V` are 0.81, and right is 1.

The room in `assert_standard_gaussian` is 0.27, so 0.9 is within it by design. What is less expected is how much more passes in the manifold's `test_law`. Its two frames have 6 Tucker directions among 62 dimensions, and the basis comes from an SVD that mixes them with the others, which spreads the error over many entries. `V` multiplied after the projection by the factor given, then the test's own assertion:

| Factor on `V` | manifold `test_law`, seeds 0, 1, 2 | `test_entrywise`, seeds 0, 1, 2 | shared `test_law` |
|---|---|---|---|
| 0.5 | fails, fails, fails | fails, fails, fails | fails |
| 0.7 | fails, fails, passes | fails, fails, fails | fails |
| 0.8 | passes, passes, passes | fails, fails, fails | fails |
| 0.9 | passes, passes, passes | passes, fails, passes | passes |
| 1.2 | passes, fails, passes | fails, fails, fails | fails |
| 1.3 | passes, fails, fails | fails, fails, fails | fails |
| 1.5 | fails, fails, fails | fails, fails, fails | fails |

A frame with more Tucker directions (larger modes beside the down ranks) would sharpen it.

**`rf_rank_zero_to_one`.**

    _, masks = ut3.random_orthogonal_frame((4, 5, 6), (2, 0, 2), (1, 2, 0, 1))
    masks.down_ranks, masks.left_ranks      # returns [2 1 2] [1 2 1 1]; right: [2 0 2] [1 2 0 0]

No test here gives this function a rank 0. The library is right on it: the frame is orthonormal and has these ranks.

**`like_none_minimal`.**

    frame, _ = ut3.random_orthogonal_frame((6, 6, 6), 4, 1)
    ut3.random_orthogonal_frame_like(frame, None)[1].down_ranks      # returns [1 1 1]; right: [4 4 4], the widths

`test_every_slot_real` has widths `nD = 4`, `rL = 2`, `rR = 3`, at which the minimal ranks are the widths. A wider `nD` (or narrower bonds) would tell them apart.

**`s_first_group_only`, `z_first_group_only`.** Two groups of two modes.

    geometry = ut3.shared(ut3.MANIFOLD, (0, 0, 1, 1))      # at a tied point p, modes (6, 6, 5, 5)
    v = geometry.randn(p, masks)                           # returned: modes 2, 3 not tied, geometry.project_tied(p, v, masks) differs from v; right: equal
    ufv_zero_point_frame(frame, (6, 6, 5, 5), frame_masks, ((0, 1), (2, 3)))[0]      # returned: D[2] and D[3] differ; right: equal

Every `sharing` and `groups` in the two files has at most one group of more than one mode.

**`z_global_state`.** The frame is right, and the caller's random state is not.

    np.random.seed(s); ufv_zero_point_frame(...); np.random.rand()      # returns 0.5866 for every s; right: 0.5488 for s = 0, 0.4170 for s = 1

Every later draw of the caller then repeats. `test_one_frame_for_given_ranks` says that the global state does not matter to the function, and not that the function leaves it alone.

## 2. The reading

Marks: **S** several claims, or none that fits a line. **X** a correct implementation could fail it. **I** an input that cannot show a mistake it is there for. **P** a bound or an identity proved in the test. **H** a helper to be studied. **T** a claim made twice. Claims that are missing are listed at the end.

`P_Q` is the orthogonal projector onto a space `Q`.

| Test | Its claim | Marks |
|---|---|---|
| **`TestRandomOrthogonalFrame`** | | |
| `test_orthonormal_with_the_ranks_given` | `D, U, L, R` orthonormal, with the ranks given, in each form, first slots real | |
| `test_ranks_that_an_orthonormal_core_cannot_have` | ranks cut to `[4 2 2], [4 2 2], [2 8 9 3], [2 8 6 3]` | X |
| `test_law` | `E[P_Q] = (dim Q / m) I` for each space `Q` of the frame | P H |
| `test_draws_from_numpys_global_state` | one seed, one frame up to its bases; the next draw is another | |
| `test_refusals` | too few ranks, or a negative one: `ValueError` | |
| **`TestRandomOrthogonalFrameLike`** | | |
| `test_ranks_of_the_frame_of_a_t3` | ranks(like(F)) = ranks(F) for F the frame of a T3 | |
| `test_ranks_of_any_frame` | ranks(like(F)) are those of the frame of a T3 with ranks `(nD, (rL[0..d-1], rR[d]))` | |
| `test_every_slot_real` | `None`: the same with the widths as ranks | I |
| `test_refuses_masks_that_do_not_fit` | masks of another up width: `ValueError` | |
| `test_law` | `E[P_Q] = (dim Q / m) I`, whatever the frame given | T |
| **`TestManifoldRandn`** | | |
| `test_law` | in an orthonormal basis of the tangent space the coefficients are `N(0, I)`; the coordinates are gauged | I P H |
| `test_entrywise` | the real coordinates are `N(0, I)`, at any frame | |
| `test_one_vector_and_every_slot_real` | default `K = ()`; `None`: gauged at the full masks, with no real entry zero | |
| `test_zero_padding` | the option changes the padding only, and by default it is zero | |
| `test_refuses_a_frame_that_is_not_orthonormal` | each of 12 cores, in element 1: `ValueError` in safe mode only | |
| `test_refuses_masks_that_do_not_fit` | masks of another up width: `ValueError` | |
| **`TestSharedManifoldRandn`** | | |
| `test_law` | in an orthonormal basis of the tied tangent tensors the coefficients are `N(0, I)`; gauged | I |
| `test_companion` | the draw does not depend on giving the companion; two wrong companions are refused; the default `K` | S |
| `test_every_slot_real` | `None`: gauged, and a tied tangent tensor | H |
| `test_zero_padding` | as above | |
| `test_refuses_a_point_without_the_properties` | not orthonormal, or not tied, in element 1: `ValueError` in safe mode only | |
| `test_refuses_groups_that_do_not_fit` | mode sizes or real slots that differ in a group: `ValueError` in unsafe mode too | |
| **`TestCorewiseRandn`** | | |
| `test_law` | the real entries are `N(0, I)` | |
| `test_law_with_tied_factors` | `dB` equal in the group; `sqrt(g) dB` and the other entries are `N(0, I)` | P |
| `test_one_vector_and_every_slot_real` | default `K = ()`; `None`: no entry within the mode sizes is zero | |
| `test_zero_padding` | as above, tied and not | |
| `test_refuses_masks_that_do_not_fit` | masks of another Tucker width: `ValueError` | |
| `test_refuses_groups_that_do_not_fit` | mode sizes or real slots that differ in a group: `ValueError` | I |
| **`TestUfvCoordinatesRandn`** | | |
| `test_law` | every entry of `(V, H)` is `N(0, 1)`, independent, shape `(d,)+K+C+...` | I P |
| `test_one_vector_by_default` | shapes with `K = ()` | |
| `test_numpy_or_jax_as_the_frame` | the array type is that of the frame | |
| **`TestUfvZeroPointFrame`** | | |
| `test_orthonormal` | `D, U, L, R` orthonormal at the template's real slots | |
| `test_one_frame_for_given_ranks` | the frame is a function of the ranks and the mode sizes | |
| `test_down_cores_are_nested` | a higher rank adds rows; `D_1, D_2` do not depend on the rank or size of mode 0 | S |
| `test_groups` | `D_0 = D_2` if and only if the modes are a group | I |
| `test_law_over_the_seeds` | over the seeds, `E[D^T D] = (n/N) I` | P |
| `test_refuses_ranks_without_an_orthonormal_frame` | each of the four cores too large: `ValueError` | X |
| `test_refuses_a_group_that_does_not_fit` | sizes or ranks that differ in a group: `ValueError` | |
| `test_limitations` | a stack, or a gap inside the chain: `ValueError` | |

### The marks

**S, several claims (2).**
- `test_companion`: that a companion given changes nothing, that one of another point is refused in safe mode and accepted in unsafe mode, that one of other groups is refused in every mode, and the default `K`. The refusals would stand better apart from the first claim.
- `test_down_cores_are_nested`: nesting within a mode, and independence between the modes. The name says only the first.

**X, a correct implementation could fail it (2).**
- `test_ranks_that_an_orthonormal_core_cannot_have`: the left ranks at bond 2 (9) and the right ranks at bond 1 (8) depend on the order of the two sweeps. An implementation that sweeps from the right first gives 6 and 9, just as orthonormal and for the same tensor. Checked: the library on the mirrored ranks, `(6, 5, 4), (2, 2, 9), (3, 9, 9, 2)`, gives left `[2 8 6 3]` and right `[2 9 6 3]` when mirrored back, not `[2 8 9 3]` and `[2 8 6 3]`. The rest of the claim does not depend on the order: down 4, left 8 at bond 1, right 6 at bond 2.
- `test_refuses_ranks_without_an_orthonormal_frame` looks for the word "orthonormal" in the message, which is its wording and neither the function nor an argument. A light mark: it does tell this refusal from others.

**I, an input that cannot show the mistake (6).**
- `test_every_slot_real` (`like`): see `like_none_minimal`.
- `TestManifoldRandn.test_law`: 6 of 62 dimensions are Tucker directions; see `m_V_scale`.
- `TestSharedManifoldRandn.test_law`: one group of two modes; see `s_first_group_only`. The tied corewise law has a group of three, and also only one.
- `TestCorewiseRandn.test_refuses_groups_that_do_not_fit`: "different real slots in one element" is left to the draw. At the seed used it is so (element 1 only). Two random pairs of slots out of 4 agree in one element with chance 1/6, in both with 1/36, and then nothing is wrong with the input and the test fails; when both elements differ, a check of the first element only would pass. None of the 14 other seeds failed. The shared manifold's test of the same claim builds its input, by rolling one mask.
- `TestUfvCoordinatesRandn.test_law`: all samples come from one call; see `b_V_H_correlated`.
- `TestUfvZeroPointFrame.test_groups`: one group; see `z_first_group_only`.

**P, proved in the test (5): all hold.**
- `assert_uniform_spaces`: the law commutes with the product of the orthogonal groups of modes and legs, which acts irreducibly on their tensor product, so the mean projector is a multiple of `I` and its trace gives `k/m`. It needs the ranks to be those the tensor needs; `(3, 4, 3)`, 2, `(2, 3, 3, 2)` are. Entries of a projector: `[0, 1]` on the diagonal, `[-1/2, 1/2]` off it, so an interval of length 1 is right. With `M = 2000` the room is 0.069 and the chance `2 exp(-19)` = 1.1e-8, for each entry.
- `assert_standard_gaussian`: the standard deviations and the Dvoretzky-Kiefer-Wolfowitz bound are right, the latter because all the numbers are independent if the claim is true. "6 of them" is a rate for a normal variable; the squares have a heavier tail, about 2e-7 for each diagonal entry, still ample.
- `test_law_with_tied_factors`: `sqrt(g) dB` standard normal, from `|v|^2 = g |dB|^2 + ...`. Right.
- `TestUfvCoordinatesRandn.test_law`: as `assert_standard_gaussian`, with 248,000 numbers.
- `test_law_over_the_seeds`: as the first, for one mode; `2 exp(-22.5)` = 3.4e-10. Right.

**H, a helper to be studied (3).**
- `spaces` with `assert_uniform_spaces`: which spaces, why these ranks, why the mean is a multiple of `I`. The argument is there, and it takes a while.
- `coefficients`: it draws a basis from spanning tensors, and also asserts that the tensors lie in the space and that there are enough of them.
- `TestSharedManifoldRandn.test_every_slot_real`: the claim "tied" is made only inside `coefficients`, whose value is thrown away, after `self.x` is replaced so that `tied_tangent_tensors` reads another point. The comment says so; a reader still has to go to both helpers.

**T, made twice (1).** `test_law` of `random_orthogonal_frame_like` repeats that of `random_orthogonal_frame`, by the same helper. It adds only that the draw does not follow the frame given, which a line would show. It costs 0.9 s.

**Claims expected and not found (5).**
- A rank 0 in `random_orthogonal_frame`.
- Two groups of tied modes at once, in the shared `randn` of both geometries and in `ufv_zero_point_frame`.
- No number is used twice in one draw of `(V, H)`.
- `ufv_zero_point_frame` leaves numpy's global state alone.
- `random_orthogonal_frame_like` at a stack with two axes, or with one mode. Tried by hand: right on both.

### Lines

| File | Helpers | Tests |
|---|---|---|
| `test_random_draws.py` | 118 (14 functions, and the `setUp` and helper methods) | 226 |
| `test_backend_random_draws.py` | 18 | 96 |

The check of a Gaussian law is written out twice, in `assert_standard_gaussian` and in the backend's `test_law`.
