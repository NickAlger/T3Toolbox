# Random draws: report

Tests: `tests/uniform/test_random_draws.py` (29 tests) and `tests/uniform/test_backend_random_draws.py` (13 tests). Both pass, in about 11 s; also at eight other seeds. They were revised after a check (`random_draws_check.md`): the last section says how. Findings 1 to 3 are open with the maintainer and stand as first written; the tests no longer touch them.

## Findings

**1. `random_orthogonal_frame_like`: the signature says that the padded mode width `N` is kept, and it is not.** The result has `N = max(shape)`. A frame may be stored wider:

    frame, masks = random_frame(rng, (4, 5, 6), N=7)                      # of the reference module
    ut3.random_orthogonal_frame_like(frame, masks)[0].N                   # 6; the return is stated '(d,)+C+(mD, N)' with the N of frame

`random_frame` draws `N` as 6 or 7, so the tests meet this. The type test mode reports it, and **CI will fail on it** until the return's letter is changed (or its key is listed, under "returns refused"):

    t3toolbox.uniform.tangent_vectors:random_orthogonal_frame_like | random_orthogonal_frame_like: returned[#].down_tucker_supercore and frame.down_tucker_supercore disagree on the padded width N.

I left the test as it is: the input is an ordinary one. It is the only new finding of that mode on the two files.

**2. `random_orthogonal_frame_like`: "the ranks of an orthogonal representation: those of frame if it is one, else smaller" is not so.** They can be larger. An orthonormal frame with down ranks 2, up ranks 1 and bonds 2 gives up ranks 2. The left and right ranks can rise too (`test_ranks_of_any_frame`). The behaviour is reasonable: the new frame is that of a T3 with the down ranks and the TT ranks at the given one. The docstring's "with the ... ranks ... of `frame`" has the same trouble.

**3. `random_orthogonal_frame_like`: "the boundary legs of `frame`" are kept in size and not in their real slots.** The masks returned are prefix masks, as the signature says. A left leg `[0 0 1 0 1]` becomes `[1 1]`, so what fits an open leg of `frame` does not fit the new one: `project_ambient` accepts a T3 with that leg at `frame` and refuses it at the new frame. The frames of `base_point` keep the slots of the T3, so such legs do occur. Whether "like" should mean the slots is not mine to say; the tests assert the sizes and, from the signature, the prefix masks.

**4. `random_orthogonal_frame` states no shapes for what it returns**, only properties, while `random_orthogonal_frame_like` spells them out.

**5. `ufv_zero_point_frame` is documented as the twin of the ragged function** ("its real blocks are the ragged construction's exactly"). By the project guide the uniform layer is defined on its own. The tests do not compare the two layers.

Not tested: `use_jax=True` of `random_orthogonal_frame`. On jax even the smallest frame, one mode of size 2, compiles for about 10 s, too much for what it says. I found no other test of it: `tests/test_dispatch.py` has no row for the two frame functions.

## Results that stand only in the tests

- **The spaces of a random frame are uniformly distributed** (`assert_uniform_spaces`): for a space of dimension `k` in `R^m`, the mean of its projector is `(k/m) I`. The cores of the T3 are standard normal, so the law of its tensor does not change under an orthogonal matrix at a mode or at a leg. At ranks that the tensor needs, each space is one of the tensor and turns with it. So the mean commutes with the products of orthogonal matrices, which act irreducibly on the product of the modes and legs (over the complex numbers too), and is a multiple of the identity; the trace gives `k/m`. Where the ranks are not minimal, a completion chooses part of the space and the argument does not hold. The room is Hoeffding's bound.
- **Tied Gaussian of the core space**: a tied vector has one `dB` at the `g` modes of a group, and `|dB|^2` counts `g` times in its norm. So the standard Gaussian has `sqrt(g) dB` standard normal.

## What the older tests check, and is left out

| Older test | Left out, and why |
|---|---|
| `TestUniformManifoldRandnPadding` | that the real entries are the gauge projection of a raw draw of the same seed, bit by bit: this is how the draw is made, and not what it is. The law and the gauge are tested. The option `zero_padding` is tested |
| `TestConstructors` | zeros, `zeros_like` and `unit`: none of these functions |
| `TestRandom` | equal bits with the old classes |
| `TestZeroPointFrame` | the pinned numbers, that a group draws with the stream of its first mode, equality with the ragged frame: conventions of today's code. That the seed matters, nesting, and independence of the other modes are tested. The zero centers and `riesz` belong to the geometry's `zero_base_point` |
| `TestUniformSharedGeometry` | the parts on fits and regularizers. `zero_padding=False` on a ragged point, refused: there is no ragged layer in these geometries |

`zero_padding` is the one place where a test looks at padding: it is what the option is for.

## Planted faults

Every line is as wanted but two, both on `use_jax` of `random_orthogonal_frame` (above). `junk` had nothing to change in any of them.

    target: t3toolbox.uniform.tangent_vectors.random_orthogonal_frame
    tests:  tests/uniform/test_random_draws.py::TestRandomOrthogonalFrame
      unchanged                            green    3.6 s
      ignore:stack_shape                   red      2.7 s   wanted red    seen
      ignore:use_jax                       green    4.7 s   wanted red    NOT SEEN (it changed an argument in 0 calls)
      force:use_jax=True                   green  192.2 s   wanted red    NOT SEEN (it changed an argument in 14 calls)
      nudge                                green    4.3 s   wanted green  ok
      junk                                 green    4.2 s   wanted green  nothing to change
    target: t3toolbox.uniform.tangent_vectors.random_orthogonal_frame_like
    tests:  tests/uniform/test_random_draws.py::TestRandomOrthogonalFrameLike
      unchanged                            green    4.1 s
      forget:masks                         red      5.7 s   wanted red    seen
      nudge                                green    3.6 s   wanted green  ok
      junk                                 green    3.6 s   wanted green  nothing to change
    target: t3toolbox.uniform.manifold.UT3ManifoldGeometry.randn
    tests:  tests/uniform/test_random_draws.py::TestManifoldRandn
      unchanged                            green    7.4 s
      forget:masks                         red      3.5 s   wanted red    seen
      ignore:stack                         red      4.2 s   wanted red    seen
      ignore:entrywise                     red      6.4 s   wanted red    seen
      force:entrywise=True                 red      8.5 s   wanted red    seen
      ignore:zero_padding                  red     10.0 s   wanted red    seen
      force:zero_padding=False             red     11.3 s   wanted red    seen
      nudge                                green    8.0 s   wanted green  ok
      junk                                 green    7.1 s   wanted green  nothing to change
    target: t3toolbox.uniform.manifold.UT3SharedManifoldGeometry.randn
    tests:  tests/uniform/test_random_draws.py::TestSharedManifoldRandn
      unchanged                            green    8.4 s
      forget:masks                         red      4.3 s   wanted red    seen
      ignore:stack                         red      4.6 s   wanted red    seen
      ignore:shared_data                   red      6.3 s   wanted red    seen
      ignore:zero_padding                  red      8.0 s   wanted red    seen
      force:zero_padding=False             red      7.7 s   wanted red    seen
      nudge                                green    7.6 s   wanted green  ok
      junk                                 green    6.7 s   wanted green  nothing to change
    target: t3toolbox.uniform.manifold.UT3CorewiseGeometry.randn
    tests:  tests/uniform/test_random_draws.py::TestCorewiseRandn
      unchanged                            green    3.5 s
      forget:masks                         red      3.8 s   wanted red    seen
      ignore:stack                         red      2.9 s   wanted red    seen
      ignore:zero_padding                  red      3.1 s   wanted red    seen
      force:zero_padding=False             red      3.2 s   wanted red    seen
      nudge                                green    3.4 s   wanted green  ok
      junk                                 green    2.4 s   wanted green  nothing to change
    target: t3toolbox.backend.algebra.ufv_operations.ufv_coordinates_randn
    tests:  tests/uniform/test_backend_random_draws.py::TestUfvCoordinatesRandn
      unchanged                            green    4.6 s
      ignore:K                             red      4.0 s   wanted red    seen
      nudge                                green    3.5 s   wanted green  ok
      junk                                 green    4.0 s   wanted green  nothing to change
    target: t3toolbox.backend.algebra.ufv_operations.ufv_zero_point_frame
    tests:  tests/uniform/test_backend_random_draws.py::TestUfvZeroPointFrame
      unchanged                            green    6.1 s
      forget:frame_masks                   red      9.1 s   wanted red    seen
      ignore:groups                        red      5.6 s   wanted red    seen
      ignore:seed                          red      5.3 s   wanted red    seen
      nudge                                green    5.5 s   wanted green  ok
      junk                                 green    5.5 s   wanted green  nothing to change

## Guidance and reference module

- `random_t3` and `random_frame` served as they are. `test_guidelines.md` asks for a Gaussian draw's moments; one helper that checks them, and the distribution, is now in `test_constructors.py`, in `test_random_draws.py` and in `test_backend_random_draws.py` in three forms. If more families need it, the reference module could hold it.
- `planted_faults.py`: `force:use_jax=True` took 170 s, all of it compiling. `junk` does not reach a frame or a tangent, only a T3.
- I ran one `git status` by mistake, against the brief. It changes nothing.

## After the check

**`random_orthogonal_frame_like`.** What it keeps (the width `N`, the ranks, the slots of the legs) is an open question, so the tests say nothing of it. The three tests of the ranks are replaced by `test_definition` and a smaller `test_every_slot_real`: an orthonormal frame, the mode sizes, the stack, and the sizes of the two legs, also with two stack axes and with one mode. Every frame given has `N = max(shape)`. The signature mode now reports no new finding on the two files.

**The seven faults that were not seen.** Six are now seen; each was planted again in the new tests.

| Fault | Seen by |
|---|---|
| `b_V_H_correlated` | `test_one_vector_by_default` (backend): every number of `(V, H)` is different. The corewise geometry, which draws its own numbers, has the same line |
| `m_V_scale` | the three laws of a frame: `assert_standard_gaussian` also compares the mean of all squares with 1, with room `6 sqrt(2 / size)`. The manifold's frame now has about half of its directions in `V`. The factors 0.9 and 1.1 both fail |
| `rf_rank_zero_to_one` | `test_ranks_of_zero`, new |
| `s_first_group_only` | `test_two_groups_and_every_slot_real`; the same fault in the core space by `test_law_with_tied_factors`, now with a group of three and one of two |
| `z_first_group_only` | `test_groups`, now with two groups |
| `z_global_state` | `test_leaves_numpys_global_state`, new |
| `like_none_minimal` | not taken: it is about the ranks, which are the open question |

**The marks.**

- S: `test_companion` and `test_down_cores_are_nested` are two tests each.
- X: `test_ranks_that_an_orthonormal_core_cannot_have` looks only at the ranks that do not depend on which chain is made first. The refusal in `ufv_zero_point_frame` is known by the function's name and no longer by the word "orthonormal".
- I: the corewise refusal builds its masks by rolling one, in element 1. The other inputs are in the table above.
- H: `coefficients`, which computed and also asserted, is gone. `orthonormal_basis` gives the basis, and a test that claims "tied" says so in a line of its own.

**Not taken.**

- `like_none_minimal`, above. For the same reason the faults in the ranks of `random_orthogonal_frame_like` that the first tests saw (`like_up_for_down`, and the interior bonds in `like_left_leg_from_right`) are not looked for now. They need a test when the question is answered.
- T, `test_law` of `random_orthogonal_frame_like`: kept. The law is what the function promises beside the sizes, and it costs a second.
- H, `spaces` with `assert_uniform_spaces`: kept. It is the one statement of what "random" means for a frame, and I found no shorter one.
- P: the bounds hold as checked; nothing to change.
- The Gaussian check written out in the backend file too: kept. Sharing it would mean changing the reference module.
