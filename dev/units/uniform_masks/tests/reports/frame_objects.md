# Tests of a uniform frame, its masks, and what stands at a frame, as objects

Files: `tests/uniform/test_frame_objects.py` (32 tests) and `tests/uniform/test_backend_frame_objects.py` (19 tests, one an expected failure). About
4 s together. They were also run with five other sets of seeds, and once in the mode that checks signatures (no findings).

## Findings about the library

**1. Masks cannot be printed while jax traces them** (no test: what the text should be there is not settled). The docstring of `UT3FrameMasks` says that masks can be
an argument of a compiled function. A `print(masks)` inside one, or an error message that holds the masks, then raises. A frame, a vector and a point do
print there. `UT3Masks` has the same fault.

    masks = masks.to_jax()
    jax.eval_shape(lambda m: (repr(m), m.down_mask)[1], masks)      # TracerArrayConversionError

The cause is `common.ranks_in_words`, which reads the values of the ranks. The widths and the stack are known there.

**2. `ufv_make_frame_masks` reads a negative rank in an array as rank 0** (expected failure `test_refuses_a_negative_rank_in_an_array`). In a sequence it
is refused. `ut3_make_masks` is already known to do the same.

    ones = lambda edges: np.ones((edges, 2), dtype=int)
    down = ones(3); down[1, 1] = -1
    ufv_make_frame_masks(down, ones(3), ones(4), ones(4), 2, 2, 2, 2)[0].sum(-1)     # [[1 1] [1 0] [1 1]], no error
    ufv_make_frame_masks([1, -1, 1], [1] * 3, [1] * 4, [1] * 4, 2, 2, 2, 2)          # ValueError: down_ranks has a negative size

**3. Stale docstrings.**

| Where | What it says | What holds |
|---|---|---|
| `ufv_coordinate_shapes` | it is the twin of `UT3Frame.uniform_coordinate_shapes` | that is the old bundled class; the new one is `UT3FrameSupercores.coordinate_shapes` |
| `ufv_coordinate_masks_over_stack`, `_masks_over_stack` | "Host numpy: static structure" | the code broadcasts with jax where the masks are on jax, as the module's docstring says |
| `ufv_coordinate_masks`, `ufv_coordinate_masks_over_stack` | how the code was before ("previously open-coded at four sites", "used to ... fail in a reshape") | history, which the project guide keeps out of docstrings |

**4. One error does not name its function**: a width that is too small in `ufv_make_frame_masks` ("padded size nD=2 is too small: ..."). The same message is
known from `ut3_make_masks`. The test asks for the width's name, which is there.

Not determined: whether a frame of no modes is meant to be allowed. `UT3FrameSupercores` with `d = 0` and `shape = ()` is accepted. No test asserts it.

## Results that stand only in the tests

`TestUfvFrameWidths`: the widths are the ranks that a random point `(B, G)` of widths `N, n, r` needs in the four places. `D` spans the rows of `B`,
`(n, N)`: rank `min(n, N)`. The core `G` with `B` under it is `(r, N, r)`. As a matrix from its two bonds to the mode it is an `(r r, n)` matrix times `B`,
of rank `min(r r, n, N)`, the up rank. As a matrix from one bond to the rest its rank is `r`. The test computes these ranks with
`np.linalg.matrix_rank` of random cores, and no point has larger ones. In a few probes outside the tests, `ut3.orthogonal_representations` gave a frame
of these widths.

Everything else is the definition, entry by entry or by counting.

## What the older tests check that these do not

| Older test | Why not here |
|---|---|
| `test_pytree_roundtrip` (frame, tangent), `test_jit_over_frame_keeps_masks_concrete` | Registration with jax, which is not in the table of functions. **These files do not test it for the new classes**: worth a row for each class in the table of functions under jax, with masks made from ranks on jax (`ufv_make_frame_masks`) and the ranks of masks on jax |
| `test_apply_masks_idempotent` | Follows from the definition, which is tested |
| `uniform_structure`, `data`, `frame_stack_shape`, `_coordinate_masks` | The new classes do not have them. The masks over `K` are tested in the backend file |
| `test_stores_are_named_by_side` | Mostly about the converters. That each array and mask has its own name is tested, at four widths that differ |
| `TestRefusals.test_masks_left_out` | A law over all functions, better as one table. Here only the two functions that take masks |
| `TestRefusals.test_what_a_message_names_exists` | That `==` names the comparing function is tested. That the function exists is seen by its own tests |
| `TestRefusals.test_printed_masks` | It asserts the whole printed line. Here each part is asked for, without their order |
| `test_repr_and_data`, by identity (`v.frame is B`) | That the parts are the given ones is compared by their numbers |
| the wording of refusals in `TestTheClassesParseTheirParts` | Wording. The tests ask for the class's name |
| the rest of `TestBasePoint`, `TestTangent`, `TestRefusals`, `test_a_tensor_of_other_mode_sizes_is_refused`, `test_two_tangents_with_other_stacks` | About functions of other families |

Nothing had to be added after reading them.

## The fault script

| Function | Fault | Result |
|---|---|---|
| `frame_apply_masks` | `forget:masks` | red, seen |
| `tangent_apply_masks` | `forget:masks` | red, seen |
| `ufv_coordinate_masks` | `forget:frame_masks` | red, seen |
| `ufv_apply_frame_masks` | `forget:frame_masks` | red, seen |
| `ufv_apply_coordinates_masks` | `forget:masks` | red, seen |
| `ufv_coordinate_masks_over_stack` | `forget:frame_masks` | red, seen |
| `utv_apply_masks` | `forget:frame_masks` | red, seen |
| `ufv_make_frame_masks`, `ufv_frame_widths`, `ufv_coordinate_shapes` | none that the script can plant | |
| `UT3FrameSupercores`: `validate`, `__repr__`, `to_jax`, `to_numpy`, `copy` | none | |
| `_AtFrame` (what the point, the vector and the covector share): `to_jax`, `to_numpy`, `copy`; `_Coordinates.__repr__` | none | |
| `validate` of the point, the vector and the covector; `__repr__` of the point | none | |
| `UT3FrameMasks`: `validate`, `__repr__`, `to_jax`, `to_numpy` | none | |

The script was run again after the revision below, with the same results.

The allowed change `nudge` stayed green for all, or had nothing to change. `junk` had nothing to change anywhere: it knows only a `UT3Supercores` beside its
`UT3Masks`, and not a frame. No line needed a new test.

Since the script plants nothing in most of the methods, sixteen faults were planted by hand in the frontend, one at a time, and all turned the tests red:
`rL` read from the right core; `nU` read from `D`; `rL` and `rR` exchanged in `coordinate_shapes`; `contains_jax` that looks at the frame alone or at the pair
alone; `copy` that shares the frame, or returns a vector for a point; `to_jax` that leaves the frame; `stack_shape` that is the frame's; `K` read from the end
of the stack; a `validate` that checks nothing, in four of the five classes; a left rank read as the last real slot; left and right exchanged in `data`.

## After the check (`frame_objects_check.md`)

Each fault that no test saw was planted again in the test process, and is now seen.

| Fault or mark | Change |
|---|---|
| f06, N1: `shape` held as it was given | `test_mode_sizes_given_otherwise`: a list, and integers of numpy |
| f52, I2, and `left[0]` not compared with `rL` | `test_refuses_a_width_below_a_rank` puts the rank that is too large at each edge in turn, the boundary legs included |
| N2: `None` for the masks without a stack | Both `test_every_slot_real` run without a stack too |
| I1: `to_jax` wrong by 0.05 | The two `test_to_jax_and_to_numpy` of arrays draw numbers of one size |
| H1: `assert_same` in `test_every_slot_real` | The expected arrays are written out there |
| H3: refusals of a frame built in a loop | A list written out, as for vectors |
| T: 21 cases of a frame and a `K` | Five named cases in each file: each of `K` and `C` alone, both, neither, and both of one size |
| `test_repr_while_jax_traces` | Taken out; finding 1 stays |

Not taken:

- S, several claims in a test: `to_jax` and `to_numpy` stay together, as a jax array to convert back is made by the first. The parts of the equality tests
  are together what the class says about equality. That a function leaves its argument alone is read off the same call as its definition.
- W, the format of a `repr`: that a number stands beside its name cannot be asked for without some of the format.
- P, the argument compared in its padding: masking in place would write only there, and the arrays are the caller's.
- H1 elsewhere: what is stored past the mode sizes means nothing, so comparing the arrays there would assert something about padding.
- H2, `coordinate_real_slots` in both files: it belongs in the reference module, which was not to be changed here. See below.
- B, `ufv_frame_widths`: that `ut3.orthogonal_representations` gives these widths is a claim about that function, for its own tests.
- N3, ranks and masks on jax: for the table of functions under jax.

## The guidance page and the reference module

- The reference module has `frame_real_slots`, and nothing like it for the coordinates: `random_tangent` works it out inside. Both files have a helper of
  three lines, `coordinate_real_slots`. A public one in the reference module would serve them and `random_tangent`.
- It has no generator of a point either. Here the coordinates of a random vector without `K` serve as centers, which is enough where the centers need not
  belong to one point.
- `to_jax` gives single precision unless jax is set otherwise, so the small jax tests compare at the reference module's looser tolerance. They assert
  no dtype.
