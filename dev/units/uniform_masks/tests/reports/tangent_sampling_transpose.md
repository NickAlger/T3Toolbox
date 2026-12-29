# `tangent_entries_transpose`, `tangent_apply_transpose`, `tangent_probe_transpose`: report

Files: `tests/uniform/test_tangent_sampling_transpose.py` (32 tests) and `tests/uniform/test_backend_tangent_sampling_transpose.py` (21 tests). Together
about 9 s. They also pass at three other sets of seeds, and in the mode that checks signatures (`T3TOOLBOX_TYPE_TEST_MODE`) with no finding.

Each covector is tested by the identity that defines it, `<J^T c, v> = <c, J v>`, for one random `v` at each frame, with `J v` from `Jp` of the dense
definitions. The files follow those of the transposes in the cores (`test_corewise_transpose.py`). What differs is the frame: the left and the right chain
have different widths, which catches one used for the other, and the frames are not orthonormal.

## Findings about the library

No wrong numbers. The first three are texts, the fourth a limitation.

1. **Refusals that do not name the function called.** A closing vector of a wrong width, a message part of a wrong shape and an index out of range are
   refused as `sampling_variables: ...`. Everything else names `tangent_..._transpose`. A bad `order` has the prefix `ut3.`, which the others lack.
   (Rows 47 and 69 of `findings.md`, now for these functions.)

       ut3.tangent_apply_transpose(frame, ww, c, masks, incoming_left=np.ones(frame.rL + 1))
       ValueError: sampling_variables: incoming_left has shape (6,), where the leg is 5 wide: ...

2. **A closing vector `(r,)` is accepted, and `BoundaryMessage(plain)` of the same shape is refused** ("needs F+W+C and the leg's padded width"). The class
   docstring says that a boundary vector "is the message with a `plain` part alone", which holds only for a vector given for each sample and frame.
   (Beside row 46.)
3. **The backend docstrings** define the three functions as twins of the ragged ones, with "the flip of `c`" and `JtJp_seed`, and do not state
   `<J^T c, v> = <c, J v>`. The frontend's do. (As row 69.)

4. **A limitation that is not written down: a `probe` message at one end and an open leg at the other.** The values at the outer modes have the open leg as an
   axis, so `c` has it there too, and the `tilde` part that the outer modes send depends on it. The message has no place for that axis: with it, the
   part is refused; without it, it is taken as the same for every slot of the leg. So the covector of the end piece of a chain with an open leg cannot be had
   from one call of `utv_probe_transpose` or `tangent_probe_transpose`, unless `c` is zero at the modes outside the piece.
   `docs/boundary_legs.md`, "Pieces that exchange messages", does not say so. `entries` and `apply` need no `tilde` part, and work (tested).

       f, ww, c = <a frame of plain supercores, rL = 2, rR = 5>, r((3, 6, 4)), r((3, 6, 2, 4))        # r draws normal numbers; 6 samples, the left leg open
       utv_probe_transpose(f, ww, c, incoming_left='open', incoming_right=BoundaryMessage(r((6, 5)), tilde=r((6, 2, 5))))
       ValueError: sampling_variables: incoming_right.tilde has shape (6, 2, 5), where this call needs (6, 5): F+W+C and the leg's padded width

## Results that stand only in the tests

- **One `v` is enough.** `<g, v> - <c, J v>` is linear in `v`. If it is not zero as a function of `v`, it vanishes only on a hyperplane, which a normal draw
  hits with probability zero.
- **A piece cut out of a chain** (`cut_out`). Let `v` be zero at the other modes. Then every term of the tensor of `v` has down and left cores to the left of
  the piece, and down and right cores to its right. For `entries` and `apply` the outer sides enter `<c, J v>` as fixed vectors at the cuts: the
  `plain` parts, `mu` in the left basis and `nu` in the right. For `probe` the value at an outer mode has that mode open, and pairing it with `c` puts `c` in
  place of the vector there: the sum over the outer modes of one side is its `tilde` part. No term has `c` twice, so none has a `tilde` part on both
  sides. The messages come from `mu`, `nu`, `mu_tilde` and `nu_tilde` of the dense definitions.

## The older tests

Read after writing. Nothing was added because of them. Left out:

| Older test | Left out | Why |
|---|---|---|
| `TestUT3TangentTranspose`, `...Derivatives` | `sum_over_samples=True` is the sum of the result of `False` over `W` | both are tested against the definition |
| `TestUT3TangentTranspose.test_transpose_masks_are_gauge`, `TestTransposesOnTheRealSlots` (a) | the masks of the result | the new functions return none: the covector is read through the frame's |
| `TestUT3TangentTransposeDerivatives.test_entries_transpose_adjoint` | jets of `entries` | the functions take no `order` |
| `TestTransposesOnTheRealSlots` (b), (c) | equality with the ragged function; equal bits with and without junk; the control with masking patched out | the layers are defined separately; every input here has junk in its padding, and the answer comes from the real slots |
| `TestTransposes.test_the_blocks_per_sample` | each sample against a call with that sample alone | `test_each_sample` and the open-leg tests compare each sample with the definition |
| `TestAcrossACut` | values and the forward tangent across a cut; messages made by the engine (`outgoing_left`, `outgoing_right`) | other families. Here the messages come from the dense definitions |

In `tests/test_ut3.py`, `TestSampling.test_transposes_at_a_frame` and `test_jets_and_open_legs_of_a_tangent` take `J v` from the library's own forward
function. The second also asserts zeros at the slots of an open leg that are not real, which is a promise about padding (as row 1).

## The fault script

`compiled` is the one argument that no test notices, for all six functions: it is an option for jax, and changes nothing on numpy. The brief asks to leave
it at its default. `junk` had nothing to change: the script fills the padding of a returned T3, not of a covector. The tests pair with a `v` that is zero
at the slots that are not real, so they do not see what the covector holds there.

```
target: t3toolbox.uniform.tangent_sampling.tangent_entries_transpose
tests:  tests/uniform/test_tangent_sampling_transpose.py -k Entries
  unchanged                            green    3.0 s
  forget:masks                         red      6.9 s   wanted red    seen
  ignore:sum_over_samples              red      4.0 s   wanted red    seen
  force:sum_over_samples=False         red      5.3 s   wanted red    seen
  ignore:incoming_left                 red      6.3 s   wanted red    seen
  ignore:incoming_right                red      5.8 s   wanted red    seen
  ignore:compiled                      green    2.6 s   wanted red    NOT SEEN (it changed an argument in 0 calls)
  force:compiled=False                 green    2.9 s   wanted red    NOT SEEN (it changed an argument in 81 calls)
  nudge                                green    2.8 s   wanted green  ok
  junk                                 green    2.7 s   wanted green  nothing to change
target: t3toolbox.uniform.tangent_sampling.tangent_apply_transpose
tests:  tests/uniform/test_tangent_sampling_transpose.py -k Apply
  unchanged                            green    3.3 s
  forget:masks                         red      8.3 s   wanted red    seen
  ignore:order                         red      6.4 s   wanted red    seen
  ignore:sum_over_samples              red      4.6 s   wanted red    seen
  force:sum_over_samples=False         red      5.7 s   wanted red    seen
  ignore:incoming_left                 red      6.8 s   wanted red    seen
  ignore:incoming_right                red      6.8 s   wanted red    seen
  ignore:compiled                      green    3.2 s   wanted red    NOT SEEN (it changed an argument in 0 calls)
  force:compiled=False                 green    3.2 s   wanted red    NOT SEEN (it changed an argument in 87 calls)
  nudge                                green    3.1 s   wanted green  ok
  junk                                 green    3.1 s   wanted green  nothing to change
target: t3toolbox.uniform.tangent_sampling.tangent_probe_transpose
tests:  tests/uniform/test_tangent_sampling_transpose.py -k Probe
  unchanged                            green    4.0 s
  forget:masks                         red      8.7 s   wanted red    seen
  ignore:order                         red      7.2 s   wanted red    seen
  ignore:sum_over_samples              red      5.3 s   wanted red    seen
  force:sum_over_samples=False         red      6.5 s   wanted red    seen
  ignore:incoming_left                 red      6.8 s   wanted red    seen
  ignore:incoming_right                red      6.0 s   wanted red    seen
  ignore:compiled                      green    3.4 s   wanted red    NOT SEEN (it changed an argument in 0 calls)
  force:compiled=False                 green    3.5 s   wanted red    NOT SEEN (it changed an argument in 90 calls)
  nudge                                green    3.4 s   wanted green  ok
  junk                                 green    3.6 s   wanted green  nothing to change

target: t3toolbox.backend.sampling.utv_sampling.utv_entries_transpose
tests:  tests/uniform/test_backend_tangent_sampling_transpose.py -k Entries
  unchanged                            green    2.9 s
  ignore:sum_over_samples              red      3.8 s   wanted red    seen
  force:sum_over_samples=False         red      5.1 s   wanted red    seen
  ignore:incoming_left                 red      4.4 s   wanted red    seen
  ignore:incoming_right                red      4.9 s   wanted red    seen
  ignore:compiled                      green    2.5 s   wanted red    NOT SEEN (it changed an argument in 0 calls)
  force:compiled=False                 green    2.8 s   wanted red    NOT SEEN (it changed an argument in 96 calls)
  nudge                                green    2.8 s   wanted green  ok
  junk                                 green    2.8 s   wanted green  nothing to change
target: t3toolbox.backend.sampling.utv_sampling.utv_apply_transpose
tests:  tests/uniform/test_backend_tangent_sampling_transpose.py -k Apply
  unchanged                            green    3.6 s
  ignore:order                         red      5.6 s   wanted red    seen
  ignore:sum_over_samples              red      4.5 s   wanted red    seen
  force:sum_over_samples=False         red      6.8 s   wanted red    seen
  ignore:incoming_left                 red      5.4 s   wanted red    seen
  ignore:incoming_right                red      5.6 s   wanted red    seen
  ignore:compiled                      green    3.0 s   wanted red    NOT SEEN (it changed an argument in 0 calls)
  force:compiled=False                 green    2.9 s   wanted red    NOT SEEN (it changed an argument in 106 calls)
  nudge                                green    3.0 s   wanted green  ok
  junk                                 green    2.9 s   wanted green  nothing to change
target: t3toolbox.backend.sampling.utv_sampling.utv_probe_transpose
tests:  tests/uniform/test_backend_tangent_sampling_transpose.py -k Probe
  unchanged                            green    4.0 s
  ignore:order                         red      6.3 s   wanted red    seen
  ignore:sum_over_samples              red      5.0 s   wanted red    seen
  force:sum_over_samples=False         red      7.6 s   wanted red    seen
  ignore:incoming_left                 red      6.9 s   wanted red    seen
  ignore:incoming_right                red      7.3 s   wanted red    seen
  ignore:compiled                      green    4.1 s   wanted red    NOT SEEN (it changed an argument in 0 calls)
  force:compiled=False                 green    3.9 s   wanted red    NOT SEEN (it changed an argument in 112 calls)
  nudge                                green    4.3 s   wanted green  ok
  junk                                 green    4.1 s   wanted green  nothing to change
```

## The guidance page, the reference module, the brief

- **`random_frame` of the reference module** says "boundary legs wider than one". By default it draws the rank of each leg from 1 up, so some are of size 1
  (both, one time in twenty, at the default widths). The frontend file gives `legs=(2, 3)` through a small `random_frame` of its own. `random_t3` has that
  default already.
- The same small function draws masks with given ranks for the edges of `D, U, L, R`. Other files on frames may want it too: it could go in the reference
  module as an argument `ranks=`.
- The helpers of the corewise transposes and of these (`pair_with_derivative`, and `cut_in_three` there, `cut_out` here) are nearly the same text, four times. I kept each file
  readable alone; sharing them is possible.
- The heading of the brief names "`tangent_entries_`, `tangent_apply_`" without `transpose`. The table is clear.

## After the check

The table of the fault script above is from the revised tests. `g01`, `g02`, `b17` and `f09` were planted again, as I read them from the check: both files now
see all four.

| Item | What changed |
|---|---|
| `g01`, `g02`, N1, N2: messages at one end, and a piece of one mode | `cut_in_three` became `cut_out`, which cuts any piece out of a chain of four modes. `test_messages` runs four: two modes inside, one mode inside, the left end, the right end. At an end piece the other leg is open for `entries` and `apply`, and closed with a vector for `probe` (finding 4) |
| `b17`, N3: closing vectors with the samples kept | the tests of the legs run with both values of `sum_over_samples`, in both files. The backend's `test_each_sample` lost its open legs, which are covered there |
| `f09`, N4: an index below `-N` | a row in the backend's refusals |
| N5: a point for its frame, the masks of a T3 | a small test for each frontend function. A tangent and a T3 in place of the frame are the same check of the class, and are left out |
| F1: `g.frame is frame` | the four supercores are compared at the real slots |
| I1: `c` with a leg that is closed | the row is gone: such a `c` can be a `c` with a stack `K` |
| H1, H3: `pair_with_derivative` | the reshape to `f, w, k, e` is gone, and a comment says that `K` is on `c` and not on `J v` |

Not taken:

- **S1, the refusals in one method.** It is one claim, that what does not fit is refused by name. The `subTest` label says which row failed, and the files of
  the neighbouring families are laid out so.
- **H2, H4, the helper that cuts the chain.** It stays, and is longer by the end pieces. The messages have to come from the dense definitions, and this is the only
  test in which a `tilde` part is not zero.
- **P1, the tolerance is relative to the largest value in the stack.** The elements are drawn at one size, so a mistake in one of them is far above it.
