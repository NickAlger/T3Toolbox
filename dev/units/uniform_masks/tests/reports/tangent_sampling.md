# Sampling a tangent: `tangent_entries`, `tangent_apply`, `tangent_probe`

Tests: `tests/uniform/test_tangent_sampling.py` (28) and `tests/uniform/test_backend_tangent_sampling.py` (18). About 11 s together, start-up included.
They passed at other seeds (three since the revision), and the signature check (`T3TOOLBOX_TYPE_TEST_MODE`) has no findings on them.

## What is claimed

The value is the sampling function `S` of the tensor of `v`, the sum of the `2 d` chains with a coordinate at one mode. The expected value is `Jp` of the
dense definitions at the real blocks, for each sample, vector and frame. The frames are not orthonormal and the coordinates not gauged.

Where the legs are closed by messages, a vector of three or four modes is cut in three, and the middle piece, given what the outer two send, has the value
of the whole. That `J v` is also the derivative of `S(x)` along `v` is not tested here: it is a statement about the tensor of `v`, and not about sampling.

## Stands only in these tests

The cut of a tangent tensor, in the docstring of both files. With `X`, `M`, `Y` the pieces as matrices over the two cut bonds, a prime for the tensor of the
piece of `v`, and a subscript for the chain a piece is made of:

    v  =  X' M_R Y_R  +  X_L M' Y_R  +  X_L M_L Y'

Proof: sort the `2 d` chains by the piece that holds the coordinate. Every core before it is an `L`, every core after it an `R`. Two consequences are used:

- the `plain` part of the left message is over a bond of the left chain (`rL` slots) and its `dot` part over one of the right chain (`rR` slots); on the right
  it is the other way round;
- a `dot` part alone on the left gives `S` of the T3 `(D, R)` closed by it, and one alone on the right gives `S` of the T3 `(D, L)`: the coordinates do not enter.

## Findings about the library

No wrong number, and nothing accepted that should be refused among what was tried.

1. **The width of the `dot` part is not said where a caller looks.** The signatures give a leg as `rL` (left) or `rR` (right), and list a `BoundaryMessage`
   beside it with "reads of a message: plain, dot". The `dot` part has the *other* width, as above. The docstrings of `tangent_*` and `utv_*` do not say so. It is
   in a comment on the field of `BoundaryMessage` and in `docs/sampling_variables.md`. The refusal gives the right shape and not the reason:

       # rL = 5, rR = 6, W = (4,), K = (3,), C = (2,)
       ut3.tangent_apply(v, ww, masks, incoming_left=BoundaryMessage(np.ones((4, 2, 5)), dot=np.ones((4, 3, 2, 5))))
       # ValueError: sampling_variables: incoming_left.dot has shape (4, 3, 2, 5), where this call needs (4, 3, 2, 6): F+W+K+C and the leg's padded width

   "The leg's padded width" is 5 for a reader of the signature. Where `rL = rR` nothing is refused, and a `dot` part written in the wrong basis is read as if it
   were right; no check can see that, so the docstring is the place for it.

2. **A promise about padding in the docs.** `docs/boundary_legs.md`, "The uniform layer", says that sampling with an open leg is zero at a slot that is not
   real, in a table and again below it. This is finding 1 of `findings.md` (`to_dense`) in another place. The tests here read real slots only.

3. **The docstrings of the backend functions do not say what they compute.** `utv_apply` is "the uniform twin of `tv_apply` (the bare `J`, no gauge projector):
   one call of the engine on the frame wanting `Jp`". The frontend's say it: the tensor of `v`, contracted. The module docstring still speaks of `UT3Tangent`
   and of a frame with masks as one tuple `(down, up, left, right, shape, masks)`, the old bundled form.

4. **Refusals name different functions**, as in the family of the corewise derivatives: `tangent_probe: ...` for most, `sampling_variables: ...` for the width
   of a boundary vector, a message or the range of an index, and `ut3.tangent_probe: ...` for a bad order. The tests ask only that the argument is named.

## The older tests

| Older test | Here |
|---|---|
| `test_uniform_probing.py::TestUT3TangentForward` | covered by `test_definition`: no stack, `K`, `C`, both, and one sample; ranks vary over `C` in every test with a stack. Its expected values are the ragged layer's |
| `test_uniform_probing.py::TestUT3TangentForwardDerivatives` | covered by `test_jets`. Left out: that coefficient 0 is the plain value, which follows from the definition at both; and jets for `entries`, which has none now |
| `test_sampling_uniform.py::TestEquivalence` | the engine against the ragged engine, over all its variables. What concerns `Jp` (two axes in each stack, two jet variables, junk in every padded slot) is covered |
| `test_sampling_boundary.py::TestValues` | one method is about tangents. Covered: each way to close or open a leg, and frames whose two chains differ in rank at an end bond, which every random frame here has. The others are about a T3 and outgoing messages |
| `test_ut3.py::TestSampling` | `test_values_of_a_tangent` is covered. Its second half, `masks=None` on a vector with zero padding, is replaced by `masks=None` where every slot is real. From `test_jets_and_open_legs_of_a_tangent`, left out: zeros at the slots of an open leg that are not real (finding 2), and agreement with the ragged layer |

Nothing had to be added after reading them.

## The fault script

Every `ignore` and `forget` of the masks, the order and the two legs is seen. `compiled` is not, in either form: it has no effect on numpy arrays, and the
brief leaves it at its default. `junk` has nothing to change: the script fills the padding of a returned T3, and these return arrays or a `PackedVectors`.

```
target: t3toolbox.uniform.tangent_sampling.tangent_entries
tests:  tests/uniform/test_tangent_sampling.py -k TangentEntries
  unchanged                            green    3.5 s
  forget:masks                         red      4.8 s   wanted red    seen
  ignore:incoming_left                 red      4.1 s   wanted red    seen
  ignore:incoming_right                red      3.9 s   wanted red    seen
  ignore:compiled                      green    3.2 s   wanted red    NOT SEEN (it changed an argument in 0 calls)
  force:compiled=False                 green    3.1 s   wanted red    NOT SEEN (it changed an argument in 66 calls)
  nudge                                green    3.1 s   wanted green  ok
  junk                                 green    3.0 s   wanted green  nothing to change
target: t3toolbox.backend.sampling.utv_sampling.utv_entries
tests:  tests/uniform/test_backend_tangent_sampling.py -k UtvEntries
  unchanged                            green    3.5 s
  ignore:incoming_left                 red      4.2 s   wanted red    seen
  ignore:incoming_right                red      4.3 s   wanted red    seen
  ignore:compiled                      green    3.3 s   wanted red    NOT SEEN (it changed an argument in 0 calls)
  force:compiled=False                 green    3.4 s   wanted red    NOT SEEN (it changed an argument in 77 calls)
  nudge                                green    3.3 s   wanted green  ok
  junk                                 green    3.3 s   wanted green  nothing to change
target: t3toolbox.uniform.tangent_sampling.tangent_apply
tests:  tests/uniform/test_tangent_sampling.py -k TangentApply
  unchanged                            green    3.8 s
  forget:masks                         red      5.1 s   wanted red    seen
  ignore:order                         red      5.1 s   wanted red    seen
  ignore:incoming_left                 red      4.7 s   wanted red    seen
  ignore:incoming_right                red      4.2 s   wanted red    seen
  ignore:compiled                      green    3.7 s   wanted red    NOT SEEN (it changed an argument in 0 calls)
  force:compiled=False                 green    3.7 s   wanted red    NOT SEEN (it changed an argument in 72 calls)
  nudge                                green    3.5 s   wanted green  ok
  junk                                 green    3.6 s   wanted green  nothing to change
target: t3toolbox.backend.sampling.utv_sampling.utv_apply
tests:  tests/uniform/test_backend_tangent_sampling.py -k UtvApply
  unchanged                            green    4.2 s
  ignore:order                         red      7.5 s   wanted red    seen
  ignore:incoming_left                 red      4.7 s   wanted red    seen
  ignore:incoming_right                red      4.7 s   wanted red    seen
  ignore:compiled                      green    4.3 s   wanted red    NOT SEEN (it changed an argument in 0 calls)
  force:compiled=False                 green    4.0 s   wanted red    NOT SEEN (it changed an argument in 81 calls)
  nudge                                green    4.2 s   wanted green  ok
  junk                                 green    3.9 s   wanted green  nothing to change
target: t3toolbox.uniform.tangent_sampling.tangent_probe
tests:  tests/uniform/test_tangent_sampling.py -k TangentProbe
  unchanged                            green    4.3 s
  forget:masks                         red      5.0 s   wanted red    seen
  ignore:order                         red      5.2 s   wanted red    seen
  ignore:incoming_left                 red      4.5 s   wanted red    seen
  ignore:incoming_right                red      4.6 s   wanted red    seen
  ignore:compiled                      green    3.9 s   wanted red    NOT SEEN (it changed an argument in 0 calls)
  force:compiled=False                 green    3.9 s   wanted red    NOT SEEN (it changed an argument in 71 calls)
  nudge                                green    4.2 s   wanted green  ok
  junk                                 green    4.3 s   wanted green  nothing to change
target: t3toolbox.backend.sampling.utv_sampling.utv_probe
tests:  tests/uniform/test_backend_tangent_sampling.py -k UtvProbe
  unchanged                            green    5.0 s
  ignore:order                         red      8.2 s   wanted red    seen
  ignore:incoming_left                 red      5.4 s   wanted red    seen
  ignore:incoming_right                red      5.3 s   wanted red    seen
  ignore:compiled                      green    4.6 s   wanted red    NOT SEEN (it changed an argument in 0 calls)
  force:compiled=False                 green    4.7 s   wanted red    NOT SEEN (it changed an argument in 81 calls)
  nudge                                green    4.9 s   wanted green  ok
  junk                                 green    4.9 s   wanted green  nothing to change
```

## The guidance and the reference

- The guidance page was clear, and nothing in it was in the way.
- `random_frame` needs `masks=` for a rank of zero or a rank above a mode size, since it takes no ranks as `random_t3` does (`tucker_ranks`, `tt_ranks`). The
  helper `vector_of_ranks` does it in two lines.
- What `masks=None` stands for has to be written out for `frame_blocks`, which wants masks; `real_blocks` takes `None`. Here it is `every_slot_real`.
- `at`, `plain_sample` and the wrapper of the dense definitions stand in this family too, as in the corewise ones. The transposes at a frame will want them.

## After the check

The check is `tangent_sampling_check.md`. The tables above are of the revised tests. All 24 faults it planted blind were already seen. Changed:

- **An index with some coordinates negative** (`g03`, c2). Every coordinate was negative; now half are, in both files.
- **An index out of range** (`g01`, c3). One too large and one too small in each mode, in both files. The frontend stores the modes 8 wide there, so that every
  one of these is inside the stored width.
- **The mode sizes of `ww`** (`g02`, c3). Each mode in turn.
- **A leg of rank 0** (c1). It is two cases, one for each leg, so that one of the two frames has a tensor that is not zero.
- **A message without its jet axes**. A refusal for each leg, in `apply` and `probe` of both files.
- **A direction met by more than two jet coefficients** (the thin spot at `e07`). The case with fewer coefficients than returned now has three, at order 3.
- **The docstrings of the refusals** (a) in the frontend say what is asked of the index, of `ww` and of the order.

I planted `g01`, `g02`, `g03` and a function that returns zero for the whole stack where one frame's tensor is zero (c1, on `tangent_apply`). Each is seen
now, by the test meant for it; `g01` and `g03` in both files.

Not taken:

- **`test_ranks` split in two** (a). The check is one and the same line, and the names of the cases say which failed.
- **The refusals split** (a). One kind of claim, with a name for each case.
- **A simpler `cut_in_three`** (e). A message with jets is a polynomial, which the dense definitions do not take as a closing vector, so the expected value needs
  the cut or a product of polynomials written out, which is no shorter.
- **A part that is not read passes without effect**. It is what `BoundaryMessage` says of every sampling function, so if it is tested, it is one table for all of
  them and not a test in each family.
