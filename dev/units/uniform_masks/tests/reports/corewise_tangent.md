# The derivative of sampling in the cores: `entries_`, `apply_`, `probe_corewise_tangent`

Tests: `tests/uniform/test_corewise_tangent.py` (25) and `tests/uniform/test_backend_corewise_tangent.py` (18). About 12 s together.
They passed at six other seeds, and the signature check (`T3TOOLBOX_TYPE_TEST_MODE`) has no findings on them.

## What is claimed

`J v` is the sum of the `2 d` values of the sampling function with one core replaced by its direction. The expected value is `Jp` of the dense
definitions at the real blocks, for each sample, vector and point. Where the legs are closed by messages, a chain of four modes is cut in three, and the
middle piece, given the value and the derivative of the outer two, has the derivative of the whole.

No bound or identity stands only in these tests. The one statement beyond the definition is the product rule for a message: a `dot` part `da` adds `S`
closed by `da`, since `S` is linear in what closes a leg.

## Findings about the library

No wrong number, and no signature that disagrees with what the functions do. Small things:

1. **Refusals name different functions.** Most misfits of an argument are refused as `probe_corewise_tangent: ...`. A boundary vector of the wrong width,
   a part of a message, and an index out of range are refused as `sampling_variables: ...`, a function the caller did not call. A bad order is refused as
   `ut3.probe_corewise_tangent: ...`, with a prefix the others lack. The tests ask only that the argument is named.

       ut3.apply_corewise_tangent(x, ww, v, masks, incoming_left=np.ones(x.r - 1))
       # ValueError: sampling_variables: incoming_left has shape (4,), where the leg is 5 wide: ...

2. **The backend docstrings define the functions by the ragged layer** ("the uniform twin of `t3_apply_corewise_tangent`, `J x_dot` along
   `core_directions`"), and do not say what `J` is the derivative of. The frontend's do.

## The older tests

| Older test | Here |
|---|---|
| `test_ut3.py::TestSampling::test_derivatives` | covered by `test_definition`, which adds rank zero, one mode, and a T3 with wide legs |
| `test_packed_frontend.py::TestEveryUniformMethod` | the cases are covered. Not taken over: zero padding in a probe (`padding_is_zero`), and agreement with the ragged layer |
| `test_frontend_sampling.py::TestTheChecks` | covered by the refusals; "too few axes for the jet shape" was added from it. Left out: that `entries` has no `order` parameter (a signature, not a claim), and other wrong classes as `v`, which one check refuses together with the two tried |
| `test_sampling_uniform.py::TestEquivalence` | tests the engine against the ragged engine, over all its variables. The cases that concern `Jp` (both stacks, jets in two variables, ranks that vary) are covered |
| `test_uniform_probing.py::TestUniformT3PlainDerivatives` | is about jets of the plain sampling functions and not about these: nothing to take over |

## The fault script

Every `ignore` and `forget` of masks, order and the two legs is seen. `compiled` is not, in either form: it has no effect on numpy arrays, and
the brief leaves it at its default. `junk` has nothing to change: the script fills the padding of a returned T3, and these return arrays or a `PackedVectors`.

```
target: t3toolbox.uniform.corewise_vectors.entries_corewise_tangent
tests:  tests/uniform/test_corewise_tangent.py -k EntriesCorewiseTangent
  unchanged                            green    3.7 s
  forget:masks                         red      4.9 s   wanted red    seen
  ignore:incoming_left                 red      4.6 s   wanted red    seen
  ignore:incoming_right                red      4.3 s   wanted red    seen
  ignore:compiled                      green    3.6 s   wanted red    NOT SEEN (it changed an argument in 0 calls)
  force:compiled=False                 green    3.5 s   wanted red    NOT SEEN (it changed an argument in 62 calls)
  nudge                                green    3.4 s   wanted green  ok
  junk                                 green    3.4 s   wanted green  nothing to change
target: t3toolbox.backend.sampling.ut3_sampling.ut3_entries_corewise_tangent
tests:  tests/uniform/test_backend_corewise_tangent.py -k Ut3EntriesCorewiseTangent
  unchanged                            green    3.9 s
  ignore:incoming_left                 red      4.8 s   wanted red    seen
  ignore:incoming_right                red      4.7 s   wanted red    seen
  ignore:compiled                      green    3.7 s   wanted red    NOT SEEN (it changed an argument in 0 calls)
  force:compiled=False                 green    3.8 s   wanted red    NOT SEEN (it changed an argument in 65 calls)
  nudge                                green    3.5 s   wanted green  ok
  junk                                 green    3.7 s   wanted green  nothing to change
target: t3toolbox.uniform.corewise_vectors.apply_corewise_tangent
tests:  tests/uniform/test_corewise_tangent.py -k ApplyCorewiseTangent
  unchanged                            green    4.7 s
  forget:masks                         red      5.6 s   wanted red    seen
  ignore:order                         red      5.3 s   wanted red    seen
  ignore:incoming_left                 red      5.0 s   wanted red    seen
  ignore:incoming_right                red      5.0 s   wanted red    seen
  ignore:compiled                      green    4.3 s   wanted red    NOT SEEN (it changed an argument in 0 calls)
  force:compiled=False                 green    4.0 s   wanted red    NOT SEEN (it changed an argument in 68 calls)
  nudge                                green    4.6 s   wanted green  ok
  junk                                 green    4.0 s   wanted green  nothing to change
target: t3toolbox.backend.sampling.ut3_sampling.ut3_apply_corewise_tangent
tests:  tests/uniform/test_backend_corewise_tangent.py -k Ut3ApplyCorewiseTangent
  unchanged                            green    4.6 s
  ignore:order                         red      7.5 s   wanted red    seen
  ignore:incoming_left                 red      5.2 s   wanted red    seen
  ignore:incoming_right                red      5.2 s   wanted red    seen
  ignore:compiled                      green    4.2 s   wanted red    NOT SEEN (it changed an argument in 0 calls)
  force:compiled=False                 green    4.6 s   wanted red    NOT SEEN (it changed an argument in 71 calls)
  nudge                                green    4.3 s   wanted green  ok
  junk                                 green    4.5 s   wanted green  nothing to change
target: t3toolbox.uniform.corewise_vectors.probe_corewise_tangent
tests:  tests/uniform/test_corewise_tangent.py -k ProbeCorewiseTangent
  unchanged                            green    4.8 s
  forget:masks                         red      6.0 s   wanted red    seen
  ignore:order                         red      5.9 s   wanted red    seen
  ignore:incoming_left                 red      5.6 s   wanted red    seen
  ignore:incoming_right                red      5.3 s   wanted red    seen
  ignore:compiled                      green    4.6 s   wanted red    NOT SEEN (it changed an argument in 0 calls)
  force:compiled=False                 green    5.2 s   wanted red    NOT SEEN (it changed an argument in 67 calls)
  nudge                                green    4.7 s   wanted green  ok
  junk                                 green    4.5 s   wanted green  nothing to change
target: t3toolbox.backend.sampling.ut3_sampling.ut3_probe_corewise_tangent
tests:  tests/uniform/test_backend_corewise_tangent.py -k Ut3ProbeCorewiseTangent
  unchanged                            green    5.3 s
  ignore:order                         red      8.0 s   wanted red    seen
  ignore:incoming_left                 red      5.9 s   wanted red    seen
  ignore:incoming_right                red      6.0 s   wanted red    seen
  ignore:compiled                      green    5.2 s   wanted red    NOT SEEN (it changed an argument in 0 calls)
  force:compiled=False                 green    5.0 s   wanted red    NOT SEEN (it changed an argument in 71 calls)
  nudge                                green    5.2 s   wanted green  ok
  junk                                 green    5.6 s   wanted green  nothing to change
```

## The guidance and the reference

- `sampling_definitions.Jp` at a corewise point takes the direction as `coordinates`, and not as `core_directions`, though the module's docstring calls the
  latter the raw form of a direction at the base point. The example in the docstring of `Jp` shows it; the text does not say it.
- `at` and the wrapper that feeds the real blocks to the dense definitions now stand in several test files (`test_apply_probe.py` and these, and the
  transposes and Hessians will want them). They may belong in `tests/_uniform_reference.py`.

## After the check

The check is `corewise_tangent_check.md`. The tables above are of the revised tests. Changed:

- **An index too small** (`f06`, `f07`, G1, C). Two rows, one too large and one too small, in the last of four samples. In the frontend they are in the
  smallest mode, past the mode and inside the stored width, whatever width is drawn.
- **Messages at a chain of one mode** (`g2`, G2). The chain is now also cut with one mode between the ends.
- **A plain part alone, with jets** (`g3`, G3). The chain is also cut with ends that do not move, which send a plain part alone. This takes the place of the
  half of `test_a_message_with_one_part` that said a plain part is a vector. The other half is `test_a_message_without_a_plain_part`: one claim each (A).
- **Which argument is named** (B). Where two arguments disagree, or two parts of one were changed, either may be named.
- **"The same at every s"** (E) is now "constant in the jet variables".
- **The chain cut in three** (D, H). The module docstrings give the product rule for `X M Y`. `cut_in_three` no longer sends the `tilde` part, a claim made only
  in a comment; so nothing here checks now that the part is not read.

I planted `f06`, `f07`, `g2` (on each side) and `g3` again, as I read them from the check, in a copy of the library: both files see each of them.

Not taken:

- **H, a simpler `cut_in_three`.** It got clearer names and not fewer lines. A message with jets is a polynomial in the jet variables, which the dense definitions
  do not take as a closing vector, so its expected value needs either the cut or a product of polynomials written out here, which is no shorter.
- **`masks=None` with a stack.** The check found no plausible fault that it would show, and nor did I.
- **A dot part alone, with jets.** The Taylor coefficients of the dot part are in the cut chain; what is particular to a missing plain part, that it is zero,
  does not depend on them.
