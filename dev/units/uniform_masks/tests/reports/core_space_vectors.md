# Vectors and covectors of the core space: report

Tests: `tests/uniform/test_core_space_vectors.py` (36) and `tests/uniform/test_backend_core_space_vectors.py` (4). Two of the 40 are expected failures, findings A and B.
Together they take 4 to 7 s.

## Findings

In the examples `x, masks` is a T3, `v` a vector there with entries of size about 1, and `g` a covector.

**A. `coordinate_norm` is `inf` or 0 where the square of the norm is not representable.** Expected failure `TestCoordinateNorm.test_very_large_and_very_small`.

    ut3.coordinate_norm(1e200 * v, masks)     # inf;  |v| * 1e200 is about 8e200
    ut3.coordinate_norm(1e-200 * v, masks)    # 0.0

It takes the root of `coordinate_dot(v, v)`. The norm of a tangent vector of the manifold has the right algorithm already: `tangent_vectors.py` calls
`utv_operations._utv_corewise_norm`, which takes the same arguments as the dot used here.

**B. `corewise_allclose` then calls different vectors close.** It has the same cause, and is worse, since the answer is wrong without a sign of it. Expected failure
`TestCorewiseAllclose.test_very_large_and_very_small`.

    ut3.corewise_allclose(1e-200 * v, 2e-200 * v, masks)    # True: 0 <= 0
    ut3.corewise_allclose(1e200 * v, 2e200 * v, masks)      # True: inf <= inf

**C. `x + v` gives advice for another mistake.** `v + x` names `ut3.COREWISE.retract`. `x + v`, the order one writes, raises `TypeError` too, but its message is about the sum
of two T3s and names `direct_sum`. The old bundled classes named the retraction in both orders. The message is `UT3Supercores`', so it is not tested here.

**D. `utv_corewise_inner` does not check `n_stack`.** Above the number of stack axes it sums too few axes. Usually numpy then fails to broadcast; where `nU = rL` it returns
an array with a core axis in it: at a stack `(2,)` with `nU = rL = 5`, `n_stack=2` gives shape `(2, 5)`. The signature says only `int`. Not tested.

**E. Small.**

- The docstring of `utv_corewise_inner` says that `UT3Tangent.coordinate_dot` "delegates here", which is about the old class, and describes `K + C` and an optimizer's use where the
  signature says any stack `S`.
- An array with axes is refused by `v * s` with `TypeError` and by `v / s` with `ValueError`. The tests accept either.
- `v / s` multiplies by `1 / s`, as its docstring says, so it is `inf` where `1 / s` overflows (`s = 1e-310`), although the quotient may be representable.

## Results that stand only in the tests

None. Every expected value is a dot product or a norm of the row of real entries, or an exact selection of slots.

## What the older tests check that these do not

| Older check | Why not here |
|---|---|
| the ragged classes, `to_vector` and `from_vector`, `riesz`, `retract`, `inner`, `pushforward`, sampling, conversions, save and load | functions of other families |
| two layers mixed in one call | the refusal by class is tested with the other uniform class and with a point; a ragged object is one more class |
| masks carried by a vector: a sum of two with other masks refused, masks over more of the stack | the new classes hold no masks |
| `x + v` names the retraction | it does not: finding C |
| exact equality of numbers, zeros in the padding of `zeros` | the guidance page: neither bits nor padding |

Added after reading them: `v + x` names the retraction, a point as a factor, ragged cores and a single array as coordinates, `zeros` at what is not a point.

## The fault script

Every fault was seen, and no allowed change turned a test red.

- "nothing to change" for `junk`: the script puts junk only into a `UT3Supercores` that stands before its masks, and these functions return none. By hand, with junk past the mode
  sizes in what every method returns (`copy`, `zeros`, `stack`, `unstack`, `to_numpy`, the arithmetic), the tests stay green. Junk at rank slots was not tried.
- "nothing to change" for `nudge`: the function returns booleans, text, nothing, or arrays of jax.
- The methods sit on the private base class of the two, so the script is given `_CorewiseCoordinates.<method>`. `__rmul__` is `__mul__`.

Each file also passes at five other seeds. The signature check (`T3TOOLBOX_TYPE_TEST_MODE`) of the two files has no findings. The table is that of the revised tests.

```
target: t3toolbox.uniform.corewise_vectors.corewise_apply_masks
tests:  tests/uniform/test_core_space_vectors.py
  unchanged                            green    4.9 s
  forget:masks                         red      7.9 s   wanted red    seen
  nudge                                green    7.4 s   wanted green  ok
  junk                                 green    7.3 s   wanted green  nothing to change
target: t3toolbox.uniform.corewise_vectors.coordinate_dot
tests:  tests/uniform/test_core_space_vectors.py
  unchanged                            green    4.8 s
  forget:masks                         red      8.0 s   wanted red    seen
  nudge                                green    7.4 s   wanted green  ok
  junk                                 green    7.5 s   wanted green  nothing to change
target: t3toolbox.uniform.corewise_vectors.coordinate_norm
tests:  tests/uniform/test_core_space_vectors.py
  unchanged                            green    5.0 s
  forget:masks                         red      8.3 s   wanted red    seen
  nudge                                green    7.6 s   wanted green  ok
  junk                                 green    7.5 s   wanted green  nothing to change
target: t3toolbox.uniform.corewise_vectors.pair
tests:  tests/uniform/test_core_space_vectors.py
  unchanged                            green    4.9 s
  forget:masks                         red      8.6 s   wanted red    seen
  nudge                                green    8.6 s   wanted green  ok
  junk                                 green    8.2 s   wanted green  nothing to change
target: t3toolbox.uniform.corewise_vectors.corewise_allclose
tests:  tests/uniform/test_core_space_vectors.py
  unchanged                            green    5.1 s
  forget:masks                         red      8.1 s   wanted red    seen
  ignore:rtol                          red      8.3 s   wanted red    seen
  ignore:atol                          red      7.7 s   wanted red    seen
  nudge                                green    7.2 s   wanted green  nothing to change
  junk                                 green    7.2 s   wanted green  nothing to change
target: t3toolbox.uniform.corewise_vectors._CorewiseCoordinates.validate
tests:  tests/uniform/test_core_space_vectors.py
  unchanged                            green    4.8 s
  nudge                                green    7.6 s   wanted green  nothing to change
  junk                                 green    7.1 s   wanted green  nothing to change
target: t3toolbox.uniform.corewise_vectors._CorewiseCoordinates.__repr__
tests:  tests/uniform/test_core_space_vectors.py
  unchanged                            green    4.7 s
  nudge                                green    7.2 s   wanted green  nothing to change
  junk                                 green    7.2 s   wanted green  nothing to change
target: t3toolbox.uniform.corewise_vectors._CorewiseCoordinates.to_jax
tests:  tests/uniform/test_core_space_vectors.py
  unchanged                            green    4.8 s
  nudge                                green    7.2 s   wanted green  nothing to change
  junk                                 green    7.3 s   wanted green  nothing to change
target: t3toolbox.uniform.corewise_vectors._CorewiseCoordinates.to_numpy
tests:  tests/uniform/test_core_space_vectors.py
  unchanged                            green    4.7 s
  nudge                                green    7.3 s   wanted green  ok
  junk                                 green    7.3 s   wanted green  nothing to change
target: t3toolbox.uniform.corewise_vectors._CorewiseCoordinates.copy
tests:  tests/uniform/test_core_space_vectors.py
  unchanged                            green    4.8 s
  nudge                                green    7.2 s   wanted green  ok
  junk                                 green    7.2 s   wanted green  nothing to change
target: t3toolbox.uniform.corewise_vectors._CorewiseCoordinates.zeros
tests:  tests/uniform/test_core_space_vectors.py
  unchanged                            green    4.7 s
  ignore:stack                         red      7.2 s   wanted red    seen
  nudge                                green    7.4 s   wanted green  ok
  junk                                 green    7.3 s   wanted green  nothing to change
target: t3toolbox.uniform.corewise_vectors._CorewiseCoordinates.unstack
tests:  tests/uniform/test_core_space_vectors.py
  unchanged                            green    4.7 s
  nudge                                green    7.3 s   wanted green  ok
  junk                                 green    7.5 s   wanted green  nothing to change
target: t3toolbox.uniform.corewise_vectors._CorewiseCoordinates.stack
tests:  tests/uniform/test_core_space_vectors.py
  unchanged                            green    4.9 s
  nudge                                green    7.4 s   wanted green  ok
  junk                                 green    7.4 s   wanted green  nothing to change
target: t3toolbox.uniform.corewise_vectors._CorewiseCoordinates.__add__
tests:  tests/uniform/test_core_space_vectors.py
  unchanged                            green    4.8 s
  nudge                                green    7.3 s   wanted green  ok
  junk                                 green    7.3 s   wanted green  nothing to change
target: t3toolbox.uniform.corewise_vectors._CorewiseCoordinates.__sub__
tests:  tests/uniform/test_core_space_vectors.py
  unchanged                            green    4.8 s
  nudge                                green    7.4 s   wanted green  ok
  junk                                 green    7.5 s   wanted green  nothing to change
target: t3toolbox.uniform.corewise_vectors._CorewiseCoordinates.__mul__
tests:  tests/uniform/test_core_space_vectors.py
  unchanged                            green    5.0 s
  nudge                                green    7.5 s   wanted green  ok
  junk                                 green    7.7 s   wanted green  nothing to change
target: t3toolbox.uniform.corewise_vectors._CorewiseCoordinates.__truediv__
tests:  tests/uniform/test_core_space_vectors.py
  unchanged                            green    4.9 s
  nudge                                green    7.4 s   wanted green  ok
  junk                                 green    7.1 s   wanted green  nothing to change
target: t3toolbox.uniform.corewise_vectors._CorewiseCoordinates.__neg__
tests:  tests/uniform/test_core_space_vectors.py
  unchanged                            green    4.6 s
  nudge                                green    7.1 s   wanted green  ok
  junk                                 green    7.1 s   wanted green  nothing to change
target: t3toolbox.backend.algebra.ufv_masking.ufv_corewise_coordinate_masks
tests:  tests/uniform/test_backend_core_space_vectors.py
  unchanged                            green    1.9 s
  forget:point_masks                   red      2.4 s   wanted red    seen
  nudge                                green    1.6 s   wanted green  nothing to change
  junk                                 green    1.6 s   wanted green  nothing to change
target: t3toolbox.backend.algebra.utv_operations.utv_corewise_inner
tests:  tests/uniform/test_backend_core_space_vectors.py
  unchanged                            green    2.0 s
  forget:masks                         red      8.0 s   wanted red    seen
  nudge                                green    1.6 s   wanted green  ok
  junk                                 green    1.6 s   wanted green  nothing to change
```

## The guidance page and the reference module

- The reference module makes a T3 and a tangent vector at a frame, but no vector of the core space. `random_vector` and `entries` in the frontend file do that. The families on
  `ut3.COREWISE` and on the corewise sampling functions will need the same two, so they may belong in the module.
- The brief's list of functions names both classes. For the fault script it would help to say that their methods are planted through the base class.

## After the check

`core_space_vectors_check.md` planted 38 faults, 4 of them not seen, and made 11 marks. The four faults, planted again, are now seen.

| Item | What changed |
|---|---|
| `up` read as `down` | a case of `utv_corewise_inner` with the two legs of one width and other real slots |
| `stack` of elements without a stack (also marks 7 and 11) | `test_stack_undoes_unstack`, on every input: points of different ranks among them |
| `shape` and `coordinates` kept as given | `test_parts_given_as_lists`. The constructor converts them on purpose, and the fields are typed as tuples, so the held parts are what is claimed |
| 1, 2, 3: several claims in a test | the repr, the zeros at a point on jax, and the default tolerance under the safety modes each have a test |
| 4: padding compared | `dB` is compared within the mode sizes |
| 5: equal bits | `assert_close` with a scale |
| 8: one factor for each element | the stack is now as long as the last axes, so that numpy alone would accept the array. Seen with the check of `v * s` removed |
| 9: `v + x` twice | a point has a test of its own, in both orders |
| "one mode" with padding only by the draw | `N` is given |

Not taken:

- **10, `entries` and `masks_at` in the reference module.** I agree, but that file is not mine to change here.
- **11, in part: the masks of elements at different points, stacked too.** `UT3Masks.stack` belongs to the family of the masks. The stacked vectors are read through the masks of
  the points they came from.
