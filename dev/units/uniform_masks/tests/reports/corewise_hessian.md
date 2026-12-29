# `entries_`, `apply_` and `probe_corewise_hessian`: the new tests

`tests/uniform/test_corewise_hessian.py` (26 tests, frontend) and `tests/uniform/test_backend_corewise_hessian.py` (20 tests, backend). Both files together
take about 10 seconds. They pass at five sets of seeds, and the signature check (`T3TOOLBOX_TYPE_TEST_MODE`) has no new finding.

No wrong value was found. The expected values are those of `sampling_definitions.Kp`, at one place of the stack `K + C` in each case (at both, where there are two).

## Findings

**A. The reference `Kp` loses digits when the direction is much larger than the cores.** Its docstring says "exact to rounding". That holds for a direction
of the size of the cores. The step of its difference quotient is fixed (points up to `e = 1`), and for a direction `t v` the terms that cancel grow as high powers
of `t`. The Hessian is linear in the direction, so `Kp(t v) / t` should not depend on `t`; for `apply` with three modes, numpy:

| `t` | 1 | 10 | 100 | 1000 | 10000 |
|---|---|---|---|---|---|
| relative change of `Kp(t v) / t` | 0 | 8e-14 | 4e-10 | 1e-5 | 8e-2 |

The library's functions are not involved. The tests of `masks=None` first gave the vector its junk of size 1000 as real numbers and failed for this reason;
they now draw it with `junk=1.0`. Scaling the direction to the size of the cores inside `Kp`, and the result back, would remove it.

**B. The docstrings of the three backend functions need the ragged layer to be read.** They say "the uniform twin of `t3_probe_corewise_hessian`", and use
`theta`, `theta_hat`, `Phi`, `phi_c` and `M r` without saying what they are. `ut3_probe_corewise_hessian` has an example that checks against the ragged function through
`t3toolbox.uniform_tucker_tensor_train`, which is to be removed. The frontend's docstrings say it plainly.

**C. An open leg of `c`: the signatures do not say which of its slots are read.** `c` has `[(r,) if left_open]`. The frontend reads the real slots of the leg,
and the tests put random numbers at the others.

**D. Known from the family of `apply` and `probe`, and here too:** `F_in[i]` in the shape of `ww`, where one array has one `F_in`; and `BoundaryMessage` has no frontend
name, so the frontend test imports it from the backend.

## What stands only in the tests

- **The cut in three** (`test_messages`). A chain of four modes is cut into its outer modes and the two middle ones. The function `<c, z>` of the whole depends on the
  middle cores through the middle piece and what arrives at its two ends, so the middle blocks of the Hessian of the whole are what the function gives for the middle
  piece with those messages. The four parts of a message are the reference's `mu` and `nu_L` with their `_dot`, `_tilde` and `_tilde_dot`, at the cuts. The engine's own
  outgoing messages are not tested here.
- **One result for each sample.** `<c, z>` is linear in `c`, so the term of sample `w` is the Hessian for a `c` that is zero at every other sample.

## The older tests

| Older check | Here |
|---|---|
| `TestUT3DerivativeHardening` | has tangents and transposes, no Hessian. Its subject, junk in the padding, is in every frontend input: cores, vector, samples, the `c` of a probe |
| `TestUniformPlainKindsTwoHole`, `TestEveryUniformMethod`: equal to the ragged layer | left out: the expected values are dense |
| `TestUniformPlainKindsTwoHole`: equal bits with and without junk | left out: bits. The value with junk is compared with the definition |
| `TestUniformPlainKindsTwoHole`: `d = 1`, `3`, `4` | covered. Four modes were left out at first, wrongly: see "After the check" |
| `TestCorewiseTransposeAndHessian` | tests `inner_product_derivative`, the Hessian of an inner product with another T3, and none of these six functions. **It belongs to another family** |
| `TestEveryUniformMethod`: jets, `W` with 0, 1, 2 axes, a wide mode axis | covered |
| `TestSampling.test_hessians`: the central difference of the transpose | left out: it uses the library's transpose for the expected value. The reference differentiates the dense function |

Symmetry, `<H u, v> = <H v, u>`, is not tested: it follows from the definition, which is checked block by block.

## The fault script

The same for the frontend and the backend function of each kind, each against its own class of tests. The backend has no masks.

| Change | `entries` | `apply` | `probe` |
|---|---|---|---|
| `forget:masks` (frontend) | red | red | red |
| `ignore:order` | no order | red | red |
| `ignore:sum_over_samples` | red | red | red |
| `force:sum_over_samples=False` | red | red | red |
| `ignore:incoming_left`, `ignore:incoming_right` | red | red | red |
| `ignore:compiled` | green, 0 calls | green, 0 calls | green, 0 calls |
| `force:compiled=False` | green | green | green |
| `nudge` | green | green | green |
| `junk` | nothing to change | nothing to change | nothing to change |

`compiled` is an option for jax and changes nothing on numpy, so its two lines are meant to be green. `junk` finds no T3 with masks in what these return; by reading, the
frontend tests take the returned covector through the masks of `x`. The table is the same for the revised tests.

## The guidance and the reference module

- `Kp` takes `c` as `w_tilde`, turned round on every jet axis, and a T3 as the frame `(B, G, G, G)` with centers. Both are in its module docstring. The translation is the
  function `arguments` in each file, the longest thing a reader has to learn there.
- `random_corewise_vector(rng, x, None)` fails: it needs masks. For `masks=None`, drawing with the masks of `x` and `junk=1.0` serves.
- `Kp` is slow, 10 to 40 ms for a call and more with jets, which is why a stack is compared at one place.
- **One line on the comparison of a stack at few places would help the guidance page.** Which place is a real choice: see the last paragraph below.

## After the check

`corewise_hessian_check.md` planted 30 faults, of which the tests saw 27, and made two more later. All 32 were run again on the final files, and all are seen, each by
the file or files that run the faulty code.

| Changed | For |
|---|---|
| an input of four modes in `test_definition` | the unseen fault where the first core's motion does not reach the last core |
| a coordinate `N_i` in the last mode and `-N_i - 1` in the middle one, and an error that names the index; both also in the backend | the unseen fault in the range of an index; the row that named nothing |
| a case with one sample in `test_one_for_each_sample` | the unseen axis of size 1 |
| `test_part_left_out_of_a_message_is_zero`: without a part, the result is that of the message with zeros there, for each part on each side. It replaces `test_empty_message` | the message without a `plain` part; the expected zero `0.0 * v` |
| `test_messages` compares the results of the samples too: they add up to the middle part | a message with `sum_over_samples=False` |
| the input with a bond and a leg of rank 0 has both in element 0, and element 1 is ordinary | an input whose expected values were all zero |
| the backend's refusals ask for the name `cores` and not `tt_supercore` | a correct function could fail |
| docstrings: why the four parts of a message suffice; why `v` has `junk=1.0` where `masks=None`; the open left leg | wording |

**The time.** Both files took 40 to 50 s and take about 10 s. About half of that is now the library, 290 calls. What was done:

- The dense reference is called at one place of a stack and not at every one.
- The tests of legs, of jets and of `masks=None` have two modes. `test_definition` has one, three and four, and `test_one_for_each_sample` three, with jets and legs.
- One vector on each side is one case, with two different vectors, and not two cases.
- The messages are computed by the definitions once, for the full case. That a missing part is zero is an identity of the function with itself, and the full case is its anchor.
  It covers less than comparing each with the definition: a mistake that both forms share is seen only in the full case.

**Given up for it.** A mistake at some places of a stack only, which spares the one compared. The test with messages in two jet variables or with three jet slots. Two jet variables are
still in `test_jets`, with closed legs.

Not taken:

- **The derivative of the transpose along `v`, or the symmetry, in place of `Kp`.** The first needs six calls of the library, which take as long as one `Kp` or longer, and shares the engine
  with what it tests. The second does not see a mistake that is itself symmetric, such as the `c` of the first T3 used for all.
- **The two files share text** (`cut_in_three`, `zero_but_at`, `places`). A common module would be a fourth file. The backend and the frontend each have their own tests by the page.
- **A message at one leg and a vector at the other.** Each leg is closed on its own; the tests of a missing part have a message at one leg and ones at the other.
- **The tables of refusals** stay, as the check advises.

**A mistake I made and the planted faults showed.** The first choice of the one place was the middle. In a stack `(3, 5)` the middle place `(1, 2)` is a fixed point of reading the two
axes in the wrong order, and the fault "two axes of `W` exchanged", seen before, was no longer seen. The place is now the last but one in each axis, `(n-2, m-2)`, which is fixed only if
`n = m`. The docstring of `places` has the argument.
