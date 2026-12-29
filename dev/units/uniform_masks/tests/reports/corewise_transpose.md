# `entries_`, `apply_`, `probe_corewise_transpose`: report on the new tests

`tests/uniform/test_corewise_transpose.py` (29 tests) and `tests/uniform/test_backend_corewise_transpose.py` (21 tests). All pass, in about 6 seconds
together, and also at five other sets of seeds. The run that checks signatures against what tests pass has no finding on these files. The files were revised
after a check by a second reader; the last section says how.

## What is checked

`<J^T c, v> = <c, J v>` for a random `v` at each element of `C`, with `J v` from `sampling_definitions.Jp`. Without the sum over the samples, the same for
each sample.

Boundary messages: a chain of four modes is cut in three, and the middle piece, given what the outer two send, must have the whole chain's covector at its
modes: the identity on the whole chain, for a `v` that moves the middle cores only. The messages are the reference module's `mu`, `nu`, and for `probe` also
`mu_tilde`, `nu_tilde`.

## Findings about the library

None: no wrong value, no signature or docstring found wrong, nothing left undetermined.

## Results that stand only in these tests

- **One random `v` is enough.** Both sides are linear in `v`. If they differ for some `v`, they agree only on a hyperplane, which a normal draw misses with
  probability one.
- **The cut.** `<c, S(x)>` depends on the middle cores only through what the outer modes contract to at the two cut bonds. For `probe`, the values at the outer
  modes depend on the middle cores through the outer side with `c` in place of one vector: the tilde part. Each term has `c` once, so none has a tilde on both
  sides.

## The older tests

| Older test | Not taken over | Why |
|---|---|---|
| `TestUT3CorewiseTranspose`, `TestUT3CorewiseTransposeDerivatives`, `TestTransposesOnTheRealSlots` | equality with the ragged layer | the expected value is the dense definition |
| `TestUT3CorewiseTransposeDerivatives` | derivatives of `entries` | they are `apply` with jets whose order 0 is a unit vector; `apply` is tested with jets |
| `TestTransposesOnTheRealSlots` | equal bits with clean and with junk padding; the check that this fails without masking | every input has junk, and the values are compared with the definition; run by hand, the tests fail without masking |
| `TestTheTransposes`, `TestTransposes` | the library's own `J v` in the adjoint identity | the identity is what the new tests check, with `J v` from the dense definitions |
| `TestTransposes` | the ragged and frame transposes, the Hessians, `f` | other functions |
| `TestCorewiseTransposeAndHessian` | all of it | it tests the derivative of the inner product (`ut3_inner_product_corewise_transpose`), not these functions; it seems to be on the list by its name |

Added after reading them: open legs together with `sum_over_samples=False` in the backend, where the right leg of a probe can be open too.

## Faults

Lines not seen: `ignore:compiled` and `force:compiled=False`, for all six functions. `compiled` changes nothing on numpy arrays, and the brief says to leave
it. `junk` had nothing to change: the script fills only a T3 returned next to its masks, not a covector. I did that by hand (first line below).

By hand, outside the script. The first line was run again on the revised tests; the others were run on the first version:

| Change | Tests |
|---|---|
| allowed: junk of size 1e6 in the padding of the frontend's covectors | green |
| the jet axes of `c` not reversed; only the first of two reversed | red |
| the left, or the right, tilde part of a message dropped | red |
| the cores not masked in the frontend | red |
| a negative index counted from the stored width in the frontend | red |

The script's tables, for the revised tests:

```
target: t3toolbox.uniform.corewise_vectors.entries_corewise_transpose
tests:  tests/uniform/test_corewise_transpose.py -k EntriesCorewise
  unchanged                            green    3.0 s
  forget:masks                         red      5.1 s   wanted red    seen
  ignore:sum_over_samples              red      3.4 s   wanted red    seen
  force:sum_over_samples=False         red      4.5 s   wanted red    seen
  ignore:incoming_left                 red      4.6 s   wanted red    seen
  ignore:incoming_right                red      4.6 s   wanted red    seen
  ignore:compiled                      green    2.7 s   wanted red    NOT SEEN (it changed an argument in 0 calls)
  force:compiled=False                 green    2.4 s   wanted red    NOT SEEN (it changed an argument in 60 calls)
  nudge                                green    2.5 s   wanted green  ok
  junk                                 green    2.6 s   wanted green  nothing to change
target: t3toolbox.backend.sampling.ut3_sampling.ut3_entries_corewise_transpose
tests:  tests/uniform/test_backend_corewise_transpose.py -k Ut3Entries
  unchanged                            green    2.6 s
  ignore:sum_over_samples              red      2.7 s   wanted red    seen
  force:sum_over_samples=False         red      4.5 s   wanted red    seen
  ignore:incoming_left                 red      4.6 s   wanted red    seen
  ignore:incoming_right                red      4.5 s   wanted red    seen
  ignore:compiled                      green    2.4 s   wanted red    NOT SEEN (it changed an argument in 0 calls)
  force:compiled=False                 green    2.3 s   wanted red    NOT SEEN (it changed an argument in 59 calls)
  nudge                                green    2.3 s   wanted green  ok
  junk                                 green    2.4 s   wanted green  nothing to change
target: t3toolbox.uniform.corewise_vectors.apply_corewise_transpose
tests:  tests/uniform/test_corewise_transpose.py -k ApplyCorewise
  unchanged                            green    3.3 s
  forget:masks                         red      5.4 s   wanted red    seen
  ignore:order                         red      5.2 s   wanted red    seen
  ignore:sum_over_samples              red      3.2 s   wanted red    seen
  force:sum_over_samples=False         red      4.8 s   wanted red    seen
  ignore:incoming_left                 red      4.5 s   wanted red    seen
  ignore:incoming_right                red      4.7 s   wanted red    seen
  ignore:compiled                      green    2.9 s   wanted red    NOT SEEN (it changed an argument in 0 calls)
  force:compiled=False                 green    3.0 s   wanted red    NOT SEEN (it changed an argument in 63 calls)
  nudge                                green    2.9 s   wanted green  ok
  junk                                 green    2.7 s   wanted green  nothing to change
target: t3toolbox.backend.sampling.ut3_sampling.ut3_apply_corewise_transpose
tests:  tests/uniform/test_backend_corewise_transpose.py -k Ut3Apply
  unchanged                            green    2.7 s
  ignore:order                         red      4.5 s   wanted red    seen
  ignore:sum_over_samples              red      2.9 s   wanted red    seen
  force:sum_over_samples=False         red      4.9 s   wanted red    seen
  ignore:incoming_left                 red      4.9 s   wanted red    seen
  ignore:incoming_right                red      4.9 s   wanted red    seen
  ignore:compiled                      green    2.7 s   wanted red    NOT SEEN (it changed an argument in 0 calls)
  force:compiled=False                 green    2.7 s   wanted red    NOT SEEN (it changed an argument in 66 calls)
  nudge                                green    2.6 s   wanted green  ok
  junk                                 green    2.6 s   wanted green  nothing to change
target: t3toolbox.uniform.corewise_vectors.probe_corewise_transpose
tests:  tests/uniform/test_corewise_transpose.py -k ProbeCorewise
  unchanged                            green    3.3 s
  forget:masks                         red      5.9 s   wanted red    seen
  ignore:order                         red      4.8 s   wanted red    seen
  ignore:sum_over_samples              red      3.3 s   wanted red    seen
  force:sum_over_samples=False         red      5.2 s   wanted red    seen
  ignore:incoming_left                 red      4.8 s   wanted red    seen
  ignore:incoming_right                red      4.3 s   wanted red    seen
  ignore:compiled                      green    3.2 s   wanted red    NOT SEEN (it changed an argument in 0 calls)
  force:compiled=False                 green    3.1 s   wanted red    NOT SEEN (it changed an argument in 65 calls)
  nudge                                green    3.1 s   wanted green  ok
  junk                                 green    3.1 s   wanted green  nothing to change
target: t3toolbox.backend.sampling.ut3_sampling.ut3_probe_corewise_transpose
tests:  tests/uniform/test_backend_corewise_transpose.py -k Ut3Probe
  unchanged                            green    3.3 s
  ignore:order                         red      5.0 s   wanted red    seen
  ignore:sum_over_samples              red      3.4 s   wanted red    seen
  force:sum_over_samples=False         red      5.7 s   wanted red    seen
  ignore:incoming_left                 red      6.2 s   wanted red    seen
  ignore:incoming_right                red      7.5 s   wanted red    seen
  ignore:compiled                      green    3.6 s   wanted red    NOT SEEN (it changed an argument in 0 calls)
  force:compiled=False                 green    3.7 s   wanted red    NOT SEEN (it changed an argument in 71 calls)
  nudge                                green    3.3 s   wanted green  ok
  junk                                 green    3.0 s   wanted green  nothing to change
```

## The guidance page and the reference module

- `tools/planted_faults.py`: `junk` could cover vectors and covectors of the core space, whose padding is that of the T3 given.
- `dense_arguments` and `pair_with_derivative` are in both files, nearly the same. The first translates a stacked T3 into the arguments of the dense definitions, as `definition` in `test_apply_probe.py` does. The
  Hessians will need it a third time, so it may belong in `tests/_uniform_reference.py`.

## After the check

**The time**, 24 to 26 seconds before, about 6 now. It went into the dense Jacobian: a column for each entry of each core, for each element of `K + C`, and again for
each sample. The tests now use the identity that defines the transpose, with one random `v`. That takes one dense `J v` for each element of `C`, whatever `K` and
`W` are. No case was dropped.

What is given up: a red test no longer says which entry of the covector is wrong, only for which element of the stack, and which sample, the pairing is.

**The faults.** The two files were run against all 38 faulty copies of the check. Each fault is seen. The files that stay green do so where the check says
nothing is wrong: b04 in the frontend, which refuses such a `c` itself, and x1 and x2 in the backend, where numpy raises.

| Item | Change |
|---|---|
| a12, b04; G | a row in each of the six refusal tests: `c` without the stack `C` |
| x1, x2; C, G | frontend: a test of its own, one coordinate out of range at a time, at both ends of each mode |
| x3; C | the `dot` part of a message has junk of its own |
| x4; G | the cut chain is tried with `sum_over_samples=False` as well, for each function in both files |
| E | `dense_arguments` no longer handles `c`; the docstring of `cut_in_three` says why no term has a tilde on both sides |
| D, each sample | the argument is gone: the pairing is taken for each sample |

Not taken:

| Item | Why |
|---|---|
| A, open legs summed and for each sample | one claim, the definition, with an option in both its values where it meets another; the cases are subtests with names |
| A, `message_without_some_parts` | one claim, that a missing part is zero, in its two cases |
| D, the cut and the empty message | they hold, and the argument for the cut is in the docstring |
| the masks of a T3 with another number of modes; a message at a chain of one mode | the reader did not count them. The first is a check that every function with masks shares; one mode is tested with closing vectors |
| the import of `BoundaryMessage` from the backend | the frontend does not offer it |
