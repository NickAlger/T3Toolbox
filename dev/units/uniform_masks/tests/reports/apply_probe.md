# `apply` and `probe`: the new tests

`tests/uniform/test_apply_probe.py` (17 tests, frontend) and `tests/uniform/test_backend_apply_probe.py` (12 tests, backend): both files together
take about 4 seconds. They pass at five seeds. The signature check (`T3TOOLBOX_TYPE_TEST_MODE`) has no new finding.

No wrong value was found. The expected values are those of `sampling_definitions.z` on the real blocks of each stack element.

## Findings

All are about words or signatures.

**A. Jets with no slots are refused with a message about something else.** The caller gave a good `order`, and is told that it is wrong. The same in
`ut3_apply` and in the probes. `packing._require_jet_slots` has the right message, and these functions do not reach it.

```python
x, masks = ut3.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,))
ut3.apply(x, ut3.PackedVectors(np.ones((3, 0, 7, 6)), x.shape), masks, order=(1,))
# ValueError: jet_contract('PWo,Cio->PWCi'): every entry of the jet shape is >= 0, got (-1,).
```

**B. `docs/boundary_legs.md`, the table "What meets the leg".** It gives a closing vector the shapes "`(r,)` or `stack_shape + (r,)`; in sampling also
one per sample". Sampling refuses `stack_shape + (r,)` when there are samples; the signatures, and the page's own section "Sampling", say
`(r,)` or `W + C + (r,)`. The code and the signatures look right, and the table wrong.

```python
ut3.apply(x, ut3.PackedVectors(np.ones((3, 7, 6)), x.shape), masks, incoming_left=np.ones((2, x.r)))
# ValueError: apply: incoming_left has shape (2, 2): 2 axes, where its pattern needs 1 for shape=(r,), 3 for shape=W+C+(r,)
```

**C. The same table promises zeros in padding.** It says that an open leg is zero at a slot that is not real. The guidance page says that nothing is
promised there. The signatures of `apply` and `probe` do not mention which slots of an open leg are real. The tests read the real slots only.

**D. `F_in[i]` in the signatures of the packed vectors.** `shape='(d,)+F_in[i]+W+(N,)'` lets the jet sizes differ by mode, which one array cannot do. The
module docstring of `ut3_sampling` writes `(d,)+F_in+W+(N,)`.

**E. The docstring of `ut3_apply`** says "one array per sample comes out". One number per sample does.

**F. `BoundaryMessage` has no frontend name.** The frontend's signatures take one, and `t3toolbox.uniform` does not export it, so the frontend test
imports it from the backend.

## What stands only in the tests

The test of messages cuts a chain of four modes in three. The value of the whole is `sum_ab l(s)_a T(s)_ab r(s)_b`, with `T` the middle piece, and `l` and `r`
what the outer pieces give with the cut leg open: this is the contraction, grouped, with nothing to prove. `l` and `r` are computed by the dense
definitions, so the engine's own outgoing messages are not tested here.

## The older tests

Every case on `apply` and `probe` of a T3 is covered, but for these, left out on purpose:

| Older check | Why not |
|---|---|
| `TestEveryUniformMethod`: the padding of a probe is zero | padding means nothing |
| `TestSampling`: an open leg is zero at slots that are not real | the same |
| `TestEquivalence`, `TestSampling`, `TestEveryUniformMethod`: equal to the ragged layer | the expected values are dense |
| `TestSampling`: the masks applied beforehand, then `masks=None` | a test of `apply_masks`; `None` is tested on cores with no zeros |
| `TestPackedJets`: packing jets whose sizes differ by mode | the work of `PackedVectors.pack`. Here an array with fewer jet slots than the order is tested |
| `TestUT3ProbingHardening` | it has tangents and corewise transposes, no `apply` or `probe` of a T3. Its subject, junk in the padding, is in every input here |

From that list came one addition: the backend's refusal of ragged cores.

## The fault script

The same table for all four functions, each against its own class of tests:

| Change | `apply` | `probe` | `ut3_apply` | `ut3_probe` |
|---|---|---|---|---|
| `forget:masks` | red | red | no masks | no masks |
| `ignore:order` | red | red | red | red |
| `ignore:incoming_left` | red | red | red | red |
| `ignore:incoming_right` | red | red | red | red |
| `ignore:compiled` | green, 0 calls | green, 0 calls | green, 0 calls | green, 0 calls |
| `force:compiled=False` | green | green | green | green |
| `nudge` | green | green | green | green |
| `junk` | nothing to change | nothing to change | nothing to change | nothing to change |

`compiled` is an option for jax and changes nothing on numpy, so its two lines are meant to be green.

`junk` finds no T3 in what these return. The padding of a returned `PackedVectors`, and an open leg's slots that are not real, are not junked by the script. By
reading: the tests take the first through `.unpack()` and the second through the masks.

## The guidance and the reference module

- `sampling_definitions.z` takes no `BoundaryMessage`, so messages needed the cut chain above.
- It asks for a frame and centers where a T3 is meant: `(B, G, G, G)` with `centers=(B, G)`. Its module docstring says so, under the arguments.
- `_uniform_reference` has no generator of packed vectors with junk past the mode sizes. `random_vectors`, three lines in the frontend file, would serve the
  other sampling families too.

## After the check

`apply_probe_check.md` found nine planted faults that no test saw. The revised files were run against the checker's copies of the library: eight of
the nine are now seen, so are the two copies it made later (the top slot of a message, a message's unread parts), and all those seen before still are.

| Changed | For |
|---|---|
| the tests of closing vectors run over four cases: two axes of `W` and of `C` with jets, a stack without samples, samples without a stack, one mode | `one_mode_left`, `one_mode_right`, `vector_first_of_samples` |
| stored jet sizes `(2, 3)` at `order=(1, 2)`; a row with `order=(0,)` | `jets_leaf_first_order`, mark A; `order_zero_axis` |
| rows with a Tucker edge of rank 0, a boundary leg of rank 0, no samples | `rank_zero_tucker`; missing claims |
| masks without a stack, in place of masks of another stack | `apply_masks_stack`, mark C |
| a message of one sample for several, in place of one without its jet axis | `message_shape_check`, mark D |
| the vectors of the cut chain have as many jet slots as the order; its messages have a dot part, which `apply` and `probe` do not read | mark B; a missing claim |
| the empty message is a test of its own, on both sides | mark E |
| a sentence on `(B, G, G, G)` in the docstring of `definition`; the needless `scale=1.0` with its comment is gone | marks G, I |

Not taken:

- **`probe_masks_default`** (`masks` is required). It is a law of every function that takes masks, and a table has it for all of `ut3.__all__`:
  `tests/test_ut3.py::TestRefusals::test_masks_left_out`. That file needs to keep it, or hand it on.
- **F, H: the cut in three.** The checker agrees with the argument and sees no simpler way. The helper stays.
- **J: two imports from the backend.** The dense definitions are the test's oracle, and `BoundaryMessage` has no frontend name (finding F).

The fault script gives the same table as above for all four functions, and the signature check has no finding outside the list. The files also pass at four other sets of seeds.
