# A check of the tests of `continuation_ranks`

The tests: `tests/uniform/test_continuation_ranks.py` (10, "front") and `tests/uniform/test_backend_continuation_ranks.py` (12, "back"). Both files pass on the
library as it is, at their own seed and at seeds 0 to 29.

37 faults were planted, all chosen before the test files were opened. **8 were seen by neither file.** The three points that matter most:

1. `test_edges_without_room` says that `max_grow` passes over a full edge. At its seed no full edge is ever reached, so it does not test that (f07).
2. The tensor of `uneven_t3` has two edges whose condition numbers agree to 5e-9, and two tests put a cut between them.
3. The frontend docstring says the ragged method "gives the same ranks". With a tolerance it often does not, and `test_numerical_ranks` asserts the uniform answer.

## 1. The faults

Each changes a result, or a refusal, on a valid input; this was checked on a few hundred random inputs, or on one made for it. "-" means the fault is in the
frontend only, so the backend file cannot see it.

| | Fault | Where | Front | Back |
|---|---|---|---|---|
| f01 | the boundary legs count in `kappa_max` | `ranks.py` | seen | seen |
| f02 | the fallback also grows the right boundary leg | `ranks.py` | seen | seen |
| f03 | `kappa_guard` not applied in the fallback | `ranks.py` | seen | seen |
| f04 | `kappa_guard` not applied to the bonds in the rule | `ranks.py` | seen | seen |
| f05 | with `max_grow`, a group is one candidate for each of its modes | `ranks.py` | seen | seen |
| f06 | `max_grow` takes edges in mode order, not the best conditioned first | `ranks.py` | seen | seen |
| **f07** | `max_grow` counts an edge that has no room | `ranks.py` | **no** | **no** |
| f08 | `rtol` relative to the largest singular value, not to the norm | `ut3_svd.py` | seen | seen |
| f09 | the tolerance applied to each singular value, not to the tail | `ut3_svd.py` | seen | seen |
| f10 | with both tolerances, `rtol` is lost | `ut3_svd.py` | seen | seen |
| f11 | a tolerance lowers the Tucker ranks only | `ut3_svd.py` | seen | seen |
| **f12** | with a tolerance, the condition numbers are those of the cut spectra, not of the truncated T3 | `ut3_svd.py` | **no** | **no** |
| f13 | with a tolerance, the Tucker masks are read as prefixes | `ut3_svd.py` | seen | seen |
| f14 | `masks=None` gives the right leg one real slot | `uniform/tucker_tensor_train.py` | seen | - |
| f15 | tied factors not checked | `uniform/tucker_tensor_train.py` | seen | - |
| f16 | new ranks clipped to the padded widths | `ut3_svd.py` | seen | seen |
| **f17** | an edge of rank zero never grows | `ranks.py` | **no** | **no** |
| **f18** | an edge with a singular value of exactly zero sets `kappa_max` | `ranks.py` | **no** | **no** |
| **f19** | the spectrum of a group leaves out its third mode | `ut3_svd.py` | **no** | **no** |
| f20 | a group whose modes are not adjacent is split in the rank rule | `ut3_svd.py` | seen | seen |
| f21 | useless-rank removal: the largest ceiling of a group's modes, not the sum | `ranks.py` | no | seen |
| f22 | the fallback grows by 1, not by `n_chunk` | `ranks.py` | seen | seen |
| f23 | with `max_grow`, a bond grows by 1, not by `n_chunk` | `ranks.py` | seen | seen |
| f24 | no fallback when `max_grow` is given | `ranks.py` | seen | seen |
| f25 | no fallback with one mode | `ranks.py` | seen | seen |
| f26 | useless-rank removal takes the left leg to have size 1 | `ranks.py` | seen | seen |
| f27 | Tucker ranks bounded by the stored mode width, not by `N[i]` | `ut3_svd.py` | seen | seen |
| f28 | with sharing, the cores are not masked | `ut3_svd.py` | seen | seen |
| **f29** | the masks of a group are not compared slot by slot | `ut3_svd.py` | **no** | **no** |
| f30 | the frontend swaps `rtol` and `atol` | `uniform/tucker_tensor_train.py` | seen | - |
| f31 | `max_grow=0` not refused | `ranks.py` | seen | seen |
| f32 | a stack not refused | both functions | seen | seen |
| f33 | with `max_grow`, `tau` not applied to the Tucker edges | `ranks.py` | seen | seen |
| f34 | with `max_grow`, the useless-rank removal forgets sharing | `ranks.py` | no | seen |
| **f35** | in the fallback, the useless-rank removal forgets sharing | `ranks.py` | **no** | **no** |
| **f36** | a zero T3 with a tolerance keeps its ranks | `ut3_svd.py` | **no** | **no** |
| f37 | the T3-SVD at the numerical ranks forgets sharing | `ut3_svd.py` | seen | seen |

f21 and f34 are seen only by `test_a_group_can_use_more_than_its_modes`, which stands in the backend file alone.

One fault was replaced after planting: "with one mode, the legs count in `kappa_max`" turned out to change nothing, because with one edge that can grow the rule and
the fallback agree. f25 took its place, still before the tests were opened.

### The eight that no test saw

All use `R = np.random.default_rng`, `C = ut3.continuation_ranks`, and `random_t3`, `tied` from the reference module. "Right" is what the unchanged library returns,
with the reason beside it.

**f07.** Seen at 9 of the seeds 0 to 19 of `test_edges_without_room`, and not at its own.

```python
x, m = random_t3(R(0), (3, 4, 5), n=6, r=6, tucker_ranks=[3, 4, 3], tt_ranks=[2, 3, 4, 3])     # the input of the test
C(x, m, tau=1.0, max_grow=3)      # fault ((3, 4, 4), (2, 4, 4, 3))      right ((3, 4, 4), (2, 4, 5, 3))
```

The order of the edges is bond 2, mode 2, mode 0, bond 1, mode 1. Mode 0 is full, so the third edge to grow is bond 1. The test stops at `max_grow=2`. With
`for k in (1, 2, 3)` it would see the fault at its own seed.

**f12.** Not seen at any of 20 seeds.

```python
x, m = random_t3(R(6), (4, 5, 6), junk=1.0, N=7)                         # ranks (3, 2, 2), (2, 3, 3, 3); at rtol=0.3: (2, 1, 2), (2, 2, 2, 3)
C(x, m, rtol=0.3, tau=1.2)        # fault ((2, 2, 3), (2, 2, 3, 3))      right ((2, 2, 3), (2, 2, 2, 3))
```

Bond 2 has `kappa` 2.43 in the truncated T3 and 2.15 in the cut spectrum of the full one. The thresholds are 2.75 / 1.2 = 2.29 and 2.64 / 1.2 = 2.20. In
`test_growth_from_numerical_ranks` the part cut away has size 1e-7, so the two spectra agree. That the truncated T3 is the one meant is my reading of the
backend docstring (the spectra are those of a T3-SVD) and of the ragged method; no text says it outright.

**f17.** Rank zero is not tested.

```python
x, m = random_t3(R(0), (4, 5, 6), n=3, r=4, tucker_ranks=[2, 0, 2], tt_ranks=[2, 3, 2, 3])
C(x, m)                           # fault ((0, 0, 0), (2, 0, 0, 3))      right ((1, 1, 1), (2, 1, 1, 3))
```

The tensor is zero, and by the rule for a zero tensor every edge grows. The fault says "nothing to go on with".

**f18.** `T = e0 ⊗ diag(1, .35) ⊗ diag(1, .1)` in five modes, with mode 0 and bond 1 stored at rank 2 where `T` needs 1. Their second singular value comes out as `0.0`.

```python
g = np.zeros((5, 2, 2, 2)); g[0, 0, 0, 0] = g[1, 0, 0, 0] = g[1, 0, 1, 1] = g[2, 0, 0, 0] = g[3, 0, 0, 0] = g[3, 0, 1, 1] = g[4, 0, 0, 0] = 1
g[2, 1, 1, 0], g[4, 1, 1, 0] = .35, .1
x = ut3.UT3Supercores(np.stack([np.eye(2, 4)] * 5), g, (4,) * 5)
m = ut3.UT3Masks(np.ones((5, 2), bool), np.array([[1, 0], [1, 1], [1, 1], [1, 0], [1, 1], [1, 0]], bool))
C(x, m, tau=2.0)                  # fault ((2, 3, 3, 3, 3), (1, 2, 3, 2, 3, 1))      library ((2, 3, 3, 2, 2), (1, 2, 3, 2, 2, 1))
```

The docstring of `compute_continuation_ranks` says `kappa_max` is the largest *finite* one, which is 10, so the edges with `kappa` 10 stay. This is finding 1 of the
writer's report: at rounding level instead of exactly zero, the library itself does what the fault does. Leaving it untested until the rule is chosen is sound.

**f19.** Seen at 2 of the seeds 0 to 19 of `test_other_partitions` (7 and 12), and not at its own.

```python
x, m = tied(*random_t3(R(7), (6, 6, 6), n=6, r=6, tucker_ranks=3, tt_ranks=[2, 3, 4, 3], junk=1.0), (0, 0, 0))
C(x, m, tau=1.0, max_grow=1, sharing=(0, 0, 0))      # fault ((3, 3, 3), (2, 4, 4, 3))      right ((4, 4, 4), (2, 3, 4, 3))
```

The group has `kappa` 3.8 and bond 1 has 6.1. From modes 0 and 1 alone the group would have 8.0.

**f29.** Two masks of one group with the same rank and different slots.

```python
x, m = tied(*random_t3(R(0), (5, 5, 4), junk=1.0, tucker_ranks=[2, 2, 3]), (0, 0, 1))
t = m.tucker_edge_mask.copy(); t[1] = ~t[0]                                                      # [1 0 0 1] and [0 1 1 0]
ut3_continuation_ranks(x.supercores, x.shape, (t, m.tt_edge_mask), sharing=(0, 0, 1))      # fault ((3, 3, 3), (2, 3, 3, 3))      right ValueError
```

The frontend refuses it in safe mode by its own check of tied factors, and under the fault accepts it in unsafe mode. The tests refuse unequal *ranks* only.

**f35.** The fallback with a group that uses more than either mode could.

```python
x, m = tied(*random_t3(R(0), (6, 7, 6), tucker_ranks=[3, 2, 3], tt_ranks=[1, 2, 2, 1], junk=1.0), (0, 1, 0))
C(x, m, tau=1e6, sharing=(0, 1, 0))      # fault ((3, 3, 3), (1, 3, 3, 1))      right ((4, 3, 4), (1, 3, 3, 1))
```

The group can use up to 3 + 3 = 6. `usable(shape, [4, 3, 4, 1, 3, 3, 1], groups)` of the test file gives the right answer. In `test_sharing` the legs are wide, and the
shared and the unshared removal agree.

**f36.** A zero T3 with ranks `(3, 4, 3), (2, 3, 4, 3)` and `rtol=0.1`: fault `((4, 5, 4), (2, 4, 5, 3))`, library `((2, 2, 2), (2, 2, 2, 3))`. What is right is not
stated anywhere, except that the code takes a numerical rank of at least 1. The writer reports it as undetermined (finding 3), and I agree.

## 2. The reading

`s_e` are the singular values of `T` at edge `e`, `κ_e = s_e[0] / s_e[last]`, `U(ranks)` is `usable`, `g` is the set of edges that can grow.

| Test | File | Its claim in one line | Marks |
|---|---|---|---|
| `test_which_edges_grow` | both | ranks grow by `n_chunk` exactly on `{e in g : κ_e < cut}`, the cut set by `tau`, `kappa_guard`, `max_grow` or two of them | A, B1, F |
| `test_defaults` | both | with no options, `+1` on `{e in g : κ_e < κ_max / 10}` | |
| `test_edges_without_room` | back | full edges are passed over: the `k` best of the others grow, and `n_chunk` is cut to `U` | C1 |
| `test_when_nothing_grows_by_the_rule` | both | if the rule grows nothing, the answer is `U(ranks + n_chunk · {e in g : κ_e < guard})` | A, B1 |
| `test_zero_tensor` | back | `T = 0` gives `U(ranks + 1 on g)` | |
| `test_nothing_to_go_on_with` | both | with full ranks, or `κ >= guard` everywhere, the answer is `U(ranks)` | A |
| `test_numerical_ranks` | both | with `guard = 1` the answer is `U(k)`, `k_e` the least with `‖s_e[k_e:]‖ < max(atol, rtol ‖s_e‖)` | B2, D |
| `test_growth_from_numerical_ranks` | both | for `T + O(1e-7)` and `rtol = 1e-4` the answer is that for `T` | C2 |
| `test_sharing` | both | a group is one edge, with the singular values of its matricizations side by side | |
| `test_other_partitions` | back | the same for a group of three; and singleton groups are no sharing | A, B3, C3 |
| `test_a_group_can_use_more_than_its_modes` | back | the ceiling of a group is the sum of those of its modes | |
| `test_every_slot_real` | front | `masks=None` starts from the widths | |
| `test_tied_factors_are_checked` | front | untied factors raise in safe mode, and not in unsafe mode | |
| `test_structural_refusals` | both | each of four misfits raises (front: in both modes) | |

### The marks

**A. Several claims (4 tests, 7 with both files).**
- `test_which_edges_grow` is the rule, the guard, `max_grow`, two pairs of options and the legs in one: 40 subtests. Each has its name, so a failure says which.
- `test_when_nothing_grows_by_the_rule` has six cases in a table of five-tuples. I had to read the table twice.
- `test_nothing_to_go_on_with` has three cases. Its line `assertEqual(sum(usable(...), ()) != tuple(...), name == 'surplus ranks')` checks the input of all three at once, and is the hardest line of the file.
- `test_other_partitions` has two unrelated claims in a loop.

**B. A correct implementation could fail (4 tests, 7 with both files).**
- **B1**, `test_which_edges_grow` and `test_when_nothing_grows_by_the_rule`: `uneven_t3` scales one slot of the left leg by 1e-5, so the leg has almost size 1. Then bond 1 and mode 0 are almost the same matrix, and their condition numbers are 15.8466331890 and 15.8466332732 at the test's seed, 5.3e-9 apart. The cut for `k = 3`, and the guard of the second test, go between them. The library's condition numbers agree with the dense ones to 2e-14, so the test passes with room today; but which of the two edges is better is not what it means to test. Over 30 seeds the gap is 6.8e-12 at the smallest and 2e-9 at the median. Milder factors would separate them (the gap goes as the square of the leg's factor).
- **B2**, `test_numerical_ranks`: the test cuts each edge by the spectrum of the full `T`. The ragged method cuts inside the T3-SVD sweep, each edge after the ones before it have been cut, and that also "leaves a tail below the tolerance". The ragged answer differs from the uniform one on the test's own plain input in 30 of 40 tries (20 seeds, `rtol` and `atol`). See the finding below.
- **B3**, `test_other_partitions`: `np.unique(kappa)` needs the three modes of a group to have equal bits in the test's own computation. They come from the same matrix and the same routine, so this holds in practice. `in_order` over one mode of the group, as in `test_sharing`, would not need it.

**C. The input cannot show the mistake (3 tests, 4 with both files).** Checked by running.
- **C1**, `test_edges_without_room`: see f07. At seed 0 the edges that `max_grow` = 1 and 2 take come before both full modes, so none is passed over. This is so at 8 of the first 12 seeds. The test does not assert that one is.
- **C2**, `test_growth_from_numerical_ranks`: "from the condition numbers of the T3 alone" cannot be told from the cut spectra (f12). It does show that the ranks start lower.
- **C3**, `test_other_partitions`: leaving the third mode out of the group does not change the answer, at 18 of 20 seeds (f19).

**D. What the tests prove for themselves.**
- `usable`, the ranks that random cores need. The argument holds: the rank at an edge is at its maximum for almost all cores. I compared it with `compute_minimal_ranks` on 800 random structures, 1 to 4 modes, wide legs, with and without one group: no difference.
- `kappa_guard=1.0` lets nothing grow. It holds, as `κ >= 1` and the comparison is strict.
- `test_numerical_ranks` also uses that `T` truncated to the ranks `k` has ranks `U(k)`. This is true for a tensor in general position, and is not said in the test.
- A cut at the geometric mean of two neighbours lets through exactly the smaller ones. It holds where they differ (B1).

**E. A helper I had to study (2).** `usable`, 11 lines: its docstring says what it is, but it takes a moment to see that a random draw stands for a formula. `uneven_t3`: what the factor 1e-5 does to the leg is said, and what it does to its neighbours (B1) is not.

**F. A claim made twice (2).** In `test_which_edges_grow` the line before the call asserts `usable(SHAPE, expected) == expected`, and the call is then compared with `usable(SHAPE, expected)`: comparing with `expected` would say it once. And 8 of the 10 frontend tests repeat a backend test line for line, helpers included. The guidance asks for tests on both layers, so this may be intended.

**G. Expected and not found (6).**
- rank zero (f17);
- `max_grow` passing over a full edge, at an input where it happens (f07);
- masks of a group with one rank and different slots (f29);
- the fallback with a group that uses more than its modes (f35);
- condition numbers after a real truncation, not one of 1e-7 (f12);
- in the frontend file, an edge without room and the ceiling of a group (f21, f34). The backend file has them.

### Lines

| File | Helpers | Constants | Test class, blank lines included | Tests |
|---|---|---|---|---|
| `test_continuation_ranks.py` | 26 | 2 | 142 | 10 |
| `test_backend_continuation_ranks.py` | 26, the same | 2 | 173 | 12 |

## 3. A finding about the library

**With a tolerance, the uniform function and the ragged method give different ranks.** The docstring of `continuation_ranks` says the ragged method "gives the same ranks". The
uniform one takes the numerical rank of every edge from the full tensor, then truncates once. The ragged one passes `rtol` and `atol` to `t3svd`, which cuts edge by edge.

```python
x, m = random_t3(R(0), (6, 7, 8), n=7, r=8, tucker_ranks=[5, 6, 5], tt_ranks=[2, 5, 6, 3])
C(x, m, kappa_guard=1.0, rtol=0.3)                                                                       # ((3, 4, 4), (2, 3, 4, 3))
t3.TuckerTensorTrain(*[tuple(b) for b in real_blocks(x, m)]).continuation_ranks(kappa_guard=1.0, rtol=0.3)       # ((3, 4, 3), (2, 3, 4, 3))
```

They differ in 49 of 160 tries (40 seeds, `rtol` 0.05 to 0.3). Neither is wrong as a numerical rank. The sentence in the docstring is, and which cut is meant should be stated
before a test asserts one of them. The writer's report does not mention it.
