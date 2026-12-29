# Tests of `continuation_ranks`

`tests/uniform/test_continuation_ranks.py` (13 tests) and `tests/uniform/test_backend_continuation_ranks.py` (19 tests), about 3 s together. They were also run
with 29 other seeds, and in the type test mode: no findings.

The expected ranks come from the dense tensor: the condition numbers are ratios of the singular values of its unfoldings, the rule is one line of numpy, and
"what no tensor of these sizes can use" is what a dense tensor from random cores needs. No library function is used for them.

## Findings

### 1. A zero singular value and one at rounding level give different ranks

An edge with `kappa = inf` is left out of `kappa_max`; one with `kappa = 1e34` is not, and then sets it. So the answer depends on whether a zero singular value
comes out of the SVD as `0.0` or as `1e-32`. It is the same tensor, with the same masks, in another basis at mode 1:

```python
import numpy as np, t3toolbox as t3t, t3toolbox.uniform as ut3
np.random.seed(0)
a = t3t.TuckerTensorTrain.randn((6, 7, 8), (3, 4, 3), (1, 3, 3, 1)).t3svd()[0]
x, masks = ut3.resize(*ut3.from_t3(a, n=5), (3, 5, 3), (1, 3, 3, 1))           # a zero slot at mode 1
Q = np.linalg.qr(np.random.default_rng(0).standard_normal((5, 5)))[0]
B, G = x.tucker_supercore.copy(), x.tt_supercore.copy()
B[1], G[1] = Q @ B[1], np.einsum('mn,anb->amb', Q, G[1])
y = ut3.UT3Supercores(B, G, x.shape)
for z in (x, y):
    print(ut3.continuation_ranks(z, masks, tau=1.5), ut3.t3svd(z, masks)[2][1])
# ((3, 5, 4), (1, 3, 4, 1)) [335.3 149.8 123.4 51.6 0.0]
# ((4, 5, 4), (1, 4, 4, 1)) [335.3 149.8 123.4 51.6 1.2e-32]
```

The cause is `compute_continuation_ranks` (`finite_kappas`), so the ragged method does the same. The input is that of the documented loop: a point padded with
zeros by `resize`, whose fit has not used the new slots. Two rules would be consistent: leave every edge at or above `kappa_guard` out of `kappa_max`, or let an
infinite `kappa` set it (then every other edge below the guard grows). I could not tell which is meant. There is no expected-failure test: what it should assert
depends on that choice, and whether an SVD returns an exact zero differs between machines. The tests cover what both rules agree on: such an edge does not grow,
at the default `kappa_guard`, when the fallback raises the others.

### 2. "The ranks come back unchanged" does not hold for surplus ranks

The ranks start from those the T3-SVD leaves, not from those of the masks. Where the masks have ranks that no tensor of these sizes can use, nothing grows and the
ranks still change:

```python
np.random.seed(0)
x, masks = ut3.randn((4, 5, 6), (4, 4, 4), (1, 2, 2, 1))
ut3.continuation_ranks(x, masks, kappa_guard=1.0)      # ((2, 4, 2), (1, 2, 2, 1)); the masks have (4, 4, 4), (1, 2, 2, 1)
```

The computation looks right to me, and the tests assert it. The words are off. The frontend docstring says that unchanged ranks are the signal to stop, and the
comment at `atol` says "instead of the ranks of the masks". A loop that compares with the masks' ranks goes one round more, at lower ranks.

### 3. Could not determine: the numerical rank of a zero tensor

With `rtol` or `atol`, the code takes a numerical rank of at least 1 at each edge (`kept`), so a zero tensor of rank one goes on to `((2, 2, 2), (1, 2, 2, 1))`. By
the definition stated in the signature its numerical rank is 0. The floor is sensible, and is written nowhere a user would see it. Not tested.

### 4. A sentence in the docs

`docs/howdoi/shared_factors.md`: "A uniform T3 has no `share`, `resize` or `continuation_ranks`" is true of the old bundled class only.

### 5. With a tolerance, the uniform and the ragged function give different ranks (found by the checker)

The frontend docstring says that the ragged method "gives the same ranks". The uniform function takes the numerical rank of every edge from the full tensor and then
truncates once; the ragged one cuts edge by edge inside its T3-SVD. I ran the checker's example:

```python
x, m = random_t3(np.random.default_rng(0), (6, 7, 8), n=7, r=8, tucker_ranks=[5, 6, 5], tt_ranks=[2, 5, 6, 3])
ut3.continuation_ranks(x, m, kappa_guard=1.0, rtol=0.3)                                          # ((3, 4, 4), (2, 3, 4, 3))
TuckerTensorTrain(*real_blocks(x, m)).continuation_ranks(kappa_guard=1.0, rtol=0.3)              # ((3, 4, 3), (2, 3, 4, 3)), the blocks as tuples
```

Both are numerical ranks. The sentence is wrong, or one of the functions is to change. The tests now hold for both ways of cutting.

### 6. With a tolerance, the condition numbers belong to no single tensor

The singular values that a truncating `ut3.t3svd` reports are taken during its sweep from left to right: an edge before a cut has those of the full tensor, one after it
those of the truncated tensor. With only bond 2 cut, `random_t3(default_rng(0), (6, 7, 8), n=6, r=6, tucker_ranks=[3, 4, 3], tt_ranks=[2, 3, 4, 3])` to rank 2 gives

| Edge | Reported | Full tensor | Truncated tensor |
|---|---|---|---|
| mode 0 | 591.6, 248.2, 113.3 | 591.6, 248.2, 113.3 | 584.3, 236.9, 111.0 |
| mode 2 | 610.0, 182.3, 66.9 | 610.6, 198.9, 109.7 | 610.0, 182.3, 66.9 |

The ragged `t3svd` reports the same. So after a real truncation `continuation_ranks` compares condition numbers of different tensors, and its answer depends on the
direction of the sweep. For a small tolerance, the use it is made for, this does not matter.

## Results that stand only in these tests

No new bound. Two things are used and argued only briefly:

- The usable ranks are measured on random cores. That random cores need the largest rank is the argument of `docs/t3svd_minimal_ranks.md`; with a shared factor it is
  the same argument with a tied tensor.
- `kappa_guard=1.0` lets no edge grow, since every condition number is at least 1. So what comes back is the ranks the function starts from, which is how the
  numerical ranks are tested.

## What the older tests check that these do not

| Older test | Why not here |
|---|---|
| `test_ut3_rank_continuation`: equal to the ragged method, on many options | the uniform layer is defined on its own; each option is tested against the dense definition |
| `test_sharing`: the group spectrum of a symmetric tensor, the bound of the group's `kappa` by its modes' | facts about singular values, not about this function. A group better conditioned than its modes is in `test_a_group_can_use_more_than_its_modes` |
| `test_sharing`: the padded restart, its escape, the loop to the true ranks | tests of `resize` and of the optimizer |
| `tests/test_rank_continuation.py` | the experimental driver, not these functions |
| `tests/backend/test_ranks.py`: rules on made-up spectra | tests of `compute_continuation_ranks`, which stays and keeps them. The rules are checked here on tensors |
| the same: unequal spectra within a group raise | cannot be reached here: the function computes the spectra |

The older tests led to one addition: a partition into single modes. An edge that the tensor does not fill was added at the
same time as I read them.

## Planted faults

`t3toolbox.uniform.tucker_tensor_train.continuation_ranks`, and the same outcome on every line for `t3toolbox.backend.algebra.ut3_svd.ut3_continuation_ranks`:

| Change | Result | Wanted |
|---|---|---|
| `forget:masks` | red | red |
| `ignore:tau`, `n_chunk`, `kappa_guard`, `max_grow`, `rtol`, `atol`, `sharing` (one line each) | red | red |
| `nudge`, `junk` | green, nothing to change: the function returns integers | green |

## The guidance page and the reference module

- `edge_singular_values` and `edge_ranks` served well. Several families now write the "usable ranks" of a structure themselves (`needed_ranks` in
  `test_minimal_ranks.py`, `usable` here); it may belong in the reference module.
- With `masks=None` the default `junk=1e3` is no longer padding, and makes condition numbers above 1e6. `junk=1.0` is needed there; a word at `random_t3` would help.
- `usable` and the spectra helpers stand in both of my files, since a test file imports only the reference module.

## After the check

The report of the checker is `continuation_ranks_check.md`. Frontend: 10 tests in 208 lines before, 13 in 224 after. Backend: 12 in 238 before, 19 in 280 after.

I planted these of its faults again, by patching the functions in memory: f01, f05, f07 to f11, f13, f17, f19, f22, f24, f29, f34, f35, f37. The f19 I planted takes the
group's spectrum from modes 0 and 1. Every one is seen by the backend file. The frontend file does not see f07, f17, f19, f34 and f35. The fault script's table is as above.

**Changed**

| Item | Change |
|---|---|
| f07, C1 | `test_edges_without_room`: mode 2 and bond 2 are made the worst edges, so the full modes come first and are passed over. The test asserts the order |
| f17 | new `test_rank_zero` |
| f19, C3, B3, the two claims of `test_other_partitions` | split. `test_a_group_of_three`: a direction weak in modes 0 and 1, and not in mode 2. `test_each_mode_in_its_own_group` |
| f29 | a row in `test_structural_refusals`, in both files |
| f35 | new `test_a_group_above_its_modes_grows_with_the_others` |
| B1 | milder factors in `uneven_t3`, and its docstring says why |
| B2 | `test_numerical_ranks`: one edge has a small tail and only it is cut, so every way of cutting gives the same ranks. The expected ranks are now written down, not computed |
| A | `test_when_nothing_grows_by_the_rule` and `test_nothing_to_go_on_with` split into one claim each; the hard line is gone |
| E, F | the docstring of `usable` says that the ranks are measured on random cores; `test_which_edges_grow` states its expected ranks once |

**Not taken**

| Item | Why |
|---|---|
| f12, C2 | what the condition numbers are after a real truncation is not settled (finding 6). A test would fix the direction of the sweep. After a negligible truncation all readings agree, and that is tested |
| f18 | waits for the choice in finding 1 |
| f36 | waits for the choice in finding 3 |
| f07, f17, f19, f21, f34, f35 in the frontend file | the frontend passes its arguments on, and has tests that each arrives. The rules themselves are tested on the backend |
| A, `test_which_edges_grow` in one test | the options are three ways to state one cut, and each subtest has its name |
| F, tests that stand in both files | the guidance asks for tests of both layers against the mathematics |
