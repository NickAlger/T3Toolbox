# Tests of the ranks that a uniform T3 can use

Files: `tests/uniform/test_minimal_ranks.py` (21 tests: `minimal_ranks`, `has_minimal_ranks`, `oversampled_ranks`, `rank_adjustment_sweep`) and `tests/uniform/test_backend_minimal_ranks.py` (5 tests: `ut3_rank_adjustment_sweep`). Together about 4.5 s, imports included. They also pass at ten other seeds, and in the mode that checks signatures (0 findings).

The definition used throughout: the rank needed at an edge is the matrix rank of the dense tensor, legs open, between the two sides of that edge; for a group, of its matricizations side by side. The cores are random, so this is what the structure can use.

## Findings

No function returned a wrong result. Three texts are not quite right.

**1. The backend docstring promises an orthogonality that holds only for some inputs.** `ut3_rank_adjustment_sweep` says "`'right_to_left'` returns a **right-orthogonal** result". Where the Tucker cores of the input are not orthonormal, those of the result are not either:

    x, m = random_t3(np.random.default_rng(0), (4, 5, 6), n=4, r=5)
    y, ym = ut3.rank_adjustment_sweep(x, m)          # the frontend, which calls it
    ut3.is_right_orthogonal(y, ym)                   # False: B B^T differs from I by 3.7; the TT cores are right-orthogonal

The frontend's signature comment and `docs/t3svd_minimal_ranks.md` have the condition. The backend docstring should too.

**2. With a real sharing group, the direction does not matter for the ranks.** The frontend docstring says that surplus ranks may stay unless `x` is orthogonal the other way round. That is true without sharing. With a group, one sweep in either direction reached the minimal ranks in all of 12502 random rank structures (left-to-right rank arithmetic, `compute_raw_sweep_ranks` against `compute_minimal_ranks`); without one, 2324 of 6664 kept a surplus. The grouped sweep goes over the chain both ways. I observed this and did not prove it, and no test asserts it. The docstring is safe but could say so.

**3. `oversampled_ranks` can return ranks above the padded widths** (`x.n`, `x.r`), which is right, but its docstring does not say it. That of `continuation_ranks` does, with the way out (`widened`).

## Results that stand only in the tests

- *Random cores need the largest rank that any cores of these sizes need.* A rank below the largest is a polynomial condition on the entries, so it has probability zero. That this rank is what the inequalities of `docs/t3svd_minimal_ranks.md` give is stated there, and is what the tests check, on 60 random structures at a time.
- *A sweep and a second one back reach the minimal ranks from any input* (`test_there_and_back`). The TT cores that the first leaves are orthogonal in the direction the second needs, whatever the Tucker cores are. The backend docstring says it too, and the checker counted ranks in 20000 random cases without an exception.

## Older tests: what is taken over, and what is left out

Taken over after reading them: there and back on any input, one rank for each of two groups.

| Left out | Why |
|---|---|
| ranks, masks and tensors equal to those of the ragged layer | the uniform layer is defined on its own; the expected values are dense |
| vectors on the boundary legs, legs closed by `squash_tails` first | the tensor is compared with its legs open, which decides every way to close them |
| `t3svd` with caps, then the sweep | the inputs are built left-orthogonal with surplus ranks, which is all that the sweep sees of a `t3svd` |
| results of other functions (`retract`, `base_point`, orthogonalizations, ...) keep minimal ranks | a claim about those functions |
| frames: `minimal_ranks`, dimension of the tangent space | other functions |
| hand-worked ranks of single structures, a trivial partition equal to no sharing | they test `compute_minimal_ranks`, in `tests/backend/test_ranks.py` |
| `p` that is `True` or a float | refused today with `ValueError`, in the function of `ranks.py`; only `p < 0` is tested here |

## The fault script

Every fault was seen, and no allowed change turned a test red.

| Function | forget:masks | ignore:sharing | ignore:direction | force:direction | nudge | junk |
|---|---|---|---|---|---|---|
| `minimal_ranks` | seen | seen | | | nothing to change | nothing to change |
| `has_minimal_ranks` | seen | seen | | | nothing to change | nothing to change |
| `oversampled_ranks` | seen | seen | | | nothing to change | nothing to change |
| `rank_adjustment_sweep` | seen | seen | seen | seen | ok | ok |
| `ut3_rank_adjustment_sweep` | seen | seen | seen | seen | ok | nothing to change |

"Nothing to change": the first three return integers or booleans. The last returns bare arrays, which the script does not recognize as a T3, so junk in its padding was not tried; the tests read it through the returned masks only.

## The guidance page and the reference module

- `random_t3(r=2)` fails with numpy's "Cannot take a larger sample than population", since the default legs are 2 and 3. A width below 3 needs `legs=` or `tt_ranks=`. A line in its docstring would do.
- `tied` needs `x` drawn with `junk=1.0`; the docstring says so, and it is easy to forget.
- The matrix rank of a dense tensor at each edge (`needed_ranks`, some ten lines) is written in both files. The T3-SVD tests have a similar one. It may be worth a place in the reference module.

## After the check

`minimal_ranks_check.md` planted 36 faults, of which the frontend file missed seven. I planted those seven again: the frontend file now sees all of them. The fault script was run again on the five functions, and its table is as above.

| Item of the check | What changed |
|---|---|
| fault 1, I1: the ceiling of a group is taken once | the first element of `many_t3s` has fixed ranks that need it twice |
| faults 2, 3: gaps looked for in some places only | new test `test_gaps_in_some_places` |
| fault 4, I3: `n_i > N_i` noticed only above the largest mode | the mode sizes of `many_t3s` are now (5, 6, 5, 5): ranks are above their own mode size and never above the largest |
| faults 5, 6: one mode, and minimal ranks, returned as they came | two more inputs in `test_minimal_from_orthogonal`. That the real slots come first is now asserted wherever the tensor is |
| fault 7, I4: the width shrinks | `test_widths_and_precision` has `n > N` and `n_i > N_i`, and compares the tensor in single precision too. The backend's `test_same_tensor` compares the shapes of the arrays, and sees the fault as well |
| I2, I5: the check of mode sizes hidden by another | the modes now differ in size alone. With that check taken out, both files fail |
| A1: a wrong reason in `test_there_and_back` | it is the TT cores that are orthogonal, and the docstring says so |
| H2: ranks to be worked out by hand | a row for each element, with the ranks it needs beside it |
| `has_minimal_ranks`, unequal ranks of a group in one element | the test has a stack of two, and expects `[True, False]` |
| wording | `test_rank_zero` has one edge of rank 0, `G[1] = 1.0`, and the four tests without a claim have one |

Not taken:

- **Faults 2 to 5 in the backend file.** They are faults of the backend function, and the frontend tests run the same lines and see them. The same inputs a second time would catch nothing more. The cost is that the backend file run alone does not notice them.
- **S, several claims in the `test_minimal_*`.** They are one statement about one result, and a failure names the part. `test_a_group_has_one_rank` and `test_singular_values_that_are_zero` stay whole too: each is one loop over named cases.
- **D1, the same claims in both files.** Both layers are public. The helper that both write out is a matter for the reference module (above).
- **D2, the tensor in `test_there_and_back`.** One line; ranks mean little if the tensor is not known to be the same.
- **TT cores orthogonal on any input.** Only `docs/t3svd_minimal_ranks.md` promises it, and the signature does not. What it is good for, the minimal ranks after a second sweep, is tested.
