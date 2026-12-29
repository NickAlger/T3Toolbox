# Tests of `pushforward` and `pushforward_boundaries`

`tests/uniform/test_pushforward.py` (frontend, 7 tests) and `tests/uniform/test_backend_pushforward.py` (backend, 10 tests); about 2 s together.

The expected tensor is the product rule: the tensor is linear in each of its `2 d` cores, so the derivative along `v` is the sum of the `2 d` tensors with one core replaced by its direction, each read by the reference module's `dense`. The legs are closed with random vectors.

## Findings

No wrong result, signature or docstring found. One small thing:

**A closing vector of a wrong width is refused without the function's name.** Other misfits name it.

```python
x, masks = ut3.randn((4, 5, 6), (2, 3, 2), (2, 2, 3, 3))
ut3.pushforward_boundaries(x, ut3.COREWISE.randn(x, masks), np.ones(2 * x.r))
# ValueError: the left boundary vector has shape (6,); the leg is 3 slots wide, real or not, so it needs shape (3,) or stack_shape + (3,) = (3,)
```

It comes from `_require_leg_width` in `backend/algebra/ut3_masking.py`, which other functions call too. The tests here ask only for the side, `left` or `right`.

## Results that stand only in the tests

None beyond the product rule above.

## In the older tests and left out

- `TestPushforward`: a central difference beside the sum over cores. The product rule is a theorem, and the docstring example runs the difference.
- `TestPushforward`: the corewise tangent methods are samples of the pushforward. That is a claim about the sampling methods, for their family. `d = 4`: three modes already have a first, an inner and a last core.
- `TestTheChainOfATangent`: cut in two and put back together. A claim about `segment` and `concatenate`, on any T3.
- `TestTheChainOfATangent`: `project_ambient` keeps the pushforward, and transport of it. For the family of those functions.
- `TestTheChainOfATangent`: the chain joined on open legs, `(I, 0)` and `(0, I)`, slot by slot. Here the matrices are compared with `(I, 0)` and `(0, I)` themselves, and the chain is tested for every slot of its legs.
- `TestCorewiseVectors`: equal to the ragged pushforward. The layers are not compared.

Reading them led to no added test: the rest of what they check was there.

## The fault script

| Target | Change | Tests | Wanted |
|---|---|---|---|
| `uniform.corewise_vectors.pushforward` | `forget:masks` | red | red |
| | `nudge`, `junk` | green | green |
| `uniform.corewise_vectors.pushforward_boundaries` | `ignore:left_boundary`, `ignore:right_boundary` | red | red |
| | `nudge` | green | green |
| | `junk` | green | nothing to change |
| `ut3_operations.ut3_pushforward` | `nudge` | green | green |
| | `junk` | green | nothing to change |
| `ut3_operations.ut3_pushforward_boundaries` | `ignore:left_boundary`, `ignore:right_boundary` | red | red |
| | `nudge` | green | green |
| | `junk` | green | nothing to change |
| `ut3_masking.ut3_pushforward_masks` | `forget:masks`, `ignore:K` | red | red |
| | `nudge`, `junk` | green | nothing to change |

Run again after the revision below, with the same result. Every line is as wanted, so none needs an answer. The files also pass at three other sets of seeds.

## The guidance page and the reference module

- The reference module has no generator for a vector of the core space. `random_vector` in the frontend file (three lines, with junk off the real slots and a stack `K`) is one; the families of the corewise sampling functions and of the corewise metric will want the same.
- "Padding" says to assert nothing about it. `pushforward_boundaries` returns `(a, 0)`, whose zeros stand at slots that the masks of the pushforward do not count as real. The function takes no masks and its signature states the zeros, so the tests check them as a stated result. In the backend, without masks, the zeros change the answer.

## After the check (`pushforward_check.md`)

Changed:

- `mask_rank_zero`, not seen before: the frontend's definition has a Tucker edge of rank 0 in one element of a stack, and the backend's masks have a test of edges without a real slot. The second also sees `late_bond_rank_zero`.
- `mask_in_place`, not seen before: a backend test that the caller's masks are left as they were. This function clears the ends of an array, so the mistake is a near one here.
- `late_slots_reversed`, not seen by the backend file: a backend test that reads the cores through `ut3_pushforward_masks`.
- Refusals: masks of another number of modes (frontend), and masks that are numbers (backend).
- The helper to study: the tests of the closing vectors now compare element by element, and `leg`, `a_KC` and `b_KC` are gone.
- The claim made twice: `test_they_close_the_pushforward` is removed. The definition of `pushforward` holds for every vector on its legs, and that of `pushforward_boundaries` says which vectors those are.

The four faults above were planted again by hand (wrapped functions, not the checker's edits). The backend file sees each of them. The frontend file sees the three others than `mask_in_place`, whose frontend masks are read-only.

Not taken:

- `masks` left out: Python refuses it, for every function with that argument. It is a row of a table of all of them.
- "Several claims", three tests of refusals: each is one table with named rows, and a red row says which misfit it is. Splitting by argument would only repeat the inputs.
- `core_check_dropped`, `mask_check_dropped` and `bnd_check_dropped` are not seen by the frontend file: the frontend's own check stands, so nothing is wrong there. The backend file sees them.
- The zeros of `(a, 0)` and `(0, b)`: a stated result of a function without masks, so the tests stay.
