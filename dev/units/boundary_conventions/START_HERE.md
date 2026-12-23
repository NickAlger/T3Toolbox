# U8 with U14, boundary legs: where it stands

_Updated 2026-12-22. **The design is decided and built**, but for one step: `inner` with a pair of vectors or a matrix (below). Then U9, which has its own design._

## State

The maintainer agreed to the design ("Let's go with the proposed design then"; "Agree with all your recommendations, go ahead and build it"). Two commits on `matcher-arc`:

| Commit | What |
|---|---|
| `f21715527` | `x + y`, `x - y` and `sum_stack` share the legs; `direct_sum` joins them; `from_canonical` gives legs of size 1; `x - y` evens out the scale by powers of 2; `x + 1.5` stops on wide legs and `t3_plus_scalar` takes the environment; `allclose` takes boundary arguments |
| `601f51fe5` | builders of T3s and frames, rank functions and the geometry have no boundary arguments; only the squash functions close a leg; a dense `z` in `project_ambient` is read in an environment; `'open'`, `'ones'` or an array, no `None`; `left_svd_tt_core` at the last core and `right_svd_tt_core` at the first refuse |

**Open: `inner`.** Today one array closes the leg of both operands. A matrix (what a neighbouring piece sends for an inner product) cannot be told from a vector for each element of a stack by its shape alone, so
accepting both under one argument is ambiguous. Asked of the maintainer: keep the single vector, add only the pair `(a, b)`, and let the matrix wait until U9 needs it.

**Learnt in the build**
- After the respelling, places that took any string for `'ones'` gave wrong numbers for `'open'` without a word. Test an end with `tt_operations.tt_boundary_is_open`, or compare with `== 'ones'`.
- `ut3_masking.ut3_boundary_vector` returns `'open'` for an open leg and an array otherwise.
- The augmented frames' layout checks read the right leg from the right store.
- `sum_stack` has no twin that joins the legs: call `direct_sum` on the elements.

The rest of this page is the design's record, written before the build.

## Read, in this order

1. `README.md` here, section "The framework": his decisions in his words.
2. `defaults_2026-12-22.html`: the rule, the inventory, five questions, the order of work. **The design as built.**
3. `framework_2026-12-22.html`: the reasons. Its parts 6, 7 and 9 are partly overtaken: a wide leg no longer "needs a statement", and `x + y` does not stop on wide legs.
4. `true_and_cut_ends_2026-12-22.html`: **not adopted** (a fact stored on the objects does not help the backend). Do not propose it again.
5. `checks/`: numpy checks of every claim. `docs/contributor/boundary_internals.md` before touching code.

## Decided (firm)

- Objects store nothing about their ends. A function takes the environment it needs, of the type of the message a neighbouring piece would send in that task.
- Defaults are local to each function, and name one fixed environment whatever the size of the leg. Ranks 1 and 0 are ordinary cases. Raising is acceptable where the meaning is unclear, but better avoided.
- Older and still firm: legs of any size stay legal; nothing closes a wide leg unasked; joining uniform T3s with different masks is refused.

## Proposed, then agreed and built

The rule: **a function that returns a value closes with ones; one that returns an object keeps its legs.** The answers I recommended:

| | Question | Recommended |
|---|---|---|
| 1 | `x + y`, `x - y`, `sum_stack` | share the legs (the sum of the matrices of tensors; 1 + 1 stays 1); the sum that joins legs gets a name of its own; `from_canonical` returns legs of size 1 |
| 2 | the geometry | loses its boundary arguments: the open environment is the only right one (50 functions) |
| 3 | `x + 1.5` on wide legs | stops |
| 4 | dense `Z` in `project_ambient` | read in the environment, ones by default: the tangent representing v -> <v closed, Z> |
| 5 | spelling | `'open'`, `'ones'` or an array; no `None` |
| 6 | separate: may `x - y` even out the scale of its cores? | yes. In float32 `(z - s).norm()` is off by 1e-1 of the norm at 7 modes, 4e-6 when evened (`t3_linalg.t3_even_out`); `allclose` already does it |

Order of work: sums and `from_canonical` on both layers; the objects' defaults and the spelling; the geometry without arguments, `allclose` with them; `inner` with a matrix or a vector for each operand; then U9.

## The type language (checked 2026-12-22, at his request; `checks/types_check.py`, `checks/returns.py`)

- **Values: no gap.** The bracketed legs `[(r[0],)]` say it. Spelling open as `'open'` is one line in the matcher (the tag is set from `None`).
- **`inner` with a matrix, or a pair of vectors: no gap** (`(rx[0], ry[0]) | C+(rx[0], ry[0])`, and a `Tuple` of two). A bare vector beside a matrix is refused as ambiguous: a pair must be a tuple.
- **Objects: a return depends on the call only where a function can also close.** Proposed (question 2b, open): object-returning functions lose their boundary arguments, as the geometry does; close first with
  `squash_tails(v, w)`. Then only the squash functions have a dependent return, and it stays a comment. The rank functions lose "only whether it is None is read" (30 comments).
- **The one gap:** ranks of their own with the ends of another object (`q[0] = r[0], q[d] = r[d]`), today a comment in about 25 signatures. It **widens** with question 1: `r[i]+r_other[i]` is checked exactly today and is
  wrong at shared ends. `squashed if self` still catches it at legs of size 1. A property word (`legs of self`) would close it and replace most of the 92 `squashed if x`. Recommended: not now.

## The survey (2026-12-22): `who_loses_the_argument_2026-12-22.html`, `checks/squash_first.py`

Oblivious objects can lose the argument (22 builders, 42 checks, 25 rank functions); values and **covectors (transposes, Hessians)** keep it. Agreed: an SVD step at the end core refuses.
For the build: `optimization/fitting.py` `_is_minimal` relies on the default of `compute_minimal_ranks` at rank 0; `method='t3svd'` of the projection refuses open legs; a frame's `has_minimal_ranks` with open legs skips the two far
legs (add that check); `tt_zipper_*` can use `start=`; `fv_operations.py` has an error text that recommends `base_point(x, left_boundary=...)`; `experimental/weights.py` forwards keywords to `t3svd`; a uniform leg of size 1 whose real
slot is not slot 0 is moved to slot 0 by closing and stays where it is when open.

## The sums: the plan (built)

- `x + y`: at each end the two legs are identified, slot by slot (uniform: real slots in order, as `ut3_inner` pairs them); different sizes raise. `sum_stack` the same. `from_canonical`: legs of size 1.
- `x - y`: `t3_even_out` on both first. Use factors that are exact powers of 2 (round the running sums of the logs), so that the scaling loses no bits; `stop_gradient` on the factors, else the gradient at a zero core is nan.
- Settled: the name `direct_sum`; `t3_plus_scalar` spreads the number as `a/|a|^2` (with `'open'`, added to every entry of the matrix of tensors).

## Facts worth not finding again

- In the 56 how-do-I programs the default closes a wide leg in 50 places; 47 come from a sum or `from_canonical`.
- At legs of size 1, `t3svd`, minimal ranks, base points and the metric give today's results with the legs kept (both layers). Sizes (0,1), (2,3), (4,1) work.
- A gradient of values closed with ones, then `riesz` with the legs open, is right. So is `project_ambient` of `1 (x) Z (x) 1`.
- Truncating with a leg open and closing afterwards can lose the closed tensor (error 1.0 against 1e-11): `x.squash_tails().t3svd()`; the docstring must say it.
- Adding pieces with shared legs and joining them is wrong, silently if the ranks agree; with joined legs it is right.
- `inner` with open legs on the uniform layer pairs real slots in order, and must: it has to agree with ragged.
- U9: plain, dot, tilde and tilde-dot are the coefficients of one polynomial message (`checks/polynomial_message.py`). Not enough for the exact Hessian on the manifold (a term that is an inner product of two
  chains; the lift needs a global norm) nor for shared factors.
- Open, small: a tangent's `to_dense` can read `(K, r)` as `C + (r,)`; the environment belongs to the point, so `C` is the natural stack.

## Done on 2026-12-22, all pushed on `matcher-arc`

U2 archived. U18, U13, U16 (`t3toolbox.experimental.weights`) and the mechanical part of U17. Two silent wrong answers on wide legs fixed (`README.md`). The full suite, the doctests, the docs build and CI on both numpy
versions passed on `f0f593696`; after it only notes, two names in `__all__` (docs build and doctests checked) and the archiving.
