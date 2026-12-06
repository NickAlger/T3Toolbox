# Corewise `mask=`: the plan

The maintainer's mini-arc (decision 189): an optional `mask=` on the corewise functions, wired into the uniform
classes. Light edits on a short side branch, one review, the gate. Every claim about today's behaviour below was
run (scripts in the session scratchpad; branch `graded-messages` at `3f5c8783`).

## 1. (a) The survey: `t3toolbox/corewise.py`

| function | what it does | does a mask help? | verdict |
|---|---|---|---|
| `corewise_add`, `_sub`, `_scale`, `_neg`, `_zeros_like`, `_map`, `_stack_scale` | leafwise arithmetic | No. They map entries to entries, so padding stays in the padding and nothing outside it is read. | no |
| `corewise_logical_not` | leafwise `not` | No, same reason. | no |
| `corewise_sum`, `_stack_sum` | sums over the given axes, keeping the tree | Not in practice. They sum over stack axes (gradient accumulation) and the padding stays where it was, so nothing reads it. No caller would pass a mask. | no |
| `corewise_dot` | collapses every axis to one scalar | Yes. It reduces every entry, so junk adds in. | **`mask=`** |
| `corewise_stack_dot` | a dot that keeps the leading `n_stack` axes | Yes, same reason. | **`mask=`** |
| `corewise_norm`, `_stack_norm` | `sqrt` of the dot | Yes (passed through to the dot) | **`mask=`** |
| `corewise_err`, `_relerr` | the norm of `X_true - X` (and its ratio) | Yes (passed through to the norm). No library caller today. | **`mask=`** |
| `corewise_equal` | exact equality of two trees, `False` on any mismatch | Yes. Today it reads the padding, and it uses numpy's `nan` rule. | **`mask=`** |

Seven functions get `mask=`. Three of them do the work (`equal`, `dot`, `stack_dot`); the other four pass it on.

## 2. (b) The argument

**Form.** `mask` is `None` or a tree with the same nesting as `X`. Each leaf is either a **host-numpy boolean
array** that broadcasts to the shape of the matching leaf of `X` (no larger than it), or `None`, meaning "no mask
on this leaf". `True` marks a real entry. `mask=None` at the top behaves like an all-`None` tree. Stacks need no
special case: a uniform supercore's elementwise mask already has the stack axes in it (`(d,)+K+C+(...)`, so the
ranks can differ per stack element), and a mask without them broadcasts across them. If the mask tree does not
match the tree of `X`, that is a caller error and raises `ValueError`. (It is not an inequality, so
`corewise_equal`'s "never raises" covers only `X` against `Y`.)

**Meaning.**
- `corewise_equal(X, Y, mask=M)`: the structure and leaf-shape checks are as today (any mismatch gives `False`).
  Inside the mask, entries must be equal, with numpy's rule for `nan` (a `nan` on a real slot is still unequal).
  Outside the mask, entries are ignored. Per leaf: `np.all(np.where(m, x == y, True))`.
- `corewise_dot` / `corewise_stack_dot`: entries outside the mask contribute exactly nothing. The mask is applied
  by selection **on each operand before the product**: `where(m, x, 0) * where(m, y, 0)`. Multiplying by the
  mask does not remove junk, because `0 * inf` is `nan`. Selecting the product instead, `where(m, x*y, 0)`, has
  the right values but a `nan` gradient. Measured under `jax.grad` with `nan`/`inf` padding: selecting the
  operands gives a finite gradient, selecting the product gives `nan`. The zero takes `x`'s dtype, and the array
  module is the data's (`xnp`). The mask stays host numpy (masks → `np`), so it folds into a compiled program as
  a constant.
- `norm`, `stack_norm`, `err`, `relerr`: pass `mask` through. In `err`, `nan - nan` in the padding is selected
  away by the norm.

**`mask=None` is today's code exactly.** The selection sits behind a Python `if m is not None` at the leaf, so
with no mask the traced program and the values are bitwise unchanged.

**Example signature** (the others follow the same pattern):

```python
def corewise_stack_dot(
        X:          NDArrayTree,              # tree; each leaf shape = stack_shape + (core dims)
        Y:          NDArrayTree,              # same tree structure / leaf shapes as X
        n_stack:    int,                      # number of leading stack axes kept (contract the rest)

        mask:       typ.Optional[NDArrayTree] = None,   # X's tree of HOST bool (or None) leaves, each broadcast to its leaf; True = real
) -> NDArray:  # array of shape = common stack_shape (scalar when n_stack==0); entries outside mask contribute 0
```

One way to get the elementwise mask of uniform supercores already exists: `ufv_operations._zero_the_padding`
applies the mask chokepoint (`ut3_apply_masks` / `ufv_apply_frame_masks` / `ufv_apply_variations_masks`) to
ones. The new code uses the same trick on host `np.ones(np.shape(sc))` (the shapes are static even under `jit`)
and takes `!= 0`. It lives in one private helper of about 6 lines in `backend/common.py`, next to `prefix_mask`:
`_real_slots(apply_masks, supercores, statics) -> tuple of HOST bool`. I leave `_zero_the_padding` itself alone,
because pointing it at host ones would change its compiled program. The weight classes need no helper: their
`masks.data` already have the supercores' shapes. `PackedVectors` already has `_real_slots(mode_sizes, N, ndim)`.

## 3. (c) The wiring

| # | method | file:line | mask from |
|---|---|---|---|
| 1 | `PackedVectors.corewise_equal` | `uniform_tucker_tensor_train.py:294` | `_real_slots(self.mode_sizes, self.N, ndim)` (existing) |
| 2 | `UniformTuckerTensorTrain.corewise_equal` | `uniform_tucker_tensor_train.py:688` | new helper with `ut3_masking.ut3_apply_masks` |
| 3 | `UT3Weights.corewise_equal` | `uniform_tucker_tensor_train.py:1698` | `self.masks.data` |
| 4 | `UT3Weights.allclose` | `uniform_tucker_tensor_train.py:1673` | `self.masks.data`: per family, `cw.corewise_stack_dot(a, b, 1+n_stack, mask=m).sum(axis=0)` replaces `sc * m` |
| 5 | `UT3Frame.corewise_equal` | `uniform_frame_variations_format.py:364` | new helper with `ufv_masking.ufv_apply_frame_masks` |
| 6 | `UT3Variations.corewise_equal` | `uniform_frame_variations_format.py:718` | new helper with `ufv_masking.ufv_apply_variations_masks` |
| 7 | `UT3Variations.allclose` | `uniform_frame_variations_format.py:692` | the same; the masked `stack_dot` replaces `apply_masks()` + `sq` |
| 8 | `UT3FrameWeights.corewise_equal` | `uniform_frame_variations_format.py:1408` | `self.masks.data` |
| 9 | `UT3FrameWeights.allclose` | `uniform_frame_variations_format.py:1384` | `self.masks.data`, as #4 |

In each `corewise_equal`, the masks (and shape) are still compared bitwise first. The supercores are then
compared under `self`'s mask; the masks are equal by then, so either object's mask would do. `UT3Tangent.corewise_equal`
(`uniform_manifold.py:284`) delegates to #5 and #6 and gets the change for free; only its docstring changes. In
the three `allclose` sites the reduction is per family, because Tucker and TT lead with `d` vs `d+1` for weights.
The verdict is a boolean, so a change in summation order does not matter there. Docstrings that say "incl.
padding" change at `uniform_manifold.py:390`, `uniform_frame_variations_format.py:333, 369, 701, 723, 1392` and
`uniform_tucker_tensor_train.py:297-301, 693, 1682`. The prose changes at `docs/numerical_contracts.md:39`,
`docs/glossary.md:678` and the message at `backend/common.py:555,570`.

**Not wired:**
- Every ragged site has no padding: `manifold.py:459-466, 484, 495, 1277, 1295`;
  `frame_variations_format.py:714-719, 1115-1125, 1199-1200, 1521-1531`; `tucker_tensor_train.py:2283, 5063-5073`;
  `backend/geometry.py:375, 614, 619`; `backend/fv_operations.py:1087, 1100`.
- `cw.corewise_equal(self.masks.data, other.masks.data)` (every uniform class): the masks *are* the structure,
  and comparing them all is the point.
- `UniformTuckerTensorTrain.allclose` and `UT3Frame.allclose`: these compare tensors through the norm and
  orthogonalization, not corewise.
- `backend/optimizers.py:2491` (`x_norm`, a display figure): the generic optimizer holds no masks.
- `UT3Tangent.corewise_inner` / `corewise_norm` / `allclose`, via `utv_corewise_inner`: see J2.

## 4. What a user sees change

Each item was measured today with `nan` in the padding and real slots untouched:
- **`corewise_equal(q, q)` becomes `True`** on `UniformTuckerTensorTrain`, `UT3Frame`, `UT3Variations`,
  `UT3Tangent`, `UT3Weights`, `UT3FrameWeights` and `PackedVectors` (all `False` today). Two objects that differ
  only in their padding (finite junk) become corewise-equal. A different width (`n`, `r`, `N`) is still `False`.
  **This changes a released behaviour** (2026.5.0 documents "bitwise incl. padding"; `PackedVectors` is
  branch-only).
- **`allclose` against the clean object becomes `True`** on `UT3Variations`, `UT3Weights`, `UT3FrameWeights` (all
  `False` today: the multiply in `sc * m` and `apply_masks` turns `nan` into `nan`). This is a bug fix. The
  documented behaviour ("padding don't-care") is unchanged. Finite junk already worked.
- Unchanged: `PackedVectors.allclose` (it already selects); every ragged class.

**J1 (maintainer's call): what `corewise_equal` means on uniform objects.** Options: (i) real slots only, as
above; (ii) keep it bitwise including padding, and wire the mask only into `allclose`. Recommendation: **(i)**.
Decision 189 records this as the answer to the question kept from K7. Under the equivalence contract the padding
is don't-care, so it is not part of what the object holds. Cost: a released behaviour changes, and three
assertions in `tests/test_packed_frontend.py` (166, 184, 185) flip. They pinned the old rule on purpose (K7).

**J2 (maintainer's call): `utv_corewise_inner`** (behind `UT3Tangent.corewise_inner` / `corewise_norm` /
`allclose` and the uniform geometries' `inner`, bound by the optimizers). Today it masks by multiplying, so a
tangent with `nan` in its padding has a `nan` corewise norm (measured). Routing it through
`cw.corewise_stack_dot(mask=)` reorders the sum: 49 of 50 random cases differed in the last bits, inside every
uniform optimizer's inner product. Recommendation: **leave it out of this slice**. Its multiply is the same one
in the chokepoints behind every uniform operation (projection, gauge and so on), so the fix belongs to the
backlog item on the padding rule, not here. Consequence: `UT3Tangent.allclose` still answers `False` with `nan`
in the variation padding, while `UT3Variations.allclose` answers `True`. If he wants them to agree now, the light
alternative is to keep its reduction and select instead of multiply: about 3 lines, bitwise unchanged for finite
padding.

## 5. The tests

- `tests/test_corewise.py`, a new class covering `equal`, `dot`, `stack_dot`, `norm`, `stack_norm`, `err` and
  `relerr`:
  - with a mask, each against a reference computed on the real entries only (`x[m]`);
  - with `mask=None`, bitwise equal to the call without the keyword;
  - `nan`, `inf` and finite junk outside the mask leave the answer unchanged;
  - a `nan` inside the mask still makes `equal` `False`;
  - a broadcast mask, `None` leaves, a stacked leaf with a per-stack-element mask, and a mismatched mask tree
    raising.
- `tests/test_equality_semantics.py`, for each of the seven uniform classes:
  - `nan` padding gives `corewise_equal(self)` `True`;
  - changing one real entry gives `False`;
  - a different width still gives `False`;
  - `allclose` is `True` against the clean object for the three wired `allclose` methods.
- `tests/test_packed_frontend.py`: flip 166, 184 and 185, and update `test_pickle`'s docstring (if J1 is (i)).
- `tests/test_dispatch.py`, one row:
  - `jax.jit` of `cw.corewise_stack_dot(..., mask=host_mask)`, with jax in and jax out and the right value;
  - `jax.grad` of the masked norm with `nan` padding, finite.
- Gate: the full suite (`-n 3`) and the docs doctests (the edited docstrings carry no new examples).

## 6. Left out, and why

- **The multiply chokepoints** (`ut3_apply_masks`, `ufv_apply_*_masks`) turn `nan` padding into `nan` for every
  uniform operation, `utv_corewise_inner` included (J2). Fixing that by selection is the backlog item on the
  padding rule, with bitwise effects across the layer.
- **`UniformTuckerTensorTrain.allclose` / `UT3Frame.allclose` with `nan` padding raise `LinAlgError`** (measured:
  an SVD in the orthogonalization). These compare tensors, not corewise. Same backlog item.
- **`optimizers.py:2491`'s `x_norm`** reads a uniform iterate's padding. That needs masks in the generic optimizer,
  and the junk reaches it only through the corewise geometry passing its start's padding through, the known gap
  G-2.
- **`mask=` on `corewise_sum` / `stack_sum` and the arithmetic functions**: no reader and no use (§1).
- **A public elementwise-mask builder** (e.g. a `real_slots()` method on each uniform class): new surface. The
  private helper is enough for the wiring.
- **A CHANGELOG entry**: it belongs to the branch's documentation slice (P19). The J1 change should be listed
  there, and I'll note it in the handover.

## 7. Expected size

| file | lines (about) |
|---|---|
| `t3toolbox/corewise.py` | +40 (7 signatures, 3 leaf branches, a mask-tree walk, docstring sentences; one doctest for `stack_dot`) |
| `t3toolbox/backend/common.py` | +7 (helper) +2 (message wording) |
| `t3toolbox/uniform_tucker_tensor_train.py` | +8 / -10 (sites 1 to 4, docstrings) |
| `t3toolbox/uniform_frame_variations_format.py` | +10 / -14 (sites 5 to 9, docstrings) |
| `t3toolbox/uniform_manifold.py` | 2 (docstrings) |
| `docs/numerical_contracts.md`, `docs/glossary.md` | 2 to 3 |
| tests | about +90, 3 flipped |

That is about 70 library lines net of docstrings, with no new module, class or public return type.
