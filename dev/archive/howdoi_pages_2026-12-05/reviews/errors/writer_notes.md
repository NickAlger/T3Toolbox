# Writer notes: `docs/howdoi/errors.md`

## Proposed landing-page entry

```markdown
**... fix a shape or rank error?** → [Shape and rank errors](errors.md)

- [find your error message, its cause and the fix](errors.md#how-do-i-fix-a-shape-or-rank-error)
- [look at the shape, ranks and stack shapes of an object](errors.md#look-at-an-object)
- [read the shape comment in a signature](errors.md#read-the-shape-comment-in-a-signature)
- [build a T3 from your own cores](errors.md#build-a-t3-from-cores), and
  [give ranks to a constructor](errors.md#ranks-for-a-constructor)
- [combine or stack T3s of different shapes or ranks](errors.md#combine-two-t3s)
- [mix ragged and uniform objects](errors.md#ragged-and-uniform-together)
- [tangent vectors at different frames, or with confused stacks](errors.md#tangent-vectors)
- [check raw backend data](errors.md#backend-raw-data)
```

Toctree entry: `errors`.

## Organization

By symptom, not by layer, as the scope asks: a table at the top maps the message (or its
recognizable part) to the cause and the fix, each row linking to the section that raises it. The
layers appear where the errors live: ragged T3s (constructor, ranks, two operands), uniform T3s
(mixing, padded sizes), tangent vectors (frames, stacks, construction, ragged/uniform), and the
backend (no checks; build the class to validate, `t3_core_shapes`, `UT3Masks` for uniform raw data).

## Programs

`errors_look`, `errors_signatures`, `errors_build`, `errors_operands`, `errors_uniform`,
`errors_tangent`, `errors_backend`. None needs jax, scipy or optax. `errors_signatures` prints the
source of `t3_conversions.t3_from_tensor_train` with `inspect.getsource`, so it changes if that
signature changes (deliberately: the guard then flags the page).

All messages printed are the library's own and identical on both exports and both Python
environments (checked by the four runs). The two numpy errors (`stack` of different ranks,
`t3_to_dense` of transposed cores) print only their type and a line of my own.

## Left out, and why

- Safe-mode numerical errors (orthogonality, gauge): `safety.md`, linked as a page. The
  same-frame check is numerical too, but its message reads like a structural one and users meet it
  while combining tangent vectors, so it has a short section here.
- Sampling, jets, fitting, packing: areas under change.
- jax: no jax-specific shape errors are shown (e.g. `vmap` over a stacked T3 on old jax, finding 51,
  is on `numpy_jax.md`).
- Weights (`T3Weights`, `T3FrameWeights` consistency errors): not a common route to a shape error;
  could be a short section later.
- `validate()`: it runs on construction, so calling it adds nothing for frozen objects; building
  the class is the check.

## Library behaviour that surprised me

1. (Corrected in r1.) `randn` takes `d` from the Tucker ranks and does not check lengths; `zeros`
   checks and says `Wrong number of TT ranks` / `Wrong number of Tucker ranks`. 
   `TuckerTensorTrain.randn((10, 11, 12), (3, 5), (1, 3, 2, 1))` returns a 2-mode T3 of shape
   `(10, 11)`, TT ranks `(1, 3, 2)`. `randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1, 1))` silently
   drops the extra TT rank. Backend `t3_core_shapes((10,11,12), (3,5,2), (1,3,2))` returns two TT
   core shapes. (On the page.)
2. `randn` / `zeros` with `d` TT ranks instead of `d + 1`: `IndexError: tuple index out of range`,
   which does not say what is wrong. (On the page.)
3. Ranks as numbers: `TuckerTensorTrain.randn((10,11,12), 3, (1,3,3,1))` gives `TypeError: object of
   type 'int' has no len()`; a number for the TT ranks gives `'int' object is not subscriptable`;
   `stack_shape=4` gives `TypeError: unsupported operand type(s) for +: 'int' and 'tuple'`;
   `MANIFOLD.randn(frame, stack_shape=4)` gives `'int' object is not iterable`. `t3svd` caps accept
   a number (consistent with finding 37).
4. **`x + ux` (ragged T3 plus uniform T3) does not raise.** It takes the scalar branch, returns a T3
   with every rank one larger and object-dtype TT cores, and fails only at `to_dense()` (`TypeError`)
   or `norm()` (`UFuncTypeError`). `x * ux` likewise returns a T3 at `x`'s ranks without raising.
   Same mechanism as finding 3. (On the page.)
5. **`MANIFOLD.frame(ux)` on a uniform T3 returns a frame without complaint**, of the T3 whose cores
   are the padded supercore slices: `T3Frame(shape=(12, 12, 12), down_ranks=(5, 5, 5),
   left_ranks=(3, 3, 3, 3))` for `x` of shape `(10, 11, 12)`. `MANIFOLD.randn` on it works too.
   (On the page.) The reverse, `UNIFORM_MANIFOLD.frame(x)`, raises `ValueError: not enough values to
   unpack (expected 4, got 2)`.
6. Unhelpful messages when ragged and uniform objects meet: `ux + x` and `ux.inner(x)`:
   `AttributeError: 'TuckerTensorTrain' object has no attribute 'N'`; `x.inner(ux)`:
   `NotImplementedError` (clear); `uu + u` (uniform tangent plus ragged):
   `AttributeError: 'T3Variations' object has no attribute 'masks'`; `u + uu`:
   `AttributeError: 'int' object has no attribute 'shape'`; `MANIFOLD.randn(uframe)`:
   `AttributeError: 'UT3Frame' object has no attribute 'variation_shapes'`. (Partly on the page.)
7. `T3Tangent(frame, x)` with a T3 in place of variations: `AttributeError: 'TuckerTensorTrain'
   object has no attribute 'variation_shapes'`; `T3Tangent(frame.data, v.data)` with raw data:
   `AttributeError: 'tuple' object has no attribute 'validate'`.
8. `u_k + u_c` (four vectors at one point plus one vector at each of four points; both
   `stack_shape (4,)`) raises "different tangent spaces: their frames have different core shapes"
   followed by every core shape of both frames (a very long line). (On the page, truncated.)
9. Rebuilding a uniform object from its raw data needs the mask holder:
   `UniformTuckerTensorTrain(*ux.data)` raises `AttributeError: 'tuple' object has no attribute
   'data'` (the raw masks are a tuple of arrays; the class wants `UT3Masks`). Same for `UT3Frame`,
   `UT3Variations`. (On the page, for the uniform T3.)
10. Backend functions do not validate: `t3_from_tensor_train` accepts cores stored as
    `(N, r_left, r_right)` and returns cores the frontend then rejects; `t3_to_dense` of transposed
    Tucker cores raises numpy's `operands could not be broadcast`; `t3_add` of different shapes
    raises numpy's concatenate error. There is no backend validator; building the class is the
    check. (On the page.)
11. `x == x` returns `True` (identity shortcut in `ExplicitEquality.__eq__`) while `x == y` raises.
    Deliberate in the source; mentioned here only because a quick test with `x == x` suggests `==`
    works.
12. `TuckerTensorTrain.stack` of different ranks: numpy's inhomogeneous-shape `ValueError`
    (finding 14, again) on numpy 2. **On numpy 1.22 (the `tttt` env) the error differs:** numpy
    builds an object array (with a `VisibleDeprecationWarning` on stderr) and the library raises
    `ValueError: Inconsistent TuckerTensorTrain. tt_cores[0] has less than 3 indices. shape=(2,)`.
    The page prints only the type, and the table gives both messages. `T3Frame.variation_shapes` on a stacked frame omits the stack axes, as
    `core_shapes` does on a stacked T3 (documented by the page, not a wart).
13. `T3Tangent.structure` is the frame's structure: its stack shape is the frame stack `C`, not the
    tangent's `K + C`.
14. (r1) On numpy 1.22, `stack` of different ranks also gives `could not broadcast input array
    from shape (3,3) into shape (1,)`, depending on the input. `x * ux` then `to_dense()` gives
    `unsupported operand type(s) for +: 'int' and 'UniformTuckerTensorTrain'`; on numpy 1.22 the
    late failures read `invalid data type for einsum` and `Cannot cast ufunc 'svd_n_s'`.
15. (r1) `UniformTuckerTensorTrain.from_t3(x, n=3)` with a Tucker rank 5 cuts the cores without an
    error (ranks `[3 3 2]`, different tensor), though the `stack` message itself suggests
    `from_t3(x, n=, r=)`. `N` too small does raise.
