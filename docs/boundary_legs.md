# Boundary legs

A Tucker tensor train has two legs beyond its modes: the first TT rank `r0`, on the left of the
first TT core, and the last TT rank `rd`, on the right of the last one.

            r0        r1        r2       r(d-1)          rd
        b_L ---- G0 ------ G1 ------ ... ------ G(d-1) ---- b_R
                 |         |                    |
                 B0        B1                   B(d-1)
                 |         |                    |

A boundary leg is **closed** by contracting it with a vector (`b_L`, `b_R` above), or left **open**,
as a leg of the tensor. A function whose result depends on how the legs are treated takes two
keyword arguments, `left_boundary=` and `right_boundary=`:

| Value | Meaning |
|---|---|
| `'ones'`, the default | the leg is closed with the vector of ones |
| an array, shape `(r,)` or `stack_shape + (r,)` | the leg is closed with that vector (one per stack element if stacked) |
| `None` | the leg is open: an axis of the tensor |

Most T3s have `r0 = rd = 1`, and then closing with ones changes nothing. A vector of the wrong size
raises `ValueError`.

## The dense tensor

An open leg is an axis of the result: the left leg before the modes, the right leg after.

```python
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> np.random.seed(0)
>>> x = t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 3), (2, 5, 5, 1))
>>> b = np.random.randn(2)
>>> x.tt_ranks
(2, 5, 5, 1)
>>> x.to_dense().shape
(10, 11, 12)
>>> x.to_dense(left_boundary=None, right_boundary=None).shape
(2, 10, 11, 12, 1)
>>> x.to_dense(left_boundary=b, right_boundary=None).shape
(10, 11, 12, 1)
>>> X = x.to_dense(left_boundary=None, right_boundary=None)
>>> bool(np.allclose(x.to_dense(left_boundary=b), np.einsum('a...z,a->...', X, b)))
True

```

[`squash_tails`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.squash_tails) contracts the
vectors into the end cores, so that a closed leg has size 1 and the closed tensor is unchanged: for
closing vectors `a` and `b`, `x.squash_tails(a, b).to_dense()` is `x.to_dense(a, b)`.

## What each kind of function does with them

| Function | Closed leg | Open leg (`None`) |
|---|---|---|
| `to_dense`, a full `sum` | contracted with its vector | an axis of the result |
| a partial `sum` (a T3) | an array is contracted into the end core; `'ones'` leaves the leg as it is | left as it is |
| `inner(other)` | with `'ones'`, each operand's leg closed with ones of its own size; with an array, both closed with it | contracted between the two operands, whose sizes must agree |
| `norm` | contracted first | the norm of the tensor with that leg as an axis |
| `t3svd`, `rank_adjustment_sweep`, `share` | contracted into the end core first, so the result has that leg of size 1 | kept as an outer leg, never truncated |
| `get_minimal_ranks`, `oversampled_ranks`, `continuation_ranks` | its minimal size is 1 | keeps its size, and bounds the bonds next to it |
| `left_svd_tt_core` at the last core, `right_svd_tt_core` at the first | the factor is contracted with the vector | raises |
| `t3_orthogonal_representations`, `MANIFOLD.base_point` | contracted into the end core first, so the frame has that leg of size 1 | kept: a frame of the tensor with that leg open ([below](#frames-of-open-tensors)) |
| the metric and the gauge of a frame: `inner`, `riesz`, `gauged`, ... | `'ones'` on a leg of size 1; a wider leg, or any array, raises | the metric of the tensors with that leg open ([below](#the-metric-and-the-gauge-need-each-leg-open-or-of-size-1)) |
| a tangent's `to_dense` | contracted with its vector | an axis of the result |
| `entries`, `apply`, `probe` of a T3 or a tangent, and their transposes | contracted with its vector, which may differ per sample ([below](#sampling)) | an axis of the value; a transpose's `c` carries it |

## Sums and products take no boundary arguments

`x + y`, `x - y`, `x * y`, scaling, `sum_stack`, `segment`, `concatenate` and `reverse` are operations
on chains. They keep the legs, and the caller closes the result. On frames, base points, tangents and cotangents,
`segment`, `concatenate` and `reverse` are such operations too ([below](#cut-and-join)).

- A **sum** `x + y` shares the legs, so the two must have legs of the same sizes. As matrices of tensors between
  their legs, the operands are added, and that is right whatever closes them. `sum_stack` is the same over a stack.
- A **direct sum** `x.direct_sum(y)` joins the legs: sizes `r0x + r0y` and `rdx + rdy`. It is the sum for the
  pieces of a chain: the direct sums of the pieces, concatenated, are the sum of the wholes. Closed with ones it is
  the sum of the operands closed with ones.
- A **number**, `x + 1.5`, needs legs of size 1. On a wide leg "1.5 more in every entry" depends on what stands beyond
  it, and an operator cannot be told: it raises. `t3_linalg.t3_plus_scalar(x.data, 1.5, a, b)` takes the closing vectors.
- A **product** `x * y` is the Kronecker product of the chains: its legs have sizes `r0x·r0y` and
  `rdx·rdy`. Closed with ones it is the product of the operands closed with ones.

```python
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> np.random.seed(0)
>>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (2, 2, 2, 3))
>>> y = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 2, 2), (2, 2, 2, 3))
>>> (x + y).tt_ranks, x.direct_sum(y).tt_ranks, (x * y).tt_ranks
((2, 4, 4, 3), (4, 4, 4, 6), (4, 4, 4, 9))
>>> a, b = np.random.randn(2), np.random.randn(3)
>>> bool(np.allclose((x + y).to_dense(a, b), x.to_dense(a, b) + y.to_dense(a, b)))
True
>>> pieces = [x.segment(*cut).direct_sum(y.segment(*cut)) for cut in ((0, 1), (1, 3))]     # add piece by piece
>>> bool(np.allclose(t3.TuckerTensorTrain.concatenate(pieces).to_dense(), (x.to_dense() + y.to_dense())))
True

```

## Sampling

`entries`, `apply` and `probe` contract a chain with a sample's inputs. For one sample `w` the chain becomes a
matrix `T(w)` between its two legs, of size `r0 × rd`, and the sampled value is

    a(w)ᵀ T(w) b(w),       a(w) = left_boundary,  b(w) = right_boundary

Read the chain as a **segment** of a larger network. The boundary vectors are what the rest of that network, its
**environment**, contributes at the two end bonds; the default, ones, is the chain closed by itself. So a vector may
be one for all, or **one per sample** and stack element (`W + C + (r,)`, every axis written): the left vector of a piece
is what the piece to its left contributes for that sample. One vector per stack element, the same for every sample, is repeated over the
samples, `np.broadcast_to(a, W + a.shape)`, or contracted in first with `squash_tails(a)`.

| Argument | The value of sample `w` |
|---|---|
| `'ones'`, the default | `1ᵀ T(w) 1` |
| a vector, `(r,)` | `aᵀ T(w) b` |
| one per sample, `W + C + (r,)` | `a(w)ᵀ T(w) b(w)` |
| `None` | the leg is an axis of the value: `apply` and `entries` `W + C + (r0, rd)`, `probe` mode `i` `W + C + (r0, N_i, rd)`, each leg only where open (with a tangent's stack, `W + K + C + ...`) |

With both legs open, `apply` returns the transfer matrix `T(w)` itself, and every other answer is a contraction of
it. A transpose takes the same arguments: its `c` has the value's shape, open legs included, and its result (a
covector, or the corewise blocks) contracts them, so it has its usual shape. The ambient transposes take neither
argument: they take no tensor and no frame; they are adjoints on the dense space, where there is no chain to close.
A tangent's legs are its frame's `left_ranks[0]` and
`right_ranks[d]`.

Two pieces of a chain reproduce the whole: their transfer matrices multiply, and a piece sampled with its
neighbour's contribution as its boundary vector gives the whole's value. That contribution is the far entry of the
sampling engine's left chain `mu[d]` (or of its right chain, `nu[0]`), one per sample:

```python
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.backend.sampling.sampling_variables as sampling_variables
>>> np.random.seed(0)
>>> x = t3.TuckerTensorTrain.randn((4, 5, 6, 7), (2, 3, 2, 3), (2, 3, 4, 3, 3))
>>> ww = [np.random.randn(5, N) for N in x.shape]                    # 5 samples: W = (5,)
>>> open_legs = dict(left_boundary=None, right_boundary=None)
>>> T = x.apply(ww, **open_legs)
>>> T.shape                                                           # one 2 x 3 matrix per sample
(5, 2, 3)
>>> a, b = x.segment(0, 2), x.segment(2, 4)
>>> Ta, Tb = a.apply(ww[:2], **open_legs), b.apply(ww[2:], **open_legs)
>>> Ta.shape, Tb.shape
((5, 2, 4), (5, 4, 3))
>>> bool(np.allclose(np.einsum('wak,wkb->wab', Ta, Tb), T))
True
>>> (mu,) = sampling_variables.sampling_variables('apply', a.data, ww[:2], ('mu',))
>>> mu[-1].shape                                                      # what a contributes at the cut, per sample
(5, 4)
>>> np.round(b.apply(ww[2:], left_boundary=mu[-1]), 4)
array([-1419.3337,    -6.8204,  -816.8046,  1389.8406,  -152.5105])
>>> np.round(x.apply(ww), 4)
array([-1419.3337,    -6.8204,  -816.8046,  1389.8406,  -152.5105])

```

The sampling engine (`sampling_variables`) takes the same two arguments. The boundary vector is the start of its plain
sweeps (`mu[0]`, `nu[d]`); every other start (the dot and tilde chains) the engine derives from it, and a caller
sets none. Its variables are stated, with the axes an open leg adds to each, in
[the sampling variables](sampling_variables.md#boundary-data). A held variable (`HeldVariables`) depends on the
boundary data it was computed with: hand it back only to a call with the same.

On the uniform layer a vector has the leg's real length and closes its real slots in order, and an outgoing `mu[d]` is
read at the real slots of its bond. A uniform `probe` returns a `PackedVectors`, which keeps the mode edge last, so its
right leg cannot be open there; the backend's `ut3_sampling.ut3_probe` returns it as above.

## Segments

A segment ([`segment`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.segment)) is cut at interior
bonds, so its natural reading is with both legs open. The default closure with ones still applies to
it and sums over those bonds, which is rarely what you want; pass `None`.

## Frames of open tensors

With a leg open, [`t3_orthogonal_representations`](#t3toolbox.tangent_vectors.t3_orthogonal_representations)
returns a frame of the tensor with that leg as an axis: every core is orthonormal as a 3-tensor, and every center
alone in its slot is the open tensor.

Each end of a frame has two sizes. The tensor's own legs are `left_ranks[0]` and `right_ranks[d]`; the other two,
`right_ranks[0]` and `left_ranks[d]`, are the outer legs of the end cores `R[0]` and `L[d-1]`. They are

    left_ranks[d]  = min(left_ranks[d-1] * down_ranks[d-1], right_ranks[d])
    right_ranks[0] = min(left_ranks[0], down_ranks[0] * right_ranks[1])

so they are smaller only when an open leg is wider than the rest of the network can fill. At a closed leg all of
them are 1.

```python
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.tangent_vectors as bvf
>>> np.random.seed(0)
>>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (3, 4, 1), (2, 3, 2, 5))
>>> p = bvf.t3_orthogonal_representations(x, left_boundary=None, right_boundary=None)
>>> p.frame.left_ranks, p.frame.right_ranks        # bond 3: 2 * 1 = 2 slots on the left, the leg's 5 on the right
((2, 3, 2, 2), (2, 3, 2, 5))
>>> bool(p.frame.is_orthogonal())
True
>>> X = x.to_dense(left_boundary=None, right_boundary=None)
>>> bool(np.allclose(p.to_t3().to_dense(left_boundary=None, right_boundary=None), X))
True

```

A tangent at such a frame has the frame's legs `left_ranks[0]` and `right_ranks[d]`, and its `to_dense` takes the
two arguments as a T3's does.

## The metric and the gauge need each leg open or of size 1

On a frame whose cores are orthonormal, the coordinate dot of gauged coordinates is the inner product of the tensors
**with their boundary legs open**, and the Riesz map and the projections are those of the open tensors. Closing a
wide leg with a vector changes the frame, and the coordinate metric cannot see through it. So every function that
uses the metric or the gauge takes the two arguments, and each leg must be open or of size 1:

| Argument | Leg of size 1 | Wider leg |
|---|---|---|
| `'ones'`, the default | as before | raises `ValueError`; the message names `None` and the way to close |
| `None` | the same numbers as `'ones'`; a dense input or output carries the leg as an axis of size 1 | the metric of the tensors with that leg open |
| an array | raises: close the point first | raises: close the point first |

It is a structural check: it raises in every mode, safe or not. The functions under it:
`MANIFOLD.inner`, `norm`, `riesz`, `project_ambient`, `transport`, `randn` (not with `entrywise=True`, whose
white noise does not depend on the legs), and the same on
`shared(MANIFOLD, s)` with `project_tied`; a tangent's `gauged`, `gauge_residual`, `is_gauged`, `normalized`,
`allclose`; a cotangent's `pair` and `allclose`; a frame's `minimal_ranks`, `tangent_space_dimension`,
`has_minimal_ranks`, `has_numerically_minimal_ranks` (a tensor's `minimal_ranks` and `has_minimal_ranks` do not
raise: they read only whether a leg is open). With two operands
(`project_ambient(frame, z)`, `transport(v, frame)`): with `'ones'` the frame's leg has size 1 and a leg of `z` or
`v` of any size is closed with ones; with `None` the leg is open on both and the sizes must agree. A dense `z` then
has the open legs as axes, the left one first and the right one last, as `to_dense` returns them.

```python
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.manifold as t3m
>>> np.random.seed(0)
>>> legs = dict(left_boundary=None, right_boundary=None)
>>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (2, 2, 2, 3))
>>> p = t3m.MANIFOLD.base_point(x, **legs)
>>> u, v = t3m.MANIFOLD.randn(p.frame, **legs), t3m.MANIFOLD.randn(p.frame, **legs)
>>> round(float(t3m.MANIFOLD.inner(u, v, **legs)), 6)
6.102937
>>> U, V = u.to_dense(**legs), v.to_dense(**legs)
>>> U.shape                                            # the legs 2 and 3 first and last
(2, 5, 6, 7, 3)
>>> bool(np.isclose(t3m.MANIFOLD.inner(u, v, **legs), np.sum(U * V)))
True
>>> t3m.MANIFOLD.inner(u, v)                           # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
ValueError: ManifoldGeometry.inner: the left boundary leg has size 2, and left_boundary='ones' would close it ...

```

The optimizers and the local model take no boundary arguments. A start given as a T3 has its legs closed with ones,
as `base_point` does by default: they fit the tensor closed with ones. A start given as a base point (`start_base_point=`,
`local_model(base_point=)`) must have boundary legs of size 1, since closing a frame changes it: squash the T3 first
(`x.squash_tails()`) and make its base point.

## Squashing a frame or a tangent

`squash_tails(left_boundary, right_boundary)` on a [`T3Frame`](#t3toolbox.tangent_vectors.T3Frame.squash_tails),
a [`T3BasePoint`](#t3toolbox.tangent_vectors.T3BasePoint.squash_tails) or a
[`T3Tangent`](#t3toolbox.tangent_vectors.T3Tangent.squash_tails) contracts the vectors into every core that
carries the tensor's legs: `L[0]`, `U[0]` and the slot `H[0]` (`Hc[0]` of a base point) on the left, `R[d-1]`,
`U[d-1]` and `H[d-1]` on the right. The closed tensor does not change: `v.squash_tails(a, b).to_dense()` is
`v.to_dense(a, b)`, and a squashed base point's centers are the centers of the closed point. The far legs are
untouched, and `None` keeps a leg. A cotangent has no squash: closing maps vectors, and covectors go the other way.

Orthonormality and the gauge do not survive a squash on a wide leg. To come back to an orthonormal frame at the
closed point, make its base point and transport the squashed vector there; the transport is exact, since the closed
vector lies in the new tangent space:

    xc = MANIFOLD.base_point(x.to_t3(), left_boundary=a, right_boundary=b)
    vc = MANIFOLD.transport(v.squash_tails(left_boundary=a, right_boundary=b), xc.frame)

```python
>>> a, b = np.random.randn(2), np.random.randn(3)
>>> w = u.squash_tails(a, b)
>>> w.frame.left_ranks, w.frame.right_ranks, bool(w.frame.is_orthogonal())
((1, 2, 2, 3), (2, 2, 2, 1), False)
>>> bool(np.allclose(w.to_dense(), u.to_dense(a, b)))
True
>>> xc = t3m.MANIFOLD.base_point(p.to_t3(), left_boundary=a, right_boundary=b)
>>> uc = t3m.MANIFOLD.transport(u.squash_tails(a, b), xc.frame)
>>> vc = t3m.MANIFOLD.transport(v.squash_tails(a, b), xc.frame)
>>> bool(xc.frame.is_orthogonal()), bool(np.allclose(uc.to_dense(), u.to_dense(a, b)))
(True, True)
>>> bool(np.isclose(uc.coordinate_dot(vc), np.sum(u.to_dense(a, b) * v.to_dense(a, b))))
True

```

## Cut and join

`segment(start, stop)` cuts a frame, a base point, a tangent or a cotangent: every store sliced to the sites
`start, ..., stop - 1`. `concatenate` joins pieces, and checks that both bases agree in size at each seam (on the
uniform layer, that the masks agree slot by slot). A piece's legs at the cut are interior bonds, so a piece is read
with them open. Orthonormality survives a cut and a join; the gauge does not survive a join, and neither do the
centers of base points made separately.

```python
>>> u = t3m.MANIFOLD.randn(p.frame, entrywise=True, **legs)          # any coordinates, not gauged
>>> first, second = u.segment(0, 1), u.segment(1)
>>> first.shape, second.shape
((5,), (6, 7))
>>> g = type(u).concatenate([first.gauged(**legs), second.gauged(**legs)])
>>> bool(g.is_gauged(**legs)), bool(np.allclose(g.to_dense(**legs), u.to_dense(**legs)))
(False, True)

```

## The uniform layer

A [`UniformTuckerTensorTrain`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain) takes the same two
arguments, with the same meanings. Its boundary legs are padded like every bond, so a leg's length is its number of
**real slots**, `tt_ranks[0]` or `tt_ranks[-1]`, not the padded width `r`:

- A closing vector has the leg's real length, shape `(k,)` or `stack_shape + (k,)`, and closes the real slots in
  order. An open leg in a dense result is an axis of that length.
- The end masks may have gaps: `direct_sum` concatenates them, as `+` does the interior masks, and `from_t3`
  keeps the legs as they are. A closed leg is brought to one real slot, slot 0, by `squash_tails`, and by the
  truncation tools (`t3svd`, `rank_adjustment_sweep`), which close it first; an open leg is kept.
- An open leg is contracted between two operands real slot by real slot, so their real lengths must agree; their
  gaps and padded widths need not. A closing vector or an open leg needs one length across a stack.
- [`segment`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.segment) keeps the padded widths;
  [`concatenate`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.concatenate) pads the pieces to
  common widths and requires the masks at each seam to agree slot by slot, since the join contracts slot with slot.
  The same holds on the uniform frames, base points, tangents and cotangents.
- The metric's rule reads a uniform leg's real slots: one real slot is size 1, wherever it sits in the mask.

```python
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.uniform_tucker_tensor_train as ut3
>>> np.random.seed(0)
>>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (2, 2, 2, 1))
>>> y = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 2, 2), (1, 2, 2, 2))
>>> s = ut3.UniformTuckerTensorTrain.from_t3(x).direct_sum(ut3.UniformTuckerTensorTrain.from_t3(y))
>>> s.tt_ranks.tolist(), s.masks.tt_edge_mask[-1].astype(int).tolist()   # a gap in the right end mask
([3, 4, 4, 3], [1, 0, 1, 1])
>>> b = np.random.randn(3)                                                # the right leg's real length
>>> bool(np.allclose(s.to_dense(right_boundary=b), x.direct_sum(y).to_dense(right_boundary=b)))
True

```
