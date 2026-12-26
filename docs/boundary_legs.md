# Boundary legs

A Tucker tensor train has two legs beyond its modes: the first TT rank `r0`, on the left of the
first TT core, and the last TT rank `rd`, on the right of the last one.

            r0        r1        r2       r(d-1)          rd
        b_L ---- G0 ------ G1 ------ ... ------ G(d-1) ---- b_R
                 |         |                    |
                 B0        B1                   B(d-1)
                 |         |                    |

A boundary leg is **closed** by contracting it with a vector (`b_L`, `b_R` above), or left **open**,
as a leg of the tensor. The T3 says nothing of what stands beyond its legs, its **environment**: the caller knows, and
tells a function that needs it, with two keyword arguments, `left_boundary=` and `right_boundary=`:

| Value | Meaning |
|---|---|
| `'ones'`, the default | the leg is closed with the vector of ones |
| an array, shape `(r,)` or `stack_shape + (r,)` | the leg is closed with that vector (one per stack element if stacked) |
| `'open'` | the leg is open: an axis of the tensor |

Most T3s have `r0 = rd = 1`, and then closing with ones changes nothing. A vector of the wrong size
raises `ValueError`.

Which functions need it:

- **A function that returns a value takes the environment**: `to_dense`, `norm`, `inner`, `apply`, `entries`, `probe`, a full
  `sum`, and the transposes and derivatives of these. The default is ones, whatever the size of the leg.
- **A function that returns a T3 or a frame keeps the legs**, and takes no such argument: `t3svd`, `x + y`, `segment`,
  `base_point`. Nothing closes a leg on the way. To close one, call `squash_tails`.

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
>>> x.to_dense(left_boundary='open', right_boundary='open').shape
(2, 10, 11, 12, 1)
>>> x.to_dense(left_boundary=b, right_boundary='open').shape
(10, 11, 12, 1)
>>> X = x.to_dense(left_boundary='open', right_boundary='open')
>>> bool(np.allclose(x.to_dense(left_boundary=b), np.einsum('a...z,a->...', X, b)))
True

```

[`squash_tails`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.squash_tails) contracts the
vectors into the end cores, so that a closed leg has size 1 and the closed tensor is unchanged: for
closing vectors `a` and `b`, `x.squash_tails(a, b).to_dense()` is `x.to_dense(a, b)`.

## What each kind of function does with them

| Function | Closed leg | Open leg (`'open'`) |
|---|---|---|
| `to_dense`, a full `sum` | contracted with its vector | an axis of the result |
| a partial `sum` (a T3) | an array is contracted into the end core; `'ones'` leaves the leg as it is | left as it is |
| `inner(other)` | with `'ones'`, each operand's leg closed with ones of its own size; with a **matrix** `M`, `Σ M[a, b] ⟨x_a, y_b⟩`, a row for each index of `self`'s leg and a column for each of `other`'s | contracted between the two operands, whose sizes must agree |
| `norm` | contracted first | the norm of the tensor with that leg as an axis |
| a tangent's `to_dense` | contracted with its vector | an axis of the result |
| `entries`, `apply`, `probe` of a T3 or a tangent, and their transposes | contracted with its vector, which may differ per sample ([below](#sampling)) | an axis of the value; a transpose's `c` carries it |

An inner product has two operands, so what the rest of the two networks contributes at an end is one matrix between the
two legs. `'open'` is the identity and `'ones'` is `1 1ᵀ`; to close the legs with vectors `a` and `b`, it is `np.outer(a, b)`. It is
also what a neighbouring pair of pieces sends: `np.einsum('ia,ib->ab', X, Y)` of the two pieces, their modes flattened into `i` and the leg at the cut
left open.

## Functions that keep the legs

The truncations (`t3svd`, `rank_adjustment_sweep`, `share`), the orthogonalizations, the frames (`t3_orthogonal_representations`,
`MANIFOLD.base_point`), sums and products, `segment`, `concatenate` and `reverse` are operations on chains. The legs of the
result are those of the input, and the caller closes the result, or the input. The ranks (`minimal_ranks`,
`continuation_ranks`, `manifold_dim`) are those of the tensor with its legs: a leg keeps its size and bounds the bonds next to it.

- A **truncation** never truncates a leg, and is the best approximation of the tensor with its legs. That is another
  tensor than the closed one: where the closed tensor is what you want, close first, `x.squash_tails(a, b).t3svd(...)`. Truncated
  with a wide leg and closed afterwards, it can be lost altogether.
- A **sum** `x + y` (ragged layer; [uniform](#the-uniform-layer)) shares the legs, so the two must have legs of the same sizes. As matrices of tensors between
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

    a(w)ᵀ T(w) b(w),       a(w) = incoming_left,  b(w) = incoming_right

The sampling functions name these arguments for what they hold: what comes in at each end. Read the chain as a **segment**
of a larger network. The boundary vectors are what the rest of that network, its
**environment**, contributes at the two end bonds; the default, ones, is the chain closed by itself. So a vector may
be one for all, or **one per sample** and stack element (`W + C + (r,)`, every axis written): the left vector of a piece
is what the piece to its left contributes for that sample. One vector per stack element, the same for every sample, is repeated over the
samples, `np.broadcast_to(a, W + a.shape)`, or contracted in first with `squash_tails(a)`.

| Argument | The value of sample `w` |
|---|---|
| `'ones'`, the default | `1ᵀ T(w) 1` |
| a vector, `(r,)` | `aᵀ T(w) b` |
| one per sample, `W + C + (r,)` | `a(w)ᵀ T(w) b(w)` |
| `'open'` | the leg is an axis of the value: `apply` and `entries` `W + C + (r0, rd)`, `probe` mode `i` `W + C + (r0, N_i, rd)`, each leg only where open (with a tangent's stack, `W + K + C + ...`) |

With both legs open, `apply` returns the transfer matrix `T(w)` itself, and every other answer is a contraction of
it. A transpose takes the same arguments: its `c` has the value's shape, open legs included, and its result (a
covector, or the corewise blocks) contracts them, so it has its usual shape. The ambient transposes take neither
argument: they take no tensor and no frame; they are adjoints on the dense space, where there is no chain to close.
A tangent's legs are its frame's `left_ranks[0]` and
`right_ranks[d]`.

Two pieces of a chain reproduce the whole: their transfer matrices multiply, and a piece sampled with its
neighbour's contribution as its boundary vector gives the whole's value. The sampling
engine gives that contribution under the name `'outgoing_right'` (from the piece on its right, `'outgoing_left'`), one
per sample:

```python
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.backend.sampling.sampling_variables as sampling_variables
>>> np.random.seed(0)
>>> x = t3.TuckerTensorTrain.randn((4, 5, 6, 7), (2, 3, 2, 3), (2, 3, 4, 3, 3))
>>> ww = [np.random.randn(5, N) for N in x.shape]                    # 5 samples: W = (5,)
>>> open_legs = dict(incoming_left='open', incoming_right='open')
>>> T = x.apply(ww, **open_legs)
>>> T.shape                                                           # one 2 x 3 matrix per sample
(5, 2, 3)
>>> a, b = x.segment(0, 2), x.segment(2, 4)
>>> Ta, Tb = a.apply(ww[:2], **open_legs), b.apply(ww[2:], **open_legs)
>>> Ta.shape, Tb.shape
((5, 2, 4), (5, 4, 3))
>>> bool(np.allclose(np.einsum('wak,wkb->wab', Ta, Tb), T))
True
>>> (message,) = sampling_variables.sampling_variables('apply', a.data, ww[:2], ('outgoing_right',))
>>> mu = message.plain                                                # the part that is not a derivative
>>> mu.shape                                                          # what a contributes at the cut, per sample
(5, 4)
>>> np.round(b.apply(ww[2:], incoming_left=mu), 4)
array([-1419.3337,    -6.8204,  -816.8046,  1389.8406,  -152.5105])
>>> np.round(x.apply(ww), 4)
array([-1419.3337,    -6.8204,  -816.8046,  1389.8406,  -152.5105])

```

### Pieces that exchange messages

A vector is enough for the value. The derivatives need more, since the rest of the network may move too: its cores along
the direction `p`, or its inputs along the seed `c` of a transpose. What a neighbour sends is then a **message**,

    BoundaryMessage(plain, dot, tilde, tilde_dot)

whose parts are the coefficients of `1, e1, e2, e1 e2` of one polynomial, where `e1` moves the cores along `p` and `e2` the inputs
along `c`. A part that is zero is `None` and need not be written, and a vector is the message that does not move. A piece sends
its message in the same form (`'outgoing_right'`, `'outgoing_left'`), so it goes into the next piece as it is.

Here a tangent varies in both pieces, and its probes `J p` are computed piece by piece. One exchange is enough: each piece
sends what it knows alone, and then samples itself with what it was sent.

```python
>>> import t3toolbox.manifold as t3m
>>> sample = sampling_variables.sampling_variables
>>> v = t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(x).frame)
>>> v1, v2 = v.segment(0, 2), v.segment(2, 4)
>>> ((to_right,), (to_left,)) = (
...     sample('probe', v1.frame.data, ww[:2], ('outgoing_right',), coordinates=v1.coordinates),
...     sample('probe', v2.frame.data, ww[2:], ('outgoing_left',), coordinates=v2.coordinates))
>>> to_right                                                          # its two parts are in the two bases of the cut
BoundaryMessage(plain=(5, 4), dot=(5, 4))
>>> Jp = v1.probe(ww[:2], incoming_right=to_left) + v2.probe(ww[2:], incoming_left=to_right)
>>> all(np.allclose(a, b) for a, b in zip(Jp, v.probe(ww)))
True

```

A transpose has the seed in both pieces, and its messages carry the tilde part:

```python
>>> c = [np.random.randn(*z.shape) for z in Jp]
>>> held = lambda part: sampling_variables.HeldVariables(JtJp_seed=tuple(part))
>>> ((to_right,), (to_left,)) = (
...     sample('probe', v1.frame.data, ww[:2], ('outgoing_right',), held=held(c[:2])),
...     sample('probe', v2.frame.data, ww[2:], ('outgoing_left',), held=held(c[2:])))
>>> to_right
BoundaryMessage(plain=(5, 4), tilde=(5, 4))
>>> g1 = v1.frame.probe_transpose(ww[:2], c[:2], incoming_right=to_left)
>>> g2 = v2.frame.probe_transpose(ww[2:], c[2:], incoming_left=to_right)
>>> g = v.frame.probe_transpose(ww, c)
>>> all(np.allclose(a, b) for k in (0, 1) for a, b in zip(g1.data[1][k] + g2.data[1][k], g.data[1][k]))
True

```

How many exchanges a quantity takes follows from what it is made of. A message with a seed that is itself computed, the
residual of a gradient or the `J p` of `Jᵀ J p`, is right only when that seed is, so there the plain and dot parts are
exchanged first, and then the tilde parts. For `apply` and `entries` each piece knows the value of the whole once it has the
plain part, and no tilde is exchanged. Which parts each quantity reads is a table in
[the sampling variables](sampling_variables.md#boundary-data), with the shapes and the bases. A held variable
(`HeldVariables`) depends on the messages it was computed with: hand it back only to a call with the same.

Not covered by these messages: the exact Hessian on the manifold, which also needs an inner product of two chains, and
shared Tucker factors, which couple every site of a group.

On the uniform layer a vector and each part of a message are as wide as the padded leg, an entry for each slot, both coming in and
going out ([below](#the-uniform-layer)). A uniform `probe` returns a `PackedVectors`, which keeps the mode edge last, so its
right leg cannot be open there; the backend's `ut3_sampling.ut3_probe` returns it as above.

## Segments

A segment ([`segment`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.segment)) is cut at interior
bonds, so its natural reading is with both legs open. The default closure with ones still applies to
it where a value is taken, `x.segment(1, 3).to_dense()`, and sums over those bonds, which is rarely what you want; pass `'open'`.

## Frames of tensors with wide legs

[`t3_orthogonal_representations`](#t3toolbox.tangent_vectors.t3_orthogonal_representations)
returns a frame of the tensor with its legs as axes: every core is orthonormal as a 3-tensor, and every center
alone in its slot is the tensor with its legs.

Each end of a frame has two sizes. The tensor's own legs are `left_ranks[0]` and `right_ranks[d]`; the other two,
`right_ranks[0]` and `left_ranks[d]`, are the outer legs of the end cores `R[0]` and `L[d-1]`. They are

    left_ranks[d]  = min(left_ranks[d-1] * down_ranks[d-1], right_ranks[d])
    right_ranks[0] = min(left_ranks[0], down_ranks[0] * right_ranks[1])

so they are smaller only when a leg is wider than the rest of the network can fill. At legs of size 1 all of them are 1.

```python
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.tangent_vectors as bvf
>>> np.random.seed(0)
>>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (3, 4, 1), (2, 3, 2, 5))
>>> p = bvf.t3_orthogonal_representations(x)
>>> p.frame.left_ranks, p.frame.right_ranks        # bond 3: 2 * 1 = 2 slots on the left, the leg's 5 on the right
((2, 3, 2, 2), (2, 3, 2, 5))
>>> bool(p.frame.is_orthogonal())
True
>>> X = x.to_dense(left_boundary='open', right_boundary='open')
>>> bool(np.allclose(p.to_t3().to_dense(left_boundary='open', right_boundary='open'), X))
True

```

A tangent at such a frame has the frame's legs `left_ranks[0]` and `right_ranks[d]`, and its `to_dense` takes the
two arguments as a T3's does. A closing vector is one for all, or one per base point: the environment is the point's, and the
tangents `K` at a point share it.

## The metric counts the legs in

Take the left basis of an orthonormal frame up to a bond, `Q[a, i, j]`, with `a` the left leg, `i` the modes and `j` the bond.
That the frame is orthonormal says

    sum over a and i of  Q[a, i, j] Q[a, i, k]  =  1 if j = k, else 0.

The leg is summed over like a mode. So the coordinate dot of gauged coordinates is the inner product of the tensors **with
their boundary legs**, and it is that for no other environment: closed with a vector, the same frame is no longer
orthonormal, and tangents that differ can have the same closed tensor. So the metric and the gauge (`MANIFOLD.inner`, `riesz`,
`gauged`, `pair`, `project_ambient`, `transport`, ...) take no boundary arguments. For the metric of the closed tensors, close the
point, take its own orthonormal frame, and move the vectors there ([below](#squashing-a-frame-or-a-tangent)).

With two operands (`project_ambient(frame, z)`, `transport(v, frame)`) the legs of the tensor are contracted with those of the
frame, so their sizes must agree. A dense `z` has no legs unless you give it some, so there `project_ambient` takes the two arguments:
with `'open'` the leg is an axis of `z`, the left one first and the right one last, as `to_dense` returns them; with ones (the
default) or a vector `a`, the result represents `v -> <v closed with a, z>`, as the gradient of a function of the closed tensor
does. On legs of size 1 that is the projection of `z`.

```python
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.manifold as t3m
>>> np.random.seed(0)
>>> legs = dict(left_boundary='open', right_boundary='open')
>>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (2, 2, 2, 3))
>>> p = t3m.MANIFOLD.base_point(x)
>>> u, v = t3m.MANIFOLD.randn(p.frame), t3m.MANIFOLD.randn(p.frame)
>>> round(float(t3m.MANIFOLD.inner(u, v)), 6)
6.102937
>>> U, V = u.to_dense(**legs), v.to_dense(**legs)
>>> U.shape                                            # the legs 2 and 3 first and last
(2, 5, 6, 7, 3)
>>> bool(np.isclose(t3m.MANIFOLD.inner(u, v), np.sum(U * V)))
True
>>> Z = np.random.randn(5, 6, 7)                       # a dense tensor without legs, read closed with ones
>>> z = t3m.MANIFOLD.project_ambient(p.frame, Z)
>>> bool(np.isclose(t3m.MANIFOLD.inner(z, v), np.sum(Z * v.to_dense())))
True

```

The optimizers and the local model work at boundary legs of size 1, a limitation: a start with a wide leg raises
`ValueError`. Squash it first (`x.squash_tails()`). On the uniform layer the one real slot of a leg may be any slot, and the result of a fit
has it in the same place.

## Squashing a frame or a tangent

`squash_tails(left_boundary, right_boundary)` on a [`T3Frame`](#t3toolbox.tangent_vectors.T3Frame.squash_tails),
a [`T3BasePoint`](#t3toolbox.tangent_vectors.T3BasePoint.squash_tails) or a
[`T3Tangent`](#t3toolbox.tangent_vectors.T3Tangent.squash_tails) contracts the vectors into every core that
carries the tensor's legs: `L[0]`, `U[0]` and the slot `H[0]` (`Hc[0]` of a base point) on the left, `R[d-1]`,
`U[d-1]` and `H[d-1]` on the right. The closed tensor does not change: `v.squash_tails(a, b).to_dense()` is
`v.to_dense(a, b)`, and a squashed base point's centers are the centers of the closed point. The far legs are
untouched, and `'open'` keeps a leg. A cotangent has no squash: closing maps vectors, and covectors go the other way.

Orthonormality and the gauge do not survive a squash on a wide leg. To come back to an orthonormal frame at the
closed point, make its base point and transport the squashed vector there; the transport is exact, since the closed
vector lies in the new tangent space:

    xc = MANIFOLD.base_point(x.to_t3().squash_tails(a, b))
    vc = MANIFOLD.transport(v.squash_tails(left_boundary=a, right_boundary=b), xc.frame)

```python
>>> a, b = np.random.randn(2), np.random.randn(3)
>>> w = u.squash_tails(a, b)
>>> w.frame.left_ranks, w.frame.right_ranks, bool(w.frame.is_orthogonal())
((1, 2, 2, 3), (2, 2, 2, 1), False)
>>> bool(np.allclose(w.to_dense(), u.to_dense(a, b)))
True
>>> xc = t3m.MANIFOLD.base_point(p.to_t3().squash_tails(a, b))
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
>>> u = t3m.MANIFOLD.randn(p.frame, entrywise=True)          # any coordinates, not gauged
>>> first, second = u.segment(0, 1), u.segment(1)
>>> first.shape, second.shape
((5,), (6, 7))
>>> g = type(u).concatenate([first.gauged(), second.gauged()])
>>> bool(g.is_gauged()), bool(np.allclose(g.to_dense(**legs), u.to_dense(**legs)))
(False, True)

```

## The uniform layer

A [`UniformTuckerTensorTrain`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain) takes the same two
arguments, with the same meanings. Its two legs are padded like every bond: each is `r` slots wide, and the end mask,
`masks.tt_edge_mask[0]` or `[-1]`, says which slots are real. **Slot `k` is component `k` of what stands beyond the leg**, and the real
slots may have gaps between them. So

- A closing vector has shape `(r,)` or `stack_shape + (r,)`, and entry `k` closes slot `k`. Its entries at slots that are not real are
  ignored. `'ones'` is ones on the real slots.
- An open leg is an axis of length `r`, zero at the slots that are not real. So the elements of a stack may have legs of different sizes.
- Between two operands, slot `k` of one meets slot `k` of the other, and a slot that is not real in both adds nothing. `inner` with an
  open leg needs both legs of one width: bring the narrower operand to it with
  [`widened`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.widened). A matrix between them is `(r, r_other)`.
  A projection onto a tangent space (`project_ambient`, `transport`) takes a tensor of any width.
- **A function that keeps the legs leaves their slots where they are**, gaps included: the orthogonalizations, the truncations
  (`t3svd`, `rank_adjustment_sweep`), the frame of a point and the retraction. The end masks of the result are those of
  the input. An interior bond is a basis of the chain's own, and a truncation orders its real slots, largest singular value first; a leg is
  shared with what stands beyond it. Only `squash_tails` changes a leg: to one real slot, slot 0. In a frame the
  tensor's legs are `left[0]`, as wide as the left basis, and `right[d]`, as wide as the right one.
- The T3 of a tangent ([`to_ut3`](#t3toolbox.uniform_tangent_vectors.UT3Tangent.to_ut3)) and
  [`pushforward`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.pushforward) have the point's legs, slot for slot. Their bonds are
  twice as wide, and so are their legs; the slots past the point's width are not real.
- **Uniform T3s are added by [`direct_sum`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.direct_sum)**, and the sum is in how the result is
  closed ([below](#adding-uniform-t3s)). `+`, `-` and `sum_stack` are ragged only.
- `allclose` compares two uniform T3s with their legs open, slot for slot, so both need one width `r`. Closed as `to_dense` closes them, it
  is `x.allclose(y, left_boundary='ones', right_boundary='ones')`, for any widths; that is the ragged default.
- [`segment`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.segment) keeps the padded widths;
  [`concatenate`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.concatenate) pads the pieces to
  common widths and requires the masks at each seam to agree slot by slot, since the join contracts slot with slot.
  The same holds on the uniform frames, base points, tangents and cotangents.

`to_t3` lists the real slots of a leg in ascending order, and `from_t3` puts them first. That is how a closing vector of a ragged T3
and one of a uniform T3 are related.

```python
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.uniform_tucker_tensor_train as ut3
>>> np.random.seed(0)
>>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (2, 2, 2, 1))
>>> y = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 2, 2), (1, 2, 2, 2))
>>> s = ut3.UniformTuckerTensorTrain.from_t3(x).direct_sum(ut3.UniformTuckerTensorTrain.from_t3(y))
>>> real = s.masks.tt_edge_mask[-1]                                       # a gap in the right end mask
>>> s.r, s.tt_ranks.tolist(), real.astype(int).tolist()
(4, [3, 4, 4, 3], [1, 0, 1, 1])
>>> t = s.t3svd(max_tt_ranks=3)[0]                                        # the bonds are truncated, the legs stay
>>> t.tt_ranks.tolist(), t.masks.tt_edge_mask[-1].astype(int).tolist()
([3, 3, 3, 3], [1, 0, 1, 1])
>>> b = np.random.randn(4)                                                # one entry for each slot of the right leg
>>> closed = s.to_dense(right_boundary=b)
>>> bool(np.allclose(closed, x.direct_sum(y).to_dense(right_boundary=b[real])))
True
>>> S = s.to_dense(right_boundary='open')
>>> S.shape, bool(np.all(S[..., ~real] == 0)), bool(np.allclose(S @ b, closed))
((4, 5, 6, 4), True, True)

```

### Adding uniform T3s

A sum that shares the legs, `x + y` on the ragged layer, widens the bonds and keeps the legs, while the legs of a uniform T3 are as wide as
its bonds. Nor does such a sum go with cutting: done on two pieces of a chain and joined, it has cross terms, the first piece of `x` with the second of
`y`. The direct sum joins the legs and the end masks end to end, `x`'s slots first, like every bond, and the direct sums of the pieces, joined, are the direct sum of the wholes.

What stands beyond the joined legs is what stood beyond each, joined in the same way. So the closing vectors are joined end to end:

| `x` is closed by | `y` is closed by | `x.direct_sum(y)`, closed by | is |
|---|---|---|---|
| ones | ones | ones, the default | the sum of the two tensors |
| `a`, `b` | the same `a`, `b` | `(a, a)`, `(b, b)` | the sum of the two tensors in one environment |
| `a_x`, `b_x` | `a_y`, `b_y` | `(a_x, a_y)`, `(b_x, b_y)` | the sum of the two closed tensors |

Each vector is as wide as its operand's leg. `squash_tails` with the joined vectors gives the sum with one-slot legs; do that before truncating it, since a truncation approximates
the tensor with its legs. The difference is `x.direct_sum(-y)`, and `direct_sum_stack` adds the elements of a stack, `k` of them closed by `np.tile(a, k)`.

```python
>>> ux, uy = (ut3.UniformTuckerTensorTrain.from_t3(z) for z in (x, y))
>>> a_x, a_y = np.random.randn(ux.r), np.random.randn(uy.r)
>>> total = ux.direct_sum(uy).squash_tails(np.concatenate([a_x, a_y]))      # the right legs closed with ones
>>> total.tt_ranks.tolist()
[1, 4, 4, 1]
>>> bool(np.allclose(total.to_dense(), ux.to_dense(a_x) + uy.to_dense(a_y)))
True

```
