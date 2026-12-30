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
  `base_point`. Nothing closes a leg on the way. To close one, call `squash_tails`. The T3 of a tangent has a second block beside each leg
  ([below](#the-t3-of-a-tangent)).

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

If a leg of the whole is open, the seed has an axis for it at every mode, and so what a piece sends depends on the slot of the
leg. To get the messages, make the slots one more axis of the samples, the last one, with the same inputs for every slot; the
piece at that end closes the leg of slot `k` with the unit vector `e_k`. That piece then takes the message as it comes, beside
its open leg. For the other piece the slots stay samples, and its result sums over them:

```python
>>> r = v.frame.right_ranks[-1]                                       # the right leg is open
>>> c = [np.random.randn(5, N, r) for N in x.shape]
>>> ww_slots = [np.repeat(w[:, None], r, axis=1) for w in ww]         # samples and slots, W = (5, 3)
>>> c_slots = [np.moveaxis(c_i, -1, 1) for c_i in c]
>>> e = np.broadcast_to(np.eye(r), (5, r, r))                         # e[w, k] is the unit vector of slot k
>>> ((to_right,), (to_left,)) = (
...     sample('probe', v1.frame.data, ww_slots[:2], ('outgoing_right',), held=held(c_slots[:2])),
...     sample('probe', v2.frame.data, ww_slots[2:], ('outgoing_left',), held=held(c_slots[2:]), incoming_right=e))
>>> to_right                                                          # an axis for the slots, after the 5 samples
BoundaryMessage(plain=(5, 3, 4), tilde=(5, 3, 4))
>>> g1 = v1.frame.probe_transpose(ww_slots[:2], c_slots[:2], incoming_right=to_left)
>>> g2 = v2.frame.probe_transpose(ww[2:], c[2:], incoming_left=to_right, incoming_right='open')
>>> g = v.frame.probe_transpose(ww, c, incoming_right='open')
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
No value of a tangent reads the end cores `R[0]` and `L[d-1]`. A message from a neighbouring piece that holds the varied core passes through them, and in [the T3 of a tangent](#the-t3-of-a-tangent)
their outer legs are the second block of each boundary leg.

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
uniform layer, that the same slots are real in both pieces, since slot `k` meets slot `k`). A piece's legs at the cut are interior bonds, so a piece is read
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

## The T3 of a tangent

A tangent vector is a sum over the site of its varied core. With `a`, `b` closing the point's legs, and the Tucker cores left out, it is a chain with one form of core at every site:

        a H R R b + a L H R b + a L L H b  =  [a, 0] [L, H] [L, H] [L, H] [0]
                                                     [0, R] [0, R] [0, R] [b]

On a bond, the first block says that the varied core has not been passed yet, and the second that it has. `pushforward` is the same chain with `[[G, dG], [0, G]]`.

**A boundary leg has both blocks, like every bond.** Its sizes are `rL[0] + rR[0]` on the left and `rL[d] + rR[d]` on the right; for `pushforward`, `2 r0` and `2 rd`. For what stands beyond a leg may
move too. The chain is the coefficient of `ε` in `(a + ε a')(X + ε dX)(b + ε b')`, where `dX` is the tensor of the tangent, and a closing vector has a part of order 1 and a part of order `ε`:

        (a, a') chain (b', b)  =  a dX b  +  a' (R[0] ... R[d-1]) b  +  a (L[0] ... L[d-1]) b'

| Leg | First block | Second block |
|---|---|---|
| left, closed by `(a, a')` | order 1 | order `ε`, as wide as the left leg of `R[0]` |
| right, closed by `(b', b)` | order `ε`, as wide as the right leg of `L[d-1]` | order 1 |

- **The tensor of the tangent, closed with `a` and `b`, is the chain closed with `(a, 0)` and `(0, b)`.** The zeros are entries of the closing vectors: `(a, a')` and `(a, 0)` give different tensors.
  With ones for `a` and `b` these are not ones on the whole leg. `'ones'`, the default of the functions that take a value of a T3, would add the two other terms, so give the two vectors.
- **A piece cut from the chain is a chain of the same form**, and what its neighbour sends across the cut, a part of order 1 and a part of order `ε`, fits its leg slot for slot. A leg of one block would
  be a chain that can only stand at the end of the network, in an environment that does not move.
- **`R[0]` and `L[d-1]` enter no tangent whose environment does not move.** They are the cores through which the messages of order `ε` pass.

The functions of a tangent that return a value (`to_dense`, `apply`, `entries`, ...) take `a` and `b` themselves, and add the zeros.

The environment is the point's, `a` and `b`. What differs is how an object is attached to it: a point directly, the chain of a tangent by the matrices `[I, 0]` and `[0, I]`, which take `a` to
`(a, 0)` and `b` to `(0, b)`. For the tasks a user meets, with code:
[How do I close the boundary legs of a tangent vector?](howdoi/closing_tangents.md) On both layers one function gives the vectors and the matrices, and another the chain with the matrices contracted into it:

| For a tangent `v`, and a corewise vector `w` at `x` | What it gives | When |
|---|---|---|
| [`v.to_t3_boundaries(a, b)`](#t3toolbox.tangent_vectors.T3Tangent.to_t3_boundaries), [`x.pushforward_boundaries(w, a, b)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.pushforward_boundaries); uniform: [`v.to_ut3_boundaries(a, b)`](#t3toolbox.uniform_tangent_vectors.UT3Tangent.to_ut3_boundaries), [`x.pushforward_boundaries(w, a, b)`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.pushforward_boundaries) | the vectors `(a, 0)` and `(0, b)` that close the chain | the environment is given by closing vectors of the point |
| the same functions with `'open'`, `'open'` | the matrices `(I, 0)` and `(0, I)`: row `k` closes the chain where the environment is slot `k` of the point's leg | the chain is joined to another object on the point's legs: on the uniform layer, the boundary arguments of `project_ambient`, and the matrix between two legs in `inner` |
| [`v.to_t3_fixed_environment()`](#t3toolbox.tangent_vectors.T3Tangent.to_t3_fixed_environment), [`x.pushforward_fixed_environment(w)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.pushforward_fixed_environment); uniform: [`ut3.tangent_to_ut3_fixed_environment(v, masks)`](#t3toolbox.uniform.tangent_vectors.tangent_to_ut3_fixed_environment), [`ut3.pushforward_fixed_environment(x, w, masks)`](#t3toolbox.uniform.corewise_vectors.pushforward_fixed_environment) | the tensor `dX` as a T3 with the legs of `x`, closed by `a` and `b` | it is added to `x`, or truncated: the retraction truncates this T3 of `x + v` |

A retraction gives a point again, closed by what closes `x`, and `transport` a tangent at the new point, in the same environment. A projection is orthogonal for the tensors with their legs as axes: closed
with an `a` and a `b` afterwards, it is not in general the projection of the closed tensor. For that, squash first.

```python
>>> dX = u.to_t3_fixed_environment()                         # u is a tangent at x, whose legs have sizes 2 and 3
>>> u.to_t3().tt_ranks, dX.tt_ranks
((4, 4, 4, 6), (2, 4, 4, 3))
>>> bool(np.allclose(u.to_t3().to_dense(*u.to_t3_boundaries(a, b)), u.to_dense(a, b)))
True
>>> bool(np.allclose((x + dX).to_dense(a, b), x.to_dense(a, b) + u.to_dense(a, b)))
True

```

## The uniform layer

A [`UniformTuckerTensorTrain`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain) takes the same two arguments, with the same meanings. Its legs are padded like every bond: each is
`r` slots wide, and the end mask, `masks.tt_edge_mask[0]` or `[-1]`, says which slots are real. They need not be the first ones.

**Slot `k` of a leg is component `k` of what stands beyond it.** So whatever meets a leg has an entry for each slot, real or not:

| What meets the leg | Shape | At a slot that is not real |
|---|---|---|
| a closing vector | `(r,)` or `stack_shape + (r,)`; in sampling `(r,)`, or one per sample with every axis written, `W + stack_shape + (r,)` | its entry is ignored; `'ones'` is ones on the real slots |
| a part of a [message](#pieces-that-exchange-messages) | every axis written, `F + W + stack_shape + (r,)`, with a tangent's `K` before `stack_shape` where the part has it, and an axis for the slots of an open leg at the other end where it differs between them ([the shapes](sampling_variables.md#boundary-data)); not `(r,)` | its entry is ignored |
| nothing, the leg is `'open'` | an axis of length `r` | padding: read the axis at the real slots, which may differ between the elements of a stack |
| a matrix between it and the leg of another tensor, in `inner` | `(r, r_other)` | its entries there are ignored |
| the leg of another tensor or of a frame | any two widths | it must not be real in the other either ([below](#where-two-legs-meet)) |

In [`t3toolbox.uniform`](#t3toolbox.uniform) the two conversions to a dense tensor are the exception. In [`to_dense`](#t3toolbox.uniform.tucker_tensor_train.to_dense) and
[`tangent_to_dense`](#t3toolbox.uniform.tangent_vectors.tangent_to_dense) an open leg is an axis over its real slots only, in the order of the slots, as on the ragged layer: every entry of
the result is an entry of the tensor. A stack with an open leg is refused there, since its elements may have legs of different ranks; convert them one at a time, with
[`map_over_stack`](#t3toolbox.tucker_tensor_train.map_over_stack). Sampling with an open
leg keeps the axis of length `r`, of which only the real slots hold values, so that it runs over a stack and under `jit`.

A ragged T3 has no slots to spare. `from_t3` puts the components of its leg in the first slots, so its closing vector `a` closes the uniform T3 as
`np.pad(a, (0, r - len(a)))`. `to_t3` lists the real slots in ascending order, so a vector `b` of the uniform T3 closes the ragged one as `b[real]`.

```python
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.uniform_tucker_tensor_train as ut3
>>> np.random.seed(0)
>>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (2, 2, 2, 1))
>>> y = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 2, 2), (1, 2, 2, 2))
>>> ux, uy = (ut3.UniformTuckerTensorTrain.from_t3(z) for z in (x, y))
>>> s = ux.direct_sum(uy)
>>> real = s.masks.tt_edge_mask[-1]                                       # the right leg: slot 1 is not real
>>> s.r, s.tt_ranks.tolist(), real.astype(int).tolist()
(4, [3, 4, 4, 3], [1, 0, 1, 1])
>>> b = np.random.randn(4)                                                # one entry for each slot
>>> closed = s.to_dense(right_boundary=b)
>>> bool(np.allclose(closed, s.to_t3().to_dense(right_boundary=b[real])))
True
>>> S = s.to_dense(right_boundary='open')
>>> S.shape, bool(np.allclose(S[..., real] @ b[real], closed))
((4, 5, 6, 4), True)

```

### What an operation does to the legs

An interior bond is a basis of the chain's own, and a truncation orders its real slots, largest singular value first. A leg is shared with what stands beyond it, so **no
function moves a leg's slots**. Where an operation changes the legs, it does to them what it does to every bond, and the closing vectors change in the same way:

| Operation | The legs of the result | It is closed by |
|---|---|---|
| a multiple, the orthogonalizations, `t3svd`, `rank_adjustment_sweep`, the frame of a point, the retraction | the same slots, the same end masks | the same vectors |
| [`direct_sum`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.direct_sum), [`direct_sum_stack`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.direct_sum_stack) | joined end to end | the vectors joined end to end |
| [`widened`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.widened), [`narrowed`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.narrowed) | slots that are not real, appended or dropped | the vectors with anything appended, or cut |
| the T3 of a tangent ([`to_ut3`](#t3toolbox.uniform_tangent_vectors.UT3Tangent.to_ut3)), [`pushforward`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.pushforward) | two blocks, like the bonds: the point's left leg is the first block of the left one, its right leg the second block of the right one, and the other block of each is for a message of order `ε` ([above](#the-t3-of-a-tangent)) | `(a, 0)` and `(0, b)` |
| [`reverse`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.reverse) | swapped | the vectors, swapped |
| [`segment`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.segment) | at a cut, the bond that was cut | what the neighbouring piece contributes |
| [`concatenate`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.concatenate) | those of the first and the last piece; where two pieces meet, the same slots must be real in both | the outer pieces' vectors |
| [`squash_tails`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.squash_tails) | the leg is contracted; what is left is one real slot, slot 0 | nothing: it is closed |

Ones on the real slots stay ones on the real slots in every row but the T3 of a tangent. The same holds on the uniform frames, base points, tangents and cotangents, for the operations they have. A frame has the tensor's legs in
`left[0]`, as wide as the left basis, and `right[d]`, as wide as the right one.

```python
>>> t = s.t3svd(max_tt_ranks=3)[0]                                        # the bonds are truncated, the legs stay
>>> t.tt_ranks.tolist(), t.masks.tt_edge_mask[-1].astype(int).tolist()
([3, 3, 3, 3], [1, 0, 1, 1])
>>> bool(np.allclose(s.widened(r=6).to_dense(right_boundary=np.append(b, [7.0, 7.0])), closed))
True

```

### Where two legs meet

Slot `k` of one is joined to slot `k` of the other, so **the same slots must be real in both**. It is the uniform form of the ragged rule that the two sizes agree, and a mismatch raises `ValueError`:
`[1, 0, 0, 1, 0]` does not fit `[1, 1, 0, 0, 0]`, although each has two real slots. The width of a uniform object is how many slots it stores, and a slot that is not stored is not real: `widened` gives the same object. So the widths may differ, `[1, 0, 1]` fits `[1, 0, 1, 0, 0]`,
and a real slot past the other's width is a mismatch: it does not fit `[1, 0, 1, 0, 1]`. The joins of `t3toolbox.uniform` and of the backend ask for more: the pieces are stored at one
set of widths, and `widened` brings them there first.

| Where | The two legs |
|---|---|
| `inner` with `'open'`, `allclose` with `'open'` | the left legs of the two T3s; the right legs |
| `project_ambient`, `transport` | the left leg of the T3, or of the tangent's frame, and the frame's `left[0]`; the right leg and `right[d]` |
| `concatenate` | the right leg of a piece and the left leg of the next; of frames, their left masks at the seam, and their right masks |

A leg that is closed, by ones, a vector or a message, meets no other leg, and the entries of what closes it are ignored at slots that are not real. In `inner`, a matrix between two legs that do not fit says what is
joined to what.

The methods make this comparison. The raw functions `ut3_inner` and `ut3_inner_product` see no masks and cannot: two open legs need one width there, and legs
whose real slots differ are summed over the slots real in both, with no error. Compare them first, with
[`ut3_require_same_slots`](#t3toolbox.backend.algebra.ut3_masking.ut3_require_same_slots).

```python
>>> bool(np.allclose(ux.inner(ux.widened(r=6), 'open', 'open'), x.inner(x, 'open', 'open')))      # one leg, at two widths
True
>>> ux.inner(uy, left_boundary='open')
Traceback (most recent call last):
...
ValueError: ut3_inner_product: the left leg of x and the left leg of y do not fit: their real slots differ at slots [1] ([1, 1] and [1, 0]). Slot k of one leg is joined to slot k of the other, so the same slots must be real in both.
>>> bool(np.isclose(ux.inner(uy, left_boundary=np.eye(ux.r, uy.r)), np.sum(x.to_dense('open')[0] * y.to_dense('open')[0])))      # what both have
True

```

### The T3 of a uniform tangent

The two blocks of a leg are `left[0]` and `right[0]` side by side, and `left[d]` and `right[d]`, each with its real slots ([above](#the-t3-of-a-tangent)). The zeros of the closing vectors stand in real slots.

```python
>>> import t3toolbox.manifold as t3m
>>> p = t3m.MANIFOLD.base_point(ux)                                       # legs of sizes 2 and 1
>>> v = t3m.MANIFOLD.randn(p.frame)
>>> z = v.to_ut3()
>>> z.masks.tt_edge_mask[[0, -1]].astype(int).tolist()                    # left[0] and right[0]; left[d] and right[d]
[[1, 1, 1, 1], [1, 0, 1, 0]]
>>> a, b = np.random.randn(ux.r), np.random.randn(ux.r)
>>> bool(np.allclose(z.to_dense(*v.to_ut3_boundaries(a, b)), v.to_dense(a, b)))
True
>>> joined = type(z).concatenate([v.segment(0, 1).to_ut3(), v.segment(1).to_ut3()])      # the chains of two pieces, joined at the cut
>>> bool(joined.allclose(z, left_boundary='open', right_boundary='open'))
True
>>> left, right = v.to_ut3_boundaries('open', 'open')
>>> left.astype(int).tolist(), right.astype(int).tolist()                 # [I, 0] and [0, I]
([[1, 0, 0, 0], [0, 1, 0, 0]], [[0, 0, 1, 0], [0, 0, 0, 1]])
>>> bool(t3m.MANIFOLD.project_ambient(p.frame, z, left_boundary=left, right_boundary=right).allclose(v))      # v is in the tangent space
True

```

### Adding uniform T3s

The recipe is a direct sum, and then the closing. With ones, the default, `x.direct_sum(y)` is the sum of the two tensors. In a known environment, squash it with the closing
vectors of the operands joined end to end, each as wide as its operand's leg:

```python
>>> bool(np.allclose(ux.direct_sum(uy).to_dense(), x.to_dense() + y.to_dense()))
True
>>> a_x, a_y = np.random.randn(ux.r), np.random.randn(uy.r)
>>> total = ux.direct_sum(uy).squash_tails(np.concatenate([a_x, a_y]))    # the right legs closed with ones
>>> total.tt_ranks.tolist()
[1, 4, 4, 1]
>>> bool(np.allclose(total.to_dense(), ux.to_dense(a_x) + uy.to_dense(a_y)))
True

```

Two T3s in one environment `a`, `b` are closed by `(a, a)` and `(b, b)`, and `k` elements of a stack, added by `direct_sum_stack`, by `np.tile(a, k)`. The difference is
`x.direct_sum(-y)`. Squash a sum before truncating it, since a truncation approximates the tensor with its legs.

`+`, `-` and `sum_stack` are ragged only. A sum that shares the legs keeps them and widens the bonds, and here a leg is as wide as the bonds. Nor does it go with cutting: done on
two pieces of a chain and joined, it has cross terms, the first piece of `x` with the second of `y`.
