# Cutting and joining

A Tucker tensor train can be cut at any bond, and so can a frame, a base point, a tangent vector or a covector. Each piece is an
object of the same kind as the whole, and pieces that fit join back into it.

After a cut, each piece is the **environment** of the other: all that one piece needs to know of the other reaches it through the
bond that was cut. An end of a chain is the same situation. It is a cut whose other piece the caller holds, and so the functions
of the library take what that piece contributes as arguments.

## A chain can be cut at any bond

    r0        r1        r2        r3        r4             r0        r1        r2         r2        r3        r4
     ---- G0 ----- G1 ----- G2 ----- G3 ----                ---- G0 ----- G1 ----          ---- G2 ----- G3 ----
          |        |        |        |            cut            |        |                     |        |
          B0       B1       B2       B3           at r2          B0       B1                    B2       B3
          |        |        |        |                           |        |                     |        |

`segment(start, stop)` takes the cores at the sites `start, ..., stop - 1`, unchanged. `concatenate` puts the cores of the pieces
one after the other. The legs of a piece at the cut were interior bonds a moment ago, so they have the sizes of those bonds.

For a T3, **the whole is the product of its pieces, contracted over the bond that was cut**:

```python
>>> import numpy as np
>>> import t3toolbox as t3t
>>> np.random.seed(0)
>>> x = t3t.TuckerTensorTrain.randn((4, 5, 6, 7), (2, 3, 3, 2), (2, 3, 4, 3, 2), stack_shape=(2,))    # two T3s, with wide legs
>>> x1, x2 = x.segment(0, 2), x.segment(2, 4)
>>> x1.tt_ranks, x2.tt_ranks
((2, 3, 4), (4, 3, 2))
>>> legs = dict(left_boundary='open', right_boundary='open')
>>> X1, X2 = x1.to_dense(**legs), x2.to_dense(**legs)
>>> X1.shape, X2.shape                                                # stack, left leg, modes, right leg
((2, 2, 4, 5, 4), (2, 4, 6, 7, 2))
>>> bool(np.allclose(np.einsum('saijk,skmnb->saijmnb', X1, X2), x.to_dense(**legs)))
True
>>> t3t.TuckerTensorTrain.concatenate([x1, x2]).corewise_equal(x)
True

```

Read a piece with its cut legs `'open'`, as here. The default closes a leg with ones, which on a cut bond is a sum over the bond,
and rarely what you want.

## Each piece is the environment of the other

Contract everything in piece 2 that a value of the whole needs. What is left is an array `s` on the cut bond, and piece 1 closed
with `s` gives the value of the whole:

    a ---- G0 ----- G1 ----- G2 ----- G3 ---- b     =     a ---- G0 ----- G1 ---- s
           |        |        |        |                          |        |
           B0       B1       B2       B3                         B0       B1            s ----  =  ---- G2 ----- G3 ---- b
           |        |        |        |                          |        |                             |        |
           w0       w1       w2       w3                         w0       w1                            B2       B3
                                                                                                        |        |
                                                                                                        w2       w3

What `s` is depends on how the value depends on the tensor:

| The value is | For example | What a piece contributes on the cut bond |
|---|---|---|
| linear in the tensor | an entry, an apply, a probe, `to_dense` | a vector, in sampling one for each sample |
| quadratic, or an inner product of two tensors | `norm`, `inner` | a matrix, with one index on the bond of each tensor |

The vector is what the piece gives when it is sampled with its cut leg open:

```python
>>> ww = [np.random.randn(5, N) for N in x.shape]                     # 5 samples
>>> s = x2.apply(ww[2:], incoming_left='open')
>>> s.shape                                                           # samples, stack, the cut bond
(5, 2, 4)
>>> bool(np.allclose(x1.apply(ww[:2], incoming_right=s), x.apply(ww)))
True

```

The matrix is the inner product of piece 2 with itself over everything but the cut bond:

```python
>>> Y2 = x2.to_dense(left_boundary='open')
>>> M = np.einsum('sjmn,skmn->sjk', Y2, Y2)
>>> bool(np.allclose(x1.inner(x1, right_boundary=M), x.norm()**2))
True

```

So these arguments are one idea:

- `left_boundary=` and `right_boundary=` say what the environment contributes at the two ends: a vector, `'ones'` (the default),
  or `'open'`; in `inner`, also a matrix. [Boundary legs](boundary_legs.md) says what each function does with them.
- `incoming_left=` and `incoming_right=` are the same for the sampling functions, where the vector may differ from sample to sample.
  For derivatives, where the environment may move too, it becomes a
  [message with more than one part](boundary_legs.md#pieces-that-exchange-messages).

An object stores nothing about its environment. The caller knows it, whether it is another piece or whatever stands beyond the
end of the whole chain.

## Where pieces meet

Index `k` of one leg is summed with index `k` of the other. So two legs that meet must have **the same size**, and pieces must have
the same stack; `concatenate` raises `ValueError` otherwise.

**On the uniform layer** arrays and masks are cut and joined separately, by methods of the same names, and a join asks two things:

- *The same real slots.* Slot `k` meets slot `k`, so the same slots must be real in both legs, and not only the same number of
  them. Only the masks can tell. The arrays alone join without an error, so join the masks too.
- *One set of padded widths* for all pieces. `widened` brings a piece to larger widths without changing its tensor.

```python
>>> import t3toolbox.uniform as ut3
>>> x, x_masks = ut3.randn((4, 5), (2, 3), (2, 3, 4))
>>> y, y_masks = ut3.randn((6,), (4,), (4, 3))
>>> (x.N, x.n, x.r), (y.N, y.n, y.r)
((5, 3, 4), (6, 4, 4))
>>> ut3.UT3Supercores.concatenate([x, y])                             # Error! different widths  # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
    ...
ValueError
>>> z = ut3.UT3Supercores.concatenate([x.widened(N=6, n=4), y])
>>> z_masks = ut3.UT3Masks.concatenate([x_masks.widened(n=4), y_masks])
>>> X, Y = ut3.to_dense(x, x_masks, right_boundary='open'), ut3.to_dense(y, y_masks, left_boundary='open')
>>> bool(np.allclose(ut3.to_dense(z, z_masks), np.einsum('ijk,km->ijm', X, Y)))
True
>>> wrong = ut3.UT3Supercores.concatenate([x, x])                     # rank 4 meets rank 2: the arrays cannot tell
>>> ut3.UT3Masks.concatenate([x_masks, x_masks])                      # Error! the masks can  # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
    ...
ValueError

```

**In frames and tangents** every edge has an arrow, towards the varied core `H`, and an arrow that leaves one core enters the next:
`->L->L->` and `->L->H<-R<-` fit, and `->L-><-R<-` does not. A bond of a frame therefore has two bases, one for each direction, with sizes
`left_ranks` and `right_ranks` that may differ. At a cut both must fit: left meets left, and right meets right.

## Cutting a tangent

A tangent vector is a sum over the site of its varied core ([frame and coordinates](frame_variations.md)). With left cores `L`,
right cores `R`, the varied core `H`, closing vectors `a` and `b`, and the Tucker cores left out, at four sites:

    v  =  a H R R R b  +  a L H R R b  +  a L L H R b  +  a L L L H b

Cut in the middle, every term is a piece on the left joined to a piece on the right:

    v  =  (aHR)(RRb)  +  (aLH)(RRb)  +  (aLL)(HRb)  +  (aLL)(LHb)

       =  (aHR + aLH)(RRb)  +  (aLL)(HRb + LHb)

       =        v1 R2       +        L1 v2

Here `v1`, `v2` are the tangents of the two pieces, `L1` is the chain of left cores of piece 1, and `R2` the chain of right cores of
piece 2. So **a tangent is not the product of its pieces**. A piece carries all three of its chains (left, right and varied), so
nothing is lost in a cut.

**This is the product rule, with `H` as the derivative.** Mark every `H` with `ε`, multiply the two pieces, and keep the coefficient of `ε`:

    (aLL + ε (aHR + aLH)) (RRb + ε (HRb + LHb))   =   (aLL)(RRb)  +  ε (v1 R2 + L1 v2)  +  ε² (aHR + aLH)(HRb + LHb)

The terms kept are those with exactly one `H`. At a frame they are also the only ones that fit. Every edge has an arrow, towards the
varied core. So a piece on the left ends in the right basis if it holds `H`, and in the left basis if it does not; a piece on the
right is the other way round:

| The term | The left piece ends in | The right piece begins in | At the cut |
|---|---|---|---|
| one `H`, in piece 1: `(aHR)(RRb)`, `(aLH)(RRb)` | the right basis | the right basis | fits |
| one `H`, in piece 2: `(aLL)(HRb)`, `(aLL)(LHb)` | the left basis | the left basis | fits |
| no `H`: `(aLL)(RRb)` | the left basis | the right basis | does not fit: `->` meets `<-` |
| two `H`: `(aHR)(HRb)` and three more | the right basis | the left basis | does not fit: `<-` meets `->` |

Nothing is dropped for being small: the other five products cannot be formed. The rule on dense tensors, at a cut whose two bases
have different sizes:

```python
>>> MANIFOLD, T3 = t3t.MANIFOLD, t3t.TuckerTensorTrain
>>> p = MANIFOLD.base_point(T3.randn((4, 5, 6, 3), (2, 3, 3, 2), (2, 3, 9, 2, 3)))
>>> v = MANIFOLD.randn(p.frame, entrywise=True)                       # any coordinates, not gauged
>>> v1, v2 = v.segment(0, 2), v.segment(2, 4)
>>> v1.frame.left_ranks[-1], v1.frame.right_ranks[-1]                 # the two bases of the cut bond
(9, 6)
>>> L1 = T3(v1.frame.down_tucker_cores, v1.frame.left_tt_cores)
>>> R2 = T3(v2.frame.down_tucker_cores, v2.frame.right_tt_cores)
>>> V, V1, V2, L1, R2 = (z.to_dense(**legs) for z in (v, v1, v2, L1, R2))
>>> bool(np.allclose(np.tensordot(V1, R2, 1) + np.tensordot(L1, V2, 1), V))
True

```

A **base point** has the same nuance. Each piece holds the centers at its own sites, so the point is `c1 R2`, and also `L1 c2`, where
`c1`, `c2` are the tensors of the pieces; it is not `c1 c2`. The centers of base points made separately are not the centers of the
joined point.

What survives:

| | A cut | A join |
|---|---|---|
| The frame is orthonormal | yes | yes: it is a property of each core alone |
| The coordinates are gauged | yes | no |

For the TT coordinates, the gauge asks that `H` is orthogonal to `L` at every site **but the last**. A join
turns the last site of piece 1 into an interior one, where nothing had been asked of it. The tensor is right all the same. What is lost is what the gauge is for: with `v` gauged as a whole,
`v1 R2` and `L1 v2` are orthogonal and the squared norms of the pieces add up, and with pieces gauged on their own they do not:

```python
>>> g = v.gauged()
>>> g1, g2 = g.segment(0, 2), g.segment(2, 4)                         # gauged, then cut
>>> bool(g1.is_gauged()), bool(g2.is_gauged())
(True, True)
>>> bool(np.isclose(MANIFOLD.norm(g1)**2 + MANIFOLD.norm(g2)**2, MANIFOLD.norm(v)**2))
True
>>> h1, h2 = v1.gauged(), v2.gauged()                                 # cut, then gauged
>>> h = type(v).concatenate([h1, h2])
>>> bool(h.is_gauged()), bool(np.allclose(h.to_dense(**legs), V))
(False, True)
>>> bool(np.isclose(MANIFOLD.norm(h1)**2 + MANIFOLD.norm(h2)**2, MANIFOLD.norm(v)**2))
False

```

## The T3 of a tangent: two blocks on every bond

The sum over the site of the varied core can be written as one chain, with one form of core at every site:

    a H R R b  +  a L H R b  +  a L L H b      =      [a, 0] [L, H] [L, H] [L, H] [0]
                                                             [0, R] [0, R] [0, R] [b]

This is [`to_t3`](#t3toolbox.tangent_vectors.T3Tangent.to_t3). On a bond, the first block says that the varied core is still to come,
and the second that it has passed. The first is in the left basis and the second in the right one, so the ranks grow to `rL + rR`.

It is the product rule again, written with matrices. A number `p + ε q` with `ε² = 0` multiplies as the matrix `[[p, q], [0, p]]`:
the top right entry of a product is the derivative of the product. The core `[[L, H], [0, R]]` is that matrix, with the two forms
of one piece on its diagonal: `L` where the varied core is still to come, and `R` where it has passed. In the cores, where there is
no gauge, both are the core itself: [`pushforward`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.pushforward) is the chain
with `[[G, dG], [0, G]]`.

**This chain is the product of its pieces**, as the tangent was not. The product of the cores of piece `k` is `P_k`:

    P_1 P_2  =  [L1, v1] [L2, v2]  =  [L1 L2,  L1 v2 + v1 R2]
                [ 0, R1] [ 0, R2]     [    0,          R1 R2]

The top right corner is the rule for `v` above. Cut anywhere, each piece is a chain of the same form, with both blocks on its legs.

The environment extends in the same block form. Take `v` closed with `a` and `b`. What piece 2 contributes on the cut bond is

    [L2, v2] [0]     [v2 b]      the varied core is in piece 2
    [ 0, R2] [b]  =  [R2 b]      it is not

and piece 1 needs both. Seen from piece 1, piece 2 is an environment that moves: `R2 b` is the vector it contributes, and
`v2 b` the first-order change of that vector. An end of the whole chain has the same two blocks:

| The environment | Left leg | Right leg |
|---|---|---|
| is fixed, contributing `a` and `b` | `(a, 0)` | `(0, b)` |
| moves too, as `a + ε a'` and `b + ε b'` | `(a, a')` | `(b', b)` |

```python
>>> a, b = np.random.randn(2), np.random.randn(3)
>>> left, right = v.to_t3_boundaries(a, b)                            # (a, 0) and (0, b)
>>> v.to_t3().tt_ranks
(4, 6, 15, 4, 6)
>>> bool(np.allclose(v.to_t3().to_dense(left, right), v.to_dense(a, b)))
True
>>> ww = [np.random.randn(5, N) for N in v.shape]
>>> s = v2.to_t3().apply(ww[2:], incoming_left='open', incoming_right=right)
>>> s.shape                                                           # per sample: 9 slots for v2 b, then 6 for R2 b
(5, 15)
>>> value = v1.to_t3().apply(ww[:2], incoming_left=left, incoming_right=s)
>>> bool(np.allclose(value, v.apply(ww, incoming_left=a, incoming_right=b)))
True

```

Ones on both blocks, the default, close this chain to another tensor. How to close it, and the T3 that keeps the legs of the point:
[Boundary legs](boundary_legs.md#the-t3-of-a-tangent).

Cut first and convert, as here, or convert and cut, but do not join a piece of one kind to a piece of the other. `to_t3` rescales the
second block on the interior bonds of the chain it makes, and not on its legs, so at the cut the two differ by a factor.

## The functions

`segment` and `concatenate` have these names on every class. On the uniform layer each object has its arrays and its masks, and
the same call is made on both.

| Object | Ragged | Ragged backend | Uniform arrays | Uniform masks |
|---|---|---|---|---|
| T3 | [`TuckerTensorTrain`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.segment) | [`t3_segment`](#t3toolbox.backend.algebra.t3_operations.t3_segment), [`t3_concatenate`](#t3toolbox.backend.algebra.t3_operations.t3_concatenate) | [`UT3Supercores`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.segment) | [`UT3Masks`](#t3toolbox.uniform.masks.UT3Masks.segment) |
| frame | [`T3Frame`](#t3toolbox.tangent_vectors.T3Frame.segment) | [`fv_segment`](#t3toolbox.backend.algebra.fv_operations.fv_segment), [`fv_concatenate`](#t3toolbox.backend.algebra.fv_operations.fv_concatenate) | [`UT3FrameSupercores`](#t3toolbox.uniform.tangent_vectors.UT3FrameSupercores.segment) | [`UT3FrameMasks`](#t3toolbox.uniform.masks.UT3FrameMasks.segment) |
| base point | [`T3BasePoint`](#t3toolbox.tangent_vectors.T3BasePoint.segment) | [`tv_segment`](#t3toolbox.backend.algebra.tv_operations.tv_segment), [`tv_concatenate`](#t3toolbox.backend.algebra.tv_operations.tv_concatenate) | [`UT3BasePointSupercores`](#t3toolbox.uniform.tangent_vectors.UT3BasePointSupercores.segment) | its frame's |
| tangent, covector | [`T3Tangent`](#t3toolbox.tangent_vectors.T3Tangent.segment), [`T3Cotangent`](#t3toolbox.tangent_vectors.T3Cotangent.segment) | the same two | [`UT3TangentSupercores`](#t3toolbox.uniform.tangent_vectors.UT3TangentSupercores.segment), [`UT3CotangentSupercores`](#t3toolbox.uniform.tangent_vectors.UT3CotangentSupercores.segment) | its frame's |

- The uniform classes also have `widened`, for pieces of different widths; for example
  [`UT3Supercores.widened`](#t3toolbox.uniform.tucker_tensor_train.UT3Supercores.widened).
- The uniform backend has the same functions on raw arrays (`ut3_segment`, `ufv_segment`, `utv_segment`, and so on) and on raw
  masks (`ut3_segment_masks`, `ufv_segment_masks`, and so on).

## See also

- [How do I take some of the modes, reverse their order, or join two T3s?](howdoi/modes.md): the tasks, with code.
- [Boundary legs](boundary_legs.md): what every function does with a leg.
- [Pieces that exchange messages](boundary_legs.md#pieces-that-exchange-messages): derivatives computed piece by piece.
- [How do I close the boundary legs of a tangent vector?](howdoi/closing_tangents.md)
