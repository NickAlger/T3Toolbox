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

## Sums and products take no boundary arguments

`x + y`, `x - y`, `x * y`, scaling, `sum_stack`, `segment`, `concatenate` and `reverse` are operations
on chains. They keep the legs, and the caller closes the result.

- A **sum** is the direct sum of the chains: its legs have sizes `r0x + r0y` and `rdx + rdy`. Closed
  with ones, it is the sum of the operands closed with ones. (Operands closed with vectors `a` and
  `a'` give a sum closed with the two joined end to end.) `sum_stack` is the same over a stack of
  size `S`: legs of size `S·r0` and `S·rd`.
- A **product** `x * y` is the Kronecker product of the chains: its legs have sizes `r0x·r0y` and
  `rdx·rdy`. Closed with ones it is the product of the operands closed with ones.

```python
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> np.random.seed(0)
>>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (2, 2, 2, 3))
>>> y = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 2, 2), (1, 2, 2, 2))
>>> (x + y).tt_ranks, (x * y).tt_ranks
((3, 4, 4, 5), (2, 4, 4, 6))
>>> bool(np.allclose((x + y).to_dense(), x.to_dense() + y.to_dense()))
True

```

## Segments

A segment ([`segment`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.segment)) is cut at interior
bonds, so its natural reading is with both legs open. The default closure with ones still applies to
it and sums over those bonds, which is rarely what you want; pass `None`.
