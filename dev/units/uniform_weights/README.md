# U28. The uniform edge weights, with their masks apart

Noted 2026-12-28, not started. `UT3Weights` and `UT3FrameWeights` (`t3toolbox/experimental/weights.py`) hold their own masks, while `t3toolbox/uniform/` keeps masks beside the arrays. They work as they are; this is an idea for making them like the rest.

## The idea

A weight sits on an edge of `x`, so its real slots are those of `x`: it needs no masks of its own, and is read through the masks the caller already holds. Absorbing, `concatenate`, `kronecker`, `reverse` and stacking need no masks, since no slot
reaches another. Norms, inner products, `allclose` and the conversion to ragged do. So do `reciprocal` and `sqrt`: the padding holds zeros, and `1/0 = inf` there makes the next norm `nan`.

What it would give: masks as data, so one compiled program for every rank pattern. Today the masks in a weight are host arrays, constants of the program.

## Things to think with

- **A check would go.** Weights whose masks differ from those of `x` are refused today. With the masks apart, a mix-up at equal widths gives a wrong number: for instance the weights of `t3svd(x)` used with the masks of `x`, when the SVD lowered the ranks.
- **Masks of combined weights.** `UT3Masks.direct_sum` serves `concatenate` on a T3. There is nothing yet for `kronecker`, nor for either on a frame.
- `UT3FrameWeightsMasks` would have no use: the frame's masks do its job, `left` without its last row and `right` without its first.
- The options `n=`, `r=` of `UT3Weights.from_ut3svd` could become a method `widened`, as on the masks.
- The metric made from the weights of a T3 has the widths of the T3, and those of the frame can be smaller (`n=5`, `r=2` gives `nU=4`), so the two do not fit then. Today: narrow the T3 first.

- **Two arguments that name one mask.** `safety.check_numerical_properties` finds the masks of a tangent through the first argument whose signature names them. In `weighted_inner` that would be the weights, whose `left` and `right` have `d` rows and not
  `d + 1`, so that function compares the frames itself. With no masks in the weights the detour goes.

## A trial

It agreed with the ragged weights to rounding, and `jit` of SVD, reciprocal and weighted norm compiled once for three rank patterns. Not library code: no checks, no signatures.

```python
"""Throwaway: uniform edge weights with the masks apart."""
from dataclasses import dataclass
import numpy as np, jax, jax.numpy as jnp
import t3toolbox.uniform as ut3
def X(*a): return jnp if any(isinstance(b, jax.Array) for b in a) else np

@dataclass(frozen=True)
class UT3Weights:
    tucker_weight_supercore: object
    tt_weight_supercore: object
    @property
    def data(s): return s.tucker_weight_supercore, s.tt_weight_supercore
    def concatenate(s, o): return UT3Weights(*(X(a).concatenate([a, b], -1) for a, b in zip(s.data, o.data)))
@dataclass(frozen=True)
class UT3FrameWeights:
    down: object; up: object; left: object; right: object
    @property
    def data(s): return s.down, s.up, s.left, s.right
    @staticmethod
    def from_ut3weights(W):
        n, r = W.data
        return UT3FrameWeights(n, n, r[:-1], r[1:])
for c in (UT3Weights, UT3FrameWeights):
    jax.tree_util.register_pytree_node(c, lambda w: (w.data, None), (lambda c: lambda _, d: c(*d))(c))

def _map(f, w, m):
    xp = X(w, m); return xp.where(m, f(xp.where(m, w, 1.0)), 0.0)
def reciprocal(W, masks): return UT3Weights(*(_map(lambda a: 1/a, w, m) for w, m in zip(W.data, masks.data)))
def absorb_weights(x, W):
    n, r = W.data; B, G = x.supercores
    xp = X(B, n)
    B = B * n[..., None]; G = G * r[1:][..., None, None, :]
    G = xp.concatenate([G[:1] * r[:1][..., None, None], G[1:]], 0)
    return ut3.UT3Supercores(B, G, x.shape)
def weighted_norm(x, W, masks): return ut3.norm(absorb_weights(x, W), masks)
def tangent_absorb_weights(v, W):
    V, H = v.coordinates; k = V.ndim - 2 - (W.up.ndim - 1)
    e = lambda w: w.reshape(w.shape[:1] + (1,)*k + w.shape[1:])
    d, u, l, r = map(e, W.data)
    return type(v)(v.frame, (V * u[..., None], H * l[..., :, None, None] * d[..., None, :, None] * r[..., None, None, :]))
def tangent_weighted_norm(v, W, masks): return ut3.tangent_coordinate_norm(tangent_absorb_weights(v, W), masks)
def frame_reciprocal(M, masks):
    D, U, L, R = masks.data
    return UT3FrameWeights(*(_map(lambda a: 1/a, w, m) for w, m in zip(M.data, (D, U, L[:-1], R[1:]))))
```
