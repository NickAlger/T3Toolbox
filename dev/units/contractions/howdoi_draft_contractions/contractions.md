# How do I compute grouped and jetted contractions?

[← All "How do I ...?" pages](index.md)

Use [`contract`](#t3toolbox.backend.contractions.contract), an einsum in which an UPPERCASE letter
stands for a **group** of zero or more axes, so one string covers every batch configuration. For
Taylor coefficients, use [`jet_contract`](#t3toolbox.backend.contractions.jet_contract): it is
`contract` with one more group, `P`, whose axes hold the coefficients of polynomials and multiply as
truncated polynomials. Both live in
[`t3toolbox.backend.contractions`](#t3toolbox.backend.contractions) and take plain numpy or jax
arrays.

Because they act on plain arrays, there is no frontend spelling and no ragged/uniform split: the
columns of the table are the two functions. To contract a whole T3 with vectors, you rarely need
either: [`apply`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.apply),
[`probe`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.probe) and
[`entries`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.entries) are built on them and do it
for you ([shown below](#contract-a-stacked-t3-with-a-batch-of-vectors)).

| To compute | [Grouped: `contract`](#grouped-contractions) | [Jetted: `jet_contract`](#jetted-contractions) |
|---|---|---|
| A contraction whose batch groups ride along | [`contract('Cio,WCo->WCi', A, x)`](#t3toolbox.backend.contractions.contract) | [`jet_contract('PWCo,Cio->PWCi', w, B, lens=..., order=(3,), over_orders='loop')`](#t3toolbox.backend.contractions.jet_contract) |
| Sum a group away | leave it out of the output: `contract('WCa->Ca', v, len_W=1)` | the same: `'PWi,PWi->P'` |
| Say how many axes a group has | `len_W=1`, only when the error asks for it | [`lens=GroupLengths(P=1, W=1, K=0, C=0)`](#t3toolbox.backend.contractions.GroupLengths), always, every group |
| Truncated product of polynomials | none | `jet_contract('PWi,PWi->PW', a, b, ...)` |
| One coefficient of the product | none | `P` left out of the output: `jet_contract('PWi,PWi->W', a, b, ...)` |
| No jets | none | `order=()` with `GroupLengths(P=0, ...)`: one `contract` call |
| The input jet `w + s p` (a line) | none | [`affine_jet(ww, pp)`](#t3toolbox.backend.jets.affine_jet) |
| Contract a T3 with a batch of vectors | [`x.apply(ww)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.apply), [`t3_apply(x, ww)`](#t3toolbox.backend.apply.t3_apply) | `x.apply(affine_jet(ww, pp), order=(3,))` |
| One compiled program at every order, under `jit` | none | [`over_orders='scan'`](#under-jax-scan-or-loop) |

The letters follow the library's batching legend: `W` the sample (probe) stack, `K` the tangent
stack, `C` the frame stack (base points), in the frame-inner order `W + K + C`; `P` the jet axes.
`contract` accepts any uppercase letter as a group; `jet_contract` only `P`, `W`, `K` and `C`.

## Grouped contractions

Complete program: [contractions_grouped.py](../../examples/howdoi/contractions_grouped.py)

A batched matrix-vector product where the matrices carry a stack `C` and the vectors carry their
own stack `W` as well. One string handles any number of axes in each group, including none:

```python
import numpy as np
from t3toolbox.backend.contractions import contract

np.random.seed(0)
A = np.random.randn(2, 4, 3)     # C = (2,), axes i, o
x = np.random.randn(5, 2, 3)     # W = (5,), C = (2,), axis o

y = contract('Cio,WCo->WCi', A, x)
print(y.shape)                                         # W + C + (i,)
print(np.allclose(y, np.einsum('cio,wco->wci', A, x)))

print(contract('Cio,WCo->WCi', np.ones((4, 3)), np.ones(3)).shape)                      # W = (), C = ()
print(contract('Cio,WCo->WCi', np.ones((2, 2, 4, 3)), np.ones((7, 5, 2, 2, 3))).shape)  # W = (7, 5), C = (2, 2)
```

```text
(5, 2, 4)
True
(4,)
(7, 5, 2, 2, 4)
```

An einsum `'...'` cannot do this: it allows one batch prefix, aligned across every operand that has
it, and here `W` is on one operand only. [Batching and stacking](../batching_and_stacking.md) (§4)
says when `'...'` is enough.

### Sum a group away

A group left out of the output is summed over, all of its axes:

```python
v = np.random.randn(6, 3, 4)     # W = (6,), C = (3,), axis a
s = contract('WCa->Ca', v, len_W=1)
print(s.shape, np.allclose(s, v.sum(axis=0)))
```

```text
(3, 4) True
```

### When the shapes cannot pin a split

`contract` works out how many axes each group has from the operands' `ndim`. Above, `'WCa'` alone
does not say whether `v`'s first two axes are `W`, `C` or one of each, so `len_W=1` says it. Without
it, `contract` raises and names the keyword to pass:

```python
zo, za = np.ones((5, 2, 3)), np.ones((5, 2, 6))  # W = (5,), C = (2,)
try:
    contract('WCo,WCa->Cao', zo, za)
except ValueError:
    print('ValueError: pass len_W or len_C')
print(contract('WCo,WCa->Cao', zo, za, len_W=1).shape)
```

```text
ValueError: pass len_W or len_C
(2, 6, 3)
```

Whether a call needs `len_<G>` depends on the string only, never on the shapes, so a call that
works unstacked keeps working when a stack appears. A `len_<G>` that is not needed is checked, so it
also serves as an assertion:

```python
print(contract('Cio,WCo->WCi', A, x, len_C=1).shape)
try:
    contract('Cio,WCo->WCi', A, x, len_C=2)
except ValueError:
    print('a wrong len_C raises ValueError')
```

```text
(5, 2, 4)
a wrong len_C raises ValueError
```

### Contract a stacked T3 with a batch of vectors

The library's own use: the cores of a T3 carry the stack `C`, the vectors carry `W`. Contracting
every mode is a sweep, one Tucker core and one TT core per mode. Size-1 axes broadcast, so the
sweep can start from a single 1:

```python
import t3toolbox as t3t

xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(2,))
ww = [np.random.randn(4, N) for N in (10, 11, 12)]     # W = (4,)

mu = np.ones((1, 1, 1))                                # W, C and the first TT rank, all of size 1
for B, G, w in zip(*xs.data, ww):
    xi = contract('Cio,Wo->WCi', B, w)                 # the vector through the Tucker core
    mu = contract('WCa,Caib,WCi->WCb', mu, G, xi)      # one step along the train
z = mu[..., 0]

print(z.shape)                                         # W + C
print(np.allclose(z, np.einsum('cijk,wi,wj,wk->wc', xs.to_dense(), *ww)))
print(np.allclose(z, xs.apply(ww)))                    # the library does the same
```

```text
(4, 2)
True
True
```

### What raises

`'...'` is not part of the format, the output must be given, and `len_<G>` must name a group of the
string. Extents of the same group are checked axis by axis, so a stack transposed between two
operands raises even when the total size matches:

```python
calls = {
    "'...' in the string": lambda: contract('...a->a', np.ones((3, 4))),
    'no output term': lambda: contract('Wa', np.ones((3, 4))),
    'len_C for a string without C': lambda: contract('Wa->a', np.ones((3, 4)), len_C=1),
    'C = (2, 3) on one operand, (3, 2) on the other':
        lambda: contract('Cio,WCo->WCi', np.ones((2, 3, 4, 3)), np.ones((5, 3, 2, 3)), len_W=1),
}
for what, call in calls.items():
    try:
        call()
    except ValueError:
        print(what, 'raises ValueError')
```

```text
'...' in the string raises ValueError
no output term raises ValueError
len_C for a string without C raises ValueError
C = (2, 3) on one operand, (3, 2) on the other raises ValueError
```

## Jetted contractions

Complete program: [contractions_jetted.py](../../examples/howdoi/contractions_jetted.py)

A **jet** here is a polynomial in jet variables `s_1, ..., s_m` stored by its Taylor coefficients:
the leading `m` axes of an array (the group `P`) hold the coefficient of `s_1^k_1 ... s_m^k_m` at
the multi-index `k`. `jet_contract` multiplies its operands as polynomials, contracts them as
`contract` would with `P` deleted, and keeps the coefficients up to the **jet shape** `order`, a
tuple of maximum orders, one per variable. Its `P` axes then have sizes `order + 1` (the box).

It always takes the axis count of every group, as one
[`GroupLengths`](#t3toolbox.backend.contractions.GroupLengths) record, and an operand of the wrong
`ndim` raises. `over_orders` must be given; on numpy, `'loop'` and `'scan'` compute the same thing
the same way ([under jax they differ](#under-jax-scan-or-loop)).

```python
import numpy as np
from t3toolbox.backend.contractions import GroupLengths, jet_contract

np.random.seed(0)
lens = GroupLengths(P=1, W=1, K=0, C=0)  # one jet variable s, one sample axis
a = np.random.randn(4, 5, 3)             # P = (4,): coefficients of 1, s, s^2, s^3; W = (5,); axis i
b = np.random.randn(4, 5, 3)

ab = jet_contract('PWi,PWi->PW', a, b, lens=lens, order=(3,), over_orders='loop')
by_hand = [sum(np.einsum('wi,wi->w', a[k], b[t - k]) for k in range(t + 1)) for t in range(4)]
print(ab.shape, np.allclose(ab, by_hand))
```

```text
(4, 5) True
```

### Read one coefficient

Leave `P` out of the output and `jet_contract` returns only the coefficient at `order`, the corner
of the box, without forming the others:

```python
top = jet_contract('PWi,PWi->W', a, b, lens=lens, order=(3,), over_orders='loop')
print(top.shape, np.allclose(top, ab[3]))
```

```text
(5,) True
```

### Jets of different sizes

Each operand may have its own number of coefficients. A missing coefficient is zero, so a line
`w + s p` needs only two, and an operand with no `P` in its term is a constant:

```python
line = np.random.randn(2, 5, 3)          # w + s p: P = (2,)
M = np.random.randn(3, 3)                # a constant
out = jet_contract('PWi,ij,PWj->PW', a, M, line, lens=lens, order=(3,), over_orders='loop')
by_hand = [np.einsum('wi,ij,wj->w', a[t], M, line[0])
           + (np.einsum('wi,ij,wj->w', a[t - 1], M, line[1]) if t > 0 else 0) for t in range(4)]
print(out.shape, np.allclose(out, by_hand))
```

```text
(4, 5) True
```

### Truncation is up to you

`jet_contract` takes every operand as an exact polynomial. If an operand is itself a truncated
series, asking for a larger box than that operand's silently gives wrong coefficients past it. Here
`1 / (1 - s)` is kept to order 3, and its square, `1 / (1 - s)^2 = 1 + 2s + 3s^2 + ...`, is asked for
to order 5:

```python
geometric = np.ones((4,))                # 1 + s + s^2 + s^3: 1 / (1 - s) to order 3
lens0 = GroupLengths(P=1, W=0, K=0, C=0) # no sample axes: W is a group of zero axes
square = jet_contract('PW,PW->PW', geometric, geometric, lens=lens0, order=(5,), over_orders='loop')
print(square.tolist())                   # right to order 3, wrong past it
```

```text
[1.0, 2.0, 3.0, 4.0, 3.0, 2.0]
```

Keep `order` no larger than the jet shape the truncated operands were computed at. (The term `'PW'`
with `W` of zero axes is how to write a jet with no other axes: a term of `P` alone raises.)

### The jet of a T3 along a line

The same sweep as [for a stacked T3](#contract-a-stacked-t3-with-a-batch-of-vectors), with jets:
[`affine_jet`](#t3toolbox.backend.jets.affine_jet) makes the input jets `w_i + s p_i`, and the
result is the polynomial `s -> x(w_1 + s p_1, ..., w_d + s p_d)`, whose degree is `d = 3`. Its four
coefficients reproduce it at any `s`:

```python
import t3toolbox as t3t
from t3toolbox.backend.jets import affine_jet

x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X = x.to_dense()
ww = [np.random.randn(4, N) for N in (10, 11, 12)]  # W = (4,)
pp = [np.random.randn(4, N) for N in (10, 11, 12)]


def apply_jet(x, input_jets, order):
    lens = GroupLengths(P=len(order), W=1, K=0, C=0)
    mu = np.ones((1,) * len(order) + (1, 1))         # the constant 1: P, W and the first TT rank
    for B, G, w in zip(*x.data, input_jets):
        xi = jet_contract('PWo,Cio->PWCi', w, B, lens=lens, order=order, over_orders='loop')
        mu = jet_contract('PWCa,Caib,PWCi->PWCb', mu, G, xi, lens=lens, order=order, over_orders='loop')
    return mu[..., 0]


z = apply_jet(x, affine_jet(ww, pp), (3,))
print(z.shape)                                       # P + W
print(all(np.allclose(sum(z[k] * s**k for k in range(4)),
                      np.einsum('ijk,wi,wj,wk->w', X, *[w + s * p for w, p in zip(ww, pp)]))
          for s in (-1.0, 0.0, 0.5, 2.0)))
print(np.allclose(z, x.apply(affine_jet(ww, pp), order=(3,))))  # the library does the same
```

```text
(4, 4)
True
True
```

With two directions there are two jet variables, `w_i + s_1 p_i + s_2 q_i`, and `order` has two
entries. At `order=(1, 1)` the corner `(1, 1)` is the coefficient of `s_1 s_2`: `p` in one mode, `q`
in another, `w` in the third, summed over the choices:

```python
import itertools

qq = [np.random.randn(4, N) for N in (10, 11, 12)]
z2 = apply_jet(x, affine_jet(ww, pp, qq), (1, 1))
mixed = sum(np.einsum('ijk,wi,wj,wk->w', X, *[pp[m] if m == i else qq[m] if m == j else ww[m] for m in range(3)])
            for i, j in itertools.permutations(range(3), 2))
print(z2.shape, np.allclose(z2[1, 1], mixed))
```

```text
(2, 2, 4) True
```

### No jets

`order=()` with `GroupLengths(P=0, ...)` is one plain `contract` call on the same string, with no
jet axes anywhere. Code written for jets needs no second version:

```python
z0 = apply_jet(x, ww, ())
print(z0.shape, np.allclose(z0, np.einsum('ijk,wi,wj,wk->w', X, *ww)))
```

```text
(4,) True
```

### What raises in jet_contract

The jet shape is a tuple even for one variable, and `jet_contract` refuses group letters other than
`P`, `W`, `K`, `C`, a `lens` that is not a `GroupLengths`, and a string with no `P`:

```python
calls = {
    'order=3': lambda: jet_contract('PWi,PWi->PW', a, b, lens=lens, order=3, over_orders='loop'),
    'the group X': lambda: jet_contract('PXi,PXi->PX', a, b, lens=lens, order=(3,), over_orders='loop'),
    'lens as a dict': lambda: jet_contract('PWi,PWi->PW', a, b, lens=dict(P=1, W=1, K=0, C=0),
                                           order=(3,), over_orders='loop'),
    'no P': lambda: jet_contract('Wi,Wi->W', a[0], b[0], lens=lens, order=(3,), over_orders='loop'),
}
for what, call in calls.items():
    try:
        call()
    except (TypeError, ValueError) as e:
        print(what, 'raises', type(e).__name__)
```

```text
order=3 raises TypeError
the group X raises ValueError
lens as a dict raises TypeError
no P raises ValueError
```

## Under jax: scan or loop

Complete program: [contractions_jax.py](../../examples/howdoi/contractions_jax.py)

Both functions infer numpy or jax from the operands. With one jet variable, `over_orders` chooses
how `jet_contract` goes over the coefficients of a full jet. `'scan'` runs a `jax.lax.scan`, so
the traced program is the same size at every order; `'loop'` unrolls a Python loop, so the program
grows with the order. The values agree:

```python
import jax
import jax.numpy as jnp
import numpy as np
from t3toolbox.backend.contractions import GroupLengths, jet_contract

np.random.seed(0)
lens = GroupLengths(P=1, W=1, K=0, C=0)
G = jnp.asarray(np.random.randn(3, 4, 3))  # a TT core: axes a, i, b


def step(mu, xi, form):
    order = (mu.shape[0] - 1,)
    return jet_contract('PWCa,Caib,PWCi->PWCb', mu, G, xi, lens=lens, order=order, over_orders=form)


def program_size(n, form):
    mu, xi = jnp.ones((n + 1, 5, 3)), jnp.ones((n + 1, 5, 4))
    return len(jax.make_jaxpr(lambda mu, xi: step(mu, xi, form))(mu, xi).jaxpr.eqns)


print('scan: same size at orders 3 and 8:', program_size(3, 'scan') == program_size(8, 'scan'))
print('loop: same size at orders 3 and 8:', program_size(3, 'loop') == program_size(8, 'loop'))

mu, xi = jnp.asarray(np.random.randn(4, 5, 3)), jnp.asarray(np.random.randn(4, 5, 4))
scanned = jax.jit(lambda mu, xi: step(mu, xi, 'scan'))(mu, xi)
looped = jax.jit(lambda mu, xi: step(mu, xi, 'loop'))(mu, xi)
print(np.allclose(scanned, looped, atol=1e-5))  # jax computes in float32 by default
```

```text
scan: same size at orders 3 and 8: True
loop: same size at orders 3 and 8: False
True
```

With two or more jet variables both forms loop. `contract` under `jit` costs nothing extra: its
string is worked out once, at trace time.

## See also

- [Grouped einsum: the `contract` interpreter](../grouped_contractions.md): the format and its
  guarantees in full.
- [Batching and stacking](../batching_and_stacking.md): the stacks `W`, `K`, `C` and the
  frame-inner order.
- [Entries, applies, and probes](../entries_apply_probe.md): the sampling operations built on
  these contractions.
- [How do I work with stacked objects?](stacking.md)
- [All "How do I ...?" pages](index.md)

## API reference

Everything used on this page.

[`contractions`](#t3toolbox.backend.contractions):
[`contract`](#t3toolbox.backend.contractions.contract),
[`jet_contract`](#t3toolbox.backend.contractions.jet_contract),
[`GroupLengths`](#t3toolbox.backend.contractions.GroupLengths)

[`jets`](#t3toolbox.backend.jets): [`affine_jet`](#t3toolbox.backend.jets.affine_jet)

[`TuckerTensorTrain`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain):
[`randn`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.randn),
[`to_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_dense),
[`data`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.data),
[`apply`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.apply),
[`probe`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.probe),
[`entries`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.entries)

[`apply`](#t3toolbox.backend.apply): [`t3_apply`](#t3toolbox.backend.apply.t3_apply)
