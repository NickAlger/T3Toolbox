# How do I fix a shape or rank error?

[← All "How do I ...?" pages](index.md)

Find the message in the table below and follow the link to the code that raises it and the fix.
If your message is not there, [look at the objects](#look-at-an-object) and compare their shapes
with the [shapes in the signature](#read-the-shapes-in-a-signature) of the function
that raised. The classes check their structure (shapes, ranks, lengths, stack shapes) every time
one is built, so a structural mistake made in the frontend almost always raises at once; the
exceptions are shown below. A message starts with the name of the function that refused, as you
called it (`TuckerTensorTrain.__add__`), and names the argument. Some backend functions check less:
[build a class from the raw data](#backend-raw-data) to check it.

Errors about numbers rather than shapes (a frame that is not orthogonal, coordinates that are not
gauged) come from safe mode: see
[How do I turn the numerical safety checks on and off?](safety.md)

Some messages come from numpy and differ between numpy versions; the table gives both forms.

| The error says | Cause | Fix |
|---|---|---|
| `TuckerTensorTrain: tt_cores[0] and tucker_cores[0] disagree on n[0]` | [a Tucker core stored as `(N, n)`](#tucker-cores-the-wrong-way-round) | transpose it to `(n, N)` |
| `TuckerTensorTrain: tt_cores[1] and tt_cores[0] disagree on r[1]` | [neighbouring TT cores disagree on a rank](#tt-ranks-that-do-not-match), or the [TT core axes are in another order](#read-the-shapes-in-a-signature) | fix the core; transpose to `(r_left, n, r_right)` |
| `TuckerTensorTrain: tt_cores[0] and tucker_cores[0] disagree on the number of axes of C` | [an end core without its boundary axis](#end-cores-with-two-axes), or [Tucker and TT cores passed in the wrong order](#other-constructor-errors) | `G[np.newaxis]`; `TuckerTensorTrain(tucker_cores, tt_cores)` |
| `TuckerTensorTrain: tt_cores and tucker_cores disagree on d`, `tucker_cores[1] and tucker_cores[0] disagree on the number of axes of C` | [a core missing, or stack axes on some cores only](#other-constructor-errors) | one Tucker core and one TT core per mode, all with the same stack axes |
| `tt_ranks and shape disagree on d` (from `zeros`, `randn`); `rank spec has shape` (uniform `randn`) | [a rank sequence of the wrong length, or the Tucker and TT ranks swapped](#ranks-for-a-constructor) | `d` Tucker ranks and `d + 1` TT ranks: `randn(shape, tucker_ranks, tt_ranks)` |
| `must be a sequence of integers`, `'int' object is not iterable` | [a number where a sequence is needed](#ranks-for-a-constructor), for ranks or `stack_shape` | `(3, 3, 3)`, not `3`; `stack_shape=(4,)`, not `4` |
| `TuckerTensorTrain.__add__: other.tucker_cores[2] and self.tucker_cores[2] disagree on N[2]`, `disagree on the number of axes of C`, `other is an array of shape` (from `x + X`, `x * X`) | [two T3s, or a T3 and a dense array, of different shape or stack shape](#different-shapes-or-stack-shapes) | make the shapes and stack shapes equal |
| `TuckerTensorTrain.stack: ... disagree on` | [stacking T3s of different ranks](#stack-t3s-of-different-ranks) | [`resize`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.resize) to common ranks, or stack uniform T3s |
| `does not define ==` | `==` on a library object | [`allclose` or `corewise_equal`](checking.md#compare-two-t3s) |
| `self is a TuckerTensorTrain (ragged) and other a UniformTuckerTensorTrain (uniform)`, or the other way round | [a uniform T3 with a ragged one](#ragged-and-uniform-together) | convert one with `from_t3` or `to_t3`, as the message says |
| `different padded mode widths N`, `must share the same static layout` | [two uniform T3s padded differently](#different-padded-sizes) | `from_t3(x, N=, n=, r=)`, padding up |
| `padded size ... is too small` (from `from_t3` and the other converters to uniform) | [a padded size below the object's ranks](#different-padded-sizes) | pad up; to lower the ranks, `resize` or `t3svd` first |
| `the two are at different frames` | [tangent vectors at different frames](#tangent-vectors-at-different-frames) | `transport` one to the other's frame, or add them as T3s |
| `+: other.frame.down_tucker_cores[0] and self.frame.down_tucker_cores[0] disagree on` | [tangent vectors at frames of different ranks](#tangent-vectors-at-different-frames), or [the frame stack and the tangent stack confused](#the-frame-stack-and-the-tangent-stack) | as above; `C` for base points, `K` for vectors at one point |
| `+: other.coordinates.V[0] has shape ... where its pattern needs`, or `disagree on K` | [different tangent stacks `K`](#the-frame-stack-and-the-tangent-stack) | the same `K` on both |
| `T3Tangent: coordinates.V[0] has shape`, `T3Tangent: coordinates.V[0] and frame.up_tt_cores[0] disagree on nU[0]` | [coordinates that do not fit the frame](#a-tangent-vector-from-a-frame-and-coordinates) | compare with `frame.coordinate_shapes` |
| `+ takes a T3Tangent, not a UT3Tangent`, `every argument of one call is of one layer, ragged or uniform` | [ragged and uniform tangent vectors, frames or geometries mixed](#ragged-and-uniform-tangent-vectors) | convert one object, as the message says; convert one vector and transport the other |
| `t3_add: y.tucker_cores[0] and x.tucker_cores[0] disagree on C` (a backend function's name, then what does not fit), or a numpy error (`could not be broadcast`, `must match exactly`) raised inside a backend function | [raw data with a wrong shape](#backend-raw-data) | read the names in the message, or build the class from the data |

## Look at an object

Complete program: [errors_look.py](../../examples/howdoi/errors_look.py)

`print` shows the shape and the ranks.
[`structure`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.structure) gives the same numbers
plus the stack shape, and [`core_shapes`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.core_shapes)
gives the shape every core must have. A Tucker core is `(n_i, N_i)` and a TT core
`(r_i, n_i, r_{i+1})`, with any stack axes in front:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
print(x)
print(x.structure)    # shape, Tucker ranks, TT ranks, stack shape
print(x.core_shapes)  # Tucker core shapes, TT core shapes
```

```text
TuckerTensorTrain(shape=(10, 11, 12), tucker_ranks=(3, 5, 2), tt_ranks=(1, 3, 2, 1))
((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), ())
(((3, 10), (5, 11), (2, 12)), ((1, 3, 3), (3, 5, 2), (2, 2, 1)))
```

On a stacked T3, `core_shapes` leaves out the stack axes. The cores themselves have them:

```python
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))
print(xs)
print(xs.core_shapes == x.core_shapes)
print([B.shape for B in xs.tucker_cores], [G.shape for G in xs.tt_cores])
```

```text
TuckerTensorTrain(shape=(10, 11, 12), tucker_ranks=(3, 5, 2), tt_ranks=(1, 3, 2, 1), stack_shape=(4,))
True
[(4, 3, 10), (4, 5, 11), (4, 2, 12)] [(4, 1, 3, 3), (4, 3, 5, 2), (4, 2, 2, 1)]
```

A uniform T3 prints its padded sizes: `N` for the modes, `n` for the Tucker ranks and `r` for the
TT ranks. Its ranks are integer arrays read from the
[`masks`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.masks), and
[`uniform_structure`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.uniform_structure)
is `(d, N, n, r, stack_shape)`:

```python
ux = t3t.UniformTuckerTensorTrain.from_t3(x)
print(ux)
print(ux.tucker_ranks, ux.tt_ranks)
print(ux.uniform_structure)
print(ux.tucker_supercore.shape, ux.tt_supercore.shape)  # (d, n, N) and (d, r, n, r)
```

```text
UniformTuckerTensorTrain(shape=(10, 11, 12), N=12, n=5, r=3)
[3 5 2] [1 3 2 1]
(3, 12, 5, 3, ())
(3, 5, 12) (3, 3, 5, 3)
```

A tangent vector prints its frame's ranks and its two stack shapes, the tangent stack `K` and the
frame stack `C` ([the frame stack and the tangent stack](#the-frame-stack-and-the-tangent-stack)).
[`coordinate_shapes`](#t3toolbox.tangent_vectors.T3Frame.coordinate_shapes) of the frame gives
the shapes its coordinates must have, without stack axes:

```python
u = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(x).frame, tangent_stack_shape=(4,))  # four tangent vectors at x
print(u)
print(u.frame)
print(u.frame.coordinate_shapes)
print([V.shape for V in u.tucker_coordinates])
```

```text
T3Tangent(shape=(10, 11, 12), down_ranks=(3, 5, 2), left_ranks=(1, 3, 2, 1), tangent_stack=(4,), frame_stack=())
T3Frame(shape=(10, 11, 12), down_ranks=(3, 5, 2), left_ranks=(1, 3, 2, 1))
(((3, 10), (5, 11), (2, 12)), ((1, 3, 3), (3, 5, 2), (2, 2, 1)))
[(4, 3, 10), (4, 5, 11), (4, 2, 12)]
```

## Read the shapes in a signature

Complete program: [errors_signatures.py](../../examples/howdoi/errors_signatures.py)

Every function states the shapes of its arguments in its signature, beside each Python type.
The API reference shows them in the description of each parameter, and so does the source. Here is
an error, and the signature that explains it. These TT cores store their axes as
`(N, r_left, r_right)`:

```python
import inspect
import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import t3_conversions

np.random.seed(0)
tt = [np.random.randn(10, 1, 3), np.random.randn(11, 3, 2), np.random.randn(12, 2, 1)]
try:
    t3t.TuckerTensorTrain.from_tensor_train(tt)
except ValueError as e:
    print('ValueError:', e)
```

```text
ValueError: TuckerTensorTrain.from_tensor_train: tt_cores[1] and tt_cores[0] disagree on r[1].
    tt_cores[1]  has shape (11, 3, 2)  so r[1] = 11   [len=d, elm_shape=C+(r[i], N[i], r[i+1])]
    tt_cores[0]  has shape (10, 1, 3)  so r[1] = 3   [len=d, elm_shape=C+(r[i], N[i], r[i+1])]
```

The signature of the backend function that `from_tensor_train` calls:

```python
source = inspect.getsource(t3_conversions.t3_from_tensor_train)
print(source[:source.index('"""')])
```

```text
def t3_from_tensor_train(
        tt_cores: Annotated[Sequence[NDArray], Spec(len='d', elm_shape='C+(r[i], N[i], r[i+1])')],
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(N[i], N[i])')],  # identities
    Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], N[i], r[i+1])')],
]:
```

`len=d, elm_shape=C+(r[i], N[i], r[i+1])` says: a sequence of `d` arrays, array `i` of shape
`(left rank, mode size, right rank)`, after the stack axes `C`; the right rank of one core is the
left rank of the next. The error reports a left rank of 11 for core 1 where core 0 has a right rank
of 3: 11 is a mode size, so the mode axis is first. Move it to the middle:

```python
x = t3t.TuckerTensorTrain.from_tensor_train([G.transpose(1, 0, 2) for G in tt])
print(x.shape, x.tt_ranks)
```

```text
(10, 11, 12) (1, 3, 2, 1)
```

[How to read T3Toolbox signatures](../reading_signatures.md) decodes the rest of the notation, and
[Conventions](tensor_trains.md#conventions) compares the layouts with other tensor-train
libraries.

## Build a T3 from cores

Complete program: [errors_build.py](../../examples/howdoi/errors_build.py)

These cores are right. Each example below breaks one of them:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
tucker_cores = [np.random.randn(3, 10), np.random.randn(5, 11), np.random.randn(2, 12)]  # (n, N)
tt_cores = [np.random.randn(1, 3, 3), np.random.randn(3, 5, 2), np.random.randn(2, 2, 1)]  # (r, n, r)
x = t3t.TuckerTensorTrain(tucker_cores, tt_cores)
print(x)
```

```text
TuckerTensorTrain(shape=(10, 11, 12), tucker_ranks=(3, 5, 2), tt_ranks=(1, 3, 2, 1))
```

### Tucker cores the wrong way round

A Tucker core is `(n, N)`: rank first. Many libraries store a factor matrix as `(N, n)`. The
message names the two cores that disagree on the Tucker rank `n[0]`, with the shape each has and the
pattern it is read by:

```python
A = [B.T for B in tucker_cores]  # factor matrices, (N, n)
try:
    t3t.TuckerTensorTrain(A, tt_cores)
except ValueError as e:
    print('ValueError:', e)

x = t3t.TuckerTensorTrain([a.T for a in A], tt_cores)  # transpose back
```

```text
ValueError: TuckerTensorTrain: tt_cores[0] and tucker_cores[0] disagree on n[0].
    tt_cores[0]      has shape (1, 3, 3)  so n[0] = 3   [len=d, elm_shape=C+(r[i], n[i], r[i+1])]
    tucker_cores[0]  has shape (10, 3)    so n[0] = 10   [len=d, elm_shape=C+(n[i], N[i])]
```

A square factor (`N = n`) is not caught, and gives a different tensor;
[Conventions](tensor_trains.md#conventions) shows it.

### TT ranks that do not match

The right rank of each TT core must equal the left rank of the next. The message names the two
cores and the bond where they disagree (`r[1]` here, between cores 0 and 1):

```python
bad = [tt_cores[0], np.random.randn(4, 5, 2), tt_cores[2]]
try:
    t3t.TuckerTensorTrain(tucker_cores, bad)
except ValueError as e:
    print('ValueError:', e)
```

```text
ValueError: TuckerTensorTrain: tt_cores[1] and tt_cores[0] disagree on r[1].
    tt_cores[1]  has shape (4, 5, 2)  so r[1] = 4   [len=d, elm_shape=C+(r[i], n[i], r[i+1])]
    tt_cores[0]  has shape (1, 3, 3)  so r[1] = 3   [len=d, elm_shape=C+(r[i], n[i], r[i+1])]
```

### End cores with two axes

Some libraries store the first and last TT cores as matrices, dropping the boundary axis of size
1. The message says how many axes such a core has and how many its pattern needs. Add the axis
back:

```python
first, last = tt_cores[0][0], tt_cores[2][..., 0]  # shapes (3, 3) and (2, 2)
try:
    t3t.TuckerTensorTrain(tucker_cores, [first, tt_cores[1], last])
except ValueError as e:
    print('ValueError:', e)

y = t3t.TuckerTensorTrain(tucker_cores, [first[np.newaxis], tt_cores[1], last[..., np.newaxis]])
print(y.tt_ranks, y.allclose(x))
```

```text
ValueError: TuckerTensorTrain: tt_cores[0] has shape (3, 3): 2 axes, where its pattern needs 3: C has 0 axes (from tucker_cores)  [len=d, elm_shape=C+(r[i], n[i], r[i+1])]
(1, 3, 2, 1) True
```

The boundary ranks need not be 1: a T3 with boundary TT ranks above 1 is valid, and sums over both
boundary indices. [`squash_tails`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.squash_tails)
makes them 1 without changing the tensor ([Conventions](tensor_trains.md#conventions)).

### Other constructor errors

A core missing, stack axes on some cores but not others, and the two tuples of cores passed in the
wrong order (Tucker cores first):

```python
for tucker, tt in [(tucker_cores, tt_cores[:2]),
                   ([np.random.randn(4, 3, 10)] + tucker_cores[1:], tt_cores),
                   (tt_cores, tucker_cores)]:
    try:
        t3t.TuckerTensorTrain(tucker, tt)
    except ValueError as e:
        print('ValueError:', e)
```

```text
ValueError: TuckerTensorTrain: tt_cores and tucker_cores disagree on d.
    tt_cores      has 2 members  so d = 2   [len=d, elm_shape=C+(r[i], n[i], r[i+1])]
    tucker_cores  has 3 members  so d = 3   [len=d, elm_shape=C+(n[i], N[i])]
ValueError: TuckerTensorTrain: tucker_cores[1] and tucker_cores[0] disagree on the number of axes of C.
    tucker_cores[1]  has shape (5, 11)     so the number of axes of C = 0   [len=d, elm_shape=C+(n[i], N[i])]
    tucker_cores[0]  has shape (4, 3, 10)  so the number of axes of C = 1   [len=d, elm_shape=C+(n[i], N[i])]
ValueError: TuckerTensorTrain: tt_cores[0] has shape (3, 10): 2 axes, where its pattern needs 4: C has 1 axis (from tucker_cores)  [len=d, elm_shape=C+(r[i], n[i], r[i+1])]
    The call fits with tucker_cores and tt_cores exchanged. Were they given in the other order?
```

To build from the raw data `x.data`, unpack it: `TuckerTensorTrain(*x.data)`.

### Ranks for a constructor

[`zeros`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.zeros) takes `d` mode sizes, `d`
Tucker ranks and `d + 1` TT ranks, the two boundary ranks included, and says so when a length is
wrong:

```python
for tucker_ranks, tt_ranks in [((3, 5, 2), (3, 2, 1)), ((3, 5), (1, 3, 2, 1))]:
    try:
        t3t.TuckerTensorTrain.zeros((10, 11, 12), tucker_ranks, tt_ranks)
    except ValueError as e:
        print('ValueError:', e)
```

```text
ValueError: TuckerTensorTrain.zeros: tt_ranks and shape disagree on d.
    tt_ranks  has the value (3, 2, 1)     so d = 2   [value=(r[0],...,r[d])]
    shape     has the value (10, 11, 12)  so d = 3   [value=(N[0],...,N[d-1])]
ValueError: TuckerTensorTrain.zeros: tucker_ranks and shape disagree on d.
    tucker_ranks  has the value (3, 5)        so d = 2   [value=(n[0],...,n[d-1])]
    shape         has the value (10, 11, 12)  so d = 3   [value=(N[0],...,N[d-1])]
```

[`randn`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.randn) checks the same lengths. Its
message names the two arguments that disagree on the number of modes `d`, and says so when the Tucker
and TT ranks look swapped:

```python
for tucker_ranks, tt_ranks in [((3, 5, 2), (3, 2, 1)), ((1, 3, 2, 1), (3, 5, 2))]:
    try:
        t3t.TuckerTensorTrain.randn((10, 11, 12), tucker_ranks, tt_ranks)
    except ValueError as e:
        print('ValueError:', e)
```

```text
ValueError: TuckerTensorTrain.randn: tt_ranks and shape disagree on d.
    tt_ranks  has the value (3, 2, 1)     so d = 2   [value=(r[0],...,r[d])]
    shape     has the value (10, 11, 12)  so d = 3   [value=(N[0],...,N[d-1])]
ValueError: TuckerTensorTrain.randn: tucker_ranks and shape disagree on d.
    tucker_ranks  has the value (1, 3, 2, 1)  so d = 4   [value=(n[0],...,n[d-1])]
    shape         has the value (10, 11, 12)  so d = 3   [value=(N[0],...,N[d-1])]
    The call fits with tucker_ranks and tt_ranks exchanged. Were they given in the other order?
```

A number where a sequence is needed raises a `TypeError`. Give one rank per mode (or per edge), and
a tuple for `stack_shape` or `tangent_stack_shape` (`MANIFOLD.randn(frame, tangent_stack_shape=4)`
raises `TypeError: 'int' object is not iterable`, which does not say why):

```python
for call in ['t3t.TuckerTensorTrain.randn((10, 11, 12), 3, (1, 3, 3, 1))',
             't3t.TuckerTensorTrain.randn((10, 11, 12), (3, 3, 3), (1, 3, 3, 1), stack_shape=4)']:
    try:
        eval(call)
    except TypeError as e:
        print('TypeError:', e)

z = t3t.TuckerTensorTrain.randn((10, 11, 12), (3,) * 3, (1, 3, 3, 1), stack_shape=(4,))
print(z.ranks, z.stack_shape)
```

```text
TypeError: TuckerTensorTrain.randn: tucker_ranks must be a sequence of integers; got an int  [value=(n[0],...,n[d-1])]
TypeError: TuckerTensorTrain.randn: stack_shape must be a sequence of integers; got an int  [value=C]
((3, 3, 3), (1, 3, 3, 1)) (4,)
```

The uniform [`randn`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.randn)
accepts a number for the ranks, and checks the lengths (`rank spec has shape (3,), expected a
scalar, (4,), or (4,)` for three TT ranks). So do the rank caps of
[`t3svd`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd).

## Combine two T3s

Complete program: [errors_operands.py](../../examples/howdoi/errors_operands.py)

### Different shapes or stack shapes

`+`, `-`, `inner` and `allclose` need the same `shape` and the same `stack_shape`; so do `+` and
`*` with a dense array. The ranks may differ. Stacks do not broadcast, not even against an
unstacked T3:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3t.TuckerTensorTrain.randn((10, 11, 13), (2, 3, 2), (1, 2, 2, 1))
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))

for expr in ['x + y', 'x + x.to_dense().T', 'x * x.to_dense().T', 'xs + x']:
    try:
        eval(expr)
    except ValueError as e:
        print(expr, '->', 'ValueError:', e)
```

```text
x + y -> ValueError: TuckerTensorTrain.__add__: other.tucker_cores[2] and self.tucker_cores[2] disagree on N[2].
    other.tucker_cores[2]  has shape (2, 13)  so N[2] = 13   [len=d, elm_shape=C+(n_other[i], N[i])]
    self.tucker_cores[2]   has shape (2, 12)  so N[2] = 12   [len=d, elm_shape=C+(n[i], N[i])]
x + x.to_dense().T -> ValueError: TuckerTensorTrain.__add__: other is an array of shape (12, 11, 10); an array added to this T3 has shape () (a number), C = () (one number per stack element) or C+(N[0],...,N[d-1]) = (10, 11, 12) (a dense tensor).
x * x.to_dense().T -> ValueError: TuckerTensorTrain.__mul__: other is an array of shape (12, 11, 10); an array multiplied with this T3 has shape () (a number), C = () (one number per stack element) or C+(N[0],...,N[d-1]) = (10, 11, 12) (a dense tensor).
xs + x -> ValueError: TuckerTensorTrain.__add__: other.tucker_cores[0] and self.tucker_cores[0] disagree on the number of axes of C.
    other.tucker_cores[0]  has shape (3, 10)     so the number of axes of C = 0   [len=d, elm_shape=C+(n_other[i], N[i])]
    self.tucker_cores[0]   has shape (4, 3, 10)  so the number of axes of C = 1   [len=d, elm_shape=C+(n[i], N[i])]
```

To combine one T3 with every element of a stack, stack copies of it first:

```python
x4 = t3t.TuckerTensorTrain.stack((x, x, x, x))
print((xs + x4).stack_shape)
```

```text
(4,)
```

### Stack T3s of different ranks

A ragged stack holds T3s of one structure, so
[`stack`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.stack) needs equal ranks. With different
ranks it raises a `ValueError` that names the first rank on which two of the T3s disagree
(`TuckerTensorTrain.stack: xx[1].tucker_cores[0] and xx[0].tucker_cores[0] disagree on n[0]`). This happens
easily: `x + x` has the same tensor as `2 * x` but twice the ranks, and boundary TT ranks of 2:

```python
s = x + x
print(s.ranks)
try:
    t3t.TuckerTensorTrain.stack((x, s))
except ValueError:
    print('stack raises ValueError')
```

```text
((6, 10, 4), (2, 6, 4, 2))
stack raises ValueError
```

Bring them to the same ranks. [`t3svd`](rounding.md) removes rank that does not change the tensor,
and [`resize`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.resize) pads with zeros up to
common ranks, also without changing the tensor ([more](ranks.md#raise-the-ranks)):

```python
s_rounded, _, _ = s.t3svd(rtol=1e-10)
print(s_rounded.ranks)
print(t3t.TuckerTensorTrain.stack((x, s_rounded)).stack_shape)

y2 = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
y2_padded = y2.resize(y2.shape, x.tucker_ranks, x.tt_ranks)
print(y2_padded.allclose(y2), t3t.TuckerTensorTrain.stack((x, y2_padded)).stack_shape)
```

```text
((3, 5, 2), (1, 3, 2, 1))
(2,)
True (2,)
```

A uniform stack may hold T3s of different ranks
([Ranks may vary across a uniform stack](stacking.md#ranks-may-vary-across-a-uniform-stack)).

## Ragged and uniform together

Complete program: [errors_uniform.py](../../examples/howdoi/errors_uniform.py)

Ragged and uniform objects do not mix: ragged works with ragged and uniform with uniform. A method of
a T3 given a T3 of the other layer, on either side, raises a `TypeError` that says how to convert:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
ux = t3t.UniformTuckerTensorTrain.from_t3(x)

try:
    x + ux
except TypeError as e:
    print('TypeError:', e)

for expr in ['x * ux', 'x.inner(ux)', 'ux + x', 'ux.allclose(x)']:
    try:
        eval(expr)
    except TypeError as e:
        print(expr, '->', str(e).split(';')[0])
```

```text
TypeError: TuckerTensorTrain.__add__: self is a TuckerTensorTrain (ragged) and other a UniformTuckerTensorTrain (uniform); ragged works with ragged and uniform with uniform. Convert one first: UniformTuckerTensorTrain.from_t3(x) makes a ragged x uniform, ux.to_t3() makes a uniform ux ragged.
x * ux -> TuckerTensorTrain.__mul__: self is a TuckerTensorTrain (ragged) and other a UniformTuckerTensorTrain (uniform)
x.inner(ux) -> TuckerTensorTrain.inner: self is a TuckerTensorTrain (ragged) and other a UniformTuckerTensorTrain (uniform)
ux + x -> UniformTuckerTensorTrain.__add__: self is a UniformTuckerTensorTrain (uniform) and other a TuckerTensorTrain (ragged)
ux.allclose(x) -> UniformTuckerTensorTrain.allclose: self is a UniformTuckerTensorTrain (uniform) and other a TuckerTensorTrain (ragged)
```

A call of [`MANIFOLD`](#t3toolbox.manifold.MANIFOLD) with arguments of both kinds says so too:

```python
try:
    t3t.MANIFOLD.project_ambient(t3t.MANIFOLD.base_point(ux).frame, x)  # a uniform frame, a ragged T3
except TypeError as e:
    print('TypeError:', e)
```

```text
TypeError: ManifoldGeometry.project_ambient: every argument of one call is of one layer, ragged or uniform; got a UT3Frame (uniform), a TuckerTensorTrain (ragged). Convert to one layer first (UT3Frame: frame.to_t3frame(); TuckerTensorTrain: UniformTuckerTensorTrain.from_t3(x)).
```

Convert one side, with
[`from_t3`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.from_t3) or
[`to_t3`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.to_t3), and use the
same geometry `MANIFOLD` for either:

```python
print(np.allclose((ux + t3t.UniformTuckerTensorTrain.from_t3(x)).to_dense(), 2 * x.to_dense()))
print(np.allclose((x + ux.to_t3()).to_dense(), 2 * x.to_dense()))
print(t3t.MANIFOLD.base_point(ux).frame)
```

```text
True
True
UT3Frame(shape=(10, 11, 12), N=12, nD=5, nU=5, rL=3, rR=3)
```

### Different padded sizes

Two uniform T3s of the same shape can be padded differently. `+` and `inner` need the same `N`;
[`stack`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.stack) needs the same
`N`, `n` and `r`. Both messages say how to re-pad:

```python
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
uy = t3t.UniformTuckerTensorTrain.from_t3(y)
uz = t3t.UniformTuckerTensorTrain.from_t3(y, N=16)
print(ux, uy, uz, sep='\n')

try:
    ux + uz
except ValueError as e:
    print('ValueError:', e)
try:
    t3t.UniformTuckerTensorTrain.stack((ux, uy))
except ValueError as e:
    print('ValueError:', e)
```

```text
UniformTuckerTensorTrain(shape=(10, 11, 12), N=12, n=5, r=3)
UniformTuckerTensorTrain(shape=(10, 11, 12), N=12, n=3, r=2)
UniformTuckerTensorTrain(shape=(10, 11, 12), N=16, n=3, r=2)
ValueError: UniformTuckerTensorTrain.__add__: other.tucker_supercore and self.tucker_supercore disagree on the padded width N.
    other.tucker_supercore  has shape (3, 3, 16)  so the padded width N = 16   [shape=(d,)+C+(n_other, N), real=(mn_other[i], N[i])]
    self.tucker_supercore   has shape (3, 5, 12)  so the padded width N = 12   [shape=(d,)+C+(n, N), real=(mn[i], N[i])]
    The two have one shape, padded differently: re-pad one operand with from_t3(..., N=16).
ValueError: UniformTuckerTensorTrain.stack: every leaf must share the same static layout (shape, d, N, n, r); got [((10, 11, 12), 3, 12, 3, 2), ((10, 11, 12), 3, 12, 5, 3)]. Ranks may vary, padded sizes may not -- re-pad first (from_t3(x, n=, r=) or backend.algebra.ut3_operations.ut3_pad_ranks).
```

Pad up, to the larger of the two sizes: here, pad `y` like `x`. Padding below an object's ranks
raises, since it would change the tensor. To lower the ranks on purpose, use
[`resize`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.resize) (by slicing) or
[`t3svd`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd) first:

```python
uy = t3t.UniformTuckerTensorTrain.from_t3(y, N=ux.N, n=ux.n, r=ux.r)
print(t3t.UniformTuckerTensorTrain.stack((ux, uy)))

try:
    t3t.UniformTuckerTensorTrain.from_t3(x, n=3)  # x has a Tucker rank 5
except ValueError as e:
    print('ValueError:', e)
```

```text
UniformTuckerTensorTrain(shape=(10, 11, 12), N=12, n=5, r=3, stack_shape=(2,))
ValueError: padded size n=3 is too small: this object needs n >= 5. To truncate deliberately, use TuckerTensorTrain.resize (by slicing), or for the ranks t3svd.
```

[Choose the padded sizes](ragged_uniform.md#choose-the-padded-sizes) says more.

## Tangent vectors

Complete program: [errors_tangent.py](../../examples/howdoi/errors_tangent.py)

### Tangent vectors at different frames

Tangent vectors can be added, and their inner product taken, only at the same frame. Two vectors at
different points cannot:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
x2 = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
frame, frame2 = t3t.MANIFOLD.base_point(x).frame, t3t.MANIFOLD.base_point(x2).frame
u = t3t.MANIFOLD.randn(frame)
u2 = t3t.MANIFOLD.randn(frame2)
try:
    u + u2
except ValueError as e:
    print('ValueError:', e)
```

```text
ValueError: +: the two are at different frames. Coordinates combine at the same frame; run inside safety.unsafe() to skip this numerical check.
```

When the frames have different ranks, the message says so instead:

```python
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
uy = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(y).frame)
try:
    u + uy
except ValueError as e:
    print('ValueError:', str(e).splitlines()[0])  # the message goes on to show the two shapes
```

```text
ValueError: +: other.frame.down_tucker_cores[0] and self.frame.down_tucker_cores[0] disagree on nD[0].
```

There are two fixes, and they give different results.
[`MANIFOLD.transport`](#t3toolbox.manifold.ManifoldGeometry.transport) projects `u2` onto the
tangent space at `frame`, which changes the tensor it represents; use it when you need a tangent
vector at `frame`. To add the tensors exactly, add them as T3s:

```python
u2_moved = t3t.MANIFOLD.transport(u2, frame)
w = u + u2_moved
print(w.frame is u.frame, np.allclose(u2_moved.to_dense(), u2.to_dense()))  # u2 changed

t = u.to_t3() + u2.to_t3()
print(np.allclose(t.to_dense(), u.to_dense() + u2.to_dense()))
```

```text
True False
True
```

Two frames of the same point can be different frames too:
[Transport](tangent_vectors.md#transport) shows it. This check is numerical, so it is skipped inside
[`unsafe()`](#t3toolbox.safety.unsafe) and under `jit`, where the sum is then wrong
([safe mode](safety.md)).

### The frame stack and the tangent stack

A tangent vector has two stacks. The **frame stack** `C` is a batch of base points, from the frame
of a stacked T3. The **tangent stack** `K` is a batch of vectors at each base point, from
`tangent_stack_shape=` of [`MANIFOLD.randn`](#t3toolbox.manifold.ManifoldGeometry.randn). Both of these
have `stack_shape` `(4,)`, but one holds four vectors at one point and the other one vector at each
of four points:

```python
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))
u_k = t3t.MANIFOLD.randn(frame, tangent_stack_shape=(4,))  # K = (4,), C = ()
u_c = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(xs).frame)   # K = (), C = (4,)
print(u_k.stack_shape, u_k.tangent_stack_shape, u_k.frame_stack_shape)
print(u_c.stack_shape, u_c.tangent_stack_shape, u_c.frame_stack_shape)

try:
    u_k + u_c
except ValueError as e:
    print('ValueError:', str(e).splitlines()[0])  # the message goes on to show the two shapes
```

```text
(4,) (4,) ()
(4,) () (4,)
ValueError: +: other.frame.down_tucker_cores[0] and self.frame.down_tucker_cores[0] disagree on the number of axes of C.
```

Passing `tangent_stack_shape=(4,)` to `randn` at the stacked frame makes four vectors at each of four
points, `K + C = (4, 4)`. That does not add to `u_c` either:

```python
u_kc = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(xs).frame, tangent_stack_shape=(4,))
print(u_kc.stack_shape)
try:
    u_kc + u_c
except ValueError as e:
    print('ValueError:', e)
```

```text
(4, 4)
ValueError: +: other.coordinates.V[0] has shape (4, 3, 10): 3 axes, where its pattern needs 4: K has 1 axis and C has 1 axis (from self.frame.down_tucker_cores, self.frame.up_tt_cores, self.frame.left_tt_cores, self.frame.right_tt_cores, self.coordinates.V, self.coordinates.H, other.frame.down_tucker_cores, other.frame.up_tt_cores, other.frame.left_tt_cores, other.frame.right_tt_cores)  [len=d, elm_shape=K+C+(nU[i], N[i])]
```

[Stacked tangent vectors](stacking.md#stacked-tangent-vectors) shows how to split and join each
stack.

### A tangent vector from a frame and coordinates

A [`T3Tangent`](#t3toolbox.tangent_vectors.T3Tangent) built from a frame and coordinates checks that they
fit. The frame stack must be the trailing part of the coordinates' stack, and each coordinate
must have the shape in
[`coordinate_shapes`](#t3toolbox.tangent_vectors.T3Frame.coordinate_shapes):

```python
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
for other_frame in [t3t.MANIFOLD.base_point(xs).frame, t3t.MANIFOLD.base_point(y).frame]:
    try:
        t3t.T3Tangent(other_frame, u.coordinates)
    except ValueError as e:
        print('ValueError:', e)

print(t3t.MANIFOLD.base_point(y).frame.coordinate_shapes)
```

```text
ValueError: T3Tangent: coordinates.V[0] has shape (3, 10): 2 axes, where its pattern needs at least 3: C has 1 axis (from frame.down_tucker_cores, frame.up_tt_cores, frame.left_tt_cores, frame.right_tt_cores)  [len=d, elm_shape=K+C+(nU[i], N[i])]
ValueError: T3Tangent: coordinates.V[0] and frame.up_tt_cores[0] disagree on nU[0].
    coordinates.V[0]      has shape (3, 10)    so nU[0] = 3   [len=d, elm_shape=K+C+(nU[i], N[i])]
    frame.up_tt_cores[0]  has shape (1, 2, 2)  so nU[0] = 2   [len=d, elm_shape=C+(rL[i], nU[i], rR[i+1])]
(((2, 10), (3, 11), (2, 12)), ((1, 2, 2), (2, 3, 2), (2, 2, 1)))
```

### Ragged and uniform tangent vectors

A ragged tangent vector does not mix with a uniform one. `MANIFOLD` serves both layers, but one layer
per call. A mixed call raises `TypeError`, and the message names the conversion:

```python
ux = t3t.UniformTuckerTensorTrain.from_t3(x)
uframe = t3t.MANIFOLD.base_point(ux).frame
uu = t3t.MANIFOLD.randn(uframe)
for expr in ['uu + u', 'u + uu', 't3t.MANIFOLD.inner(u, uu)', 't3t.MANIFOLD.transport(uu, frame)']:
    try:
        eval(expr)
    except TypeError as e:
        print(expr, '->', type(e).__name__ + ':', e)
```

```text
uu + u -> TypeError: + takes a UT3Tangent, not a T3Tangent
u + uu -> TypeError: + takes a T3Tangent, not a UT3Tangent
t3t.MANIFOLD.inner(u, uu) -> TypeError: ManifoldGeometry.inner: every argument of one call is of one layer, ragged or uniform; got a T3Tangent (ragged), a UT3Tangent (uniform). Convert to one layer first (T3Tangent: UT3Tangent.from_t3tangent(v); UT3Tangent: v.to_t3tangent()).
t3t.MANIFOLD.transport(uu, frame) -> TypeError: ManifoldGeometry.transport: every argument of one call is of one layer, ragged or uniform; got a UT3Tangent (uniform), a T3Frame (ragged). Convert to one layer first (UT3Tangent: v.to_t3tangent(); T3Frame: UT3Frame.from_t3frame(frame)).
```

Converting one of them is not enough: the converted vector sits at a converted frame, which differs
from the other vector's frame, so the sum raises "the two are at different frames". Convert one vector, and
transport the other to its frame. Here both frames are frames of the same point `x`, so transport
does not change the vector:

```python
ut = t3t.UT3Tangent.from_t3tangent(u)
w = ut + t3t.MANIFOLD.transport(uu, ut.frame)
print(np.allclose(w.to_dense(), u.to_dense() + uu.to_dense()))
```

```text
True
```

## Backend: raw data

Complete program: [errors_backend.py](../../examples/howdoi/errors_backend.py)

The backend functions of the chain and T3 algebra refuse an argument that does not fit by the
function's name and the argument's, as the classes do (`t3_add` of T3s with different stacks says
`t3_add: y.tucker_cores[0] and x.tucker_cores[0] disagree on C`). Other backend functions check
less: a mistake may raise from numpy deep inside, with a message about arrays, or not raise at all
and give a wrong result. Here the Tucker cores are transposed:

```python
import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import t3_conversions, t3_operations

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)).data  # (tucker_cores, tt_cores)
bad = (tuple(B.T for B in x[0]), x[1])
try:
    t3_conversions.t3_to_dense(bad)
except ValueError as e:
    print('ValueError:', str(e).splitlines()[0])
```

```text
ValueError: t3_to_dense: x.tt_cores[0] and x.tucker_cores[0] disagree on n[0].
```

Where a backend function does not check, build the class from the data. It checks the structure
and says what is wrong:

```python
try:
    t3t.TuckerTensorTrain(*bad)
except ValueError as e:
    print('ValueError:', e)
```

```text
ValueError: TuckerTensorTrain: tt_cores[0] and tucker_cores[0] disagree on n[0].
    tt_cores[0]      has shape (1, 3, 3)  so n[0] = 3   [len=d, elm_shape=C+(r[i], n[i], r[i+1])]
    tucker_cores[0]  has shape (10, 3)    so n[0] = 10   [len=d, elm_shape=C+(n[i], N[i])]
```

[`t3_core_shapes`](#t3toolbox.backend.algebra.t3_operations.t3_core_shapes) gives the shapes the cores
should have, to compare with the shapes they do have:

```python
expected = t3_operations.t3_core_shapes((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
actual = (tuple(B.shape for B in bad[0]), tuple(G.shape for G in bad[1]))
print(expected[0])
print(actual[0])
```

```text
((3, 10), (5, 11), (2, 12))
((10, 3), (11, 5), (12, 2))
```

For the raw data of a tangent vector, a frame `(down, up, left, right)` and coordinates
`(tucker_coordinates, tt_coordinates)`,
[`fv_coordinate_shapes`](#t3toolbox.backend.algebra.fv_operations.fv_coordinate_shapes) gives the shapes the
coordinates must have at that frame (without stack axes), and building
[`T3Tangent`](#t3toolbox.tangent_vectors.T3Tangent) checks the pair. Here the coordinates belong to a
point of other ranks:

```python
from t3toolbox.backend.algebra import fv_operations

point = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
other = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
frame = t3t.MANIFOLD.base_point(point).frame.data
v = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(other).frame).coordinates
print(fv_operations.fv_coordinate_shapes(frame)[0])
print(tuple(V.shape for V in v[0]))

try:
    t3t.T3Tangent(t3t.T3Frame(*frame), v)
except ValueError as e:
    print('ValueError:', e)
```

```text
((3, 10), (5, 11), (2, 12))
((2, 10), (3, 11), (2, 12))
ValueError: T3Tangent: coordinates.V[0] and frame.up_tt_cores[0] disagree on nU[0].
    coordinates.V[0]      has shape (2, 10)    so nU[0] = 2   [len=d, elm_shape=K+C+(nU[i], N[i])]
    frame.up_tt_cores[0]  has shape (1, 3, 3)  so nU[0] = 3   [len=d, elm_shape=C+(rL[i], nU[i], rR[i+1])]
```

The raw data of a uniform T3 is `(tucker_supercore, tt_supercore, shape, masks)`, with the masks
as a plain pair of arrays. Wrap them in
[`UT3Masks`](#t3toolbox.uniform_tucker_tensor_train.UT3Masks) to build the class:

```python
from t3toolbox.uniform_tucker_tensor_train import UT3Masks

ux = t3t.UniformTuckerTensorTrain.from_t3(point).data
print(t3t.UniformTuckerTensorTrain(*ux[:3], UT3Masks(*ux[3])))
try:
    t3t.UniformTuckerTensorTrain(ux[0][:, :4], ux[1], ux[2], UT3Masks(*ux[3]))  # Tucker padding cut to 4
except ValueError as e:
    print('ValueError:', e)
```

```text
UniformTuckerTensorTrain(shape=(10, 11, 12), N=12, n=5, r=3)
ValueError: UniformTuckerTensorTrain: self.tt_supercore and self.tucker_supercore disagree on the padded width n.
    self.tt_supercore      has shape (3, 3, 5, 3)  so the padded width n = 5   [shape=(d,)+C+(r, n, r), real=(mr[i], mn[i], mr[i+1])]
    self.tucker_supercore  has shape (3, 4, 12)    so the padded width n = 4   [shape=(d,)+C+(n, N), real=(mn[i], N[i])]
```

For uniform frames, [`ufv_coordinate_shapes`](#t3toolbox.backend.algebra.ufv_operations.ufv_coordinate_shapes)
gives the coordinate supercore shapes.

## See also

- [How to read T3Toolbox signatures](../reading_signatures.md): the notation in full.
- [How do I create a Tucker tensor train, read it back, and save it?](create.md)
- [How do I move between tensor trains and Tucker tensor trains, or port code from another tensor-train library?](tensor_trains.md): core layouts
  in other libraries.
- [How do I work with stacked objects?](stacking.md)
- [How do I change the ranks of a Tucker tensor train?](ranks.md): `resize` to common ranks.
- [How do I convert between ragged and uniform representations?](ragged_uniform.md)
- [How do I work with tangent vectors?](tangent_vectors.md)
- [How do I check a result against the dense tensor, and compare two objects?](checking.md)
- [Batching and stacking](../batching_and_stacking.md): the stack axes `C`, `K` and `W`.
- [How do I turn the numerical safety checks on and off?](safety.md): the numerical errors.
- [Numerical contracts](../numerical_contracts.md): what each operation checks in safe mode.
- [All "How do I ...?" pages](index.md)

## API reference

Everything used on this page.

[`TuckerTensorTrain`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain):
[`randn`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.randn),
[`zeros`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.zeros),
[`from_tensor_train`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.from_tensor_train),
[`structure`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.structure),
[`core_shapes`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.core_shapes),
[`ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.ranks),
[`shape`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.shape),
[`tt_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tt_ranks),
[`stack_shape`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.stack_shape),
[`tucker_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tucker_cores),
[`tt_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tt_cores),
[`data`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.data),
[`stack`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.stack),
[`resize`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.resize),
[`t3svd`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd),
[`squash_tails`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.squash_tails),
[`allclose`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.allclose),
[`to_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_dense),
[`+`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.__add__)

[`UniformTuckerTensorTrain`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain):
[`from_t3`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.from_t3),
[`to_t3`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.to_t3),
[`randn`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.randn),
[`uniform_structure`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.uniform_structure),
[`masks`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.masks),
[`tucker_supercore`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.tucker_supercore),
[`tt_supercore`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.tt_supercore),
[`N`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.N),
[`n`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.n),
[`r`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.r),
[`stack`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.stack);
the masks: [`UT3Masks`](#t3toolbox.uniform_tucker_tensor_train.UT3Masks)

[`T3Tangent`](#t3toolbox.tangent_vectors.T3Tangent):
[`coordinates`](#t3toolbox.tangent_vectors.T3Tangent.coordinates),
[`stack_shape`](#t3toolbox.tangent_vectors.T3Tangent.stack_shape),
[`tangent_stack_shape`](#t3toolbox.tangent_vectors.T3Tangent.tangent_stack_shape),
[`frame_stack_shape`](#t3toolbox.tangent_vectors.T3Tangent.frame_stack_shape),
[`to_t3`](#t3toolbox.tangent_vectors.T3Tangent.to_t3).
[`T3Frame`](#t3toolbox.tangent_vectors.T3Frame):
[`coordinate_shapes`](#t3toolbox.tangent_vectors.T3Frame.coordinate_shapes).
[`UT3Tangent`](#t3toolbox.uniform_tangent_vectors.UT3Tangent):
[`from_t3tangent`](#t3toolbox.uniform_tangent_vectors.UT3Tangent.from_t3tangent).

Geometries: [`MANIFOLD.base_point`](#t3toolbox.manifold.ManifoldGeometry.base_point),
[`MANIFOLD.randn`](#t3toolbox.manifold.ManifoldGeometry.randn),
[`MANIFOLD.transport`](#t3toolbox.manifold.ManifoldGeometry.transport),
[`MANIFOLD.project_ambient`](#t3toolbox.manifold.ManifoldGeometry.project_ambient).
Safety: [`unsafe`](#t3toolbox.safety.unsafe)

Backend: [`t3_from_tensor_train`](#t3toolbox.backend.algebra.t3_conversions.t3_from_tensor_train),
[`t3_to_dense`](#t3toolbox.backend.algebra.t3_conversions.t3_to_dense),
[`t3_core_shapes`](#t3toolbox.backend.algebra.t3_operations.t3_core_shapes),
[`fv_coordinate_shapes`](#t3toolbox.backend.algebra.fv_operations.fv_coordinate_shapes),
[`ufv_coordinate_shapes`](#t3toolbox.backend.algebra.ufv_operations.ufv_coordinate_shapes)
