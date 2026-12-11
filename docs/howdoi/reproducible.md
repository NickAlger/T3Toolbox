# How do I make my results reproducible?

[← All "How do I ...?" pages](index.md)


Call `np.random.seed(...)` before you draw. Every random constructor in the library, `randn`,
`random_orthogonal` and their kin, in every layer, draws from numpy's global random state, also
when it returns jax arrays. Nothing else in the library draws from it. To keep your own random
stream instead, draw the cores yourself and build the object from them. Compare a result from
another machine with `allclose`, and `save` what you need exactly.

The table gives each task in each layer, and each column is run as a complete program in the
section its heading links to. Frontend: `x`, `y`, `u`, `v`, `frame` are objects; the spelling is
the same for ragged and uniform objects except where marked. Backend: they are the raw arrays the
objects hold (`.data`); `rng` is a `np.random.Generator`.

| To do | [Frontend](#seed-the-random-state) | [Ragged backend](#backend-ragged-cores) | [Uniform backend](#backend-uniform-supercores) |
|---|---|---|---|
| Fix every random draw | `np.random.seed(0)`, before the draws | the same | the same |
| Random T3 | [`TuckerTensorTrain.randn(...)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.randn); uniform: [`UniformTuckerTensorTrain.randn(...)`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.randn) | [`t3_corewise_randn(...)`](#t3toolbox.backend.algebra.t3_constructors.t3_corewise_randn) | [`ut3_corewise_randn(...)`](#t3toolbox.backend.algebra.ut3_constructors.ut3_corewise_randn) |
| Frame at a random point | [`T3Frame.random_orthogonal(...)`](#t3toolbox.frame_variations_format.T3Frame.random_orthogonal); uniform: [`UT3Frame.random_orthogonal(...)`](#t3toolbox.uniform_frame_variations_format.UT3Frame.random_orthogonal) | [`t3_orthogonal_representations`](#t3toolbox.backend.algebra.fv_conversions.t3_orthogonal_representations) of a random T3 | [`ut3_orthogonal_representations`](#t3toolbox.backend.algebra.ufv_conversions.ut3_orthogonal_representations) of a random T3 |
| Random tangent vector | [`MANIFOLD.randn(frame)`](#t3toolbox.manifold.ManifoldGeometry.randn), [`MANIFOLD.random_orthogonal(...)`](#t3toolbox.manifold.ManifoldGeometry.random_orthogonal); uniform: `UNIFORM_MANIFOLD` | [`fv_variations_randn`](#t3toolbox.backend.algebra.fv_operations.fv_variations_randn), then [`tv_orthogonal_gauge_projection`](#t3toolbox.backend.algebra.tv_operations.tv_orthogonal_gauge_projection) | `np.random.randn` supercores, then [`utv_orthogonal_gauge_projection`](#t3toolbox.backend.algebra.utv_operations.utv_orthogonal_gauge_projection) |
| Draw from your own generator | [build from your cores](#use-your-own-generator): [`TuckerTensorTrain(B, G)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain), [`T3Variations`](#t3toolbox.frame_variations_format.T3Variations) then `MANIFOLD.project` | tuples of `rng` draws | `rng` supercores, with the masks from a template |
| Compare a T3 from elsewhere | [`x.allclose(y)`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.allclose), not `corewise_equal` | [the relative distance](checking.md#ragged-cores) | [the relative distance](checking.md#uniform-supercores), squashed first |
| Compare a tangent vector from elsewhere | [`u.to_t3().allclose(v.to_t3())`](#t3toolbox.manifold.T3Tangent.to_t3) ([more](checking.md#compare-two-tangent-vectors)); uniform: [`u.to_ut3().squash_tails()`](#t3toolbox.uniform_manifold.UT3Tangent.to_ut3)`.allclose(v.to_ut3().squash_tails())` | through [`tv_to_t3`](#t3toolbox.backend.algebra.tv_operations.tv_to_t3) | through [`utv_to_ut3`](#t3toolbox.backend.algebra.utv_operations.utv_to_ut3), then [`ut3_squash_tails`](#t3toolbox.backend.algebra.ut3_operations.ut3_squash_tails) ([more](checking.md#uniform-tangent-vectors)) |
| Keep a result exactly | [`save`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.save), [`load`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.load); a tangent vector keeps its frame | [`save_core_families`](#t3toolbox.backend.base.common.save_core_families) of `x`, or of `frame + u` ([more](create.md#ragged-frame-and-variations)) | [`ut3_save`](#t3toolbox.backend.algebra.ut3_constructors.ut3_save); [`ufv_save`](#t3toolbox.backend.algebra.ufv_operations.ufv_save) the frame and the variations ([more](create.md#uniform-frame-and-variations)) |

Optimizers that draw minibatches take a `np.random.Generator` of their own, `rng`; see
[Fitting and optimization](../fitting_and_optimization.md).

## Seed the random state

Complete program: [reproducible_seed.py](../../examples/howdoi/reproducible_seed.py)

The same seed gives the same cores, bit for bit
([`corewise_equal`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.corewise_equal)). That holds
for T3s, for frames from
[`T3Frame.random_orthogonal`](#t3toolbox.frame_variations_format.T3Frame.random_orthogonal), and
for tangent vectors from [`MANIFOLD.randn`](#t3toolbox.manifold.ManifoldGeometry.randn), and
equally for [`random_orthogonal_like`](#t3toolbox.frame_variations_format.T3Frame.random_orthogonal_like), [`randn_like`](#t3toolbox.manifold.ManifoldGeometry.randn_like),
[`MANIFOLD.random_orthogonal`](#t3toolbox.manifold.ManifoldGeometry.random_orthogonal),
[`T3Variations.randn`](#t3toolbox.frame_variations_format.T3Variations.randn), `COREWISE.randn`
and the uniform twins:

```python
import numpy as np
import t3toolbox as t3t

def draw():
    x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
    frame = t3t.T3Frame.random_orthogonal((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
    return x, frame, t3t.MANIFOLD.randn(frame)

np.random.seed(0)
x, frame, u = draw()
np.random.seed(0)
x_again, frame_again, u_again = draw()
np.random.seed(1)
x_other, _, _ = draw()
print(x_again.corewise_equal(x), frame_again.corewise_equal(frame), u_again.corewise_equal(u))
print(x_other.corewise_equal(x))
```

```text
True True True
False
```

Each draw moves the global state on, so a draw depends on every draw before it. Change the ranks
of `x` and the `y` drawn after it changes too. Seed again before a draw you want to pin, or keep
the order and sizes of all draws fixed:

```python
np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))

np.random.seed(0)
x_bigger = t3t.TuckerTensorTrain.randn((10, 11, 12), (4, 5, 2), (1, 3, 2, 1))  # one Tucker rank more
y_after = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
print(y_after.corewise_equal(y))
```

```text
False
```

One seed also gives different tensors in different layouts. A uniform T3 draws its padded
supercores, and a stack draws all its elements at once, so neither matches the ragged T3 drawn
from the same seed. To get the same tensor in another layout, convert it
([Ragged and uniform](ragged_uniform.md)) or stack it ([Stacking](stacking.md)):

```python
np.random.seed(0)
ux = t3t.UniformTuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(2,))
X = x.to_dense()
print(np.allclose(ux.to_dense(), X), np.allclose(xs.to_dense()[0], X))
print(np.allclose(t3t.UniformTuckerTensorTrain.from_t3(x).to_dense(), X))
```

```text
False False
True
```

The library's other operations are deterministic and leave the random state alone: rounding,
orthogonalizing and building frames draw nothing. (The few that need random directions, such as
[`T3Frame.padded`](#t3toolbox.frame_variations_format.T3Frame.padded), take a `seed=` of their own
and use a separate stream.) So seeding once at the top fixes the whole program:

```python
state = np.random.get_state()
z, _, _ = (x + y).t3svd()
f = t3t.MANIFOLD.frame(x)
uf = t3t.UNIFORM_MANIFOLD.frame(ux)
p = t3t.T3Frame.padded(x, (4, 6, 3), (1, 4, 3, 1))
print(all(np.array_equal(a, b) for a, b in zip(state, np.random.get_state())))
```

```text
True
```

## Use your own generator

Complete program: [reproducible_generator.py](../../examples/howdoi/reproducible_generator.py)

`np.random.seed` resets a state that other code shares. To keep a stream of your own, draw the
cores with a `np.random.Generator` and build the object from them
([more on building from cores](create.md#from-your-own-cores)):

```python
import numpy as np
import t3toolbox as t3t

def randn_t3(rng, shape, tucker_ranks, tt_ranks):
    B = tuple(rng.standard_normal((n, N)) for n, N in zip(tucker_ranks, shape))
    G = tuple(rng.standard_normal((tt_ranks[i], n, tt_ranks[i + 1])) for i, n in enumerate(tucker_ranks))
    return t3t.TuckerTensorTrain(B, G)

x = randn_t3(np.random.default_rng(0), (10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
x_again = randn_t3(np.random.default_rng(0), (10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
print(x.structure)
print(x_again.corewise_equal(x))
```

```text
((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), ())
True
```

A random tangent vector is random variations, in the shapes the frame gives, then the gauge
projection [`MANIFOLD.project`](#t3toolbox.manifold.ManifoldGeometry.project). That is what
`MANIFOLD.randn` does:

```python
rng = np.random.default_rng(0)
frame = t3t.MANIFOLD.frame(x)
tucker_shapes, tt_shapes = frame.variation_shapes
g = t3t.T3Variations(tuple(rng.standard_normal(s) for s in tucker_shapes),
                     tuple(rng.standard_normal(s) for s in tt_shapes))
u = t3t.MANIFOLD.project(t3t.T3Tangent(frame, g))
print(u.is_gauged())
```

```text
True
```

For a uniform T3, convert one drawn this way with
[`from_t3`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.from_t3). For a
uniform tangent vector, take the shapes and masks from the zero vector at the frame:

```python
ux = t3t.UniformTuckerTensorTrain.from_t3(x)
uframe = t3t.UNIFORM_MANIFOLD.frame(ux)
zero = t3t.UT3Tangent.zeros(uframe).variations
g = t3t.UT3Variations(rng.standard_normal(zero.tucker_variations.shape),
                      rng.standard_normal(zero.tt_variations.shape), zero.shape, zero.masks)
uu = t3t.UNIFORM_MANIFOLD.project(t3t.UT3Tangent(uframe, g))
print(uu.is_gauged().all())
```

```text
True
```

## Jax arrays

Complete program: [reproducible_jax.py](../../examples/howdoi/reproducible_jax.py)

With `use_jax=True` the constructors still draw from numpy's global state, then convert the
draws to jax arrays (float32, unless jax's 64-bit mode is on). So `np.random.seed` fixes them, and
no jax key is involved. A jax draw is the numpy draw, rounded to float32:

```python
import numpy as np
import jax  # use_jax=True needs jax installed
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
np.random.seed(0)
xj = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), use_jax=True)
print(xj.contains_jax)
print(all(np.array_equal(np.asarray(a), b.astype(np.float32))
          for a, b in zip(xj.tucker_cores + xj.tt_cores, x.tucker_cores + x.tt_cores)))
```

```text
True
True
```

To draw from jax keys instead, draw the cores with `jax.random` and build the T3 from them, as
[with a numpy generator](#use-your-own-generator). But the numbers a jax key gives have changed
between jax releases: jax 0.4.30 and 0.10 give different `jax.random.normal` for the same key.

## On another machine

Complete program: [reproducible_machines.py](../../examples/howdoi/reproducible_machines.py)

The stream of `np.random.seed` is frozen by numpy's compatibility policy, so the draws are the same
in every numpy version. A `np.random.Generator` carries no such promise: numpy may change its
algorithms between versions, so save results that must survive an upgrade. What is computed from
the draws may differ in the last bits with another BLAS build, processor or thread count, and an
SVD may then return its vectors with other signs, or rotated where singular values tie. So compare
**tensors** with [`allclose`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.allclose), never
cores with `corewise_equal` ([Checking](checking.md#compare-two-t3s)); print comparisons, not raw
numbers; and in float32 under jax, compare in float64
([Checking: float32 and jax](checking.md#float32-and-jax)).

Cores that differ only in sign are easy to get on one machine too. Rounding a rounded T3 again
gives the same tensor, with some signs flipped:

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
z, _, _ = x.t3svd()
zz, _, _ = z.t3svd()
same_up_to_sign = all(np.allclose(abs(a), abs(b)) for a, b in zip(z.tucker_cores + z.tt_cores, zz.tucker_cores + zz.tt_cores))
print(zz.allclose(z), zz.corewise_equal(z), same_up_to_sign)
```

```text
True False True
```

### A tangent vector needs its own frame

A frame at a point is not unique: it is fixed only up to an orthogonal change of basis on each
edge, which depends on the cores it was computed from. So the same variations in another frame are
another tangent vector. Keep a vector's frame with it, or move the vector to the new frame with
[`MANIFOLD.transport`](#t3toolbox.manifold.ManifoldGeometry.transport). Vectors in different
frames compare as tensors, through [`to_t3`](#t3toolbox.manifold.T3Tangent.to_t3);
[`allclose`](#t3toolbox.manifold.T3Tangent.allclose) on the vectors raises:

```python
frame = t3t.MANIFOLD.frame(x)
u = t3t.MANIFOLD.randn(frame)
frame_z = t3t.MANIFOLD.frame(z)  # the same point, computed from other cores

print(frame_z.to_t3().allclose(frame.to_t3()))  # the same point ...
print(t3t.safety.frames_equal(frame_z.data, frame.data))  # ... but another frame

wrong = t3t.T3Tangent(frame_z, u.variations)
moved = t3t.MANIFOLD.transport(u, frame_z)
print(wrong.to_t3().allclose(u.to_t3()), moved.to_t3().allclose(u.to_t3()))
try:
    moved.allclose(u)
except ValueError:
    print('moved.allclose(u) raises ValueError: the frames differ')
```

```text
True
False
False True
moved.allclose(u) raises ValueError: the frames differ
```

### Keep a result exactly

To get the same cores later, or elsewhere, save them rather than compute them again.
[`save`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.save) and
[`load`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.load) keep every bit;
[`T3Tangent.save`](#t3toolbox.manifold.T3Tangent.save) keeps the frame with the variations.
[Create, read and save](create.md#save-and-load) covers every class and the backend:

```python
z.save('z.npz')
print(t3t.TuckerTensorTrain.load('z.npz').corewise_equal(z))

u.save('u.npz')
print(t3t.T3Tangent.load('u.npz').corewise_equal(u))
```

```text
True
True
```

## Backend: ragged cores

Complete program: [reproducible_backend_t3.py](../../examples/howdoi/reproducible_backend_t3.py)

The backend constructors draw from the same global state. A random tangent vector is
[`fv_variations_randn`](#t3toolbox.backend.algebra.fv_operations.fv_variations_randn), then the gauge
projection [`tv_orthogonal_gauge_projection`](#t3toolbox.backend.algebra.tv_operations.tv_orthogonal_gauge_projection):

```python
import numpy as np
from t3toolbox.backend.base import corewise
from t3toolbox.backend.algebra import fv_conversions, fv_operations, t3_constructors, tv_operations

def draw():
    x = t3_constructors.t3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
    frame, _ = fv_conversions.t3_orthogonal_representations(x)
    g = fv_operations.fv_variations_randn(fv_operations.fv_variation_shapes(frame))
    return x, frame, tv_operations.tv_orthogonal_gauge_projection(frame, g)

np.random.seed(0)
x, frame, u = draw()
np.random.seed(0)
x_again, frame_again, u_again = draw()
print(corewise.corewise_equal(x_again, x), corewise.corewise_equal(u_again, u))
```

```text
True True
```

With your own generator, the raw data are tuples of draws:

```python
rng = np.random.default_rng(0)
tucker_shapes, tt_shapes = fv_operations.fv_variation_shapes(frame)
g = (tuple(rng.standard_normal(s) for s in tucker_shapes), tuple(rng.standard_normal(s) for s in tt_shapes))
u = tv_operations.tv_orthogonal_gauge_projection(frame, g)
print(tv_operations.tv_gauge_residual(frame, u) < 1e-12)
```

```text
True
```

## Backend: uniform supercores

Complete program: [reproducible_backend_uniform.py](../../examples/howdoi/reproducible_backend_uniform.py)

[`ut3_corewise_randn`](#t3toolbox.backend.algebra.ut3_constructors.ut3_corewise_randn) draws from the
global state. There is no constructor for random uniform variations: fill supercores of the shapes
[`ut3_orthogonal_representations`](#t3toolbox.backend.algebra.ufv_conversions.ut3_orthogonal_representations)
returns, keep its masks, and gauge:

```python
import numpy as np
from t3toolbox.backend.base import corewise
from t3toolbox.backend.algebra import ufv_conversions, ut3_constructors, utv_operations

def draw():
    x = ut3_constructors.ut3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
    frame, v = ufv_conversions.ut3_orthogonal_representations(x)
    g = (np.random.randn(*v[0].shape), np.random.randn(*v[1].shape)) + v[2:]  # not gauged
    return x, frame, utv_operations.utv_orthogonal_gauge_projection(frame, g)

np.random.seed(0)
x, frame, u = draw()
np.random.seed(0)
x_again, frame_again, u_again = draw()
print(corewise.corewise_equal(x_again[:2], x[:2]), corewise.corewise_equal(u_again[:2], u[:2]))
print(utv_operations.utv_gauge_residual(frame, u) < 1e-12)
```

```text
True True
True
```

With your own generator, draw `rng.standard_normal(v[0].shape)` and `rng.standard_normal(v[1].shape)`
in place of `np.random.randn`.

## See also

- [How do I create a Tucker tensor train, read it back, and save it?](create.md): every random
  constructor, and saving every class.
- [How do I check a result against the dense tensor, and compare two objects?](checking.md):
  tolerances, and float32.
- [How do I use NumPy or JAX arrays, and jit-compile my code?](numpy_jax.md)
- [How do I work with tangent vectors?](tangent_vectors.md): frames, and moving a vector between them.
- [Frames and variations](../frame_variations.md): what a frame is, and why variations need theirs.
- [All "How do I ...?" pages](index.md)

## API reference

Everything used on this page.

[`TuckerTensorTrain`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain):
[`randn`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.randn),
[`corewise_equal`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.corewise_equal),
[`allclose`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.allclose),
[`t3svd`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd),
[`to_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_dense),
[`structure`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.structure),
[`contains_jax`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.contains_jax),
[`save`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.save),
[`load`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.load)

[`UniformTuckerTensorTrain`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain):
[`randn`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.randn),
[`from_t3`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.from_t3),
[`to_dense`](#t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.to_dense)

[`T3Frame`](#t3toolbox.frame_variations_format.T3Frame):
[`random_orthogonal`](#t3toolbox.frame_variations_format.T3Frame.random_orthogonal),
[`random_orthogonal_like`](#t3toolbox.frame_variations_format.T3Frame.random_orthogonal_like),
[`padded`](#t3toolbox.frame_variations_format.T3Frame.padded),
[`variation_shapes`](#t3toolbox.frame_variations_format.T3Frame.variation_shapes),
[`to_t3`](#t3toolbox.frame_variations_format.T3Frame.to_t3),
[`corewise_equal`](#t3toolbox.frame_variations_format.T3Frame.corewise_equal);
[`T3Variations`](#t3toolbox.frame_variations_format.T3Variations):
[`randn`](#t3toolbox.frame_variations_format.T3Variations.randn)

[`UT3Frame`](#t3toolbox.uniform_frame_variations_format.UT3Frame):
[`random_orthogonal`](#t3toolbox.uniform_frame_variations_format.UT3Frame.random_orthogonal);
[`UT3Variations`](#t3toolbox.uniform_frame_variations_format.UT3Variations)

[`T3Tangent`](#t3toolbox.manifold.T3Tangent):
[`is_gauged`](#t3toolbox.manifold.T3Tangent.is_gauged),
[`to_t3`](#t3toolbox.manifold.T3Tangent.to_t3),
[`allclose`](#t3toolbox.manifold.T3Tangent.allclose),
[`corewise_equal`](#t3toolbox.manifold.T3Tangent.corewise_equal),
[`save`](#t3toolbox.manifold.T3Tangent.save),
[`load`](#t3toolbox.manifold.T3Tangent.load);
[`UT3Tangent`](#t3toolbox.uniform_manifold.UT3Tangent):
[`zeros`](#t3toolbox.uniform_manifold.UT3Tangent.zeros),
[`to_ut3`](#t3toolbox.uniform_manifold.UT3Tangent.to_ut3)

[`MANIFOLD`](#t3toolbox.manifold.ManifoldGeometry):
[`frame`](#t3toolbox.manifold.ManifoldGeometry.frame),
[`randn`](#t3toolbox.manifold.ManifoldGeometry.randn),
[`randn_like`](#t3toolbox.manifold.ManifoldGeometry.randn_like),
[`random_orthogonal`](#t3toolbox.manifold.ManifoldGeometry.random_orthogonal),
[`project`](#t3toolbox.manifold.ManifoldGeometry.project),
[`transport`](#t3toolbox.manifold.ManifoldGeometry.transport);
[`UNIFORM_MANIFOLD`](#t3toolbox.uniform_manifold.UniformManifoldGeometry):
[`frame`](#t3toolbox.uniform_manifold.UniformManifoldGeometry.frame),
[`project`](#t3toolbox.uniform_manifold.UniformManifoldGeometry.project);
[`frames_equal`](#t3toolbox.safety.frames_equal)

Backend: [`t3_corewise_randn`](#t3toolbox.backend.algebra.t3_constructors.t3_corewise_randn),
[`ut3_corewise_randn`](#t3toolbox.backend.algebra.ut3_constructors.ut3_corewise_randn),
[`ut3_save`](#t3toolbox.backend.algebra.ut3_constructors.ut3_save),
[`ufv_save`](#t3toolbox.backend.algebra.ufv_operations.ufv_save),
[`t3_orthogonal_representations`](#t3toolbox.backend.algebra.fv_conversions.t3_orthogonal_representations),
[`ut3_orthogonal_representations`](#t3toolbox.backend.algebra.ufv_conversions.ut3_orthogonal_representations),
[`fv_variations_randn`](#t3toolbox.backend.algebra.fv_operations.fv_variations_randn),
[`fv_variation_shapes`](#t3toolbox.backend.algebra.fv_operations.fv_variation_shapes),
[`tv_orthogonal_gauge_projection`](#t3toolbox.backend.algebra.tv_operations.tv_orthogonal_gauge_projection),
[`tv_gauge_residual`](#t3toolbox.backend.algebra.tv_operations.tv_gauge_residual),
[`utv_orthogonal_gauge_projection`](#t3toolbox.backend.algebra.utv_operations.utv_orthogonal_gauge_projection),
[`utv_gauge_residual`](#t3toolbox.backend.algebra.utv_operations.utv_gauge_residual),
[`save_core_families`](#t3toolbox.backend.base.common.save_core_families),
[`tv_to_t3`](#t3toolbox.backend.algebra.tv_operations.tv_to_t3),
[`utv_to_ut3`](#t3toolbox.backend.algebra.utv_operations.utv_to_ut3),
[`ut3_squash_tails`](#t3toolbox.backend.algebra.ut3_operations.ut3_squash_tails),
[`corewise_equal`](#t3toolbox.backend.base.corewise.corewise_equal)
