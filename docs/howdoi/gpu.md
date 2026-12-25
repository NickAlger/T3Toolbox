# How do I run on a GPU?

[← All "How do I ...?" pages](index.md)

Install jax with GPU support, and give the library jax arrays or pass `use_jit=True` to an optimizer: the work then runs
on the GPU. Then choose the precision. jax computes in float32 by default, and on some GPUs it computes float32 matrix
products to only about three digits unless you ask for more.

The settings belong to jax and act on the whole process, so the library does not change them. They are the same for every
class and for the backend functions. Put them at the top of the program.

| To | Set |
|---|---|
| Compute in float64 | `jax.config.update('jax_enable_x64', True)` ([more](numpy_jax.md#float32-and-float64)) |
| [Compute in true float32](#float32-on-a-gpu) | `jax.config.update('jax_default_matmul_precision', 'highest')` |
| [Speed up jets](#an-xla-setting-for-jets) | `XLA_FLAGS=--xla_gpu_dot_merger_threshold_mb=0`, in the environment |

The measurements on this page are from one machine (NVIDIA A100 80 GB, jax 0.10.2, December 2026).

## Put the work on the GPU

The library follows its arrays. Numpy arrays are computed on the CPU, also when a GPU is present; jax arrays are computed where jax
puts them, which is the GPU if jax has one (`jax.devices()` says). An optimizer with `use_jit=True` moves
the start and the batch to jax itself. For anything else, convert first with
[`to_jax`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_jax)
([numpy or jax arrays](numpy_jax.md#numpy-or-jax-arrays)).

## Float32 on a GPU

Complete program: [gpu_float32.py](../../examples/howdoi/gpu_float32.py)

On some GPUs, the A100 among them, jax's default computes float32 matrix products in a reduced-precision format (TF32).
The result still says `float32`. This setting gives true float32:

```python
import jax
jax.config.update('jax_default_matmul_precision', 'highest')

import numpy as np
import t3toolbox as t3t
from t3toolbox.fitting import ApplyBatch
from t3toolbox.optimizers import newton_cg

np.random.seed(0)
A = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))  # the tensor to recover
ww = [np.random.randn(400, N) for N in A.shape]
ww = [w / np.linalg.norm(w, axis=1, keepdims=True) for w in ww]         # sample vectors of unit norm
batch = ApplyBatch((), ww, A.apply(ww))
x0 = t3t.TuckerTensorTrain.zeros((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))

x, stats = newton_cg(t3t.MANIFOLD, batch, x0, use_jit=True)
print(x.contains_jax, x.tucker_cores[0].dtype)
print(np.linalg.norm(x.to_dense() - A.to_dense()) / np.linalg.norm(A.to_dense()) < 1e-4)
```

```text
True float32
True
```

To see what is set, read it back; `None` is jax's default:

```python
print(jax.config.jax_default_matmul_precision, jax.config.jax_enable_x64)
```

```text
highest False
```

The optimizers ([`newton_cg`](#t3toolbox.optimizers.newton_cg), [`mc_sgd`](#t3toolbox.optimizers.mc_sgd),
[`adam`](#t3toolbox.optimizers.adam), [`gradient_descent`](#t3toolbox.optimizers.gradient_descent)) warn when a fit is
about to run in float32 on a GPU with the setting at its default. Nothing else in the library warns, and any value you set
yourself silences it.

What each choice cost for one Gauss-Newton product, against float64:

| | Relative error, `d = 4` to `d = 32` | Speed | Memory |
|---|---|---|---|
| float64 | | 1 | 1 |
| true float32 | 3e-7 to 6e-6 | 1.3 to 1.9 times faster | half |
| float32 by default | 7e-4 to 6e-3 | 2.0 to 2.2 times faster | half |

Lower the precision with care. The errors above are for one operation on well-conditioned synthetic problems, so read them as
the least to expect: an ill-conditioned fit, a high jet order or a long chain can lose much more. A fit also cannot
converge further than its precision allows. When in doubt, compare with a float64 run.

## An XLA setting for jets

This concerns sampling with derivatives (a jet order above 0). XLA, jax's compiler, merges small matrix products, and
with jets the merged program was slower. Turn the merging off in the shell, before the program starts:

```bash
export XLA_FLAGS=--xla_gpu_dot_merger_threshold_mb=0
```

From Python, set `os.environ['XLA_FLAGS']` before jax is first imported.

| Samples per call | Speed of a Gauss-Newton product with two derivatives | Scratch memory |
|---|---|---|
| 1,024 | 1.4 times faster | about half |
| 4,096 | 1.7 times faster | about half |
| 16,384 | no change | no change |

(TT rank 32, Tucker rank 16, `d = 8`.) An exact Hessian product with one derivative (all ranks 16, mode size 128, `d = 8`) gained at larger
counts too: at 8,192 samples per chunk it was 1.4 times faster on the ragged layout and 1.7 times on the uniform one, at 16,384 it was 1.4 and 1.5
times, and at 32,768 there was no change. Without derivatives the setting made no difference. It is a debug option of XLA and may change between
versions. A jax that does not know it stops the program with `Unknown flag in XLA_FLAGS`; jax 0.4.30 is one.

## See also

- [How do I control the memory and speed of a fit?](plans.md): chunks of samples, a memory budget, several GPUs.
- [How do I use NumPy or JAX arrays, and jit-compile my code?](numpy_jax.md): converting, float64, and what recompiles.
- [How do I convert between ragged and uniform representations?](ragged_uniform.md#which-is-faster): which form is faster on a GPU.
- [How do I check a result against the dense tensor, and compare two objects?](checking.md#float32-and-jax): tolerances in float32.
- [Fitting and optimization](../fitting_and_optimization.md): the optimizers.
- [All "How do I ...?" pages](index.md)

## API reference

Everything used on this page.

[`TuckerTensorTrain`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain):
[`randn`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.randn),
[`zeros`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.zeros),
[`apply`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.apply),
[`to_jax`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_jax),
[`contains_jax`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.contains_jax),
[`to_dense`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_dense)

Fitting: [`ApplyBatch`](#t3toolbox.fitting.ApplyBatch),
[`newton_cg`](#t3toolbox.optimizers.newton_cg),
[`mc_sgd`](#t3toolbox.optimizers.mc_sgd),
[`adam`](#t3toolbox.optimizers.adam),
[`gradient_descent`](#t3toolbox.optimizers.gradient_descent)
