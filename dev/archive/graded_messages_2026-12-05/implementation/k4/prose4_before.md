### t3toolbox/uniform_tucker_tensor_train.py::UniformTuckerTensorTrain.entries (`t3toolbox/uniform_tucker_tensor_train.py:409-424`)

```text
"""Entry/entries of the represented dense tensor, evaluated without forming it (shares
:py:func:`~t3toolbox.backend.ut3_sampling.ut3_entries`).

Precondition-free (exact for any cores). Uniform mirror of
:py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.entries`.

Examples
--------
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.uniform_tucker_tensor_train as ut3
>>> np.random.seed(0)
>>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
>>> print(bool(abs(float(x.entries((3, 5, 7))) - float(x.to_dense()[3, 5, 7])) < 1e-9))
True
"""
```

### t3toolbox/uniform_tucker_tensor_train.py::UniformTuckerTensorTrain.apply (`t3toolbox/uniform_tucker_tensor_train.py:435-451`)

```text
"""Contract the represented tensor with vectors in **all** modes, without forming it (shares
:py:func:`~t3toolbox.backend.ut3_sampling.ut3_apply`; a scalar per stack element).

Precondition-free (exact for any cores). Uniform mirror of
:py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.apply`.

Examples
--------
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.uniform_tucker_tensor_train as ut3
>>> np.random.seed(0)
>>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
>>> ww = (np.random.randn(10), np.random.randn(11), np.random.randn(12))
>>> print(bool(np.allclose(x.apply(ww), np.einsum('ijk,i,j,k->', x.to_dense(), *ww))))
True
"""
```

### t3toolbox/uniform_tucker_tensor_train.py::UniformTuckerTensorTrain.probe (`t3toolbox/uniform_tucker_tensor_train.py:461-488`)

```text
"""Probe: contract all-but-one mode, for each mode (leaving mode ``i`` free), without forming the
dense tensor (shares :py:func:`~t3toolbox.backend.ut3_sampling.ut3_probe`). **Mirrors** the sample's form:
ragged ``ww`` in, a ``len=d`` tuple out; packed ``(d,)+F_in+W+(N,)`` in, the packed array out.

The probe stack ``W`` (on ``ww``) is frame-inner with the T3 stack: each probe is ``W + stack_shape +
(Ni,)``. Precondition-free. Uniform mirror of
:py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.probe`.

See Also
--------
apply
entries
probe_corewise_tangent

Examples
--------
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.uniform_tucker_tensor_train as ut3
>>> np.random.seed(0)
>>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
>>> ww = (np.random.randn(10), np.random.randn(11), np.random.randn(12))
>>> zz = x.probe(ww)
>>> print([z.shape for z in zz])           # one free mode each: (Ni,)
[(10,), (11,), (12,)]
>>> print(bool(np.allclose(zz[0], np.einsum('ijk,j,k->i', x.to_dense(), ww[1], ww[2]))))
True
"""
```

### t3toolbox/uniform_tucker_tensor_train.py::UniformTuckerTensorTrain.apply_corewise_transpose (`t3toolbox/uniform_tucker_tensor_train.py:501-532`)

```text
"""Corewise (non-manifold) transpose of :py:meth:`apply`: gradient of ``apply(X(cores), ww)`` w.r.t.
the supercores (treated as free variables) -- for a core-wise optimizer (Adam, L-BFGS).

Returns the raw gradient supercores ``(tucker_grad, tt_grad)`` (a gradient, NOT a tensor). The Section 6.3
``(U,L,R)->G`` substitution; no orthogonality required. ``c`` is an element of ``Y`` (``P*`` per sample), with
no metric, as in the ragged method. ``sum_over_samples=True`` (default) sums the apply stack ``W`` (``Jᵀc``; the
Gauss-Newton gradient when ``c = M r``), so the grads are shaped exactly like the supercores; ``False`` keeps
``W`` as a leading grad stack. Uniform mirror of
:py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.apply_corewise_transpose`.

See Also
--------
apply
probe_corewise_transpose
apply_corewise_hessian

Examples
--------
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.uniform_tucker_tensor_train as ut3
>>> np.random.seed(0)
>>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
>>> ww = [np.random.randn(2, N) for N in (10, 11, 12)]     # apply stack W=(2,)
>>> c = np.random.randn(2)                                 # c, shape=W
>>> gB, gG = x.apply_corewise_transpose(ww, c=c)
>>> print(gB.shape == x.tucker_supercore.shape, gG.shape == x.tt_supercore.shape)   # sum W -> core shapes
True True
>>> kB, kG = x.apply_corewise_transpose(ww, c=c, sum_over_samples=False)
>>> print(kB.shape, kG.shape)                              # keep W: a leading (2,) grad stack
(3, 2, 6, 12) (3, 2, 3, 6, 3)
"""
```

### t3toolbox/uniform_tucker_tensor_train.py::UniformTuckerTensorTrain.entries_corewise_transpose (`t3toolbox/uniform_tucker_tensor_train.py:543-545`)

```text
"""Corewise transpose of :py:meth:`entries`: gradient w.r.t. the supercores (= the one-hot
:py:meth:`apply_corewise_transpose`, scattering ``c`` at ``index``). See
:py:meth:`apply_corewise_transpose` for the return contract and ``sum_over_samples``."""
```

### t3toolbox/uniform_tucker_tensor_train.py::UniformTuckerTensorTrain.probe_corewise_transpose (`t3toolbox/uniform_tucker_tensor_train.py:559-561`)

```text
"""Corewise transpose of :py:meth:`probe`: gradient w.r.t. the supercores. Like
:py:meth:`apply_corewise_transpose` but ``c`` carries one free mode per probe. See
:py:meth:`apply_corewise_transpose` for the return contract and ``sum_over_samples``."""
```

### t3toolbox/uniform_tucker_tensor_train.py::UniformTuckerTensorTrain.probe_corewise_tangent (`t3toolbox/uniform_tucker_tensor_train.py:576-579`)

```text
"""The corewise forward derivative of :py:meth:`probe` on supercores: ``J x_dot`` along ``core_directions``,
the pair of supercores (``y.data[:2]`` of a uniform train ``y`` holding the direction). The uniform mirror of
:py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.probe_corewise_tangent`; the directions' padding is
never read. Mirrors the sample's form, as :py:meth:`probe`."""
```

### t3toolbox/uniform_tucker_tensor_train.py::UniformTuckerTensorTrain.probe_corewise_hessian (`t3toolbox/uniform_tucker_tensor_train.py:594-597`)

```text
"""The corewise Hessian of :py:meth:`probe` on supercores: the second derivative of ``<c, z>`` in the
supercores, applied to ``core_directions`` (as :py:meth:`probe_corewise_tangent` takes them). The uniform mirror
of :py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.probe_corewise_hessian`; the output's padding is
exactly zero."""
```

### t3toolbox/uniform_tucker_tensor_train.py::UniformTuckerTensorTrain.apply_corewise_tangent (`t3toolbox/uniform_tucker_tensor_train.py:611-614`)

```text
"""The corewise forward derivative of :py:meth:`apply` on supercores: ``J x_dot`` along ``core_directions``,
the pair of supercores (``y.data[:2]`` of a uniform train ``y`` holding the direction). The uniform mirror of
:py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.apply_corewise_tangent`; the directions' padding is
never read."""
```

### t3toolbox/uniform_tucker_tensor_train.py::UniformTuckerTensorTrain.apply_corewise_hessian (`t3toolbox/uniform_tucker_tensor_train.py:629-632`)

```text
"""The corewise Hessian of :py:meth:`apply` on supercores: the second derivative of ``<c, z>`` in the
supercores, applied to ``core_directions`` (as :py:meth:`apply_corewise_tangent` takes them). The uniform mirror
of :py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.apply_corewise_hessian`; the output's padding is
exactly zero."""
```

### t3toolbox/uniform_tucker_tensor_train.py::UniformTuckerTensorTrain.entries_corewise_tangent (`t3toolbox/uniform_tucker_tensor_train.py:644-647`)

```text
"""The corewise forward derivative of :py:meth:`entries` on supercores: ``J x_dot`` along ``core_directions``,
the pair of supercores (``y.data[:2]`` of a uniform train ``y`` holding the direction). The uniform mirror of
:py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.entries_corewise_tangent`; the directions' padding is
never read."""
```

### t3toolbox/uniform_tucker_tensor_train.py::UniformTuckerTensorTrain.entries_corewise_hessian (`t3toolbox/uniform_tucker_tensor_train.py:661-664`)

```text
"""The corewise Hessian of :py:meth:`entries` on supercores: the second derivative of ``<c, z>`` in the
supercores, applied to ``core_directions`` (as :py:meth:`entries_corewise_tangent` takes them). The uniform
mirror of :py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.entries_corewise_hessian`; the output's
padding is exactly zero."""
```

### t3toolbox/uniform_tucker_tensor_train.py::UniformTuckerTensorTrain.unscale_coordinates (`t3toolbox/uniform_tucker_tensor_train.py:273-297`)

```text
"""This tensor, fitted in rescaled coordinates, as a function of the original coordinates.

The uniform twin of :py:meth:`t3toolbox.tucker_tensor_train.TuckerTensorTrain.unscale_coordinates`: if
the sample of a fit had coordinate ``j`` of mode ``i`` multiplied by ``scales[i][j]``
(:py:func:`t3toolbox.fitting.rescale_coordinates`), this returns the fitted tensor in the original
coordinates. ``scales`` is the ragged sequence that was given there, ``len=d``, ``elm_shape=(Ni,)``,
whatever the padded mode size ``N`` of this tensor. The ranks and the masks stay. It calls
:py:func:`t3toolbox.backend.data_preparation.ut3_unscale_coordinates`, after checking the form of
``scales`` with :py:func:`t3toolbox.backend.data_preparation.check_coordinate_scales` (a ``ValueError``
if it is not one vector of length ``Ni`` per mode).

Examples
--------
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.uniform_tucker_tensor_train as ut3
>>> np.random.seed(0)
>>> x_fitted = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
>>> scales = [10.0 ** np.random.randn(N) for N in x_fitted.shape]   # one scale per coordinate
>>> ux = ut3.UniformTuckerTensorTrain.from_t3(x_fitted).unscale_coordinates(scales)
>>> print(ux.tucker_supercore.shape, ux.shape)
(3, 3, 6) (4, 5, 6)
>>> print(np.allclose(ux.to_dense(), x_fitted.unscale_coordinates(scales).to_dense()))   # as on ragged
True
"""
```

### t3toolbox/uniform_manifold.py::UT3Tangent.probe (`t3toolbox/uniform_manifold.py:557-580`)

```text
"""Probe this tangent vector: the single-sample bare Jacobian ``𝒥`` (contract all-but-one
mode, for each mode). Uniform mirror of :py:meth:`~t3toolbox.manifold.T3Tangent.probe`; **mirrors**
the sample's form: a ragged ``ww`` gives ``d`` ragged-width vectors, stacked ``F+W+K+C``; a packed ``ww``
the packed array.
The bare ``𝒥`` (no gauge projector ``Π``).

Examples
--------
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.uniform_tucker_tensor_train as ut3
>>> import t3toolbox.uniform_manifold as ut3m
>>> import t3toolbox.backend.probing as t3p
>>> np.random.seed(0)
>>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
>>> v = ut3m.UNIFORM_COREWISE.randn(ut3m.UNIFORM_MANIFOLD.frame(x))
>>> ww = (np.random.randn(2, 10), np.random.randn(2, 11), np.random.randn(2, 12))   # probe stack W=(2,)
>>> zz = v.probe(ww)
>>> print(zz[0].shape)                                     # W + K + C + (N0,) = (2,) + () + () + (10,)
(2, 10)
>>> print(bool(max(float(np.linalg.norm(a - b))
...                for a, b in zip(zz, t3p.dense_probe(v.to_dense(), ww))) < 1e-9))   # dense reference
True
"""
```

### t3toolbox/uniform_manifold.py::UT3Tangent.apply (`t3toolbox/uniform_manifold.py:590-606`)

```text
"""Apply this tangent vector in all modes (the all-modes special case of :py:meth:`probe`; a scalar
per stack element, stacked ``W+K+C``). The bare ``𝒥``. Uniform mirror of
:py:meth:`~t3toolbox.manifold.T3Tangent.apply`.

Examples
--------
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.uniform_tucker_tensor_train as ut3
>>> import t3toolbox.uniform_manifold as ut3m
>>> np.random.seed(0)
>>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
>>> v = ut3m.UNIFORM_COREWISE.randn(ut3m.UNIFORM_MANIFOLD.frame(x))
>>> ww = (np.random.randn(10), np.random.randn(11), np.random.randn(12))
>>> print(bool(abs(float(v.apply(ww)) - float(np.einsum('ijk,i,j,k->', v.to_dense(), *ww))) < 1e-9))
True
"""
```

### t3toolbox/uniform_manifold.py::UT3Tangent.entries (`t3toolbox/uniform_manifold.py:614-628`)

```text
"""Entries of the dense tangent at ``index`` (= :py:meth:`apply` with unit vectors, by fiber
slicing). The bare ``𝒥``. Uniform mirror of :py:meth:`~t3toolbox.manifold.T3Tangent.entries`.

Examples
--------
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.uniform_tucker_tensor_train as ut3
>>> import t3toolbox.uniform_manifold as ut3m
>>> np.random.seed(0)
>>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
>>> v = ut3m.UNIFORM_COREWISE.randn(ut3m.UNIFORM_MANIFOLD.frame(x))
>>> print(bool(abs(float(v.entries((3, 5, 7))) - float(v.to_dense()[3, 5, 7])) < 1e-9))
True
"""
```

### t3toolbox/uniform_manifold.py::UT3Tangent.probe_transpose (`t3toolbox/uniform_manifold.py:643-676`)

```text
"""Apply the transpose ``𝒥ᵀ`` of the probe map to ``c``; returns a :py:class:`UT3Tangent` at ``frame``. The
adjoint of :py:meth:`probe`. Uniform mirror of :py:meth:`~t3toolbox.manifold.T3Tangent.probe_transpose`: ``c``
(an element of ``Y``, with no metric, as there) has the forward probe shape (``W+K+C``);
``sum_over_samples=True`` (default) sums the probe stack ``W`` (``K``; ``𝒥ᵀc``, the Gauss-Newton gradient when
``c = M r``), ``False`` keeps it as the result's tangent stack (``W+K``). The bare ``𝒥ᵀ`` (no gauge projector
``Π``): ``X*`` in a ``UT3Tangent``, before the projection.

See Also
--------
probe
apply_transpose

Examples
--------
The defining property -- the adjoint identity ``<c, 𝒥v> = <𝒥ᵀc, v>`` (summed over probes):

>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.uniform_tucker_tensor_train as ut3
>>> import t3toolbox.uniform_manifold as ut3m
>>> np.random.seed(0)
>>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
>>> v = ut3m.UNIFORM_COREWISE.randn(ut3m.UNIFORM_MANIFOLD.frame(x))
>>> ww = [np.random.randn(2, N) for N in (10, 11, 12)]              # probe stack W=(2,)
>>> zz = v.probe(ww)
>>> r = [np.random.randn(*np.asarray(z).shape) for z in zz]
>>> JTr = ut3m.UT3Tangent.probe_transpose(v.frame, ww, c=r)
>>> lhs = sum(float(np.sum(ri * np.asarray(zi))) for ri, zi in zip(r, zz))
>>> print(bool(abs(lhs - float(JTr.corewise_inner(v))) < 1e-9))
True
>>> keep = ut3m.UT3Tangent.probe_transpose(v.frame, ww, c=r, sum_over_samples=False)
>>> print(keep.tangent_stack_shape, JTr.tangent_stack_shape)        # keep W (=W+K) vs sum W (=K)
(2,) ()
"""
```

### t3toolbox/uniform_manifold.py::UT3Tangent.apply_transpose (`t3toolbox/uniform_manifold.py:691-694`)

```text
"""Apply the transpose ``𝒥ᵀ`` of :py:meth:`apply` -- back-project ``c`` into a tangent at ``frame``. The adjoint
of :py:meth:`apply`. Uniform mirror of :py:meth:`~t3toolbox.manifold.T3Tangent.apply_transpose` (``c`` an
element of ``Y``, with no metric, as there); ``sum_over_samples`` as in :py:meth:`probe_transpose`. The bare
``𝒥ᵀ`` (no gauge projector ``Π``): ``X*`` in a ``UT3Tangent``, before the projection."""
```

### t3toolbox/uniform_manifold.py::UT3Tangent.entries_transpose (`t3toolbox/uniform_manifold.py:707-710`)

```text
"""Apply the transpose ``𝒥ᵀ`` of :py:meth:`entries` -- scatter ``c`` at ``index`` into a tangent at
``frame``. The adjoint of :py:meth:`entries` (= :py:meth:`apply_transpose` with one-hot vectors).
Uniform mirror of :py:meth:`~t3toolbox.manifold.T3Tangent.entries_transpose`. The bare ``𝒥ᵀ``: ``X*`` in a
``UT3Tangent``, before the projection."""
```

### t3toolbox/uniform_tucker_tensor_train.py::PackedVectors.allclose

(new: no docstring before)

### t3toolbox/uniform_tucker_tensor_train.py::PackedVectors.corewise_equal

(new: no docstring before)

