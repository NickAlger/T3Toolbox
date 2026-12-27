# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Uniform Tucker tensor trains as two parts: :py:class:`UT3Supercores`, the arrays, and :py:class:`UT3Masks`, which say which slots of
the padded edges are in use. Neither is a tensor alone.

What needs both parts is a function here, and the masks are a required argument of it: ``ut3.norm(x, masks)``. ``None`` in their place says that every
slot is in use. What can be done to each part by itself is a method of both, of one name: ``x.segment(1, 3)`` and ``masks.segment(1, 3)``.

>>> import numpy as np
>>> import t3toolbox as t3t
>>> import t3toolbox.uniform as ut3
>>> np.random.seed(0)
>>> a, b = (t3t.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)) for _ in range(2))
>>> x, x_masks = ut3.from_t3(a)
>>> y, y_masks = ut3.from_t3(b)
>>> print(np.isclose(ut3.inner(x, y, x_masks, y_masks), a.inner(b)))
True
>>> z, z_masks = x.direct_sum(2.0 * y), x_masks.direct_sum(y_masks)            # a + 2 b
>>> print(np.allclose(ut3.to_dense(z, z_masks), a.to_dense() + 2.0 * b.to_dense()))
True
"""
from t3toolbox.uniform.corewise_vectors import *
from t3toolbox.uniform.corewise_vectors import __all__ as _corewise_vectors
from t3toolbox.uniform.manifold import *
from t3toolbox.uniform.manifold import __all__ as _manifold
from t3toolbox.uniform.tangent_sampling import *
from t3toolbox.uniform.tangent_sampling import __all__ as _tangent_sampling
from t3toolbox.uniform.tangent_vectors import *
from t3toolbox.uniform.tangent_vectors import __all__ as _tangent_vectors
from t3toolbox.uniform.tucker_tensor_train import *
from t3toolbox.uniform.tucker_tensor_train import __all__ as _tucker_tensor_train

__all__ = _tucker_tensor_train + _corewise_vectors + _tangent_vectors + _tangent_sampling + _manifold
