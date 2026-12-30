# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""T3Toolbox: Tucker tensor trains (T3) -- a Tucker decomposition whose central core is
stored as a tensor train.

This package root re-exports the **frontend** surface: the tensor classes (ragged and uniform) and the uniform layer's
per-mode object ``PackedVectors``, the frame/coordinates/tangent classes, the core-space vector classes, the geometry
singletons, the local model
(``local_model``, ``LocalModel`` and the batches ``ProbeBatch``, ``ApplyBatch`` and ``EntriesBatch``),
the optimizers, and ``BoundaryMessage``, which the sampling methods take at a cut. **Backend users import submodules explicitly** (e.g.
``from t3toolbox.backend.sampling import probing``) -- the backend is namespaced by module and
deliberately not re-exported here. Naming conventions: ``docs/naming_conventions.md``.
"""
import t3toolbox.uniform      # first: the older uniform modules, which the ragged ones import, take their masks from it
from t3toolbox.tucker_tensor_train import (
    TuckerTensorTrain,
    map_over_stack,
)
from t3toolbox.uniform_tucker_tensor_train import (
    UniformTuckerTensorTrain,
    PackedVectors,
    UT3Masks,
)
from t3toolbox.tangent_vectors import (
    T3Frame, T3BasePoint, T3Tangent, T3Cotangent, t3_orthogonal_representations, t3svd_orthogonal_representations,
)
from t3toolbox.uniform_tangent_vectors import (
    UT3Frame, UT3BasePoint, UT3Tangent, UT3Cotangent, ut3_orthogonal_representations,
    ut3svd_orthogonal_representations,
)
from t3toolbox.corewise_vectors import T3CorewiseTangent, T3CorewiseCotangent, UT3CorewiseTangent, UT3CorewiseCotangent
from t3toolbox.manifold import MANIFOLD, COREWISE, shared
from t3toolbox.fitting import (
    LocalModel,
    local_model,
    ProbeBatch,
    ApplyBatch,
    EntriesBatch,
    affine_jet,
    index_to_one_hot,
)
from t3toolbox.optimizers import gradient_descent, mc_sgd, adam, newton_cg
from t3toolbox.saving import save, load
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage
from t3toolbox import safety
from t3toolbox.safety import safe, unsafe

try:
    from importlib.metadata import version as _pkg_version
    __version__ = _pkg_version('t3toolbox')
except Exception:  # not installed (e.g. PYTHONPATH use) -- keep in sync with pyproject.toml
    __version__ = '2026.6.0.dev0'

__all__ = [
    # tensors
    'TuckerTensorTrain',
    'UniformTuckerTensorTrain',
    'PackedVectors',
    # frames / coordinates / tangents
    'T3Frame',
    'T3BasePoint',
    'T3Tangent',
    'T3Cotangent',
    'UT3Frame',
    'UT3BasePoint',
    'UT3Tangent',
    'UT3Cotangent',
    't3_orthogonal_representations',
    'ut3_orthogonal_representations',
    # the frame in the T3-SVD gauge, with its singular values (one SVD)
    't3svd_orthogonal_representations',
    'ut3svd_orthogonal_representations',
    # the vectors and covectors of the core space (no frame)
    'T3CorewiseTangent',
    'T3CorewiseCotangent',
    'UT3CorewiseTangent',
    'UT3CorewiseCotangent',
    # which slots of a uniform T3 are real
    'UT3Masks',
    # geometries
    'MANIFOLD',
    'COREWISE',
    # shared(MANIFOLD, sharing), shared(COREWISE, sharing): Tucker factors tied within sharing groups -- docs/sharing.md
    'shared',
    # fitting models
    'LocalModel',
    'local_model',
    # the data of a least-squares fit (the batch), for the optimizers and local_model (D7)
    'ProbeBatch',
    'ApplyBatch',
    'EntriesBatch',
    # the input jets of a sampling function with a jet shape: a point moved along directions, and one-hot vectors
    'affine_jet',
    'index_to_one_hot',
    # optimizers
    'gradient_descent',
    'mc_sgd',
    'adam',
    'newton_cg',
    # every object of the library to a file and back
    'save',
    'load',
    # a function of each element of a stack
    'map_over_stack',
    # what a neighbouring piece of a chain contributes at a cut, for incoming_left= and incoming_right=
    'BoundaryMessage',
    # safety mode
    'safety',
    'safe',
    'unsafe',
]
