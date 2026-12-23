"""pytest -p patch_plugin: the proposed defaults, and the augmented frames' layout checks naming the environment they mean."""
import types, patch_defaults; patch_defaults.apply()
from t3toolbox.backend.algebra import ranks, augmented_frames as a, uniform_augmented_frames as ua
_f, _ns = ranks.compute_orthogonal_representation_ranks, types.SimpleNamespace(**vars(ranks))
_ns.compute_orthogonal_representation_ranks = lambda *x: _f(*x, left_boundary='ones', right_boundary='ones')
a.ranks = ua.ranks = _ns
