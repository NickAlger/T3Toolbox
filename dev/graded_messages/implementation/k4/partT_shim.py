"""K4 part T's measuring shim: part R's refusals approximated on a scratch copy of part A's library, so that a run
records which nodes still use a form part R refuses (the list left for part R is recorded by a run, never predicted).

    python3 -B partT_shim.py TREE

What it changes in TREE (every replacement asserted exactly once), each refusal's words starting ``K4SHIM`` so a log
tells them from the library's own:

- U1 to U3: ``_accept_packed`` refuses all but a ``PackedVectors`` (it calls ``_require_packed`` always);
  ``unscale_coordinates`` refuses ragged scales likewise.
- I1 to I3: the uniform entries methods (``UniformTuckerTensorTrain`` and ``UT3Tangent``) refuse an index that is not
  one array (a tuple, a list, anything without ``shape``).
- E1: ``prepare_batch`` refuses a backend ``LeastSquaresBatch`` (subclasses included); E2: a ragged frontend batch on
  a uniform point. Both are lifted inside a call the 2026.5.0 translation rewrote (``optimizers._translates``), since
  part R rewrites the translation to build the frontend batch and these batches are the library's own, not a test's.

Not modelled (measured by part R's own run): the frontend ``LocalModel``'s residual and jacobian wrapping, the
translation's packing, U7 and the texts.
"""
import sys

sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__file__), 'steps'))
from _edit import Files, sub                                     # noqa: E402

F = Files(sys.argv[1])

U = 't3toolbox/uniform_tucker_tensor_train.py'
u = F[U]
u = sub(u, """    if isinstance(value, PackedVectors):
        return _require_packed(value, name, who, noun, shape, N, order)
    return value
""", """    if not isinstance(value, PackedVectors):
        who = 'K4SHIM ' + who
    return _require_packed(value, name, who, noun, shape, N, order)


def _k4shim_index(index, who):
    if isinstance(index, (tuple, list)) or not hasattr(index, 'shape'):
        raise TypeError('K4SHIM %s: index is one integer array of shape (d,)+W on the uniform layer; got a %s'
                        % (who, type(index).__name__))
    return t3._as_index(index)
""")
u = sub(u, """        else:
            data_preparation.check_coordinate_scales(scales, self.shape)
""", """        else:
            _require_packed(scales, 'scales', 'K4SHIM UniformTuckerTensorTrain.unscale_coordinates', 'this tensor',
                            self.shape, self.N)
""")
u = sub(u, "        index = t3._as_index(index)\n", "        index = _k4shim_index(index, 'UniformTuckerTensorTrain')\n",
        count=4)
F[U] = u

M = 't3toolbox/uniform_manifold.py'
F[M] = sub(F[M], "        index = t3._as_index(index)\n", "        index = ut3._k4shim_index(index, 'UT3Tangent')\n", count=2)

P = 't3toolbox/fitting.py'
F[P] = sub(F[P], """    if batch is None:
        return None
    uniform = isinstance(x, ut3.UniformTuckerTensorTrain)
""", """    if batch is None:
        return None
    uniform = isinstance(x, ut3.UniformTuckerTensorTrain)
    if isinstance(batch, fb.LeastSquaresBatch) and not _K4SHIM_TRANSLATING[0]:
        raise TypeError('K4SHIM E1 %s: %s is a t3toolbox.backend.fitting.LeastSquaresBatch' % (who, what))
    if (isinstance(batch, LeastSquaresBatch) and uniform and batch._form() == 'ragged'
            and not _K4SHIM_TRANSLATING[0]):
        raise TypeError('K4SHIM E2 %s: a UniformTuckerTensorTrain takes a packed batch' % who)
""")
F[P] = sub(F[P], "def _is_packed(batch) -> bool:\n", "_K4SHIM_TRANSLATING = [0]\n\n\ndef _is_packed(batch) -> bool:\n")

O = 't3toolbox/optimizers.py'
F[O] = sub(F[O], """        if (len(args) > 1 and isinstance(args[1], str)) or 'kind' in kwargs:
            args, kwargs = _translate(new_fn.__name__, args, kwargs)
        return new_fn(*args, **kwargs)
""", """        if (len(args) > 1 and isinstance(args[1], str)) or 'kind' in kwargs:
            args, kwargs = _translate(new_fn.__name__, args, kwargs)
            _fitting._K4SHIM_TRANSLATING[0] += 1
            try:
                return new_fn(*args, **kwargs)
            finally:
                _fitting._K4SHIM_TRANSLATING[0] -= 1
        return new_fn(*args, **kwargs)
""")
F.write()
