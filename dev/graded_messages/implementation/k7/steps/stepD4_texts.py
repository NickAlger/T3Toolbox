"""K7 part D, step 4: two library texts with no change of behaviour (K7_DESIGN_NOTE.md §2 D; prose_edits.md §1.5,
§1.9).

- G-3 (prose §1.5, ``k7/proto_lib.py`` part ``G3``, verbatim): ``backend/fitting.py::LeastSquaresBatch.data_metric``
  states its precondition.
- m3 (prose §1.9, prose-only text, verbatim): the two ``corewise_equal`` docstrings of
  ``uniform_tucker_tensor_train.py`` (``PackedVectors`` and ``UniformTuckerTensorTrain``) say that the stored arrays
  are compared, the padding included, by numpy's rule for ``nan``. The rest of ``PackedVectors.corewise_equal``'s
  docstring after its first sentence is kept (rewrapped), and its return line's comment says "equal stored arrays"
  as the docstring now does (it said "bitwise-equal arrays", untrue of two arrays with the same ``nan`` bits).

    python3 -B stepD4_texts.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])

P = 't3toolbox/backend/fitting.py'
F[P] = sub(F[P], '''        stack of directions raises when the batch has a full weight; the block weight needs none).
''', '''        stack of directions raises when the batch has a full weight; the block weight needs none). It holds no masks:
        on a packed probe batch, with zero padding in ``r`` and finite padding in the full weight, the result's padding
        is zero (the frontend batch, which carries the mode sizes, selects the padding away).
''', 'G3 data_metric')

P = 't3toolbox/uniform_tucker_tensor_train.py'
t = F[P]
t = sub(t, '''    ) -> bool:                                     # the same mode sizes and bitwise-equal arrays (padding included)
        """Bitwise equality of the REPRESENTATIONS: the same mode sizes and bitwise-equal arrays, the padding included.
        A Python ``bool``, ``False`` on any mismatch (another type among them), never raises, as
        ``UniformTuckerTensorTrain.corewise_equal`` (eager: it reads the values). For what the objects represent use
        :py:meth:`allclose`."""
''', '''    ) -> bool:                                     # the same mode sizes and equal stored arrays (padding included)
        """Bitwise equality of the REPRESENTATIONS: the same mode sizes and equal stored arrays, the padding included,
        compared by numpy's rule for ``nan`` (a ``nan`` is unequal to itself, so an object with ``nan`` in its padding
        is not corewise-equal even to itself). A Python ``bool``, ``False`` on any mismatch (another type among them),
        never raises, as ``UniformTuckerTensorTrain.corewise_equal`` (eager: it reads the values). For what the objects
        represent use :py:meth:`allclose`."""
''', 'm3 PackedVectors.corewise_equal')
t = sub(t, '''        """Bitwise equality of the REPRESENTATIONS: same ``shape``, bitwise-equal rank masks, and
        bitwise-equal supercores (padding included). ``False`` on any mismatch, never raises. For
        tensor-level equality (padding and gauge don't matter) use :py:meth:`allclose`."""
''', '''        """Bitwise equality of the REPRESENTATIONS: same ``shape``, bitwise-equal rank masks, and equal stored
        supercores, the padding included, compared by numpy's rule for ``nan`` (a ``nan`` is unequal to itself, so a
        tensor with ``nan`` in its padding is not corewise-equal even to itself). ``False`` on any mismatch, never
        raises. For tensor-level equality (padding and gauge don't matter) use :py:meth:`allclose`."""
''', 'm3 UniformTuckerTensorTrain.corewise_equal')
F[P] = t
F.write()
