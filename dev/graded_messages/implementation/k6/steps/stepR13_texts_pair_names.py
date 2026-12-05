"""K6 part R, step 13 (after part R's review, its minor; texts only): two library texts that named the deleted
``rescale_coordinates`` in code font or as a bare word, as if a function of that name existed, name the two that do.

- ``t3toolbox/backend/data_preparation.py``: ``check_coordinate_scales``' docstring, "the frontend's two
  ``rescale_coordinates`` functions" -> "the frontend's ``probe_`` and ``apply_rescale_coordinates`` functions" (the
  sentence's two lines re-wrapped within 120 columns; nothing else re-flowed).
- ``t3toolbox/fitting.py``: the comment above the preparation names in ``__all__``, "this module's own two
  rescale_coordinates" -> "this module's own probe_ and apply_rescale_coordinates".

    python3 -B stepR13_texts_pair_names.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 't3toolbox/backend/data_preparation.py'
F[P] = sub(F[P], '''    ``unscale_coordinates`` methods of the two tensor classes and the frontend's two ``rescale_coordinates``
    functions call this checker.
''', '''    ``unscale_coordinates`` methods of the two tensor classes and the frontend's ``probe_`` and
    ``apply_rescale_coordinates`` functions call this checker.
''', 'data_preparation: check_coordinate_scales, the docstring')
P = 't3toolbox/fitting.py'
F[P] = sub(F[P], '''           # preparing the data of a fit (the backend functions, and this module's own two rescale_coordinates)
''', '''           # preparing the data of a fit (the backend functions, and this module's own probe_ and
           # apply_rescale_coordinates)
''', 'fitting: the comment in __all__')
F.write()
