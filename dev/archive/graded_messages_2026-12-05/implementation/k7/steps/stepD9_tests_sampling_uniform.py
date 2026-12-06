"""K7 part D, step 9: ``tests/test_sampling_uniform.py`` (K7_DESIGN_NOTE.md §2 D "The carried tests"; §5).

A new class ``TestTheCarriedCases`` at the end (``new_tests/sampling_uniform_carried.py.txt``), with its comparator
``ragged_shape_match``: unequal padded bond widths against ragged (kills a swap of the reader's two TT widths,
decision 153); the uniform one-hot ``'w'``'s dtype; 0/1 float masks bitwise the boolean ones under hostile padding;
an entries index at ``W = (0,)`` on both layers and both frontends. The module docstring gains item 10; the imports
of the library's converters and the frontend classes the class builds its objects with.

    python3 -B stepD9_tests_sampling_uniform.py TREE
"""
import pathlib
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_sampling_uniform.py'
NEW = (pathlib.Path(__file__).parent / 'new_tests' / 'sampling_uniform_carried.py.txt').read_text()
t = F[P]
t = sub(t, '''9. **The dense reference** (`TestAgainstTheDenseReference`): the packed data-space steps against
   ``sampling_definitions``, which shares no code with the engine.
''', '''9. **The dense reference** (`TestAgainstTheDenseReference`): the packed data-space steps against
   ``sampling_definitions``, which shares no code with the engine.
10. **The carried cases** (`TestTheCarriedCases`, K7): a frame padded to unequal left and right TT widths against
    ragged, every name that reads the right store or ``H``; the one-hot ``'w'``'s dtype; 0/1 float masks bitwise the
    boolean ones; an entries index at ``W = (0,)``.
''', 'the docstring')
t = sub(t, '''import t3toolbox.backend.sampling_definitions as dense
''', '''import t3toolbox.backend.sampling_definitions as dense
import t3toolbox.backend.ufv_conversions as ufv_conversions
import t3toolbox.backend.ut3_conversions as ut3_conversions
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.manifold as t3m
import t3toolbox.uniform_tucker_tensor_train as ut3
''', 'the imports')
t = sub(t, "\n\nif __name__ == '__main__':\n", NEW + "\n\nif __name__ == '__main__':\n", 'the class')
F[P] = t
F.write()
