"""K5 part T: ``tests/test_oracle_data_space.py`` (NAME: the module's import of ``pack_vectors`` from
``ut3_operations``, which K5 deletes; ``TestTake`` uses it).

- ``from t3toolbox.backend.ut3_operations import pack_vectors`` becomes ``packing``'s (the same function).
- Not converted, left for part R: ``TestPacking.test_pack_batch_packs_the_weight_by_the_rule_of_y`` (its lines
  ``again = pack_batch(packed, NPACK)`` and the two ``assertIs`` test the old behaviour itself, a packed batch kept
  as it is: B1 under K5; the design classed the node PB, part T) and
  ``TestTheOraclesOwnSums.test_the_engine_s_rule_when_the_engine_is_not_asked`` (its last case hands the uniform
  oracle a ragged ``y``: O1's words, the design's part R).

    python3 -B stepT_oracle_data_space.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_oracle_data_space.py'
t = F[P]
t = sub(t, """from t3toolbox.backend.ut3_operations import pack_vectors
""", """from t3toolbox.backend.packing import pack_vectors
""")
F[P] = t
F.write()
