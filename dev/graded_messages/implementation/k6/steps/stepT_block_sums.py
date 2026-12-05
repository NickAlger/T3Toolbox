"""K6 part T: ``tests/test_block_sums.py``, ``TestNoWeight.test_none_ones_and_blocks_of_ones_are_the_sum_of_squares``
(``kind`` from ``CASES``: probe, apply and entries; the entries kind at ``order = ()``).

``data_block_norms(kind, order, y)``: the entries kind's ``entries_data_block_norms(y)``, the others from a dict keyed
by ``kind`` (``'probe'`` -> ``probe_data_block_norms``, ``'apply'`` -> ``apply_data_block_norms``).

    python3 -B stepT_block_sums.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_block_sums.py'
t = F[P]
t = sub(t, """                        ref = data_preparation.data_block_norms(kind, order, y) ** 2
""", """                        ref = (data_preparation.entries_data_block_norms(y) if kind == 'entries' else
                               {'probe': data_preparation.probe_data_block_norms,
                                'apply': data_preparation.apply_data_block_norms}[kind](order, y)) ** 2
""")
F[P] = t
F.write()
