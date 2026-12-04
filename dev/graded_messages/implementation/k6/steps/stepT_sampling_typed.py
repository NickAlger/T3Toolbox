"""K6 part T: ``tests/test_sampling_typed.py``, ``TestTheHelpers``: three tests looping over ``kind`` in
``('probe', 'apply')`` (``itertools.product``). The kind-first functions are read from three dicts keyed by the kind,
once for the module beside its ``BACKEND`` (inline they pass 120 columns).

    python3 -B stepT_sampling_typed.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_sampling_typed.py'
t = F[P]
t = sub(t, """FACTORIAL_ORDERS = {(2,): (0.7,), (2, 1): (0.7, 1.9)}        # some k! != 1: the converters are not the identity
""", """FACTORIAL_ORDERS = {(2,): (0.7,), (2, 1): (0.7, 1.9)}        # some k! != 1: the converters are not the identity
TO_TAYLOR = {'probe': jets.probe_derivatives_to_taylor, 'apply': jets.apply_derivatives_to_taylor}
TO_DERIVATIVES = {'probe': jets.probe_taylor_to_derivatives, 'apply': jets.apply_taylor_to_derivatives}
BLOCK_NORMS = {'probe': prep.probe_data_block_norms, 'apply': prep.apply_data_block_norms}
""")
# test_the_taylor_converters
t = sub(t, """            to_t = lambda v: jets.derivatives_to_taylor(kind, order, v)
            to_d = lambda v: jets.taylor_to_derivatives(kind, order, v)
""", """            to_t = lambda v: TO_TAYLOR[kind](order, v)
            to_d = lambda v: TO_DERIVATIVES[kind](order, v)
""")
# test_the_block_weight_converter_and_the_prepare_functions
t = sub(t, """                r_d = jets.taylor_to_derivatives(kind, order, r)
""", """                r_d = TO_DERIVATIVES[kind](order, r)
""")
# test_block_norms_equalizing_and_the_recipe
t = sub(t, """            norms = lambda y: prep.data_block_norms(kind, order, y)
""", """            norms = lambda y: BLOCK_NORMS[kind](order, y)
""")
F[P] = t
F.write()
