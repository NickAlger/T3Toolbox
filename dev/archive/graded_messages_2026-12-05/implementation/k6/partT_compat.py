"""For the measurement only (never the build): today's five kind-switched names, as thin wrappers over the new
functions, installed on the library's modules by a scratch copy's tests/conftest.py, so that a run of today's tests on
part R's library separates the tests whose CALL FORM changes (green through the wrappers: part T converts them) from
the tests of what part R changes ON PURPOSE (red through the wrappers: part R's).

Install: append `import partT_compat; partT_compat.install()` to the scratch tests/conftest.py, with this folder on
sys.path. A wrapper reads the kind as today's function did, without its words: an unknown kind is a KeyError here, so
a test of today's 'unknown sampling kind' stays red (its subject goes with the kind argument).
"""
import numpy as np


def install():
    import t3toolbox.backend.jets as jets
    import t3toolbox.backend.data_preparation as prep
    import t3toolbox.fitting as fitting

    def converter(stem):
        def old(kind, order, value):
            if kind == 'entries':                                 # no successor: the data as given (no jets)
                assert order == (), 'compat: the entries kind has no jets'
                return np.asarray(value) if not hasattr(value, 'shape') else value
            return getattr(jets, {'probe': 'probe_', 'apply': 'apply_'}[kind] + stem)(order, value)
        return old

    def block_norms(kind, order, y):
        if kind == 'entries':
            assert order == ()
            return prep.entries_data_block_norms(y)
        return getattr(prep, {'probe': 'probe_', 'apply': 'apply_'}[kind] + 'data_block_norms')(order, y)

    def rescale(module, stem):
        def old(kind, order, *args):
            return getattr(module, {'probe': 'probe_', 'apply': 'apply_'}[kind] + stem)(order, *args)
        return old

    jets.derivatives_to_taylor = converter('derivatives_to_taylor')
    jets.taylor_to_derivatives = converter('taylor_to_derivatives')
    prep.data_block_norms = block_norms
    prep.rescale_direction = rescale(prep, 'rescale_direction')
    prep.rescale_coordinates = rescale(prep, 'rescale_coordinates')
    fitting.derivatives_to_taylor = jets.derivatives_to_taylor
    fitting.taylor_to_derivatives = jets.taylor_to_derivatives
    fitting.data_block_norms = prep.data_block_norms
    fitting.rescale_direction = prep.rescale_direction
    fitting.rescale_coordinates = rescale(fitting, 'rescale_coordinates')
