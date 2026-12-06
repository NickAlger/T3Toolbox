"""Part T's conversion of the examples and of the two pages whose doctests call a K6 name (a draft of the build's
step; the build writes its own step script from it). Every edit is asserted to occur exactly once.

Usage: python -B partT_pages_examples.py ROOT     (a scratch copy; on part A's library or later)

The examples call `taylor_to_derivatives` with a literal kind: each import and call takes the kind-first name, and
the prose that names the function names the new one. The page `docs/fitting_and_optimization.md` keeps its helper
`derivative_data(kind, ...)` (a user's own code, called with both kinds) through a two-entry table; the page
`docs/numerical_contracts.md` calls the probe one.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from proto_edit import edit                                             # noqa: E402

APPLY_EXAMPLES = ('examples/fit_hilbert_from_apply_derivatives.py', 'examples/fit_hilbert_from_apply_derivatives_flat.py',
                  'examples/fit_hilbert_from_apply_derivatives_topt.py')
PROBE_EXAMPLES = ('examples/fit_hilbert_uniform_probe_derivatives_newton_cg.py', 'examples/fit_probe_display.py',
                  'examples/fit_shared_factors_jetted_probes.py')


def convert(root, path, kind):
    full = os.path.join(root, path)
    text = open(full).read()
    new = kind + '_taylor_to_derivatives'
    assert text.count('from t3toolbox.fitting import affine_jet, taylor_to_derivatives\n') == 1, path
    text = text.replace('from t3toolbox.fitting import affine_jet, taylor_to_derivatives\n',
                        'from t3toolbox.fitting import affine_jet, %s\n' % new)
    n = text.count("taylor_to_derivatives('%s', " % kind)
    assert n >= 1, path
    text = text.replace("taylor_to_derivatives('%s', " % kind, new + '(')
    text = text.replace('``taylor_to_derivatives``', '``%s``' % new)
    text = text.replace("# converts by taylor_to_derivatives, c_t[k] = k! c_d[k], the opposite of the data's "
                        "derivatives_to_taylor)",
                        "# converts by apply_taylor_to_derivatives, c_t[k] = k! c_d[k], the opposite of the data's "
                        "apply_derivatives_to_taylor)")
    assert 'taylor_to_derivatives(' not in text.replace(new + '(', ''), path
    open(full, 'w').write(text)
    return n


def main(root):
    for path in APPLY_EXAMPLES:
        print(path, convert(root, path, 'apply'))
    for path in PROBE_EXAMPLES:
        print(path, convert(root, path, 'probe'))
    edit(root, 'docs/fitting_and_optimization.md', [
        (""">>> from t3toolbox.fitting import affine_jet, taylor_to_derivatives
>>> derivative_data = lambda kind, X, ww, pp, n: taylor_to_derivatives(       # the derivatives along w + s p,
...     kind, (n,), getattr(X, kind)(affine_jet(ww, pp), (n,)))               #   the old optimizers' data form""",
         """>>> from t3toolbox.fitting import affine_jet, apply_taylor_to_derivatives, probe_taylor_to_derivatives
>>> to_derivatives = {'apply': apply_taylor_to_derivatives, 'probe': probe_taylor_to_derivatives}
>>> derivative_data = lambda kind, X, ww, pp, n: to_derivatives[kind](       # the derivatives along w + s p,
...     (n,), getattr(X, kind)(affine_jet(ww, pp), (n,)))                    #   the old optimizers' data form"""),
    ])
    edit(root, 'docs/numerical_contracts.md', [
        (""">>> derivatives = lambda t: fitting.taylor_to_derivatives('probe', (1,), t.probe(fitting.affine_jet(ww, pp), (1,)))""",
         """>>> derivatives = lambda t: fitting.probe_taylor_to_derivatives((1,), t.probe(fitting.affine_jet(ww, pp), (1,)))"""),
    ])
    print('pages converted')


if __name__ == '__main__':
    root = sys.argv[1]
    assert os.path.abspath(root) != os.path.abspath(os.path.join(HERE, '..', '..', '..', '..')), 'never the working tree'
    main(root)
