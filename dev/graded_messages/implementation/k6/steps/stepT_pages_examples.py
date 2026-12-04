"""K6 part T: the six examples' calls of ``taylor_to_derivatives`` (15, each with a literal kind) and the two pages'
doctests that call it (``k6/prose_edits.md`` §4; the designer's draft ``k6/partT_pages_examples.py``).

- The examples: each import ``from t3toolbox.fitting import affine_jet, taylor_to_derivatives`` names the kind-first
  converter, and each call ``taylor_to_derivatives('<kind>', `` becomes ``<kind>_taylor_to_derivatives(``. Three
  apply examples, three probe examples. The four calls on lines already over 120 columns (in the two probe examples
  that report the train and validation misfits) are wrapped after the converter's parenthesis. The seven docstring
  and comment lines that name the function name the kind-first one (prose §4; decision 165): the docstrings'
  ``taylor_to_derivatives`` in five examples (not the shared-factors one, whose docstrings do not name it), and in the two apply examples with the comment ``# converts by
  taylor_to_derivatives, ... the data's derivatives_to_taylor)`` both names take the ``apply_`` prefix (the comment's
  last line split after "the data's": renamed in place it would be 122 columns).
- ``docs/fitting_and_optimization.md``: the setup block's helper keeps its ``kind`` (it is called with both kinds)
  and reads the converter from a two-entry table.
- ``docs/numerical_contracts.md``: the probe converter.

    python3 -B stepT_pages_examples.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
IMPORT = 'from t3toolbox.fitting import affine_jet, taylor_to_derivatives\n'
EXAMPLES = {                    # path: (kind, the number of calls)
    'examples/fit_hilbert_from_apply_derivatives.py': ('apply', 3),
    'examples/fit_hilbert_from_apply_derivatives_flat.py': ('apply', 3),
    'examples/fit_hilbert_from_apply_derivatives_topt.py': ('apply', 2),
    'examples/fit_hilbert_uniform_probe_derivatives_newton_cg.py': ('probe', 3),
    'examples/fit_probe_display.py': ('probe', 1),
    'examples/fit_shared_factors_jetted_probes.py': ('probe', 3),
}
WRAPPED = {                     # the four calls on lines over 120 columns: (path, old line, new lines)
    'examples/fit_hilbert_uniform_probe_derivatives_newton_cg.py': [
        ("""        train_e = weighted_misfit([np.asarray(z) for z in taylor_to_derivatives('probe', (ORDER,), X.probe(affine_jet(ww_tr, pp_tr), (ORDER,)))],
""", """        train_e = weighted_misfit([np.asarray(z) for z in probe_taylor_to_derivatives(
                                      (ORDER,), X.probe(affine_jet(ww_tr, pp_tr), (ORDER,)))],
"""),
        ("""        val_e = weighted_misfit([np.asarray(z) for z in taylor_to_derivatives('probe', (ORDER,), X.probe(affine_jet(ww_va, pp_va), (ORDER,)))],
""", """        val_e = weighted_misfit([np.asarray(z) for z in probe_taylor_to_derivatives(
                                    (ORDER,), X.probe(affine_jet(ww_va, pp_va), (ORDER,)))],
""")],
    'examples/fit_shared_factors_jetted_probes.py': [
        ("""        tr_e = weighted_misfit([np.asarray(z) for z in taylor_to_derivatives('probe', (ORDER,), X.probe(affine_jet(ww_tr, pp_tr), (ORDER,)))],
""", """        tr_e = weighted_misfit([np.asarray(z) for z in probe_taylor_to_derivatives(
                                   (ORDER,), X.probe(affine_jet(ww_tr, pp_tr), (ORDER,)))],
"""),
        ("""        va_e = weighted_misfit([np.asarray(z) for z in taylor_to_derivatives('probe', (ORDER,), X.probe(affine_jet(ww_va, pp_va), (ORDER,)))],
""", """        va_e = weighted_misfit([np.asarray(z) for z in probe_taylor_to_derivatives(
                                   (ORDER,), X.probe(affine_jet(ww_va, pp_va), (ORDER,)))],
""")],
}
COMMENT = "# converts by taylor_to_derivatives, c_t[k] = k! c_d[k], the opposite of the data's derivatives_to_taylor)"
COMMENT_NEW = ("# converts by apply_taylor_to_derivatives, c_t[k] = k! c_d[k], the opposite of the data's\n"
               "    # apply_derivatives_to_taylor)")      # both names apply_ (prose §4); split: one line would be 122 columns
COMMENTED = ('examples/fit_hilbert_from_apply_derivatives.py', 'examples/fit_hilbert_from_apply_derivatives_flat.py')
total = 0
for path, (kind, n) in EXAMPLES.items():
    t = F[path]
    new = kind + '_taylor_to_derivatives'
    t = sub(t, IMPORT, 'from t3toolbox.fitting import affine_jet, %s\n' % new, path)
    for old_line, new_lines in WRAPPED.get(path, []):
        t = sub(t, old_line, new_lines, path)
    rest = n - len(WRAPPED.get(path, []))
    t = sub(t, "taylor_to_derivatives('%s', " % kind, new + '(', path, count=rest)
    assert "taylor_to_derivatives('" not in t, path
    if path != 'examples/fit_shared_factors_jetted_probes.py':                # the docstring that names it (prose §4)
        t = sub(t, '``taylor_to_derivatives``', '``%s``' % new, path)
    if path in COMMENTED:
        t = sub(t, COMMENT, COMMENT_NEW, path)
    total += n
    F[path] = t
assert total == 15

P = 'docs/fitting_and_optimization.md'
F[P] = sub(F[P], """>>> from t3toolbox.fitting import affine_jet, taylor_to_derivatives
>>> derivative_data = lambda kind, X, ww, pp, n: taylor_to_derivatives(       # the derivatives along w + s p,
...     kind, (n,), getattr(X, kind)(affine_jet(ww, pp), (n,)))               #   the old optimizers' data form
""", """>>> from t3toolbox.fitting import affine_jet, apply_taylor_to_derivatives, probe_taylor_to_derivatives
>>> to_derivatives = {'apply': apply_taylor_to_derivatives, 'probe': probe_taylor_to_derivatives}
>>> derivative_data = lambda kind, X, ww, pp, n: to_derivatives[kind](       # the derivatives along w + s p,
...     (n,), getattr(X, kind)(affine_jet(ww, pp), (n,)))                    #   the old optimizers' data form
""")
P = 'docs/numerical_contracts.md'
F[P] = sub(F[P], """>>> derivatives = lambda t: fitting.taylor_to_derivatives('probe', (1,), t.probe(fitting.affine_jet(ww, pp), (1,)))
""", """>>> derivatives = lambda t: fitting.probe_taylor_to_derivatives((1,), t.probe(fitting.affine_jet(ww, pp), (1,)))
""")
F.write()
