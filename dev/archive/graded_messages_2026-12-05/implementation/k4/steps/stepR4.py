"""K4 part R, step R4: the pages (prose §4.8, §5, §6).

- ``docs/entries_apply_probe.md``: the paragraph after the ragged doctest block keeps its first two sentences; its last
  sentence is replaced by §5's passage ("On the uniform layer", a heading under "The ways of asking for entries").
- ``docs/uniform_equivalence_contract.md``, ``docs/glossary.md``: §4.8's two PAIRs.
- ``docs/fitting_and_optimization.md``, ``docs/glossary.md``: §6's three page PAIRs (adam on a manifold geometry).

    python3 -B stepR4.py TREE
"""
import re
import sys

from _edit import Files, PROSE, block, sub, wrap

F = Files(sys.argv[1])
E = 'docs/entries_apply_probe.md'
assert '##### On the uniform layer' not in F[E], 'built already'

# ---- §5: the passage, between the ```` fences of the prose
sec5 = PROSE[PROSE.index('## 5. The ways of asking for entries'):PROSE.index('## 6. `adam` on a manifold geometry')]
passage = re.search(r'````markdown\n(.*?\n)````\n', sec5, re.S).group(1)
assert passage.startswith('##### On the uniform layer\n') and passage.endswith('\n```\n'), passage[-40:]
# Four lines of the passage pass 120 columns: re-wrapped by decision 126's rule, the words unchanged (build notes R-D5):
# the paragraph's last line wrapped; the two exception lines cut to '...' after the form they name
# (IGNORE_EXCEPTION_DETAIL); the bool example's call continued on a '...' line.
long_par = next(l for l in passage.split('\n') if l.startswith('not from the padded `N`.'))
passage = sub(passage, long_par + '\n', '\n'.join(wrap(long_par, 120, True)) + '\n', 'the long paragraph line')
for form in ('tuple', 'list'):
    passage = sub(passage, 'TypeError: UniformTuckerTensorTrain.entries: index is one integer array of shape (d,)+W on '
                  'the uniform layer; got a %s (ragged); ...\n' % form,
                  'TypeError: UniformTuckerTensorTrain.entries: index is one integer array ...; got a %s (ragged); ...\n'
                  % form, 'the %s refusal line' % form)
passage = sub(passage, ">>> print(np.array((True, 0, 1)).dtype, bool(np.isclose(ux.entries(np.array((True, 0, 1))), "
              "X[1, 0, 1])))   # numpy's int64\n",
              ">>> print(np.array((True, 0, 1)).dtype,                                # numpy's int64\n"
              "...       bool(np.isclose(ux.entries(np.array((True, 0, 1))), X[1, 0, 1])))\n", 'the bool example')
F[E] = sub(F[E], """`UniformTuckerTensorTrain.entries` describes the form the uniform class takes on its own method.
""", '\n' + passage, "§5: the paragraph's last sentence -> the passage")

# ---- §4.8
for target in ('docs/uniform_equivalence_contract.md', 'docs/glossary.md'):
    old, new = block(target, 'PAIR')
    F[target] = sub(F[target], old, new, '§4.8 ' + target)

# ---- §6's pages
sec6 = PROSE[PROSE.index('## 6. `adam` on a manifold geometry'):]
for target, k in (('docs/fitting_and_optimization.md', 0), ('docs/fitting_and_optimization.md', 1),
                  ('docs/glossary.md', 0)):
    found = re.findall(r'<!-- PAIR %s -->\n```text\n(.*?)\n```\n' % re.escape(target), sec6, re.S)
    old, new = found[k].split('\n=== NEW\n')
    F[target] = sub(F[target], old, new, '§6 %s %d' % (target, k))
F.write()
