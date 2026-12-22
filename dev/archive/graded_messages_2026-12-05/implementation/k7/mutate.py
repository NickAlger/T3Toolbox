"""K7 design: one mutant in a scratch tree.   python mutate.py TREE NAME   (asserts the edit applies once)

Engine entry selection of one input removed: y w full_weight D L U R V H D_dot L_dot Vc (the input's name, as the
engine's `inputs` dict keys it); `held`: the held variables' entry selection; `exit`: the exit selection;
`oracle`: the oracle's selection of y and the full weight; `unscale`: ut3_unscale_coordinates' selection of the
scales; `none`: no change (the control)."""
import sys

tree, name = sys.argv[1], sys.argv[2]
SV = tree + '/t3toolbox/backend/sampling_variables.py'
EDITS = {
    'held': (SV, "            held_values[name] = _mask_variable(name, held_values[name], setting)\n",
             "            pass\n"),
    'exit': (SV, "        out = tuple(_mask_variable(name, value, setting) for name, value in zip(want, out))\n",
             "        pass\n"),
    'oracle': (tree + '/t3toolbox/backend/fitting.py',
               "    y = _selected(y, mode_sizes, xnp)                                   # then mask, by selection\n",
               "    y = xnp.asarray(y)\n"),
    'unscale': (tree + '/t3toolbox/backend/data_preparation.py',
                "    scales_dN = _selected(scales, mode_mask_dN)",
                "    scales_dN = scales + 0 * (mode_mask_dN)"),
}
if name == 'none':
    sys.exit(0)
if name in EDITS:
    path, old, new = EDITS[name]
else:
    path = SV
    old = "            if name in _UNIFORM_MASKS and inputs[name] is not None:  # None is ones; the block weight has no edge (no\n"
    new = ("            if name in _UNIFORM_MASKS and inputs[name] is not None and name != %r:  # MUTANT\n" % name)
text = open(path).read()
assert text.count(old) == 1, (name, text.count(old))
open(path, 'w').write(text.replace(old, new))
