import pathlib, sys, re
root = pathlib.Path(sys.argv[1]) / 't3toolbox' / 'backend'
def sub(path, old, new, count=1):
    t = path.read_text(); assert t.count(old) == count, (path.name, old[:60], t.count(old)); path.write_text(t.replace(old, new))
# packing: tidy W read and empty sample
p = root / 'packing.py'
sub(p, "    W = tuple(int(n) for n in np.shape(sample[0])[(m if kind != 'entries' else 0):(-1 if kind != 'entries' else None)])\n",
       "    if len(sample) == 0:\n        raise ValueError('%s has no mode (an empty %s)' % ('the index' if kind == 'entries' else 'the sample', type(sample).__name__))\n"
       "    lead = np.shape(sample[0])\n    W = tuple(int(n) for n in (lead if kind == 'entries' else lead[m:-1]))\n")
# common
c = root / 'common.py'
sub(c, "    'NDArray',\n", "    'NDArray',\n    'RaggedOrPacked',\n")
sub(c, "    NDArray = typ.Union[np.ndarray, jnp.ndarray]\n",
    "    NDArray = typ.Union[np.ndarray, jnp.ndarray]\n\nRaggedOrPacked = typ.TypeVar('RaggedOrPacked', typ.Tuple[NDArray, ...], NDArray)\n")
sub(c, """    if len(x) == 0:
        return y
    elif len(y) == 0:
        return x
    else:
        return tuple(x) + tuple(y)""", """    return tuple(x) + tuple(y)""")
# jets: the core moves
j = root / 'jets.py'
t = j.read_text()
start = t.index('def _check_against_z(')
end = t.index('def check_data(')
t = t[:start] + t[end:]
t = t.replace("import t3toolbox.backend.contractions as contractions\n",
              "import t3toolbox.backend.contractions as contractions\nimport t3toolbox.backend.packing as packing\n", 1)
t = t.replace("    _check_against_z(kind, value, expected, tuple(range(start, first + len(W) + len(C))), size_one, what, describe)",
              "    packing._check_against_z(kind, value, expected, tuple(range(start, first + len(W) + len(C))), size_one, what,\n                             describe)", 1)
t = t.replace("""    m = len(directions)
    if m == 0:
        return ww
""", """    m = len(directions)
    if m == 0:
        return ww if is_ndarray(ww) else tuple(ww)
""", 1)
j.write_text(t)
# fitting
f = root / 'fitting.py'
sub(f, "import t3toolbox.backend.jets as jets\n", "import t3toolbox.backend.jets as jets\nimport t3toolbox.backend.packing as packing\n")
sub(f, "    jets._check_against_z(kind, value, expected", "    packing._check_against_z(kind, value, expected")
t = f.read_text()
start = t.index('def _stack_of_frame('); end = t.index('def _y_metric_y_terms(')
t = t[:start] + t[end:]
t = t.replace('W, C = batch._W(), _stack_of_frame(frame)', 'W, C = batch._W(), sampling_variables.frame_stack_shape(frame)')
f.write_text(t)
# engine: frame_stack_shape
sv = root / 'sampling_variables.py'
sub(sv, "    'frame_shape',\n", "    'frame_shape',\n    'frame_stack_shape',\n")
sub(sv, "def computed_names(\n", '''def frame_stack_shape(
        frame:  typ.Tuple,                  # any of the four forms (frame_form)
) -> typ.Tuple[int, ...]:                   # C, the stack of base points
    \'\'\'proto\'\'\'
    layout, _ = frame_form(frame)
    if layout == 'uniform':
        return tuple(int(n) for n in np.shape(frame[0])[1:-2])
    return tuple(int(n) for n in np.shape(frame[0][0])[:-2])


def computed_names(
''')
# ut3_operations: the alias
u = root / 'ut3_operations.py'
t = u.read_text()
start = t.index('def pack_vectors('); end = t.index('def is_packed(')
t = t[:start] + t[end:]
t = t.replace("from t3toolbox.backend.common import *\n", "from t3toolbox.backend.common import *\nfrom t3toolbox.backend.packing import pack_vectors, unpack_vectors\n", 1)
u.write_text(t)
print('ok')
