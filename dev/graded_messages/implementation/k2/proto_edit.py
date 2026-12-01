import pathlib, sys, re
root = pathlib.Path(sys.argv[1]) / 't3toolbox' / 'backend'
def sub(path, old, new, count=1):
    t = path.read_text(); assert t.count(old) == count, (path.name, old[:60], t.count(old)); path.write_text(t.replace(old, new))
# packing: the draft, as it stands
import shutil
shutil.copy(pathlib.Path(__file__).resolve().parent / 'packing_draft.py', root / 'packing.py')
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
t = t.replace("""            if not is_ndarray(p) or tuple(p.shape) != tuple(ww.shape):
                raise ValueError('affine_jet: direction %d must be packed like ww, an array of shape %s; got %s'
                                 % (j, tuple(ww.shape), tuple(p.shape) if is_ndarray(p) else type(p).__name__))""",
"""            if not is_ndarray(p):
                raise TypeError('affine_jet: direction %d must be packed like ww, one array of shape %s; got a %s'
                                % (j, tuple(ww.shape), type(p).__name__))
            if tuple(p.shape) != tuple(ww.shape):
                raise ValueError('affine_jet: direction %d must be packed like ww, an array of shape %s; got %s'
                                 % (j, tuple(ww.shape), tuple(p.shape)))""", 1)
t = t.replace("""        if is_ndarray(p) or len(p) != d:
            raise ValueError('affine_jet: direction %d must be a sequence of %d arrays, as ww is' % (j, d))""",
"""        if is_ndarray(p):
            raise TypeError('affine_jet: direction %d must be a sequence of %d arrays, as ww is; got one array'
                            % (j, d))
        if len(p) != d:
            raise ValueError('affine_jet: direction %d must be a sequence of %d arrays, as ww is' % (j, d))""", 1)
# R2-2: a mode that is neither an array nor a number is a TypeError (it was an AttributeError); a number is a 0-d array
old = """        for i, (w_i, p_i) in enumerate(zip(ww, p)):
            if tuple(p_i.shape) != tuple(w_i.shape):
                raise ValueError('affine_jet: direction %d has the shape %s in mode %d, where ww has %s'
                                 % (j, tuple(p_i.shape), i, tuple(w_i.shape)))
    return tuple(_affine_jet_of_one_array(ww[i], [p[i] for p in directions], 0, xnp) for i in range(d))"""
new = """        for i, (w_i, p_i) in enumerate(zip(ww, p)):
            for what, a in (('ww', w_i), ('direction %d' % j, p_i)):
                if not packing._is_member(a):
                    raise TypeError('affine_jet: mode %d of %s is one array (numpy or jax) or a number; got a %s'
                                    % (i, what, type(a).__name__))
            if tuple(np.shape(p_i)) != tuple(np.shape(w_i)):
                raise ValueError('affine_jet: direction %d has the shape %s in mode %d, where ww has %s'
                                 % (j, tuple(np.shape(p_i)), i, tuple(np.shape(w_i))))
    array = lambda a: a if is_ndarray(a) else np.asarray(a)                 # a number: a 0-d array
    return tuple(_affine_jet_of_one_array(array(ww[i]), [array(p[i]) for p in directions], 0, xnp) for i in range(d))"""
assert t.count(old) == 1
t = t.replace(old, new)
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
