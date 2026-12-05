"""K2 build step 3: the edits of prose §2.1-§2.3, §2.5-§2.7 to the existing modules. Fenced texts are read from
k2/prose_edits.md (pasted, not retyped); every replacement asserts one occurrence; refuses a built file."""
import ast, pathlib, re
R = pathlib.Path('/home/nick/repos/T3Toolbox')
PROSE = (R / 'dev/graded_messages/implementation/k2/prose_edits.md').read_text()


def fence(marker, k=0):
    '''The k-th fenced block after the first occurrence of marker in the prose.'''
    i = PROSE.index(marker)
    blocks = re.findall(r'```(?:python|text)\n(.*?)```', PROSE[i:], re.S)
    return blocks[k]


def sub(t, old, new, what=''):
    assert t.count(old) == 1, (what, old[:80], t.count(old))
    return t.replace(old, new)


def header(t, name):
    '''The header of the top-level def name: from "def name(" to the line before its docstring.'''
    node = next(n for n in ast.parse(t).body if isinstance(n, ast.FunctionDef) and n.name == name)
    lines = t.splitlines(True)
    return ''.join(lines[node.lineno - 1:node.body[0].lineno - 1])


def span(t, name):
    '''The def name with the blank lines after it, up to the next top-level statement.'''
    s = t.index('def %s(' % name)
    tree = ast.parse(t)
    nodes = [n for n in tree.body]
    k = next(i for i, n in enumerate(nodes) if isinstance(n, ast.FunctionDef) and n.name == name)
    lines = t.splitlines(True)
    nxt = nodes[k + 1]
    start_line = nxt.lineno - 1 - (len(nxt.decorator_list) if hasattr(nxt, 'decorator_list') else 0)
    e = sum(len(l) for l in lines[:start_line])
    return t[s:e]


# ---------------------------------------------------------------- common.py (§2.1)
p = R / 't3toolbox/backend/common.py'; t = p.read_text()
assert 'RaggedOrPacked' not in t, 'built already'
t = sub(t, "    'NDArray',\n", "    'NDArray',\n    'RaggedOrPacked',\n")
before, after = fence('### 2.1', 0), fence('### 2.1', 1)
t = sub(t, before, after)
xcat_after = fence('`xcat` before', 1)
head_after, rest = xcat_after.split('    ...\n')
t = sub(t, header(t, 'xcat') + '    """Concatenate arrays or sequences.\n    """\n', head_after)
t = sub(t, """    if len(x) == 0:
        return y
    elif len(y) == 0:
        return x
    else:
        return tuple(x) + tuple(y)
""", rest)
xa, xp = fence('`xappend` and `xprepend`').split('\n\n')
t = sub(t, header(t, 'xappend'), xa.rstrip('\n') + '\n')
t = sub(t, header(t, 'xprepend'), xp.rstrip('\n') + '\n')
p.write_text(t)

# ---------------------------------------------------------------- jets.py (§2.2)
p = R / 't3toolbox/backend/jets.py'; t = p.read_text()
assert 'import t3toolbox.backend.packing' not in t, 'built already'
t = sub(t, "import t3toolbox.backend.contractions as contractions\n",
        "import t3toolbox.backend.contractions as contractions\nimport t3toolbox.backend.packing as packing\n")
# (a)
t = sub(t, ":py:func:`~t3toolbox.backend.ut3_operations.unpack_vectors`, except in",
        ":py:func:`~t3toolbox.backend.packing.unpack_vectors`, except in")
t = sub(t, "'ut3_operations.unpack_vectors(packed, mode_sizes)')", "'packing.unpack_vectors(packed, mode_sizes)')")
t = sub(t, "'uniform layout) is refused: unpack it with ut3_operations.unpack_vectors(packed, '",
        "'uniform layout) is refused: unpack it with packing.unpack_vectors(packed, '")
assert t.count(':py:func:`~t3toolbox.backend.ut3_operations.unpack_vectors`') == 3
t = t.replace(':py:func:`~t3toolbox.backend.ut3_operations.unpack_vectors`', ':py:func:`~t3toolbox.backend.packing.unpack_vectors`')
assert t.count('>>> from t3toolbox.backend.ut3_operations import pack_vectors') == 2
t = t.replace('>>> from t3toolbox.backend.ut3_operations import pack_vectors', '>>> from t3toolbox.backend.packing import pack_vectors')
# (b) header, sentence, code, numpydoc type lines
t = sub(t, header(t, 'affine_jet'), fence('**(b) `affine_jet`**', 0))
t = sub(t, """    uniform layout, one array ``(d,) + W + (N,)``, the packed array ``(d,) + (2,) * m + W + (N,)``. With no
    direction it returns ``ww`` as it is (``m = 0``: no jets). The dtype is the one the point and the directions
    promote to. It checks only what it needs to stack: each direction has the form and the shapes of ``ww``.
""", """    uniform layout, one array ``(d,) + W + (N,)``, the packed array ``(d,) + (2,) * m + W + (N,)``. With no
    direction it returns ``ww``'s arrays as they are (``m = 0``: no jets): a tuple of them, or the packed array
    itself. The dtype is the one the point and the directions promote to. It checks only what it needs to stack: each
    direction has the form and the shapes of ``ww``.
""", 'the sentence')
t = sub(t, """    m = len(directions)
    if m == 0:
        return ww
""", """    m = len(directions)
    if m == 0:
        return ww if is_ndarray(ww) else tuple(ww)
""")
types = fence('**(b) `affine_jet`**', 1)
p1, p2, _, ret = types.split('\n')[0], types.split('\n')[2], None, types.split('\n')[5]
t = sub(t, "    ww: typ.Union[typ.Sequence[NDArray], NDArray]\n        The point.", p1 + "\n        The point.")
t = sub(t, "    *directions: typ.Union[typ.Sequence[NDArray], NDArray]\n        The directions", p2 + "\n        The directions")
t = sub(t, "    typ.Union[typ.Tuple[NDArray, ...], NDArray]\n        The input jet.", ret + "\n        The input jet.")
# (c)
t = sub(t, header(t, 'probe_data_metric'), fence('**(c) `probe_data_metric`**', 0))
# (d) the core moves
s = t.index('def _check_against_z('); e = t.index('def check_data(')
t = t[:s] + t[e:]
t = sub(t, "    _check_against_z(kind, value, expected, tuple(range(start, first + len(W) + len(C))), size_one, what, describe)\n",
        "    packing._check_against_z(kind, value, expected, tuple(range(start, first + len(W) + len(C))), size_one, what,\n"
        "                             describe)\n")
# (e), (f)
t = sub(t, fence('**(e) `affine_jet`', 0), fence('**(e) `affine_jet`', 1))
t = sub(t, fence('**(f) `affine_jet`', 0), fence('**(f) `affine_jet`', 1))
t = sub(t, """    Raises
    ------
    ValueError
        If a direction does not have the form of ``ww`` (a sequence of as many arrays, or one array) or the shape
        of ``ww`` in some mode.
""", """    Raises
    ------
    TypeError
        If a direction is not in the form of ``ww`` (a sequence where ``ww`` is one array, or the reverse), or a mode
        of ``ww`` or of a direction is neither an array nor a number (a number is a 0-d array).
    ValueError
        If a direction has another number of arrays than ``ww``, or another shape in some mode.
""")
p.write_text(t)

# ---------------------------------------------------------------- fitting.py (§2.3)
p = R / 't3toolbox/backend/fitting.py'; t = p.read_text()
assert 'import t3toolbox.backend.packing' not in t, 'built already'
t = sub(t, "import t3toolbox.backend.jets as jets\n", "import t3toolbox.backend.jets as jets\nimport t3toolbox.backend.packing as packing\n")
t = sub(t, """    \"\"\"``value`` against ``z``'s shapes read off the frame, by the rule core of :py:mod:`~t3toolbox.backend.jets`: the
    axes of the stacks in ``size_one`` may be 1.\"\"\"""",
"""    \"\"\"``value`` against ``z``'s shapes read off the frame, by the rule core of :py:mod:`~t3toolbox.backend.packing`,
    the checkers' own: the axes of the stacks in ``size_one`` may be 1.\"\"\"""")
t = sub(t, "    jets._check_against_z(kind, value, expected", "    packing._check_against_z(kind, value, expected")
t = sub(t, "(:py:func:`~t3toolbox.backend.jets._check_against_z`, against shapes read off the frame:",
        "(:py:func:`~t3toolbox.backend.packing._check_against_z`, against shapes read off the frame:")
t = sub(t, "# the stack of base points (_stack_of_frame)", "# the stack of base points (frame_stack_shape)")
t = sub(t, span(t, '_stack_of_frame'), '')
t = sub(t, "W, C = batch._W(), _stack_of_frame(frame)", "W, C = batch._W(), sampling_variables.frame_stack_shape(frame)")
p.write_text(t)

# ---------------------------------------------------------------- sampling_variables.py (§2.5)
p = R / 't3toolbox/backend/sampling_variables.py'; t = p.read_text()
assert 'def frame_stack_shape' not in t, 'built already'
t = sub(t, "    'frame_shape',\n", "    'frame_shape',\n    'frame_stack_shape',\n")
fn = fence('### 2.5', 0) + """    layout, _ = frame_form(frame)
    if layout == 'uniform':
        return tuple(int(n) for n in np.shape(frame[0])[1:-2])
    return tuple(int(n) for n in np.shape(frame[0][0])[:-2])


"""
t = sub(t, "\n\ndef computed_names(\n", "\n\n" + fn + "def computed_names(\n")
p.write_text(t)

# ---------------------------------------------------------------- ut3_operations.py (§2.6)
p = R / 't3toolbox/backend/ut3_operations.py'; t = p.read_text()
t = sub(t, """``ut3_squash_tails``/``ut3_reverse``, stack/unstack + leaf structure, and the packing seam
(``pack_vectors``/``unpack_vectors``/``is_packed``/``pack_if_ragged``) behind the
packedness-mirror convention (user-facing ops mirror the input's packedness).
""", """``ut3_squash_tails``/``ut3_reverse``, stack/unstack + leaf structure, and the packing seam
(``is_packed``/``pack_if_ragged``) behind the
packedness-mirror convention (user-facing ops mirror the input's packedness). ``pack_vectors`` and ``unpack_vectors``
are :py:mod:`~t3toolbox.backend.packing`'s, re-exported here.
""")
t = sub(t, """``len_P`` as in
    :py:func:`pack_vectors`.\"\"\"""", """``len_P`` as in
    :py:func:`~t3toolbox.backend.packing.pack_vectors`.\"\"\"""")
p.write_text(t)

# ---------------------------------------------------------------- uniform_fitting.py (§2.7)
p = R / 't3toolbox/backend/uniform_fitting.py'; t = p.read_text()
t = sub(t, ":py:func:`~t3toolbox.backend.ut3_operations.pack_vectors`", ":py:func:`~t3toolbox.backend.packing.pack_vectors`")
t = sub(t, "(with :py:func:`pack_sample` and ``pack_vectors``)",
        "(with :py:func:`pack_sample` and :py:func:`~t3toolbox.backend.packing.pack_vectors`)")
p.write_text(t)

for f in ('common', 'jets', 'fitting', 'sampling_variables', 'ut3_operations', 'uniform_fitting', 'packing'):
    for i, l in enumerate((R / 't3toolbox/backend' / (f + '.py')).read_text().splitlines(), 1):
        if len(l) > 120:
            print('LONG', f, i, len(l))
print('step 3 done')
