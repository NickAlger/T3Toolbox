"""K4 part A, step A2: ``PackedVectors`` and the uniform methods accepting it beside today's forms.

``uniform_tucker_tensor_train.py``: the class (prose §1, §2, §4.7), its pytree, ``__all__``, the module sentence;
``_given_where_packed``, ``_real_slots``, ``_require_packed`` (the final refuser, rows U1 to U5), the interim
``_accept_packed`` (a ``PackedVectors`` checked and unwrapped, anything else as it was); the 12 sampling methods that
take ``ww`` / ``c`` and ``unscale_coordinates``. ``uniform_manifold.py``: ``UT3Tangent``'s four that take ``ww``.
``__init__.py``: the export. Each docstring touched gains part A's sentence (prose §4's intro; build notes §1.3).

    python3 -B stepA2.py TREE
"""
import ast
import sys

from _edit import Files, block, docstring, fence, rewrap_for, sub, wrap

F = Files(sys.argv[1])
U = 't3toolbox/uniform_tucker_tensor_train.py'
M = 't3toolbox/uniform_manifold.py'
I = 't3toolbox/__init__.py'
t = F[U]
assert 'class PackedVectors' not in t, 'built already'


def method_span(text, cls, name):
    '''The lines (first, last), 0-based, of method ``name`` of class ``cls``.'''
    c = next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == cls)
    f = next(n for n in c.body if isinstance(n, ast.FunctionDef) and n.name == name)
    first = min([f.lineno] + [d.lineno for d in f.decorator_list]) - 1
    return first, f.end_lineno - 1


def edit_method(text, cls, name, pairs, sentence=None):
    '''Replace in the method's lines only (each old once), and add ``sentence`` to its docstring as a paragraph of its
    own: before ``See Also`` / ``Examples`` when it has them, else as its last paragraph.'''
    lines = text.split('\n')
    a, b = method_span(text, cls, name)
    body = '\n'.join(lines[a:b + 1]) + '\n'                     # its last line ends with a newline too
    for old, new in pairs:
        body = sub(body, old, new, (cls, name))
    if sentence is not None:
        tree = ast.parse('class _X:\n' + body if body.startswith('    ') else body)
        f = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
        doc = f.body[0]
        shift = 1 if body.startswith('    ') else 0
        blines = body.split('\n')
        da, db = doc.lineno - 1 - shift, doc.end_lineno - 1 - shift
        new = ['        ' + w for w in wrap(sentence, 112, True)]
        heads = [i for i in range(da, db + 1) if blines[i].strip() in ('See Also', 'Examples')]
        if heads:
            blines[heads[0]:heads[0]] = new + ['']
        else:
            assert blines[db].rstrip().endswith('"""'), (name, blines[db])
            last = blines[db].rstrip()[:-3]
            if last.strip():
                blines[db:db + 1] = [last, ''] + new[:-1] + [new[-1] + '"""']
            else:                                               # the quotes on a line of their own
                blines[db:db] = [''] + new
        body = '\n'.join(blines)
    assert body.endswith('\n')
    lines[a:b + 1] = body[:-1].split('\n')
    return '\n'.join(lines)


# ---------------------------------------------------------------- imports, __all__, the module sentence
t = sub(t, 'import typing as typ\nimport numpy as np\n', 'import numbers\nimport typing as typ\nimport numpy as np\n')
t = sub(t, 'import t3toolbox.backend.packing as packing\n',
        'import t3toolbox.backend.packing as packing\nimport t3toolbox.backend.contractions as contractions\n')
t = sub(t, "__all__ = [\n    'UT3Masks',\n", "__all__ = [\n    'PackedVectors',\n    'UT3Masks',\n")
old, new = block('t3toolbox/uniform_tucker_tensor_train.py', 'PAIR')
new = new.replace(' The entries index is one integer\narray ``(d,) + W``.\n', '\n')     # its index sentence: part R's
assert 'entries index' not in new, new
t = sub(t, old, new, 'the module sentence')

# ---------------------------------------------------------------- the class (prose §2; §4.7 for allclose, corewise_equal)
S2 = '## 2. `PackedVectors`: the texts in full'
cls_head = fence(S2, 0, after=S2)                       # decorator, class line, docstring
validate_doc = fence(S2, 1, after=S2)
pack_doc = fence(S2, 2, after=S2)
unpack_doc = fence(S2, 3, after=S2)
registration = fence(S2, 5, after=S2)
assert cls_head.startswith('@dataclass(frozen=True, eq=False)') and cls_head.rstrip().endswith('"""'), cls_head[-80:]
assert 'def validate(self) -> None:' in validate_doc and pack_doc.lstrip().startswith('"""Pack a ragged')
assert unpack_doc.lstrip().startswith('"""The ragged form') and 'register_pytree_node' in registration
validate_doc = validate_doc.split('    def validate(self) -> None:\n')[1]
LONG = ('    ValueError: UniformTuckerTensorTrain.probe: ww has the mode sizes (4, 5, 5), where this tensor has the shape '
        '(4, 5, 6) ...\n')
cls_head = sub(cls_head, LONG, '    ValueError: UniformTuckerTensorTrain.probe: ww has the mode sizes (4, 5, 5), where this '
               'tensor ...\n', 'the class doctest line over 120 (IGNORE_EXCEPTION_DETAIL)')
allclose_doc = docstring(rewrap_for(block('t3toolbox/uniform_tucker_tensor_train.py::PackedVectors.allclose'), 112), 8)
equal_doc = docstring(rewrap_for(block('t3toolbox/uniform_tucker_tensor_train.py::PackedVectors.corewise_equal'), 112), 8)

CLASS = cls_head + '''    array:       NDArray            # (d,)+lead+(N,), ndim >= 2: the packed object; a jax pytree leaf
    mode_sizes:  Tuple[int, ...]    # len=d, (N_0, ..., N_(d-1)), each 0 <= N_i <= N: the real widths; static (aux)

    def __post_init__(self) -> None:
        sizes = self.mode_sizes                                  # P4, P5 first: the sizes are normalized before use
        if not isinstance(sizes, (tuple, list)):
            raise TypeError('PackedVectors: mode_sizes is a tuple or a list of integers, (N_0, ..., N_(d-1)); got a %s'
                            % type(sizes).__name__)
        for n in sizes:
            if not isinstance(n, numbers.Integral) or isinstance(n, bool):
                raise TypeError('PackedVectors: each entry of mode_sizes is an integer; got %r' % (n,))
        object.__setattr__(self, 'mode_sizes', tuple(int(n) for n in sizes))
        self.validate()

    def validate(self) -> None:
''' + validate_doc + '''        array = self.array                                       # read by its structure: jax's abstract values pass
        if isinstance(array, (tuple, list)) or not all(hasattr(array, a) for a in ('shape', 'ndim', 'dtype')):
            raise TypeError('PackedVectors: array is one array (numpy or jax), (d,)+lead+(N,); got %s%s'
                            % (_given_where_packed(array), '; to pack a tuple or a list of d arrays use '
                               'PackedVectors.pack(vectors)' if isinstance(array, (tuple, list)) else ''))
        shape = tuple(int(n) for n in array.shape)
        if len(shape) < 2:
            raise ValueError('PackedVectors: array has shape %s; it has at least the mode axis and the edge, '
                             '(d,)+lead+(N,)' % (shape,))
        d, N = shape[0], shape[-1]
        if d == 0:
            raise ValueError('PackedVectors: array has shape %s: no mode (d >= 1)' % (shape,))
        if len(self.mode_sizes) != d:
            raise ValueError('PackedVectors: mode_sizes has %d sizes, where the array has d = %d modes (shape %s)'
                             % (len(self.mode_sizes), d, shape))
        for i, n in enumerate(self.mode_sizes):
            if not 0 <= n <= N:
                raise ValueError('PackedVectors: mode size %d is %d, outside [0, N] with N = %d the width of the array'
                                 % (i, n, N))

    @property
    def d(self) -> int:                            # the number of modes
        """The number of modes, the array's first axis."""
        return int(self.array.shape[0])

    @property
    def N(self) -> int:                            # the packed width
        """The packed width, the array's last axis (N >= max(mode_sizes)); a uniform method takes a PackedVectors of its
        own N."""
        return int(self.array.shape[-1])

    def __repr__(self) -> str:
        """The mode sizes, the width, the array's shape and dtype; never the values."""
        return ('PackedVectors(mode_sizes=%s, N=%d, array of shape %s, %s)'
                % (self.mode_sizes, self.N, tuple(int(n) for n in self.array.shape), self.array.dtype))

    @classmethod
    def pack(
            cls,
            vectors:  Sequence[NDArray],           # len=d, elm_shape=F_in_i+lead+(Ni,): lead agrees across the modes
            N:        Optional[int] = None,        # the packed width; None = max(Ni); a uniform tensor's N to match it
            order:    Tuple[int, ...] = (),        # the jet shape of input jets: len(order) leading jet axes, whose
                                                   #   sizes may differ by mode; () for anything else
    ) -> 'PackedVectors':                          # (d,)+F_in+lead+(N,), the edge zero-padded; mode_sizes the Ni
''' + pack_doc + '''        if isinstance(vectors, PackedVectors) or not isinstance(vectors, (tuple, list)):
            got = ('a PackedVectors (packed already)' if isinstance(vectors, PackedVectors)
                   else 'one array: wrap a packed array with its mode sizes, PackedVectors(array, mode_sizes)'
                   if packing._form(vectors) == 'packed' else 'a %s' % type(vectors).__name__)
            raise TypeError('PackedVectors.pack: vectors is the ragged form, a tuple or a list of d arrays, one per '
                            'mode; got %s' % got)
        order = contractions._read_order(order, 'PackedVectors.pack')
        try:
            array = packing.pack_vectors(vectors, N, len(order))
        except (TypeError, ValueError) as e:                     # the backend's refusal, in this method's words
            words = str(e)
            if not words.startswith('pack_vectors: '):
                raise
            raise type(e)('PackedVectors.pack: ' + words[len('pack_vectors: '):]) from e
        return cls(array, tuple(int(np.shape(v)[-1]) for v in vectors))

    def unpack(self) -> Tuple[NDArray, ...]:      # len=d, elm_shape=lead+(Ni,): the padding cut off
''' + unpack_doc + '''        return packing.unpack_vectors(self.array, self.mode_sizes)

    def allclose(
            self,
            other:  'PackedVectors',
            rtol:   Optional[float] = None,        # None: the ambient jax-aware default (safety.comparison_rtol)
            atol:   Optional[float] = None,        # None: 0.0
    ) -> NDArray:                                  # bool, shape=(): one verdict for the whole object, its stacks
                                                   #   included (a norm-relative test over the real slots); numpy or
                                                   #   jax, traceable; the padding and N not read; other sizes raise
''' + allclose_doc + '''        if not isinstance(other, PackedVectors):
            raise TypeError('PackedVectors.allclose: other is a PackedVectors; got %s' % _given_where_packed(other))
        if other.mode_sizes != self.mode_sizes:
            raise ValueError('PackedVectors.allclose: other has the mode sizes %s, where this has %s'
                             % (other.mode_sizes, self.mode_sizes))
        mine, theirs = tuple(self.array.shape), tuple(other.array.shape)
        if mine[:-1] != theirs[:-1]:
            raise ValueError("PackedVectors.allclose: other's array has shape %s but its width, where this has %s"
                             % (theirs, mine))
        if rtol is None:
            rtol = safety.comparison_rtol((self.array, other.array))
        atol = 0.0 if atol is None else atol
        xnp, _, _ = common.get_backend(False, common.tree_contains_jax((self.array, other.array)))
        width = min(self.N, other.N)                             # every real slot is below both widths
        real = _real_slots(self.mode_sizes, width, len(mine))    # HOST bool: the padding selected away
        a = xnp.where(real, self.array[..., :width], xnp.zeros((), dtype=self.array.dtype))
        b = xnp.where(real, other.array[..., :width], xnp.zeros((), dtype=other.array.dtype))
        diff = xnp.sqrt(xnp.sum(xnp.abs(a - b) ** 2))
        ref = xnp.maximum(xnp.sqrt(xnp.sum(xnp.abs(a) ** 2)), xnp.sqrt(xnp.sum(xnp.abs(b) ** 2)))
        return diff <= atol + rtol * ref

    def corewise_equal(
            self,
            other:  'PackedVectors',
    ) -> bool:                                     # the same mode sizes and bitwise-equal arrays (padding included)
''' + equal_doc + '''        return (type(other) is type(self) and self.mode_sizes == other.mode_sizes
                and cw.corewise_equal(self.array, other.array))


def _given_where_packed(
        value:  typ.Any,                    # what was given where a PackedVectors (or one array) is due
) -> str:                                   # how the message ends: 'a list (ragged)', 'one bare array', 'a dict'
    \'\'\'The words of a refusal for what it was given, read from the container: a tuple or a list (ragged), one bare
    array (packed, with no mode sizes), anything else by its type.\'\'\'
    form = packing._form(value)
    if form == 'ragged':
        return 'a %s (ragged)' % type(value).__name__
    if form == 'packed':
        return 'one bare array'
    return 'a %s' % type(value).__name__


def _real_slots(
        mode_sizes:  Tuple[int, ...],       # len=d, (N_0, ..., N_(d-1))
        N:           int,                   # the width of the edge
        ndim:        int,                   # the array's number of axes, >= 2
) -> NDArray:                               # shape=(d,)+(1,)*(ndim-2)+(N,), HOST bool, static: slot j of mode i real
    \'\'\'Where a packed per-mode array of these mode sizes holds data (``j < N_i`` on the edge), broadcast over the axes
    between the mode and the edge: what selects its padding away (``where(real, array, 0)``).\'\'\'
    real = np.arange(N)[None, :] < np.asarray(mode_sizes, dtype=int)[:, None]
    return real.reshape((len(mode_sizes),) + (1,) * (ndim - 2) + (N,))


def _require_packed(
        value:  typ.Union[PackedVectors, typ.Sequence[NDArray], NDArray],   # what was given; anything is refused but
                                                                           #   a PackedVectors
        name:   str,                        # its parameter: 'ww', 'c', 'scales', 'r'
        who:    str,                        # the method: 'UniformTuckerTensorTrain.probe'
        noun:   str,                        # 'this tensor' | 'this tangent' | 'the frame' | 'the batch'
        shape:  Tuple[int, ...],            # the object's mode sizes
        N:      int,                        # the object's padded width
        order:  Tuple[int, ...] = (),       # input jets: their jet shape, for the fix the message names
) -> NDArray:                               # value.array
    \'\'\'A per-mode argument of a uniform frontend method: a :py:class:`PackedVectors` whose mode sizes are the
    object's ``shape`` and whose width is its ``N`` (two static tuples, so the check runs under ``jax.jit``); its
    array is returned. Anything else is a ``TypeError`` naming the fix, other mode sizes or width a ``ValueError``.\'\'\'
    if not isinstance(value, PackedVectors):
        form = packing._form(value)
        jets = ', order=%r' % (tuple(order),) if order else ''
        if form == 'ragged':
            fix = 'pack it once with PackedVectors.pack(%s, N=%d%s)' % (name, N, jets)
        elif form == 'packed':
            fix = 'wrap a packed array with its mode sizes, PackedVectors(array, %s)' % (tuple(shape),)
        else:
            fix = 'make it with PackedVectors.pack(%s, N=%d%s)' % (name, N, jets)
        raise TypeError('%s: %s is a PackedVectors, the packed array with the mode sizes it was packed from; got %s; '
                        '%s' % (who, name, _given_where_packed(value), fix))
    if value.mode_sizes != tuple(shape):
        raise ValueError('%s: %s has the mode sizes %s, where %s has the shape %s; data of other widths are not data '
                         'of %s' % (who, name, value.mode_sizes, noun, tuple(shape), noun))
    if value.N != N:
        raise ValueError('%s: %s is packed to N = %d, where %s is padded to N = %d; repack it with '
                         'PackedVectors.pack(%s.unpack(), N=%d)' % (who, name, value.N, noun, N, name, N))
    return value.array


def _accept_packed(
        value:  typ.Union[PackedVectors, typ.Sequence[NDArray], NDArray],   # a PackedVectors, or the ragged or bare
                                                                           #   packed form the method also takes
        name:   str,                        # as _require_packed
        who:    str,
        noun:   str,
        shape:  Tuple[int, ...],
        N:      int,
        order:  Tuple[int, ...] = (),
) -> typ.Union[typ.Sequence[NDArray], NDArray]:   # a PackedVectors' array (checked), anything else as it was given
    \'\'\'A per-mode argument of a uniform frontend method that also takes the ragged form and one bare packed array:
    a :py:class:`PackedVectors` is checked against the object (:py:func:`_require_packed`) and its array returned;
    any other value is returned as it is, for the method's own checks.\'\'\'
    if isinstance(value, PackedVectors):
        return _require_packed(value, name, who, noun, shape, N, order)
    return value


'''
t = sub(t, 'def _check_sample(\n', CLASS + 'def _check_sample(\n', 'the class')

# ---------------------------------------------------------------- its pytree registration
REG_AT = '        lambda aux, children: UT3Weights(children[0], children[1], aux),\n    )\n'
t = sub(t, REG_AT, REG_AT + registration, 'the registration')

# ---------------------------------------------------------------- the methods of UniformTuckerTensorTrain
UT = 'UniformTuckerTensorTrain'
SIZES = "this tensor's"                                 # part A's sentences, by kind of method (prose §4's preamble)
WW_PROBE = ("``ww`` may also be a %s of %s mode sizes and ``N`` (its mode sizes and width are then checked); the result "
            "is then a ``PackedVectors`` of the same mode sizes.")
WW_APPLY = "``ww`` may also be a %s of %s mode sizes and ``N`` (its mode sizes and width are then checked)."
WW_C = "``ww`` and ``c`` may also be %s of %s mode sizes and ``N`` (each then checked)."
PU = ':py:class:`PackedVectors`'


def accept(name, who, noun, shape, N, order='order', indent=8):
    '''The interim call, wrapped at 120 columns with its arguments aligned after the parenthesis.'''
    head = '%s%s = %s_accept_packed(' % (' ' * indent, name, 'ut3.' if who.startswith('UT3') else '')
    args = [name, repr(name), repr(who), repr(noun), shape, N] + ([order] if order else [])
    lines, line = [], head
    for k, a in enumerate(args):
        piece = a + (', ' if k < len(args) - 1 else ')')
        if len(line) + len(piece.rstrip()) > 120:
            lines.append(line.rstrip())
            line = ' ' * len(head)
        line += piece
    return '\n'.join(lines + [line]) + '\n'


for name in ('apply', 'apply_corewise_transpose', 'apply_corewise_tangent', 'apply_corewise_hessian'):
    check = "        _check_sample('apply', order, ww, self.shape)\n"
    t = edit_method(t, UT, name, [(check, accept('ww', '%s.%s' % (UT, name), 'this tensor', 'self.shape', 'self.N')
                                   + check)], WW_APPLY % (PU, SIZES))
check = "        _check_sample('probe', order, ww, self.shape)\n"
t = edit_method(t, UT, 'probe', [
    (check, "        packed = isinstance(ww, PackedVectors)\n"
            + accept('ww', UT + '.probe', 'this tensor', 'self.shape', 'self.N') + check),
    ('        return ut3_sampling.ut3_probe(self.data, ww, order=order)\n',
     '        z = ut3_sampling.ut3_probe(self.data, ww, order=order)\n'
     '        return PackedVectors(z, self.shape) if packed else z\n')], WW_PROBE % (PU, SIZES))
t = edit_method(t, UT, 'probe_corewise_tangent', [
    (check, "        packed = isinstance(ww, PackedVectors)\n"
            + accept('ww', UT + '.probe_corewise_tangent', 'this tensor', 'self.shape', 'self.N') + check),
    ('        return ut3_sampling.ut3_probe_corewise_tangent(self.data, ww, core_directions, order=order)\n',
     '        z = ut3_sampling.ut3_probe_corewise_tangent(self.data, ww, core_directions, order=order)\n'
     '        return PackedVectors(z, self.shape) if packed else z\n')], WW_PROBE % (PU, SIZES))
for name in ('probe_corewise_transpose', 'probe_corewise_hessian'):
    who = '%s.%s' % (UT, name)
    t = edit_method(t, UT, name, [(check, accept('ww', who, 'this tensor', 'self.shape', 'self.N')
                                   + accept('c', who, 'this tensor', 'self.shape', 'self.N', order='') + check)],
                    WW_C % (PU, SIZES))
t = edit_method(t, UT, 'unscale_coordinates', [(
    '        data_preparation.check_coordinate_scales(scales, self.shape)\n',
    "        if isinstance(scales, PackedVectors):\n"
    "            who = '%s.unscale_coordinates'\n"
    "            scales = _require_packed(scales, 'scales', who, 'this tensor', self.shape, self.N)\n"
    "            if scales.ndim != 2:\n"
    "                raise ValueError('%%s: scales has shape %%s; one scale per coordinate, packed (d, N)'\n"
    "                                 %% (who, tuple(scales.shape)))\n"
    "        else:\n"
    "            data_preparation.check_coordinate_scales(scales, self.shape)\n" % UT)],
    "``scales`` may also be a :py:class:`PackedVectors` of shape ``(d, N)`` with this tensor's mode sizes and ``N`` "
    "(then checked by its mode sizes; the ragged form by ``check_coordinate_scales`` as before).")
F[U] = t

# ---------------------------------------------------------------- UT3Tangent
m = F[M]
PV = ':py:class:`~t3toolbox.uniform_tucker_tensor_train.PackedVectors`'
TS = "this tangent's"
FS = "the frame's"
check = "        ut3._check_sample('probe', order, ww, self.shape)\n"
m = edit_method(m, 'UT3Tangent', 'probe', [
    (check, "        packed = isinstance(ww, ut3.PackedVectors)\n"
            + accept('ww', 'UT3Tangent.probe', 'this tangent', 'self.shape', 'self.frame.N') + check),
    ('        return utv_sampling.utv_probe(self.frame.data, self.variations.data, ww, order=order)\n',
     '        z = utv_sampling.utv_probe(self.frame.data, self.variations.data, ww, order=order)\n'
     '        return ut3.PackedVectors(z, self.shape) if packed else z\n')],
    WW_PROBE % (PV, TS))
check = "        ut3._check_sample('apply', order, ww, self.shape)\n"
m = edit_method(m, 'UT3Tangent', 'apply', [
    (check, accept('ww', 'UT3Tangent.apply', 'this tangent', 'self.shape', 'self.frame.N') + check)],
    WW_APPLY % (PV, TS))
check = "        ut3._check_sample('probe', order, ww, frame.shape)\n"
m = edit_method(m, 'UT3Tangent', 'probe_transpose', [
    (check, accept('ww', 'UT3Tangent.probe_transpose', 'the frame', 'frame.shape', 'frame.N')
     + accept('c', 'UT3Tangent.probe_transpose', 'the frame', 'frame.shape', 'frame.N', order='') + check)],
    WW_C % (PV, FS))
check = "        ut3._check_sample('apply', order, ww, frame.shape)\n"
m = edit_method(m, 'UT3Tangent', 'apply_transpose', [
    (check, accept('ww', 'UT3Tangent.apply_transpose', 'the frame', 'frame.shape', 'frame.N') + check)],
    WW_APPLY % (PV, FS))
F[M] = m

# ---------------------------------------------------------------- the top level: the export
i = F[I]
i = sub(i, 'from t3toolbox.uniform_tucker_tensor_train import (\n    UniformTuckerTensorTrain,\n',
        'from t3toolbox.uniform_tucker_tensor_train import (\n    UniformTuckerTensorTrain,\n    PackedVectors,\n')
i = sub(i, "    'UniformTuckerTensorTrain',\n", "    'UniformTuckerTensorTrain',\n    'PackedVectors',\n")
F[I] = i
F.write()
