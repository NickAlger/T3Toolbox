"""K4 part R, step R3: the uniform frontend takes ``PackedVectors`` only (note §3.2 to §3.4, §3.9; prose §0 U1 to U7,
I1 to I3, §1, §4.1, §4.2).

- ``uniform_tucker_tensor_train.py``: ``_require_index_array`` (I1 to I3) and ``_require_no_edge`` (U7; a private
  reader prose §1 does not name, build notes R-D1) beside ``_require_packed``; every ``_accept_packed`` call becomes a
  ``_require_packed`` call (the same arguments), every ``_check_sample`` call goes, every ``t3._as_index`` +
  ``_check_sample`` pair becomes ``_require_index_array``; ``probe`` and ``probe_corewise_tangent`` always return a
  ``PackedVectors``; ``unscale_coordinates`` takes a ``PackedVectors`` only; the signatures' lines by §1; the
  docstrings by §4.1's DOC blocks; the module paragraph by §4.1's PAIR (its "before" part A's two lines, from the
  tree); the two short references of ``PackedVectors``' docstring with their full path (build notes R-D2);
  ``_accept_packed`` and ``_check_sample`` deleted.
- ``uniform_manifold.py``: ``UT3Tangent``'s six methods likewise (§1, §4.2).
- ``tucker_tensor_train.py``: ``_as_index`` deleted (its last caller gone).

The index's signature comment of §1 and ``probe_corewise_tangent``'s return comment pass 120 columns at their indent;
each is wrapped, its words unchanged (decision 126's rule).

    python3 -B stepR3.py TREE
"""
import ast
import re
import sys

from _edit import Files, block, docstring, refill, sub

F = Files(sys.argv[1])
U = 't3toolbox/uniform_tucker_tensor_train.py'
M = 't3toolbox/uniform_manifold.py'
TT = 't3toolbox/tucker_tensor_train.py'


def replace_doc(t, qual, text):
    '''The docstring of ``qual`` (``Class.method``) replaced by a DOC block's text (``prose4_apply.py``'s rule).'''
    node = ast.parse(t)
    for name in qual.split('.'):
        node = next(n for n in ast.iter_child_nodes(node)
                    if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name)
    first = node.body[0]
    assert isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant), qual
    lines = t.split('\n')
    lines[first.lineno - 1:first.end_lineno] = docstring(text, first.col_offset).rstrip('\n').split('\n')
    return '\n'.join(lines)


def require_calls(t, old_name, new_name):
    '''Every ``old_name(`` call replaced by ``new_name(``, its continuation lines moved right by the difference.'''
    shift = len(new_name) - len(old_name)
    lines = t.split('\n')
    n = 0
    for i, line in enumerate(lines):
        if re.search(r'= %s\(' % re.escape(old_name), line):
            lines[i] = line.replace(old_name + '(', new_name + '(')
            n += 1
            j = i
            while lines[j].count('(') > lines[j].count(')'):        # a call continued on the next line
                j += 1
                lines[j] = ' ' * shift + lines[j]
    return '\n'.join(lines), n


# ================================================================ uniform_tucker_tensor_train.py
t = F[U]
assert 'def _accept_packed(' in t, 'built already'

# ---- the module paragraph (§4.1's PAIR, from part A's text)
old41, new41 = block(U, 'PAIR', 0)
para = new41[new41.index('notes.\n\n') + len('notes.\n\n'):new41.index('\n"""')] + '\n'
t = sub(t, """Its per-mode objects (the input jets of ``probe`` and ``apply``, what ``probe`` returns, a fit's probe data) are
:py:class:`PackedVectors`: one packed array with the mode sizes it was packed from.
""", para, 'the module paragraph (part A -> §4.1)')

# ---- PackedVectors' two short references, with their full path
t = refill(t, ':py:class:`UniformTuckerTensorTrain` carries its ``shape``',
           ':py:class:`~t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain` carries its ``shape``',
           keep_literals=True)
t = refill(t, ':py:meth:`UniformTuckerTensorTrain.unscale_coordinates`',
           ':py:meth:`~t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.unscale_coordinates`',
           keep_literals=True)

# ---- the readers: _accept_packed and _check_sample out, _require_index_array and _require_no_edge in
a = t.index('def _accept_packed(')
b = t.index('@dataclass(frozen=True, eq=False)  # eq=False -> the mixin')
assert t[a:b].count('\ndef ') == 1 and 'def _check_sample(' in t[a:b]
t = t[:a] + '''def _require_index_array(
        index:  typ.Union[NDArray, typ.Sequence[typ.Union[NDArray, numbers.Integral, typ.Sequence]], PackedVectors],
        who:    str,                        # the method
) -> NDArray:                               # the index as given: (d,)+W (its d, dtype and range are the engine's)
    \'\'\'The entries index of a uniform frontend method: one integer array ``(d,) + W``, returned as given (its ``d``,
    dtype and range are the engine's to check). A tuple or a list (numpy's multi-index), a :py:class:`PackedVectors`,
    or anything else that is not one array is a ``TypeError`` naming
    :py:func:`~t3toolbox.backend.packing.pack_index`, which packs numpy's multi-index.\'\'\'
    if isinstance(index, PackedVectors):
        given = 'a PackedVectors (an index has no edge: it is one bare integer array)'
    elif isinstance(index, (tuple, list)) or not all(hasattr(index, a) for a in ('shape', 'ndim', 'dtype')):
        given = _given_where_packed(index)
    else:
        return index
    raise TypeError("%s: index is one integer array of shape (d,)+W on the uniform layer; got %s; pack numpy's "
                    'multi-index (a tuple of d integer arrays) with t3toolbox.backend.packing.pack_index(index)'
                    % (who, given))


def _require_no_edge(
        value:  typ.Union[NDArray, PackedVectors],   # what was given where one array with no mode axis is due
        name:   str,                        # its parameter: 'c'
        who:    str,                        # the method
) -> NDArray:                               # value, as given
    \'\'\'An argument of a uniform frontend method that has no mode axis (apply's and entries' ``c``): one array, as
    given; a :py:class:`PackedVectors` is a ``TypeError`` (its ``.array`` is the packed array).\'\'\'
    if isinstance(value, PackedVectors):
        raise TypeError('%s: %s is one array (it has no mode axis); got a PackedVectors; its .array is the packed '
                        'array' % (who, name))
    return value


''' + t[b:]                                 # two blank lines before the class (the closer's reading: one was a slip)

# ---- the calls
t, n = require_calls(t, '_accept_packed', '_require_packed')
assert n == 10, n                                              # 8 methods: 8 ww, 2 c (unscale_coordinates is below)
t = sub(t, "        c = _require_packed(c, 'c', 'UniformTuckerTensorTrain.probe_corewise_hessian', 'this tensor', self.shape, "
           "self.N)\n", "        c = _require_packed(c, 'c', 'UniformTuckerTensorTrain.probe_corewise_hessian', 'this tensor', "
           "self.shape,\n                            self.N)\n", 'a call one column too long, continued')
t, n = re.subn(r"        _check_sample\('(probe|apply)', order, ww, self\.shape\)\n", '', t)
assert n == 8, n
IDX = "        index = t3._as_index(index)\n        _check_sample('entries', (), index, self.shape)\n"
for name in ('entries', 'entries_corewise_transpose', 'entries_corewise_tangent', 'entries_corewise_hessian'):
    a = t.index('    def %s(\n' % name)
    b = a + t[a:].index(IDX)
    t = t[:b] + "        index = _require_index_array(index, 'UniformTuckerTensorTrain.%s')\n" % name + t[b + len(IDX):]
assert IDX not in t
for name, c_line in (('apply_corewise_transpose', '        return ut3_sampling.ut3_apply_corewise_transpose('),
                     ('entries_corewise_transpose', '        return ut3_sampling.ut3_entries_corewise_transpose('),
                     ('apply_corewise_hessian', '        return ut3_sampling.ut3_apply_corewise_hessian('),
                     ('entries_corewise_hessian', '        return ut3_sampling.ut3_entries_corewise_hessian(')):
    a = t.index('    def %s(\n' % name)
    b = a + t[a:].index(c_line)
    t = t[:b] + "        c = _require_no_edge(c, 'c', 'UniformTuckerTensorTrain.%s')\n" % name + t[b:]     # U7
t = sub(t, """        packed = isinstance(ww, PackedVectors)
        ww = _require_packed(ww, 'ww', 'UniformTuckerTensorTrain.probe', 'this tensor', self.shape, self.N, order)
        z = ut3_sampling.ut3_probe(self.data, ww, order=order)
        return PackedVectors(z, self.shape) if packed else z
""", """        ww = _require_packed(ww, 'ww', 'UniformTuckerTensorTrain.probe', 'this tensor', self.shape, self.N, order)
        return PackedVectors(ut3_sampling.ut3_probe(self.data, ww, order=order), self.shape)
""", 'probe: always a PackedVectors')
t = sub(t, """        packed = isinstance(ww, PackedVectors)
        ww = _require_packed(ww, 'ww', 'UniformTuckerTensorTrain.probe_corewise_tangent', 'this tensor', self.shape,
                             self.N, order)
        t3._check_core_directions(core_directions, uniform=True)
        z = ut3_sampling.ut3_probe_corewise_tangent(self.data, ww, core_directions, order=order)
        return PackedVectors(z, self.shape) if packed else z
""", """        ww = _require_packed(ww, 'ww', 'UniformTuckerTensorTrain.probe_corewise_tangent', 'this tensor', self.shape,
                             self.N, order)
        t3._check_core_directions(core_directions, uniform=True)
        z = ut3_sampling.ut3_probe_corewise_tangent(self.data, ww, core_directions, order=order)
        return PackedVectors(z, self.shape)
""", 'probe_corewise_tangent: always a PackedVectors')
t = sub(t, """        if isinstance(scales, PackedVectors):
            who = 'UniformTuckerTensorTrain.unscale_coordinates'
            scales = _require_packed(scales, 'scales', who, 'this tensor', self.shape, self.N)
            if scales.ndim != 2:
                raise ValueError('%s: scales has shape %s; one scale per coordinate, packed (d, N)'
                                 % (who, tuple(scales.shape)))
        else:
            data_preparation.check_coordinate_scales(scales, self.shape)
""", """        who = 'UniformTuckerTensorTrain.unscale_coordinates'
        scales = _require_packed(scales, 'scales', who, 'this tensor', self.shape, self.N)
        if scales.ndim != 2:                                                                    # U6
            raise ValueError('%s: scales has shape %s; one scale per coordinate, packed (d, N)'
                             % (who, tuple(scales.shape)))
""", 'unscale_coordinates: a PackedVectors only')
assert '_check_sample' not in t and '_as_index' not in t and '_accept_packed' not in t

# ---- the signatures (§1)
WW_OLD = """            ww:                Sequence[NDArray],          # input jets: P_in_i⊗V_i, len=d, F_in_i+W+(Ni,); or packed
                                                           #   (d,)+F_in+W+(N,)
"""
WW_NEW = """            ww:                'PackedVectors',            # input jets: P_in_i⊗V_i, (d,)+F_in+W+(N,), mode_sizes =
                                                           #   self.shape
"""
t = sub(t, WW_OLD, WW_NEW, 'the ww lines', count=8)
IX_OLD = "            index:             NDArray,                    # index^d, shape=(d,)+W, int (a nested list is converted)\n"
IX_NEW = ("            index:             NDArray,                    # index^d, shape=(d,)+W, an integer dtype (not bool):\n"
          "                                                           #   one array\n")
t = sub(t, IX_OLD, IX_NEW, 'the index lines', count=4)
t = sub(t, """            c:                 Sequence[NDArray],          # P*⊗V_i, len=d, F+W+[K]+C+(Ni,); or packed
""", """            c:                 'PackedVectors',            # P*⊗V_i, (d,)+F+W+[K]+C+(N,), mode_sizes = self.shape
""", "probe_corewise_transpose's c")
t = sub(t, """            c:                 Sequence[NDArray],          # P*⊗V_i, len=d, F+W+C+(Ni,); or packed
""", """            c:                 'PackedVectors',            # P*⊗V_i, (d,)+F+W+C+(N,), mode_sizes = self.shape
""", "probe_corewise_hessian's c")
t = sub(t, """    ) -> Sequence[NDArray]:                                # z: P⊗V_i*, MIRRORS ww: len=d, F+W+C+(Ni,); or packed
""", """    ) -> 'PackedVectors':                                  # z: P⊗V_i*, (d,)+F+W+C+(N,), mode_sizes = self.shape
""", "probe's return")
t = sub(t, """    ) -> Sequence[NDArray]:                                # J x_dot: P⊗V_i*, MIRRORS ww: len=d, F+W+K+C+(Ni,); or
                                                           #   packed
""", """    ) -> 'PackedVectors':                                  # J x_dot: P⊗V_i*, (d,)+F+W+K+C+(N,), mode_sizes =
                                                           #   self.shape
""", "probe_corewise_tangent's return")
t = sub(t, """            scales:  Sequence[NDArray],     # len=d, elm_shape=(Ni,): as given to rescale_coordinates
""", """            scales:  'PackedVectors',       # (d, N), mode_sizes = self.shape: as given to rescale_coordinates, packed
""", "unscale_coordinates' scales")

# ---- the docstrings (§4.1's DOC blocks)
for name in ('entries', 'apply', 'probe', 'apply_corewise_transpose', 'entries_corewise_transpose',
             'probe_corewise_transpose', 'probe_corewise_tangent', 'probe_corewise_hessian', 'apply_corewise_tangent',
             'apply_corewise_hessian', 'entries_corewise_tangent', 'entries_corewise_hessian', 'unscale_coordinates'):
    t = replace_doc(t, 'UniformTuckerTensorTrain.' + name, block('%s::UniformTuckerTensorTrain.%s' % (U, name)))
F[U] = t

# ================================================================ uniform_manifold.py
t = F[M]
assert 'ut3._accept_packed' in t, 'built already'
t, n = require_calls(t, 'ut3._accept_packed', 'ut3._require_packed')
assert n == 5, n
t, n = re.subn(r"        ut3\._check_sample\('(probe|apply)', order, ww, (self|frame)\.shape\)\n", '', t)
assert n == 4, n
for name, owner in (('entries', 'self'), ('entries_transpose', 'frame')):
    t = sub(t, "        index = t3._as_index(index)\n        ut3._check_sample('entries', (), index, %s.shape)\n" % owner,
            "        index = ut3._require_index_array(index, 'UT3Tangent.%s')\n" % name, name)
t = sub(t, """        vd = utv_sampling.utv_apply_transpose(frame.data, ww, c, order=order, sum_over_samples=sum_over_samples)
""", """        c = ut3._require_no_edge(c, 'c', 'UT3Tangent.apply_transpose')                     # U7
        vd = utv_sampling.utv_apply_transpose(frame.data, ww, c, order=order, sum_over_samples=sum_over_samples)
""", 'apply_transpose: U7')
t = sub(t, """        vd = utv_sampling.utv_entries_transpose(frame.data, index, c, sum_over_samples=sum_over_samples)
""", """        c = ut3._require_no_edge(c, 'c', 'UT3Tangent.entries_transpose')                   # U7
        vd = utv_sampling.utv_entries_transpose(frame.data, index, c, sum_over_samples=sum_over_samples)
""", 'entries_transpose: U7')
t = sub(t, """        packed = isinstance(ww, ut3.PackedVectors)
        ww = ut3._require_packed(ww, 'ww', 'UT3Tangent.probe', 'this tangent', self.shape, self.frame.N, order)
        z = utv_sampling.utv_probe(self.frame.data, self.variations.data, ww, order=order)
        return ut3.PackedVectors(z, self.shape) if packed else z
""", """        ww = ut3._require_packed(ww, 'ww', 'UT3Tangent.probe', 'this tangent', self.shape, self.frame.N, order)
        z = utv_sampling.utv_probe(self.frame.data, self.variations.data, ww, order=order)
        return ut3.PackedVectors(z, self.shape)
""", 'UT3Tangent.probe: always a PackedVectors')
assert '_check_sample' not in t and '_as_index' not in t and '_accept_packed' not in t

t = sub(t, """            ww:                typ.Sequence[NDArray],      # input jets: P_in_i⊗V_i, len=d, F_in_i+W+(Ni,); or packed
                                                           #   (d,)+F_in+W+(N,)
            order:             typ.Tuple[int, ...] = (),   # the jet shape; F=tuple(n+1 for n in order)
    ) -> typ.Sequence[NDArray]:                            # Jp: P⊗V_i*, MIRRORS ww: len=d, F+W+K+C+(Ni,); or packed
""", """            ww:                ut3.PackedVectors,          # input jets: P_in_i⊗V_i, (d,)+F_in+W+(N,), mode_sizes =
                                                           #   self.shape
            order:             typ.Tuple[int, ...] = (),   # the jet shape; F=tuple(n+1 for n in order)
    ) -> ut3.PackedVectors:                                # Jp: P⊗V_i*, (d,)+F+W+K+C+(N,), mode_sizes = self.shape
""", "UT3Tangent.probe's signature")
t = sub(t, """            ww:                typ.Sequence[NDArray],      # input jets: P_in_i⊗V_i, len=d, F_in_i+W+(Ni,); or packed
                                                           #   (d,)+F_in+W+(N,)
            order:             typ.Tuple[int, ...] = (),   # the jet shape; F=tuple(n+1 for n in order)
    ) -> NDArray:                                          # Jp: P, shape=F+W+K+C
""", """            ww:                ut3.PackedVectors,          # input jets: as in probe
            order:             typ.Tuple[int, ...] = (),   # the jet shape; F=tuple(n+1 for n in order)
    ) -> NDArray:                                          # Jp: P, shape=F+W+K+C
""", "UT3Tangent.apply's signature")
t = sub(t, """            ww:                typ.Sequence[NDArray],      # input jets: P_in_i⊗V_i, len=d, F_in_i+W+(Ni,); or packed
                                                           #   (d,)+F_in+W+(N,)
""", """            ww:                ut3.PackedVectors,          # input jets: P_in_i⊗V_i, (d,)+F_in+W+(N,), mode_sizes =
                                                           #   frame.shape
""", 'the transposes\' ww', count=2)
t = sub(t, """            c:                 typ.Sequence[NDArray],      # P*⊗V_i, len=d, F+W+[K]+C+(Ni,); or packed
""", """            c:                 ut3.PackedVectors,          # P*⊗V_i, (d,)+F+W+[K]+C+(N,), mode_sizes = frame.shape
""", "probe_transpose's c")
t = sub(t, IX_OLD, IX_NEW, 'the index lines', count=2)
for name in ('probe', 'apply', 'entries', 'probe_transpose', 'apply_transpose', 'entries_transpose'):
    t = replace_doc(t, 'UT3Tangent.' + name, block('%s::UT3Tangent.%s' % (M, name)))
F[M] = t

# ================================================================ tucker_tensor_train.py: _as_index deleted
t = F[TT]
a = t.index('def _as_index(')
b = t.index('def _sample_shape(')
assert t[a:b].count('\ndef ') == 0 and t[:a].endswith('\n\n'), t[a - 40:a]
F[TT] = t[:a] + t[b:]
F.write()
