"""K4 part A, step A3: the frontend ``LeastSquaresBatch`` (``t3toolbox.fitting``; note §3.5, prose §1, §3, §0 B0 to B13)
and where a batch enters accepting it beside the backend's (``prepare_batch`` with ``who`` and ``what``: E3, E4, E5;
the backend batch and a ragged frontend batch on a uniform point packed as today; build notes §1.5); the optimizers
pass ``who`` (``_setup``, ``_frontend_draw``, ``newton_cg``'s validation batch). §4.3's import PAIR, §4.6's PAIR.

    python3 -B stepA3.py TREE
"""
import sys

from _edit import Files, block, fence, fit_long, sub

F = Files(sys.argv[1])
P = 't3toolbox/fitting.py'
O = 't3toolbox/optimizers.py'
I = 't3toolbox/__init__.py'
t = F[P]
assert 'class LeastSquaresBatch' not in t, 'built already'

S3 = '## 3. The frontend `LeastSquaresBatch`: the texts in full'
cls_head, pack_doc, unpack_doc, take_doc, metric_doc, check_doc, _ = (fit_long(fence(S3, k)) for k in range(7))
cls_head = sub(cls_head, '    ValueError: t3toolbox.fitting.LeastSquaresBatch: the data y has the mode sizes (4, 5, 5), '
               'where the sample has (4, 5, 6)\n', '    ValueError: t3toolbox.fitting.LeastSquaresBatch: the data y has the '
               'mode sizes (4, 5, 5), where the sample ...\n', 'a doctest line over 120 (IGNORE_EXCEPTION_DETAIL)')
unpack_doc = sub(unpack_doc, '        >>> ragged = packed.unpack()                                       # the ragged',
                 '        >>> ragged = packed.unpack()                               # the ragged',
                 'a doctest comment over 120 (its column moved left)')
assert cls_head.startswith('@dataclass(frozen=True, eq=False, init=False)\nclass LeastSquaresBatch:\n')
for doc, start in ((pack_doc, 'This batch packed'), (unpack_doc, 'This batch ragged'), (take_doc, 'A draw'),
                   (metric_doc, 'The data metric'), (check_doc, 'Check this batch')):
    assert doc.startswith('        """' + start), doc[:60]

# ---------------------------------------------------------------- the import line (§4.3), the module's own batch
old, new = block('t3toolbox/fitting.py', 'PAIR', 1)
t = sub(t, old, new, 'the import line')

CLASS = '''_WHO = 't3toolbox.fitting.LeastSquaresBatch'
_PER_MODE_OF = {'probe': ('sample', 'y', 'full_weight'), 'apply': ('sample',), 'entries': ()}   # PackedVectors packed
_BATCH_FIELDS = ('sample', 'y', 'block_weight', 'full_weight', 'minibatch_scale', 'drawn_indices')
_FIELD_WORDS = {'sample': 'sample', 'y': 'data y', 'full_weight': 'full weight', 'block_weight': 'block weight',
                'minibatch_scale': 'minibatch scale', 'drawn_indices': 'drawn indices'}


def _member_form(
        kind:   str,                        # 'probe' | 'apply' | 'entries'
        name:   str,                        # the field
        value:  typ.Any,                    # the member as given
) -> typ.Optional[str]:                     # 'ragged' | 'packed' | None (absent, or a member with no mode axis)
    \'\'\'The form of one member of a frontend batch, read from its container; a ``TypeError`` (B1 to B3) for a member
    in neither of its field's forms.\'\'\'
    if value is None:
        return None
    if name in _PER_MODE_OF[kind]:
        if isinstance(value, ut3.PackedVectors):
            return 'packed'
        if isinstance(value, (tuple, list)):
            return 'ragged'
        raise TypeError('%s: the %s of the %s kind is a tuple or a list of d arrays (ragged) or a PackedVectors '
                        '(packed: PackedVectors.pack(%s), or batch.pack() for the whole batch); got %s'
                        % (_WHO, _FIELD_WORDS[name], kind, name, ut3._given_where_packed(value)))
    if kind == 'entries' and name == 'sample':
        if isinstance(value, (tuple, list)):
            return 'ragged'
        if is_ndarray(value) and not isinstance(value, ut3.PackedVectors):
            return 'packed'
        raise TypeError('%s: the index of the entries kind is a tuple or a list of d integer arrays (ragged, numpy\\'s '
                        'multi-index) or one integer array of shape (d,)+W (packed); got a %s'
                        % (_WHO, type(value).__name__))
    if isinstance(value, (tuple, list, ut3.PackedVectors)):
        raise TypeError('%s: the %s of the %s kind is one array (it has no mode axis, so no forms); got %s'
                        % (_WHO, _FIELD_WORDS[name], kind, ut3._given_where_packed(value)))
    return None


def _unwrapped(value):
    \'\'\'A member as the backend batch holds it: a PackedVectors as its array, anything else as it is.\'\'\'
    return value.array if isinstance(value, ut3.PackedVectors) else value


''' + cls_head + '''    kind:             str                                  # 'probe' | 'apply' | 'entries'; static (aux_data)
    order:            typ.Tuple[int, ...]                  # the jet shape, Python ints; entries (); static
    sample:           typ.Union[                           # ragged: input jets ww, len=d, F_in_i+W+(Ni,); or the index,
                          typ.Sequence[typ.Union[          #   len=d, W (a member an array, an integer or a nested
                              NDArray,                     #   list). Packed: the input jets a PackedVectors
                              numbers.Integral,            #   (d,)+F_in+W+(N,); the index one array (d,)+W
                              typ.Sequence]],
                          ut3.PackedVectors,
                          NDArray,
                      ]
    y:                typ.Optional[typ.Union[              # Y*: probe len=d, F+W+C+(Ni,), or a PackedVectors
                          typ.Sequence[NDArray],           #   (d,)+F+W+C+(N,); apply F+W+C; entries W+C (a number:
                          ut3.PackedVectors,               #   0-d)
                          NDArray,
                          numbers.Number]] = None
    block_weight:     typ.Optional[typ.Union[NDArray, float]] = None   # probe (d,)+F, apply F, entries (); None = ones
    full_weight:      typ.Optional[typ.Union[                          # z's shape, W and C axes 1 or full, in y's form
                          typ.Sequence[NDArray],                       #   (a PackedVectors when packed); None = ones
                          ut3.PackedVectors,
                          NDArray,
                          numbers.Number]] = None
    minibatch_scale:  typ.Optional[typ.Union[float, NDArray]] = None   # gamma: n / b on a drawn batch; None = 1
    drawn_indices:    typ.Optional[NDArray] = None                     # int, (batch_size,): the draw, flat over W

    def __init__(
            self,
            kind:             str,                               # 'probe' | 'apply' | 'entries'
            order:            typ.Tuple[int, ...],               # a tuple of nonnegative ints; entries: ()
            sample:           typ.Union[typ.Sequence[typ.Union[NDArray, numbers.Integral, typ.Sequence]],
                                        ut3.PackedVectors, NDArray],
            y:                typ.Optional[typ.Union[typ.Sequence[NDArray], ut3.PackedVectors, NDArray,
                                                     numbers.Number]] = None,
            *,
            block_weight:     typ.Optional[typ.Union[NDArray, float]] = None,
            full_weight:      typ.Optional[typ.Union[typ.Sequence[NDArray], ut3.PackedVectors, NDArray,
                                                     numbers.Number]] = None,
            minibatch_scale:  typ.Optional[typ.Union[float, NDArray]] = None,
            drawn_indices:    typ.Optional[NDArray] = None,
    ) -> None:
        kind, order = fb._read_kind_and_order(kind, order, _WHO)                  # B0: the backend's checks
        values = dict(sample=sample, y=y, block_weight=block_weight, full_weight=full_weight,
                      minibatch_scale=minibatch_scale, drawn_indices=drawn_indices)
        forms = {name: _member_form(kind, name, value) for name, value in values.items()}
        given = [(name, form) for name, form in forms.items() if form is not None]
        if len(set(form for _, form in given)) > 1:                               # B4
            raise TypeError('%s: the per-mode members of a batch are in one form; got %s'
                            % (_WHO, ', '.join('the %s %s' % (_FIELD_WORDS[n], f) for n, f in given)))
        packed = [(name, value) for name, value in values.items() if isinstance(value, ut3.PackedVectors)]
        for name, value in packed[1:]:                                            # B5, B6
            first, ref = packed[0]
            if value.mode_sizes != ref.mode_sizes:
                raise ValueError('%s: the %s has the mode sizes %s, where the %s has %s'
                                 % (_WHO, _FIELD_WORDS[name], value.mode_sizes, _FIELD_WORDS[first], ref.mode_sizes))
            if value.N != ref.N:
                raise ValueError('%s: the %s is packed to N = %d, where the %s is packed to N = %d'
                                 % (_WHO, _FIELD_WORDS[name], value.N, _FIELD_WORDS[first], ref.N))
        for name, value in (('kind', kind), ('order', order), *values.items()):
            object.__setattr__(self, name, value)

    def __eq__(self, other):
        raise TypeError('%s: == is not defined on array-carrying records; compare the fields you mean' % _WHO)

    __hash__ = None

    def _form(self) -> typ.Optional[str]:          # 'ragged' | 'packed' | None (no per-mode member)
        forms = [_member_form(self.kind, name, getattr(self, name)) for name in _BATCH_FIELDS]
        return next((f for f in forms if f is not None), None)

    def _mode_sizes(self) -> typ.Optional[typ.Tuple[typ.Tuple[int, ...], int]]:   # (mode sizes, N) of a packed member
        for name in _BATCH_FIELDS:
            value = getattr(self, name)
            if isinstance(value, ut3.PackedVectors):
                return value.mode_sizes, value.N
        return None

    def __repr__(self) -> str:
        \'\'\'The kind, the jet shape, the form and, packed, the mode sizes and N, never the arrays.\'\'\'
        sizes = self._mode_sizes()
        return ('%s(kind=%r, order=%r, %s%s)' % (_WHO, self.kind, self.order, self._form() or 'no per-mode member',
                                                  '' if sizes is None else ', mode_sizes=%s, N=%d' % sizes))

    @property
    def data(self) -> 't3toolbox.backend.fitting.LeastSquaresBatch':   # the same fields, a PackedVectors as .array
        """The backend batch (:py:class:`t3toolbox.backend.fitting.LeastSquaresBatch`) of the same fields, each
        PackedVectors as its array: what the frontend hands the backend, and what an oracle receives."""
        return fb.LeastSquaresBatch(self.kind, self.order, _unwrapped(self.sample), _unwrapped(self.y),
                                    block_weight=self.block_weight, full_weight=_unwrapped(self.full_weight),
                                    minibatch_scale=self.minibatch_scale, drawn_indices=self.drawn_indices)

    @classmethod
    def _from_data(
            cls,
            b:           'fb.LeastSquaresBatch',                 # a backend batch
            mode_sizes:  typ.Optional[typ.Tuple[int, ...]],      # its packed per-mode members' sizes; None: ragged
    ) -> 'LeastSquaresBatch':                                    # the frontend batch of the same fields
        \'\'\'The frontend batch of a backend one: with ``mode_sizes``, each per-mode member that is one array wrapped
        as a PackedVectors of those sizes.\'\'\'
        def wrap(name, value):
            if mode_sizes is not None and name in _PER_MODE_OF[b.kind] and is_ndarray(value):
                return ut3.PackedVectors(value, mode_sizes)
            return value
        return cls(b.kind, b.order, wrap('sample', b.sample), wrap('y', b.y), block_weight=b.block_weight,
                   full_weight=wrap('full_weight', b.full_weight), minibatch_scale=b.minibatch_scale,
                   drawn_indices=b.drawn_indices)

    def pack(
            self,
            N:  typ.Optional[int] = None,                # the packed width; None = the largest mode size
    ) -> 'LeastSquaresBatch':                            # the same batch packed: PackedVectors, an index (d,)+W
''' + pack_doc + '''        form = self._form()
        if form is None:
            raise ValueError('%s.pack: this batch has no per-mode member (no sample): there is nothing to pack' % _WHO)
        if form == 'packed':
            raise TypeError('%s.pack: this batch is packed already' % _WHO)
        ragged = [getattr(self, name) for name in _PER_MODE_OF[self.kind]
                  if isinstance(getattr(self, name), (tuple, list))]
        sizes = tuple(int(np.shape(a)[-1]) for a in ragged[0]) if ragged else None    # None: an entries batch
        if N is None and ragged:                         # pack_batch always gets an N: a batch may have no sample
            N = max(int(np.shape(a)[-1]) for member in ragged for a in member)
        try:
            b = ufit.pack_batch(self.data, N)
        except (TypeError, ValueError) as e:             # the backend's refusal, in this method's words
            words = str(e)
            if not words.startswith('pack_batch: '):
                raise
            raise type(e)('%s.pack: %s' % (_WHO, words[len('pack_batch: '):])) from e
        return LeastSquaresBatch._from_data(b, sizes)

    def unpack(
            self,
    ) -> 'LeastSquaresBatch':                            # the same batch ragged: tuples of d arrays of the real widths,
                                                         #   an index numpy's multi-index (a tuple of d arrays)
''' + unpack_doc + '''        form = self._form()
        if form is None:
            raise ValueError('%s.unpack: this batch has no per-mode member (no sample): there is nothing to unpack'
                             % _WHO)
        if form != 'packed':
            raise TypeError('%s.unpack: this batch is ragged already' % _WHO)

        def ragged(name, value):
            if isinstance(value, ut3.PackedVectors):
                return value.unpack()
            if self.kind == 'entries' and name == 'sample' and value is not None:
                return packing.unpack_index(value)
            return value
        return LeastSquaresBatch(self.kind, self.order, ragged('sample', self.sample), ragged('y', self.y),
                                 block_weight=self.block_weight, full_weight=ragged('full_weight', self.full_weight),
                                 minibatch_scale=self.minibatch_scale, drawn_indices=self.drawn_indices)

    def take(
            self,
            indices:  NDArray,                           # int, (b,): flat positions over W; len(indices) static
    ) -> 'LeastSquaresBatch':                            # the drawn batch, in this batch's form, W flattened to (b,)
''' + take_doc + '''        sizes = self._mode_sizes()
        return LeastSquaresBatch._from_data(self.data.take(indices), None if sizes is None else sizes[0])

    def data_metric(
            self,
            r:  typ.Union[typ.Sequence[NDArray], ut3.PackedVectors, NDArray],   # Y*, of the type of z, in the form
                                                                                #   of this batch
    ) -> typ.Union[typ.Tuple[NDArray, ...], ut3.PackedVectors, NDArray]:        # M r: Y, in r's form
''' + metric_doc + '''        who = '%s.data_metric' % _WHO
        if self.kind == 'probe' and self._form() == 'packed':
            sizes, N = self._mode_sizes()
            m = self.data.data_metric(ut3._require_packed(r, 'r', who, 'the batch', sizes, N))    # B9, B10
            xnp, _, _ = get_backend(False, is_jax_ndarray(m))
            m = xnp.where(ut3._real_slots(sizes, N, m.ndim), m, xnp.zeros((), dtype=m.dtype))   # zero padding
            return ut3.PackedVectors(m, sizes)
        if isinstance(r, ut3.PackedVectors):                                                    # B11
            clause = 'ragged: a tuple or a list of d arrays' if self.kind == 'probe' else 'apply and entries: one array'
            raise TypeError('%s: r is in the form of the batch (%s); got a PackedVectors (its .unpack() is the ragged '
                            'form)' % (who, clause))
        return self.data.data_metric(r)

    def check(
            self,
            shape:        typ.Sequence[int],             # the mode sizes (N0, ..., N(d-1))
            stack_shape:  typ.Tuple[int, ...] = (),      # C, the model's stack of base points; () unstacked
    ) -> None:
''' + check_doc + '''        if self._form() != 'packed':
            return self.data.check(shape, stack_shape)
        sizes = self._mode_sizes()
        if sizes is not None and sizes[0] != tuple(shape):                                     # B12
            raise ValueError('%s.check: the batch has the mode sizes %s, where shape is %s'
                             % (_WHO, sizes[0], tuple(shape)))
        return self.unpack().data.check(shape, stack_shape)       # one verdict for a batch and its packed form (D5)

    @property
    def n_measurements(self) -> int:                     # |W|, the number of samples
        """The number of samples, prod(W): the population a draw takes from."""
        return self.data.n_measurements


'''
t = sub(t, 'def rescale_coordinates(\n', CLASS + 'def rescale_coordinates(\n', 'the class')

# ---------------------------------------------------------------- prepare_batch: both batches accepted
t = sub(t, "    return isinstance(batch, LeastSquaresBatch) and not isinstance(batch.sample, (tuple, list))\n",
        "    return isinstance(batch, fb.LeastSquaresBatch) and not isinstance(batch.sample, (tuple, list))\n", '_is_packed')
OLD_PB = t[t.index('def prepare_batch(\n'):t.index('def check_given_frame(\n')]
NEW_PB = '''def prepare_batch(
        batch:  typ.Optional[typ.Union[LeastSquaresBatch, object]],   # the frontend batch, the backend's, or a batch
                                                                      #   of a user's own type; None
        x:      typ.Union[t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain],   # its shape; uniform: its width N
        who:    str,                         # the entry, for the messages: 'local_model', 'newton_cg', ...
        what:   str = 'the batch',           # 'the validation batch' | 'the batch a draw returned'
        check:  bool = True,                 # False: a ragged batch is not checked (a draw's, every step)
) -> typ.Optional[typ.Union['t3toolbox.backend.fitting.LeastSquaresBatch', object]]:   # what the backend takes
    \'\'\'The frontend's batch handling, the one place for it (private to the frontend; the optimizers and
    :py:func:`local_model` share it). A frontend :py:class:`LeastSquaresBatch` packed for a uniform ``x`` must have its
    mode sizes and its ``N`` (two static tuples), and is checked whole (``batch.check(x.shape,
    stack_shape=x.stack_shape)``, on its members unpacked with its mode sizes: structural, before any work) unless
    ``check=False``; a packed one is refused for a ragged ``x``; the backend gets its
    :py:attr:`~LeastSquaresBatch.data`.
    A ragged frontend batch, and a backend ``LeastSquaresBatch``, are checked (``batch.check``, when the batch has it;
    O-18: the data and the full weight of a stacked ``x`` carry its stack ``C``, of size 1 where they are shared) and,
    for a uniform ``x``, packed with :py:func:`~t3toolbox.backend.uniform_fitting.pack_batch`. A backend batch already
    packed for a uniform ``x`` is neither checked (the checker reads the ragged form) nor packed again; a batch of
    another type passes unchanged, its ``check`` called if it has one.\'\'\'
    if batch is None:
        return None
    uniform = isinstance(x, ut3.UniformTuckerTensorTrain)
    if isinstance(batch, LeastSquaresBatch):
        form = batch._form()
        if form == 'packed' and not uniform:                                                    # E5
            raise TypeError('%s: a TuckerTensorTrain takes a ragged batch; %s is packed (for a '
                            'UniformTuckerTensorTrain): batch.unpack() is the ragged batch' % (who, what))
        if form == 'packed':
            sizes = batch._mode_sizes()
            if sizes is not None and sizes[0] != tuple(x.shape):                                # E3
                raise ValueError('%s: %s has the mode sizes %s, where the point has the shape %s'
                                 % (who, what, sizes[0], tuple(x.shape)))
            if sizes is not None and sizes[1] != x.N:                                           # E4
                raise ValueError('%s: %s is packed to N = %d, where the point is padded to N = %d; pack its ragged '
                                 'form with batch.pack(N=%d)' % (who, what, sizes[1], x.N, x.N))
            if check:
                batch.check(tuple(x.shape), stack_shape=tuple(x.stack_shape))
            return batch.data
        batch = batch.data                           # ragged (or no per-mode member): handled as the backend's below
    packed = uniform and _is_packed(batch)
    if check and callable(getattr(batch, 'check', None)) and not packed:
        batch.check(tuple(x.shape), stack_shape=tuple(x.stack_shape))
    if uniform and isinstance(batch, fb.LeastSquaresBatch) and not packed:
        return ufit.pack_batch(batch, x.N)
    return batch


'''
t = sub(t, OLD_PB, NEW_PB, 'prepare_batch')
t = sub(t, '    bbatch = prepare_batch(batch, x)\n', "    bbatch = prepare_batch(batch, x, 'local_model')\n", 'local_model')
t = sub(t, '''        lambda geometry, children: LocalModel(geometry, children[0]))''',
        '''        lambda geometry, children: LocalModel(geometry, children[0]))
    # The frontend LeastSquaresBatch as a jax pytree: its six members are the children (a PackedVectors is itself a
    # node, its mode sizes in the treedef), the kind and the order the static aux_data, as for the backend batch.
    jax.tree_util.register_pytree_node(
        LeastSquaresBatch,
        lambda b: (tuple(getattr(b, name) for name in _BATCH_FIELDS), (b.kind, b.order)),
        lambda aux, children: LeastSquaresBatch(*aux, **dict(zip(_BATCH_FIELDS, children))))''', 'the pytree')
for imp in ('import numbers\n', 'import t3toolbox.backend.packing as packing\n'):
    assert imp not in t, imp
t = sub(t, 'import functools as ft\n', 'import functools as ft\nimport numbers\n', 'numbers')
t = sub(t, 'import t3toolbox.backend.uniform_fitting as ufit\n',
        'import t3toolbox.backend.uniform_fitting as ufit\nimport t3toolbox.backend.packing as packing\n', 'packing')
F[P] = t

# ---------------------------------------------------------------- optimizers: who
o = F[O]
o = sub(o, 'def _setup(geometry, batch, x0: Point) -> _Setup:\n', 'def _setup(geometry, batch, x0: Point, who: str) -> _Setup:\n')
o = sub(o, '    bbatch = _fitting.prepare_batch(batch, x0)\n', '    bbatch = _fitting.prepare_batch(batch, x0, who)\n')
o = sub(o, 'def _frontend_draw(draw: typ.Optional[typ.Callable], batch, x0: Point) -> typ.Optional[typ.Callable]:\n',
        'def _frontend_draw(draw: typ.Optional[typ.Callable], batch, x0: Point,\n'
        '                   who: str) -> typ.Optional[typ.Callable]:\n')
o = sub(o, """    uniform = isinstance(x0, ut3.UniformTuckerTensorTrain)

    def checked(rng):
        drawn = draw(rng)
        _same_kind_and_order(batch, drawn, 'the batch a draw returned')
        return _fitting.prepare_batch(drawn, x0, check=False) if uniform else drawn
""", """
    def checked(rng):
        drawn = draw(rng)
        _same_kind_and_order(batch, drawn, 'the batch a draw returned')
        return _fitting.prepare_batch(drawn, x0, who, 'the batch a draw returned', check=False)
""")
for name in ('gradient_descent', 'mc_sgd', 'adam', 'newton_cg'):
    a = o.index('\ndef %s(\n' % name)
    b = o.find('\ndef ', a + 10)
    b = len(o) if b < 0 else b
    seg = o[a:b]
    seg = sub(seg, '    s = _setup(geometry, batch, x0)\n', "    s = _setup(geometry, batch, x0, '%s')\n" % name, name)
    if name in ('mc_sgd', 'adam'):
        seg = sub(seg, 'draw=_frontend_draw(draw, batch, s.x0)', "draw=_frontend_draw(draw, batch, s.x0, '%s')" % name,
                  name)
    if name == 'newton_cg':
        seg = sub(seg, '        val_batch = _fitting.prepare_batch(val_batch, x0)\n',
                  "        val_batch = _fitting.prepare_batch(val_batch, x0, 'newton_cg', 'the validation batch')\n", name)
    o = o[:a] + seg + o[b:]
F[O] = o

# ---------------------------------------------------------------- the top level (§4.6)
old, new = block('t3toolbox/__init__.py', 'PAIR')
F[I] = sub(F[I], old, new, '§4.6')
F.write()
