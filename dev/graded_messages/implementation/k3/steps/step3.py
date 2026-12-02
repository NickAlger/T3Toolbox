"""K3 part A, step 3: the callers onto the new forms (plan §1 step 3; prose §1, §3, §4, §5.7 (a) to (e), §5.8 to
§5.13, §6, §7). The engine and the dense functions refuse nothing new yet (step 4).

    python3 step3.py TREE
"""
import re
import sys
import textwrap

from _edit import Files, fence, header, refill, sub

F = Files(sys.argv[1])
BOOL = ('a member is not of an integer dtype', 'a member is not of an integer dtype (a bool included)')   # §7


def imports(t, packing=True, numbers=True):
    if numbers:
        t = sub(t, '\nimport typing as typ\n', '\nimport numbers\nimport typing as typ\n')
    if packing:
        t = sub(t, 'import t3toolbox.backend.jets as jets\n',
                'import t3toolbox.backend.jets as jets\nimport t3toolbox.backend.packing as packing\n')
    return t


def drop_unused_jets(t):
    if 'jets.' not in t.replace('backend.jets', ''):
        t = sub(t, 'import t3toolbox.backend.jets as jets\n', '')
    return t


def checks(t, n_index, n_vectors, prefix=''):
    '''jets.check_sample -> packing.check_vectors / check_index; the line ``index = _as_index(index)`` deleted.'''
    pat = (r"( +)index = %s_as_index\(index\)\n +jets\.check_sample\('entries', \(\), index, ([^\n]*)\)\n"
           % re.escape(prefix))
    t, n = re.subn(pat, r'\1packing.check_index(index, \2)\n', t)
    assert n == n_index, ('entries checks', n)
    t, n = re.subn(r"jets\.check_sample\('(?:probe|apply)', ([^,]+), ww, ([^\n]*)\)\n",
                   r'packing.check_vectors(ww, \1, \2)\n', t)
    assert n == n_vectors, ('vector checks', n)
    assert 'jets.check_sample(' not in t
    return t


def before_see_also(t, cls, name, block):
    '''Insert ``block`` (a Raises section) before the ``See Also`` of method ``name``'s docstring.'''
    h = header(t, name, cls)
    i = t.index(h)
    j = t.index('        See Also\n', i)
    assert 'Raises\n' not in t[i:j] and t.index('\n    def ', i + 1) > j, (cls, name)
    return t[:j] + block.rstrip('\n') + '\n\n' + t[j:]


def sig(t, where, cls=None):
    '''The signature of prose §3's block headed ``where`` (`file:line` `name`), pasted over the tree's.'''
    name = where.split('`')[-1]
    return sub(t, header(t, name, cls), fence('#### `%s' % where).rstrip('\n') + '\n', where)


# =============================================================== tucker_tensor_train.py (§1, §3, §5.9)
P = 't3toolbox/tucker_tensor_train.py'
t = F[P]
assert 'packing.check_index' not in t, 'built already'
t = imports(t)
t = sub(t, fence('## 1. `TuckerTensorTrain.entries`', 7), fence('## 1. `TuckerTensorTrain.entries`', 8))
t = checks(t, 5, 10)
t = drop_unused_jets(t)
for where in ('tucker_tensor_train.py:3458` `entries', 'tucker_tensor_train.py:3933` `entries_ambient_transpose',
              'tucker_tensor_train.py:4041` `entries_corewise_transpose',
              'tucker_tensor_train.py:4122` `entries_corewise_tangent',
              'tucker_tensor_train.py:4197` `entries_corewise_hessian'):
    t = sig(t, where, 'TuckerTensorTrain')
before, after = fence('## 1. `TuckerTensorTrain.entries`', 2), fence('## 1. `TuckerTensorTrain.entries`', 3)
after = refill(after, *BOOL)
for b, a in zip(before.split('...\n'), after.split('...\n')):
    t = sub(t, b, a)
t = sub(t, """        Compute one entry:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,2,1))
        >>> index = [9, 4, 7]
        >>> result = x.entries(index)
        >>> result2 = x.to_dense()[9, 4, 7]
        >>> print(np.allclose(result, result2))
        True
""", fence('## 1. `TuckerTensorTrain.entries`', 4))
raises_apply = fence('### 5.9 `tucker_tensor_train.py`', 0)
t = sub(t, """        Raises
        ------
        ValueError
            Error raised if the provided vectors in ``ww`` are inconsistent with each other or the Tucker tensor train.
""", raises_apply)
t = before_see_also(t, 'TuckerTensorTrain', 'probe', raises_apply)
for name in ('probe_ambient_transpose', 'apply_ambient_transpose'):
    t = before_see_also(t, 'TuckerTensorTrain', name, fence('### 5.9 `tucker_tensor_train.py`', 1))
t = before_see_also(t, 'TuckerTensorTrain', 'entries_ambient_transpose',
                    refill(fence('### 5.9 `tucker_tensor_train.py`', 2), *BOOL))
# decision 110 (b), prose §5.9 (revision 6): the frame-free reader of the mode sizes returns None, not (), for what is
# not a sequence, so that check_vectors' refusal of the form says "d arrays", not "0 arrays"
t = sub(t, header(t, '_sample_shape') + """    '''The mode sizes a frame-free sample implies (the ambient transposes have no object to read them from).'''
    return tuple(np.shape(w)[-1] for w in ww) if isinstance(ww, (tuple, list)) else ()
""", fence('### 5.9 `tucker_tensor_train.py`', 3))
F[P] = t

# =============================================================== manifold.py (§3, §5.10)
P = 't3toolbox/manifold.py'
t = F[P]
t = imports(t)
t = checks(t, 2, 4, prefix='t3.')
t = drop_unused_jets(t)
t = sig(t, 'manifold.py:876` `entries', 'T3Tangent')
t = sig(t, 'manifold.py:957` `entries_transpose', 'T3Tangent')
t = refill(t, '``index`` is ``(d,) + W``: ``index[m]`` holds the (stack ``W`` of) indices into mode ``m``. Result '
              'stacked ``W + K + C``.',
           '``index`` is numpy\'s multi-index, a tuple or a list of ``d`` integer arrays of one shape ``W`` '
           '(``index[m]`` the indices into mode ``m``; a member may be an int or a list), as for '
           ':py:meth:`.TuckerTensorTrain.entries`. Result stacked ``W + K + C``.')
raises_entries = refill(fence('## 1. `TuckerTensorTrain.entries`', 3).split('...\n')[1], *BOOL)
t = before_see_also(t, 'T3Tangent', 'entries', raises_entries)
for name in ('probe', 'apply'):
    t = before_see_also(t, 'T3Tangent', name, raises_apply)
F[P] = t

# =============================================================== uniform_tucker_tensor_train.py (§5.11)
P = 't3toolbox/uniform_tucker_tensor_train.py'
t = F[P]
t = imports(t, numbers=False)
t = sub(t, header(t, '_check_sample') + """    '''``jets.check_sample`` on a ragged sample (or an index); a packed sample is the engine's to check (its ``d`` and
    ``N``), since ``check_sample`` takes the ragged form only.'''
    if kind == 'entries' or not ut3_operations.is_packed(sample):
        jets.check_sample(kind, order, sample, shape)
""", fence('### 5.11 `uniform_tucker_tensor_train.py`') + """    if kind == 'entries':
        packing.check_index(tuple(sample) if np.ndim(sample) >= 1 else sample, shape)
    elif not ut3_operations.is_packed(sample):
        packing.check_vectors(sample, order, shape)
""")
t = drop_unused_jets(t)
F[P] = t

# =============================================================== backend/fitting.py (§3, §4, §5.7 (a) to (e))
P = 't3toolbox/backend/fitting.py'
t = F[P]
t = sub(t, '\nimport typing as typ\n', '\nimport numbers\nimport typing as typ\n')
t = sub(t, fence('## 4. The batch', 0), fence('## 4. The batch', 1))
t = refill(t, '(a tuple or a list of ``d`` arrays, or one array whose first axis is the mode; packed '
              '``(d,)+F+W+C+(N,)`` on the uniform layout)',
           '(a tuple or a list of ``d`` arrays; packed ``(d,)+F+W+C+(N,)`` on the uniform layout)')
t = sub(t, """    kind:             str                                        # 'probe' | 'apply' | 'entries'; static (aux_data)
    order:            typ.Tuple[int, ...]                        # the jet shape, Python ints; entries (); static
    sample:           typ.Any                                    # P_in_i⊗V_i (the input jets ww) | index^d (entries)
    y:                typ.Any = None                             # Y*: probe len=d, F+W+C+(Ni,); apply F+W+C; entries W+C

    block_weight:     typ.Optional[typ.Union[NDArray, float]] = None   # probe (d,)+F, apply F, entries (); None = ones
    full_weight:      typ.Any = None                                   # z's shape, W and C axes 1 or full; None = ones
""", fence('#### `backend/fitting.py:120`'))
t = sub(t, """            sample:           typ.Any,
            y:                typ.Any = None,
            *,
            block_weight:     typ.Optional[typ.Union[NDArray, float]] = None,
            full_weight:      typ.Any = None,
""", """            sample:           typ.Union[typ.Sequence[typ.Union[NDArray, numbers.Integral, typ.Sequence]], NDArray],
            y:                typ.Optional[typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number]] = None,
            *,
            block_weight:     typ.Optional[typ.Union[NDArray, float]] = None,
            full_weight:      typ.Optional[typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number]] = None,
""")
# check: its docstring's first paragraph (§4) and the three-way body (note §3.8)
doc_check = fence('## 4. The batch', 2)
i = t.index("        '''Check this batch structurally against a model's mode sizes")
j = t.index('\n\n', i)
assert 'A checker: the oracle' in ' '.join(t[i:j].split())
t = t[:i] + doc_check.rstrip('\n') + t[j:]
t = sub(t, """        jets.check_sample(self.kind, self.order, self.sample, shape)
        if self.y is not None:
            jets.check_data(self.kind, self.order, self.sample, self.y, stack_shape)
        if self.full_weight is not None:
            jets._check_of_type_of_z(self.kind, self.order, self.sample, self.full_weight, stack_shape,
                                     'the full weight', size_one=('W', 'C'))
""", """        if self.kind == 'entries':
            packing.check_index(self.sample, shape)
            if self.y is not None:
                packing.check_entries_data(self.y, self.sample, stack_shape)
            if self.full_weight is not None:
                packing.check_entries_full_weight(self.full_weight, self.sample, stack_shape)
        else:
            packing.check_vectors(self.sample, self.order, shape)
            if self.kind == 'probe':
                check_data, check_full_weight = packing.check_probe_data, packing.check_probe_full_weight
            else:
                check_data, check_full_weight = packing.check_apply_data, packing.check_apply_full_weight
            if self.y is not None:
                check_data(self.y, self.sample, self.order, stack_shape)
            if self.full_weight is not None:
                check_full_weight(self.full_weight, self.sample, self.order, stack_shape)
""")
# _w_axes, _W (§5.7 (d)), B0
d_w = fence('**(c) `check`\'s docstring**: §4. **(d) `_w_axes` and `_W`**')
w_axes_doc, W_doc = d_w.split('\n\n')
t = sub(t, """    def _w_axes(self):
        '''(where W starts in the sample, the number of W axes): after the jets (and the packed d), or after the
        mode axis of an index.'''
        m = len(self.order)
        if self.kind == 'entries':
            return 1, np.ndim(self.sample) - 1
""", w_axes_doc.rstrip('\n') + """
        m = len(self.order)
        if self.kind == 'entries':
            if packing._form(self.sample) == 'ragged':
                return 0, len(self._W())
            return 1, np.ndim(self.sample) - 1
""")
t = sub(t, """    def _W(self) -> typ.Tuple[int, ...]:
        '''The sample stack ``W``, read off the sample.'''
        start, n_w = self._w_axes()
        lead = self.sample if self.kind == 'entries' or not isinstance(self.sample, (tuple, list)) \\
            else self.sample[0]
        return tuple(int(n) for n in np.shape(lead)[start:start + n_w])
""", W_doc.rstrip('\n') + """
        form = packing._form(self.sample)
        if form is None:
            raise TypeError('LeastSquaresBatch: the sample is a tuple or a list of d arrays (ragged) or one array '
                            'whose first axis is the mode (packed); got %s' % packing._given(self.sample))
        if self.kind == 'entries' and form == 'ragged':
            members = packing._require_index_members(self.sample, 'LeastSquaresBatch: ')
            return tuple(int(n) for n in np.shape(members[0]))
        start, n_w = self._w_axes()
        lead = self.sample if form == 'packed' else self.sample[0]
        return tuple(int(n) for n in np.shape(lead)[start:start + n_w])
""")
# take (§4, §5.7 (e))
t = sub(t, """        if self.kind == 'entries':
            sample = _flat_gather(self.sample, 1, n_w, indices)
""", """        if self.kind == 'entries' and isinstance(self.sample, (tuple, list)):     # a tuple: numpy's index
            sample = tuple(_flat_gather(member, 0, n_w, indices)
                           for member in packing._require_index_members(self.sample, 'LeastSquaresBatch: '))
        elif self.kind == 'entries':
            sample = _flat_gather(self.sample, 1, n_w, indices)
""")
t = refill(t, 'Traceable, ``b`` static.',
           'Traceable, ``b`` static. A ragged entries index is read by the index reader (each member one array, of '
           'the array module of its leaves), drawn member by member and returned as a tuple (numpy\'s multi-index; a '
           'ragged sample of input jets keeps its container).')
t = sub(t, """        >>> print(dc.replace(batch, block_weight=0.5).take(np.array([0, 3])).block_weight)
        0.5
""", """        >>> print(dc.replace(batch, block_weight=0.5).take(np.array([0, 3])).block_weight)
        0.5

""" + fence('**(e) `take`**'))
F[P] = t

# =============================================================== backend/uniform_fitting.py (§5.8)
P = 't3toolbox/backend/uniform_fitting.py'
t = F[P]
t = sub(t, 'from t3toolbox.backend import fitting as bfit\n',
        'from t3toolbox.backend import fitting as bfit\nfrom t3toolbox.backend import packing\n')
old_block = t[t.index('# PACKED -- no per-matvec'):t.index('# ------', t.index('# PACKED -- no per-matvec'))]
text = ' '.join(l[2:].strip() for l in old_block.strip('\n').split('\n'))
text = sub(text, 'apply/entries data, the block weight + the entries integer index need no packing.',
           'the entries index packed with packing.pack_index (no edge, so no padding); apply/entries data and the '
           'block weight need none.')
t = sub(t, old_block, '\n'.join('# ' + l for l in textwrap.wrap(text, 118, break_long_words=False,
                                                                   break_on_hyphens=False)) + '\n')
t = sub(t, '| index^d\n                                            #   ((d,)+W, int)',
        '| index^d\n                                            #   (ragged len=d, or packed (d,)+W)')
t = sub(t, '| index^d unchanged', '| index^d packed (d,)+W')
t = refill(t, 'The entries ``index`` is never packed. A packed sample is kept as it is.',
           'The entries index is packed with :py:func:`~t3toolbox.backend.packing.pack_index` (it has no edge: ``N`` '
           'does not apply). A packed sample is kept as it is.')
t = sub(t, """    if kind == 'entries':
        return sample
    return ut3_operations.pack_if_ragged(sample, N, len_P=len(order))""", """    if kind == 'entries':
        return packing.pack_index(sample) if isinstance(sample, (tuple, list)) else sample
    return ut3_operations.pack_if_ragged(sample, N, len_P=len(order))""")
t = refill(t, 'The entries ``index``, the data and the full weight of apply and entries (one array, no edge),',
           'The entries index is packed with :py:func:`~t3toolbox.backend.packing.pack_index`, ``(d,) + W`` (it has '
           'no edge, so nothing is padded and ``N`` does not apply). The data and the full weight of apply and '
           'entries (one array, no edge),')
t = sub(t, """    ValueError: pack_batch: y (mode 1) has the mode size 6, where the sample has 5; packed, the widths ...
    \"\"\"""", """    ValueError: pack_batch: y (mode 1) has the mode size 6, where the sample has 5; packed, the widths ...

""" + fence('**(c) `pack_batch`** (`:66-74`)').rstrip('\n') + '\n    """')
t = sub(t, "    if kind == 'entries':                                   # nothing to pad\n",
        "    if kind == 'entries':                                   # nothing to pad: pack_index\n")
F[P] = t

# =============================================================== t3toolbox/fitting.py (§5.12)
P = 't3toolbox/fitting.py'
t = F[P]
t = sub(t, """def _is_packed(batch) -> bool:
    '''Whether a least-squares batch is already packed for the uniform layer (its sample a supercore, not a list).
    Asked only for a uniform point: a ragged point's batch is always checked.'''
    return (isinstance(batch, LeastSquaresBatch) and batch.kind in ('probe', 'apply')
            and not isinstance(batch.sample, (tuple, list)))""",
        fence('### 5.12') + """    return isinstance(batch, LeastSquaresBatch) and not isinstance(batch.sample, (tuple, list))""")
F[P] = t

# =============================================================== t3toolbox/optimizers.py (§5.13, note §3.11)
P = 't3toolbox/optimizers.py'
t = F[P]
t = refill(t, 'An old probe dataset given as one array (the uniform layer took one) is first unpacked to its modes.',
           'An old probe dataset given as one array (the uniform layer took one) is first unpacked to its modes. An '
           'old entries index, ``(d,) + W`` (an array or a nested list; its first axis the mode), is made numpy\'s '
           'multi-index, ``tuple(index)``, before the batch and the one-hot vectors (a tuple given is itself).')
t = sub(t, """        data = _shared_by_the_stack(kind, data, stack_shape)
        block = None""", """        data = _shared_by_the_stack(kind, data, stack_shape)
        if kind == 'entries':
            sample = tuple(sample)                                # the old (d,)+W index: numpy's multi-index
        block = None""")
t = sub(t, "        base, main = 'apply', jets.index_to_one_hot(main, shape)",
        "        base, main = 'apply', jets.index_to_one_hot(tuple(main), shape)")
F[P] = t

# =============================================================== §6: the pages, the README, the example
P = 'docs/getting_started.rst'
F[P] = sub(F[P], fence('## 6. The page and the example', 0), fence('## 6. The page and the example', 1))
P = 'README.md'
F[P] = sub(F[P], fence('**`README.md:74`**', 0), fence('**`README.md:74`**', 1))
P = 'docs/entries_apply_probe.md'
F[P] = sub(F[P], 'index : int array, shape (d,) + W        # index[m] = the (stack W of) indices into mode m',
           'index : d int arrays, each of shape W        # numpy\'s multi-index; index[m] = the indices into mode m')
P = 'docs/glossary.md'                   # the list item's two lines re-filled, its continuation indent kept
t = F[P]
i = t.index('- **entries** (`entries`, `index`).')
j = t.index('\n- **', i)
item = ' '.join(l.strip() for l in t[i:j].split('\n'))
item = sub(item, 'at multi-indices `index` of shape `(d,) + W`',
           'at multi-indices `index`, numpy\'s: `d` integer arrays of one shape `W`, a tuple, which for an '
           'unstacked tensor indexes its dense array the same way (packed `(d,) + W` on the uniform layer)')
F[P] = t[:i] + '\n'.join(textwrap.wrap(item, 120, subsequent_indent='  ', break_long_words=False,
                                         break_on_hyphens=False)) + t[j:]
P = 'examples/fit_hilbert_from_entries_lbfgs.py'
t = F[P]
t = sub(t, '''    """``n`` distinct random multi-indices of ``shape``, as an int array of shape ``(d, n)`` -- the
    ``index`` format ``TuckerTensorTrain.entries`` / ``fitting.LeastSquaresBatch`` expect (mode ``i``'s
    indices in row ``i``)."""
    flat = rng.choice(int(np.prod(shape)), size=n, replace=False)
    return np.array(np.unravel_index(flat, shape))        # (d, n)''',
        '''    """``n`` distinct random multi-indices of ``shape``, in the ``index`` format ``TuckerTensorTrain.entries`` /
    ``fitting.LeastSquaresBatch`` expect: numpy's multi-index, ``d`` arrays of shape ``(n,)``."""
    flat = rng.choice(int(np.prod(shape)), size=n, replace=False)
    return np.unravel_index(flat, shape)                  # d arrays of (n,)''')
t = sub(t, '    index_all = sample_indices(N_TRAIN + N_VAL, SHAPE, rng)        # (d, N_TRAIN+N_VAL)',
        '    index_all = sample_indices(N_TRAIN + N_VAL, SHAPE, rng)        # d arrays of (N_TRAIN+N_VAL,)')
t = sub(t, '    y_clean = A[tuple(index_all)]                                  # (N_TRAIN+N_VAL,)',
        '    y_clean = A[index_all]                                         # (N_TRAIN+N_VAL,)')
t = sub(t, '    idx_tr, idx_va = index_all[:, :N_TRAIN], index_all[:, N_TRAIN:]',
        '    idx_tr = tuple(i[:N_TRAIN] for i in index_all)\n    idx_va = tuple(i[N_TRAIN:] for i in index_all)')
F[P] = t

F.write()
