#!/usr/bin/env python3
"""K3's measuring prototype: the central change of K3, made in a scratch copy, so that the suite run on it records
what breaks (the design note's §2). NOT the build: no texts, crude messages, one shortcut (the engine stacks a ragged
index into one array internally, as today, after refusing a single array).

    python3 proto_edit.py TREE        # TREE: a `git archive 569baaa6 t3toolbox tests examples pyproject.toml` copy

What it changes (each an exact replacement, asserted):
  1. the engine's ragged path: a single array where a sequence is due (the sample, the index, a probe y / full
     weight) is a TypeError; W and d of a ragged index read off its members (works under jit)
  2. index_to_one_hot, dense_entries, the dense reference's index, t3_entries_ambient_transpose: the index a tuple
  3. the ragged frontend (TuckerTensorTrain, T3Tangent): no _as_index; packing.check_index / check_vectors
  4. the uniform frontend's _check_sample: onto packing's checkers (the index still an array there, until K4)
  5. the batch: check from packing's checkers (three-way); _w_axes, _W, take on a tuple index; pack_batch packs it
  6. t3toolbox/fitting._is_packed: an entries batch with one array is packed
  7. the translation: tuple(index)
  8. every t3_*/tv_* of probing, apply, entries (but the ambient transposes and dense_*) refuses a uniform object
  9. the oracle's own sums on a ragged frame: a probe y / full weight given as one array refused
"""
import os
import re
import sys

T = os.path.abspath(sys.argv[1])


def sub(rel, old, new, count=1):
    path = os.path.join(T, rel)
    s = open(path).read()
    n = s.count(old)
    if n != count:
        raise SystemExit('%s: %r found %d times, expected %d' % (rel, old[:70], n, count))
    open(path, 'w').write(s.replace(old, new))


def resub(rel, pattern, repl, count):
    path = os.path.join(T, rel)
    s = open(path).read()
    s2, n = re.subn(pattern, repl, s)
    if n != count:
        raise SystemExit('%s: /%s/ matched %d times, expected %d' % (rel, pattern, n, count))
    open(path, 'w').write(s2)


SV = 't3toolbox/backend/sampling_variables.py'
# 1. the engine
sub(SV, "import t3toolbox.backend.ut3_operations as ut3_operations\n",
    "import t3toolbox.backend.ut3_operations as ut3_operations\nimport t3toolbox.backend.packing as packing\n")
sub(SV, """    if kind == 'entries':                               # the index's length d: what the engine reads the sample by
        d = len(frame[0])
        if np.ndim(sample) < 1 or np.shape(sample)[0] != d:""",
    """    if not uniform:                                     # K3 PROTO: the ragged layer takes sequences only
        if packing._form(sample) != 'ragged':
            raise TypeError('PROTO sampling_variables: on a ragged frame the %s is a tuple or a list of d arrays; '
                            'got one array (pass tuple(index) / unpack_vectors)' % ('index' if kind == 'entries'
                                                                                 else 'sample'))
        for given in (y, full_weight):
            if kind == 'probe' and given is not None and packing._form(given) != 'ragged':
                raise TypeError('PROTO sampling_variables: on a ragged frame a probe y or full weight is a tuple '
                                'or a list of d arrays; got one array (unpack_vectors)')
    if kind == 'entries':                               # the index's length d: what the engine reads the sample by
        d = len(frame[0])
        if (len(sample) != d) if not uniform else (np.ndim(sample) < 1 or np.shape(sample)[0] != d):""")
sub(SV, """    if kind == 'entries':                               # the grid points, (d,) + W: no jets
        F_in, W = ((),) * len(D), tuple(np.shape(sample)[1:])""",
    """    if kind == 'entries':                               # the grid points, (d,) + W: no jets
        F_in, W = ((),) * len(D), (tuple(np.shape(sample[0])) if isinstance(sample, (tuple, list))
                                   else tuple(np.shape(sample)[1:]))""")
sub(SV, "    values.update({name: xnp.asarray(inputs[name]) for name in (read & set(inputs)) & _INTEGER_ARGUMENTS})",
    "    values.update({name: (xnp.stack([xnp.asarray(a) for a in inputs[name]]) if isinstance(inputs[name], "
    "(tuple, list)) else xnp.asarray(inputs[name])) for name in (read & set(inputs)) & _INTEGER_ARGUMENTS})")

# 2. the one-hot, the dense functions, the ambient transpose
J = 't3toolbox/backend/jets.py'
sub(J, """    use_jax = tree_contains_jax(index)
    xnp, _, _ = get_backend(True, use_jax)
    if not is_ndarray(index):
        index = np.asarray(index)
    if not np.issubdtype(index.dtype, np.integer):""",
    """    if not isinstance(index, (tuple, list)):
        raise TypeError('PROTO index_to_one_hot: the index is a tuple or a list of d integer arrays; pass tuple(index)')
    use_jax = tree_contains_jax(index)
    xnp, _, _ = get_backend(True, use_jax)
    index = [m if is_ndarray(m) else np.asarray(m) for m in index]
    if len(set(tuple(m.shape) for m in index)) > 1:
        raise ValueError('PROTO index_to_one_hot: one W')
    index = xnp.stack(index) if index else np.zeros((0,), int)
    if not np.issubdtype(index.dtype, np.integer):""")
ST = 't3toolbox/backend/sampling_steps.py'
sub(ST, "    vectors = jets.index_to_one_hot(index, [np.shape(B)[-1] for B in D])",
    "    vectors = jets.index_to_one_hot(tuple(index[i] for i in range(np.shape(index)[0])),\n"
    "                                    [np.shape(B)[-1] for B in D])")
E = 't3toolbox/backend/entries.py'
sub(E, """    use_jax = tree_contains_jax((c, index))
    xnp, _, _ = get_backend(False, use_jax)
    index = xnp.array(index)""",
    """    if not isinstance(index, (tuple, list)):
        raise TypeError('PROTO t3_entries_ambient_transpose: the index is a tuple; pass tuple(index)')
    use_jax = tree_contains_jax((c, index))
    xnp, _, _ = get_backend(False, use_jax)
    index = [xnp.asarray(m) for m in index]""")
sub(E, """    T = xnp.asarray(T)
    index = xnp.asarray(index)
    d = index.shape[0]""",
    """    if not isinstance(index, (tuple, list)):
        raise TypeError('PROTO dense_entries: the index is a tuple; pass tuple(index)')
    T = xnp.asarray(T)
    index = xnp.stack([xnp.asarray(m) for m in index])
    d = index.shape[0]""")
SD = 't3toolbox/backend/sampling_definitions.py'
sub(SD, """        index = xnp.asarray(sample)
        ww = [xnp.eye""",
    """        if not isinstance(sample, (tuple, list)):
            raise TypeError('PROTO the dense reference: the index is a tuple; pass tuple(index)')
        index = [xnp.asarray(m) for m in sample]
        ww = [xnp.eye""")

# 3. the ragged frontend
for rel, pre in (('t3toolbox/tucker_tensor_train.py', ''), ('t3toolbox/manifold.py', 't3.')):
    sub(rel, "import t3toolbox.backend.jets as jets\n",
        "import t3toolbox.backend.jets as jets\nimport t3toolbox.backend.packing as packing\n")
    resub(rel, r"\n        index = %s_as_index\(index\)" % re.escape(pre), '', 5 if not pre else 2)
    resub(rel, r"jets\.check_sample\('entries', \(\), index, ", 'packing.check_index(index, ', 5 if not pre else 2)
    resub(rel, r"jets\.check_sample\('(probe|apply)', (order|\(\)), ww, ", r'packing.check_vectors(ww, \2, ',
          10 if not pre else 4)

# 4. the uniform frontend's _check_sample (its index is still an array, until K4)
U = 't3toolbox/uniform_tucker_tensor_train.py'
sub(U, """    if kind == 'entries' or not ut3_operations.is_packed(sample):
        jets.check_sample(kind, order, sample, shape)""",
    """    import t3toolbox.backend.packing as packing
    if kind == 'entries':
        packing.check_index(tuple(sample[i] for i in range(np.shape(sample)[0])), shape)
    elif not ut3_operations.is_packed(sample):
        packing.check_vectors(sample, order, shape)""")

# 5. the batch
F = 't3toolbox/backend/fitting.py'
sub(F, """        jets.check_sample(self.kind, self.order, self.sample, shape)
        if self.y is not None:
            jets.check_data(self.kind, self.order, self.sample, self.y, stack_shape)
        if self.full_weight is not None:
            jets._check_of_type_of_z(self.kind, self.order, self.sample, self.full_weight, stack_shape,
                                     'the full weight', size_one=('W', 'C'))""",
    """        if self.kind == 'entries':
            packing.check_index(self.sample, shape)
            if self.y is not None:
                packing.check_entries_data(self.y, self.sample, stack_shape)
            if self.full_weight is not None:
                packing.check_entries_full_weight(self.full_weight, self.sample, stack_shape)
        else:
            packing.check_vectors(self.sample, self.order, shape)
            data, full = ((packing.check_probe_data, packing.check_probe_full_weight) if self.kind == 'probe' else
                          (packing.check_apply_data, packing.check_apply_full_weight))
            if self.y is not None:
                data(self.y, self.sample, self.order, stack_shape)
            if self.full_weight is not None:
                full(self.full_weight, self.sample, self.order, stack_shape)""")
sub(F, """        if self.kind == 'entries':
            return 1, np.ndim(self.sample) - 1
        if isinstance""",
    """        if self.kind == 'entries':
            if isinstance(self.sample, (tuple, list)):
                return 0, np.ndim(self.sample[0])
            return 1, np.ndim(self.sample) - 1
        if isinstance""")
sub(F, """        lead = self.sample if self.kind == 'entries' or not isinstance(self.sample, (tuple, list)) \\
            else self.sample[0]""",
    """        lead = self.sample if not isinstance(self.sample, (tuple, list)) else self.sample[0]""")
sub(F, """        if self.kind == 'entries':
            sample = _flat_gather(self.sample, 1, n_w, indices)""",
    """        if self.kind == 'entries' and isinstance(self.sample, (tuple, list)):
            sample = tuple(_flat_gather(np.asarray(a) if not is_ndarray(a) else a, 0, n_w, indices)
                           for a in self.sample)
        elif self.kind == 'entries':
            sample = _flat_gather(self.sample, 1, n_w, indices)""")
UF = 't3toolbox/backend/uniform_fitting.py'
sub(UF, """    if kind == 'entries':                                   # nothing to pad
        return dc.replace(batch, sample=pack_sample(kind, order, batch.sample, N))""",
    """    if kind == 'entries':                                   # nothing to pad
        import t3toolbox.backend.packing as packing
        sample = packing.pack_index(batch.sample) if isinstance(batch.sample, (tuple, list)) else batch.sample
        return dc.replace(batch, sample=sample)""")
# 9. the oracle's own sums on a ragged frame
sub(F, """    if layout == 'ragged':                                  # mode by mode, a mode-leading array included
        for value""",
    """    if layout == 'ragged':                                  # mode by mode, a mode-leading array included
        for value in (y, full):
            if value is not None and not isinstance(value, (tuple, list)):
                raise TypeError('PROTO oracle sums: on a ragged frame a probe y or full weight is a tuple')
        for value""")

# 6. _is_packed
sub('t3toolbox/fitting.py', "batch.kind in ('probe', 'apply')", "batch.kind in ('probe', 'apply', 'entries')")

# 7. the translation
O = 't3toolbox/optimizers.py'
sub(O, "        base, main = 'apply', jets.index_to_one_hot(main, shape)",
    "        base, main = 'apply', jets.index_to_one_hot(tuple(main), shape)")
sub(O, """        if kind == 'probe' and not isinstance(data, (tuple, list)):
            data = ut3_operations.unpack_vectors(data, shape)     # an old packed dataset, to its modes""",
    """        if kind == 'probe' and not isinstance(data, (tuple, list)):
            data = ut3_operations.unpack_vectors(data, shape)     # an old packed dataset, to its modes
        if kind == 'entries':
            sample = tuple(sample)""")

# 8. the ragged sampling functions refuse a uniform object
GUARD = '''

def _k3_proto_guard(module):
    import functools
    import t3toolbox.backend.sampling_variables as _sv
    for _name in list(module.__all__):
        if 'ambient' in _name or _name.startswith('dense_'):
            continue
        _f = getattr(module, _name)
        _pos = 0
        def _wrap(f=_f, name=_name):
            @functools.wraps(f)
            def g(*args, **kwargs):
                if _sv.frame_form(args[0])[0] != 'ragged':
                    raise TypeError('PROTO %s: a ragged function; got a uniform object (call u%s)' % (name, name))
                return f(*args, **kwargs)
            return g
        setattr(module, _name, _wrap())


_k3_proto_guard(__import__(__name__, fromlist=['_']))
'''
for rel in ('t3toolbox/backend/probing.py', 't3toolbox/backend/apply.py', 't3toolbox/backend/entries.py'):
    with open(os.path.join(T, rel), 'a') as fh:
        fh.write(GUARD)
print('proto: all edits applied to', T)
