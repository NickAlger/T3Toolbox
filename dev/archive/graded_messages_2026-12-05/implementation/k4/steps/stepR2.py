"""K4 part R, step R2: where a batch enters, the frontend LocalModel, and the texts of fitting and the optimizers.

- ``prepare_batch`` final (note §3.6, prose §0 E1 to E5, §3): a backend ``LeastSquaresBatch`` (subclasses included) is
  refused (E1), a ragged frontend batch on a uniform point too (E2); the backend and ragged-on-uniform paths and
  ``_is_packed`` go; a batch of a user's own type passes with its ``check`` called; §3's final docstring.
- The frontend batch's class paragraph on the entries: §3's final text in place of part A's interim one.
- ``LocalModel`` (note §3.8): ``batch`` the frontend batch rebuilt from the backend model's; ``residual`` and
  ``jacobian`` a ``PackedVectors`` of the frame's mode sizes for the probe kind on a uniform frame (the engine's
  output, whose padding is zero).
- §4.3's PAIRs (fitting), §4.4's (optimizers; the translation's is R1's), §6's warning, ``adam``'s docstring and the
  backend ``adam``'s sentence.
- ``_frontend_draw`` and ``newton_cg``'s validation batch: the batch's type and form checked before its kind and order
  (note §3.7, D9: a backend batch of another kind is told E1).
- Two short references written with their full path (``~``), so they link (part A handover §8, minor 6).

    python3 -B stepR2.py TREE
"""
import re
import sys

from _edit import Files, PROSE, block, fence, sub, wrap

F = Files(sys.argv[1])
P = 't3toolbox/fitting.py'
O = 't3toolbox/optimizers.py'
BO = 't3toolbox/backend/optimizers.py'


def pair6(target, k=0):
    '''The k-th PAIR block for ``target`` in the prose's §6 (adam).'''
    sec = PROSE[PROSE.index('## 6. `adam` on a manifold geometry'):]
    found = re.findall(r'<!-- PAIR %s -->\n```text\n(.*?)\n```\n' % re.escape(target), sec, re.S)
    return tuple(found[k].split('\n=== NEW\n'))


# ---------------------------------------------------------------- fitting.py
t = F[P]
assert 'def _is_packed(' in t, 'built already'

S3 = '## 3. The frontend `LeastSquaresBatch`: the texts in full'
final_class = fence(S3, 0, after=S3)
i = final_class.index('    Every frontend entry (')
final_par = final_class[i:final_class.index('\n\n', i) + 1]
INTERIM = "**Part A's interim texts**"
interim_par = fence(INTERIM, 0)
interim_pb = fence(INTERIM, 1)
final_pb = fence("`prepare_batch` (private; its docstring replaced):", 0)
assert interim_par.startswith('    Every frontend entry (') and interim_pb.lstrip().startswith("'''The frontend's batch")
final_par = final_par.replace(':py:func:`local_model`', ':py:func:`~t3toolbox.fitting.local_model`')
final_par = '\n'.join('    ' + w for w in wrap(' '.join(l.strip() for l in final_par.split('\n')), 116, True)) + '\n'
t = sub(t, interim_par, final_par, "the class paragraph on the entries (§3's final)")
t = sub(t, """and pack it once with :py:meth:`pack` for a uniform point;
    :py:meth:`unpack` is the way back.""", """and pack it once with
    :py:meth:`~t3toolbox.fitting.LeastSquaresBatch.pack` for a uniform point; :py:meth:`unpack` is the way back.""",
        'the reference to pack, with its full path')

for k in (0, 2, 3, 4, 5, 6):                                    # §4.3's PAIRs (1, the import line, is part A's)
    old, new = block(P, 'PAIR', k)
    t = sub(t, old, new, '§4.3 PAIR %d' % k)

t = sub(t, interim_pb.rstrip('\n'), final_pb.rstrip('\n'), "prepare_batch's docstring (§3's final)")
t = sub(t, """        batch:  typ.Optional[typ.Union[LeastSquaresBatch, object]],   # the frontend batch, the backend's, or a batch
                                                                      #   of a user's own type; None
""", """        batch:  typ.Optional[typ.Union[LeastSquaresBatch, object]],   # the frontend batch, or a batch of a user's
                                                                      #   own type (passed through unread); None
""", "prepare_batch's batch comment (§1)")
t = sub(t, """        check:  bool = True,                 # False: a ragged batch is not checked (a draw's, every step)
""", """        check:  bool = True,                 # False: the batch is not checked (a draw's, every step)
""", "prepare_batch's check comment")
t = sub(t, '''    if batch is None:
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
''', '''    if batch is None:
        return None
    if isinstance(batch, fb.LeastSquaresBatch):                                                 # E1
        raise TypeError("%s: %s is a t3toolbox.backend.fitting.LeastSquaresBatch, the backend's; the frontend takes a "
                        't3toolbox.fitting.LeastSquaresBatch, made with the same arguments (a packed per-mode member '
                        'wrapped with its mode sizes, PackedVectors(array, mode_sizes)), and hands the backend its '
                        '.data' % (who, what))
    if not isinstance(batch, LeastSquaresBatch):     # a user's own type: its arrays unread, its check called
        if check and callable(getattr(batch, 'check', None)):
            batch.check(tuple(x.shape), stack_shape=tuple(x.stack_shape))
        return batch
    uniform = isinstance(x, ut3.UniformTuckerTensorTrain)
    form = batch._form()
    if form == 'packed' and not uniform:                                                        # E5
        raise TypeError('%s: a TuckerTensorTrain takes a ragged batch; %s is packed (for a '
                        'UniformTuckerTensorTrain): batch.unpack() is the ragged batch' % (who, what))
    if form == 'ragged' and uniform:                                                            # E2
        raise TypeError('%s: a UniformTuckerTensorTrain takes a packed batch; %s is ragged: pack it once with '
                        'batch.pack(N=%d)' % (who, what, x.N))
    sizes = batch._mode_sizes() if form == 'packed' else None    # None: an entries index has no edge
    if sizes is not None and sizes[0] != tuple(x.shape):                                        # E3
        raise ValueError('%s: %s has the mode sizes %s, where the point has the shape %s'
                         % (who, what, sizes[0], tuple(x.shape)))
    if sizes is not None and sizes[1] != x.N:                                                   # E4
        raise ValueError('%s: %s is packed to N = %d, where the point is padded to N = %d; pack its ragged '
                         'form with batch.pack(N=%d)' % (who, what, sizes[1], x.N, x.N))
    if check:                                        # structural, before any work; a packed batch on its members
        batch.check(tuple(x.shape), stack_shape=tuple(x.stack_shape))   # unpacked with its mode sizes
    return batch.data
''', 'prepare_batch: E1, E2; the backend and ragged-on-uniform paths removed')
t = sub(t, """def _is_packed(batch) -> bool:
    '''Whether a least-squares batch is already packed for the uniform layer: its sample one array, not a tuple or a
    list (the input jets of probe and apply, or the index of entries). Asked only for a uniform point: a ragged point's
    batch is always checked.'''
    return isinstance(batch, fb.LeastSquaresBatch) and not isinstance(batch.sample, (tuple, list))


""", '', '_is_packed deleted')

t = sub(t, """        it.'''
        return self.backend.batch
""", """        it.'''
        b = self.backend.batch
        if not isinstance(b, fb.LeastSquaresBatch):
            return b
        return LeastSquaresBatch._from_data(b, tuple(self.frame.shape) if _is_uniform_frame(self.frame) else None)
""", 'LocalModel.batch: the frontend batch')
t = sub(t, """                                                 #   frame's mode sizes, its padding zero; else as the backend gives it
        return self.backend.residual
""", """                                                 #   frame's mode sizes, its padding zero; else as the backend gives it
        return self._per_mode(self.backend.residual)
""", 'LocalModel.residual')
t = sub(t, """        return self.backend.jacobian(self._coordinates(p))
""", """        return self._per_mode(self.backend.jacobian(self._coordinates(p)))
""", 'LocalModel.jacobian')
t = sub(t, """    def _tangent(self, raw):                     # raw backend coordinates -> a tangent at frame
""", """    def _per_mode(self, value):                  # a probe-type value on a uniform frame -> a PackedVectors
        b = self.backend.batch
        if not (_is_uniform_frame(self.frame) and isinstance(b, fb.LeastSquaresBatch) and b.kind == 'probe'
                and is_ndarray(value)):
            return value
        return ut3.PackedVectors(value, tuple(self.frame.shape))   # the engine's output: its padding zero

    def _tangent(self, raw):                     # raw backend coordinates -> a tangent at frame
""", 'LocalModel._per_mode')
F[P] = t

# ---------------------------------------------------------------- optimizers.py
t = F[O]
for k in range(8):                                              # §4.4's PAIRs; the 9th (the translation's) is R1's
    old, new = block(O, 'PAIR', k)
    t = sub(t, old, new, '§4.4 PAIR %d' % k)
for k in (0, 1):                                                # §6: the warning, adam's docstring
    old, new = pair6(O, k)
    t = sub(t, old, new, '§6 PAIR %d' % k)
t = sub(t, """        drawn = draw(rng)
        _same_kind_and_order(batch, drawn, 'the batch a draw returned')
        return _fitting.prepare_batch(drawn, x0, who, 'the batch a draw returned', check=False)
""", """        drawn = draw(rng)
        handed = _fitting.prepare_batch(drawn, x0, who, 'the batch a draw returned', check=False)   # the type first
        _same_kind_and_order(batch, drawn, 'the batch a draw returned')                             # then the kind
        return handed
""", "_frontend_draw: the type before the kind (note §3.7, D9)")
t = sub(t, """        _same_kind_and_order(batch, val_batch, 'newton_cg: the validation batch')
        _fitting._require_layer(geometry, x0)
        val_batch = _fitting.prepare_batch(val_batch, x0, 'newton_cg', 'the validation batch')
""", """        _fitting._require_layer(geometry, x0)
        handed = _fitting.prepare_batch(val_batch, x0, 'newton_cg', 'the validation batch')     # the type first
        _same_kind_and_order(batch, val_batch, 'newton_cg: the validation batch')               # then the kind
        val_batch = handed
""", "the validation batch: the type before the kind (D9)")
F[O] = t

old, new = pair6(BO)                                            # §6: the backend adam's sentence
F[BO] = sub(F[BO], old, new, "§6: the backend adam")
F.write()
