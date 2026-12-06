"""K4 part A, step A5: the fixes after part A's build review (``../K4_partA_REVIEW_r1.md``, the orchestrator's rulings).

- Finding 1 and minor 3: the rebuild rule narrowed (an object is built unchecked only when every leaf is one of jax's
  placeholders: a bare ``object()``, or jax's ``PytreeLeaf`` read by its name and module), and the helper moved from
  ``uniform_tucker_tensor_train.py`` to ``backend/common.py``; both unflattens call ``common._rebuilt`` (prose §2,
  "After part A's build review", its three fences).
- Minor 8: ``_require_packed`` names the order in its fix only when it is a tuple (an integer order no longer crashes
  the message; the engine's reader refuses it).
- Minor 4: ``prepare_batch``'s signature in blank-line groups of similar types (prose §1 says the same of the final
  one); ``_require_packed``'s and ``_accept_packed``'s continuation ``#`` under the comment it continues.
- Finding 2 and the rule's rows: tests in ``tests/test_packed_frontend.py``.

    python3 -B stepA5.py TREE
"""
import sys

from _edit import Files, fence, sub

F = Files(sys.argv[1])
U = 't3toolbox/uniform_tucker_tensor_train.py'
C = 't3toolbox/backend/common.py'
P = 't3toolbox/fitting.py'
T = 'tests/test_packed_frontend.py'
assert '_rebuilt' not in F[C], 'built already'

S2 = '## 2. `PackedVectors`: the texts in full'
old_registration = fence(S2, 4, after=S2)                # as stepA2.py built them
old_rebuilt = fence(S2, 5, after=S2)
A5 = "**After part A's build review (`k4/steps/stepA5.py`"
registration, rebuilt, batch_tail = (fence(A5, k) for k in range(3))
assert old_rebuilt.startswith('def _rebuilt(\n') and rebuilt.startswith('def _rebuilt(\n'), (old_rebuilt[:30], rebuilt[:30])
assert 'common._rebuilt(PackedVectors' in registration and 'common._rebuilt(LeastSquaresBatch' in batch_tail

# ---------------------------------------------------------------- uniform_tucker_tensor_train.py
t = F[U]
t = sub(t, old_rebuilt + '\n\n', '', 'the helper, moved')
t = sub(t, old_registration, registration, 'the PackedVectors registration')
t = sub(t, '''
                                                                           #   a PackedVectors
''', '''
                                                                            #   a PackedVectors
''', "_require_packed's continuation")
t = sub(t, '''
                                                                           #   packed form the method also takes
''', '''
                                                                            #   packed form the method also takes
''', "_accept_packed's continuation")
t = sub(t, "        jets = ', order=%r' % (tuple(order),) if order else ''\n",
        "        jets = ', order=%r' % (order,) if isinstance(order, tuple) and order else ''   # another order: its reader's\n",
        "_require_packed's order")
assert '_rebuilt(' not in t.replace('common._rebuilt(', ''), 'a call left'
F[U] = t

# ---------------------------------------------------------------- backend/common.py: the helper, after ExplicitEquality
c = F[C]
c = sub(c, '    __hash__ = None\n\n\nclass ValueHashedMasks:\n',
        '    __hash__ = None\n\n\n' + rebuilt + '\n\nclass ValueHashedMasks:\n', 'the helper')
F[C] = c

# ---------------------------------------------------------------- fitting.py
p = F[P]
p = sub(p, 'import t3toolbox.backend.ufv_conversions as ufv_conversions\n',
        'import t3toolbox.backend.ufv_conversions as ufv_conversions\nimport t3toolbox.backend.common as common\n',
        'the import')
p = sub(p, '''    # Rebuilt through ut3._rebuilt: checked, unless jax's leaves are placeholders.
    jax.tree_util.register_pytree_node(
        LeastSquaresBatch,
        lambda b: (tuple(getattr(b, name) for name in _BATCH_FIELDS), (b.kind, b.order)),
        lambda aux, children: ut3._rebuilt(LeastSquaresBatch, jax.tree_util.tree_leaves(children),
                                           dict(zip(('kind', 'order') + _BATCH_FIELDS, aux + tuple(children)))))
''', batch_tail, 'the batch registration')
p = sub(p, '''                                                                      #   of a user's own type; None
        x:      typ.Union[t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain],   # its shape; uniform: its width N
        who:    str, ''', '''                                                                      #   of a user's own type; None

        x:      typ.Union[t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain],   # its shape; uniform: its width N

        who:    str, ''', "prepare_batch's groups")
F[P] = p

# ---------------------------------------------------------------- the tests
s = F[T]
s = sub(s, '''        both classes' ``vmap`` runs, what comes out is a checked object of real arrays, and a real rebuild of a wrong
        shape is still refused.\'\'\'
''', '''        both classes' ``vmap`` runs, what comes out is a checked object of real arrays, and a real rebuild of a wrong
        shape is still refused, as is a ``tree_map`` to anything that is not one of jax's placeholders.\'\'\'
''', "the vmap test's docstring")
s = sub(s, '''                with self.assertRaisesRegex(ValueError, 'PackedVectors: mode size 0 is 4, outside'):
                    jax.tree_util.tree_map(lambda a: a[..., :2], objects)
''', '''                with self.assertRaisesRegex(ValueError, 'PackedVectors: mode size 0 is 4, outside'):
                    jax.tree_util.tree_map(lambda a: a[..., :2], objects)
            for rebuild, to in (('shapes', lambda a: a.shape), ('a list', lambda a: [1, 2]), ('None', lambda a: None)):
                with self.subTest(case=label, rebuild=rebuild):                  # not a placeholder: checked
                    with self.assertRaisesRegex(TypeError, 'PackedVectors: array is one array'):
                        jax.tree_util.tree_map(to, objects)
''', "the vmap test's rows")
s = sub(s, '''        with self.assertRaisesRegex(TypeError, 'PackedVectors: array is one array'):  # the per-leaf in_axes form
            PackedVectors(1, (4, 5, 6))
''', '''        with self.assertRaisesRegex(TypeError, 'PackedVectors: array is one array'):  # the per-leaf in_axes form
            PackedVectors(1, (4, 5, 6))

    @unittest.skipUnless(jax_available, 'jax')
    def test_an_in_axes_that_does_not_match_meets_jax_s_own_error(self):
        \'\'\'Current jax words the error from the object rebuilt with its own placeholder, ``PytreeLeaf``, which
        the rebuild lets through unchecked: the user reads jax's message, not the library's.\'\'\'
        import jax
        placeholder = []                                # what this jax rebuilds a tree from to word a bad in_axes
        Spy = type('Spy', (), {})
        jax.tree_util.register_pytree_node(Spy, lambda o: ((0.0,), None),
                                           lambda aux, leaves: placeholder.append(type(leaves[0]).__name__) or Spy())
        with self.assertRaises(ValueError):
            jax.vmap(lambda o: 0.0, in_axes=([0],))(Spy())
        if 'PytreeLeaf' not in placeholder:             # older jax (0.4.30) rebuilds from object() and formats it
            self.skipTest('this jax words a bad in_axes from object(), not from its PytreeLeaf')
        p = PackedVectors.pack(self.y)
        batch = fitting.LeastSquaresBatch('probe', (), self.y, [2.0 * v for v in self.y]).pack()
        for label, objects in (('PackedVectors', p), ('batch', batch)):
            with self.subTest(case=label):
                with self.assertRaisesRegex(ValueError, 'specification must be a tree prefix of the corresponding'):
                    jax.vmap(lambda o: o, in_axes=([0],))(objects)
''', "the in_axes test")
s = sub(s, '''                ('E5', TypeError, 'local_model: a TuckerTensorTrain takes a ragged batch; the batch is packed',
                 lambda: fitting.local_model(t3m.MANIFOLD, oracle, p, self.x))]
''', '''                ('E5', TypeError, 'local_model: a TuckerTensorTrain takes a ragged batch; the batch is packed',
                 lambda: fitting.local_model(t3m.MANIFOLD, oracle, p, self.x)),
                ('checked at entry', ValueError,                                 # the batch's check, not the engine's
                 r'the data y of the probe kind \\(mode 0\\) has shape \\(9, 4\\); it is of the type of z',
                 lambda: fitting.local_model(ut3m.UNIFORM_MANIFOLD, oracle,
                                             dc.replace(self.batch, y=[a[:9] for a in self.y]).pack(), ux))]
''', 'the row at entry')
F[T] = s

F.write()
