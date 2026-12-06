"""K7 revision 1 (design B): the shared test helpers made hostile by default, in a scratch tree.
    python -B k7/helpers_hostile.py TREE
Copies proto/_hostile.py to TREE/tests/; edits _fits.uniform, _fits.frontend_batch, _derivative_data._packed (each
gains junk=True) and UniformCase's default junk ('finite' -> 'hostile'). With $K7_HELPER_LOG set, each helper call
appends '<helper>\t<the current test>' there (to count the tests each helper serves)."""
import os
import shutil
import sys

tree = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
shutil.copy(os.path.join(HERE, 'proto', '_hostile.py'), os.path.join(tree, 'tests', '_hostile.py'))
def log(name, indent):
    pad = ' ' * indent
    return (pad + "if os.environ.get('K7_HELPER_LOG'):                          # measurement only\n" + pad
            + "    open(os.environ['K7_HELPER_LOG'], 'a').write('%s\\t%s\\n' % ('" + name
            + "', os.environ.get('PYTEST_CURRENT_TEST', '')))\n")


def edit(path, old, new):
    p = os.path.join(tree, 'tests', path)
    s = open(p).read()
    assert s.count(old) == 1, (path, s.count(old), old[:60])
    open(p, 'w').write(s.replace(old, new))


edit('_fits.py', 'import dataclasses\n', 'import dataclasses\nimport os\n\nimport _hostile\n')
edit('_fits.py', '''        sharing=None,
) -> typ.Tuple[Fit, typ.Tuple]:                      # (the uniform fit, the start's bare supercore pair)
''', '''        sharing=None,
        junk=True,                                   # junk in the padding of the packed batch and the start
) -> typ.Tuple[Fit, typ.Tuple]:                      # (the uniform fit, the start's bare supercore pair)
''')
edit('_fits.py', '''        batch = uf.pack_batch(batch, ux.N)
    return Fit(geom, ragged.oracle, batch, ragged.regularizer), (ux.data[0], ux.data[1])
''', '''        batch = uf.pack_batch(batch, ux.N)
''' + log('uniform', 4) + '''    start = (ux.data[0], ux.data[1])
    if junk:
        start = _hostile.point_pair(ux.data[0], ux.data[1], ux.shape, ux.data[3])
        if isinstance(ragged.batch.sample, (tuple, list)):
            fields = {name: _hostile.packed(getattr(batch, name), ux.shape) for name in ('sample', 'y', 'full_weight')
                      if np.ndim(getattr(batch, name)) >= 2 and not (name == 'sample' and batch.kind == 'entries')
                      and (name == 'sample' or batch.kind == 'probe')}
            batch = dataclasses.replace(batch, **fields)
    return Fit(geom, ragged.oracle, batch, ragged.regularizer), start
''')
edit('_fits.py', '''        x=None,                               # the point it goes to: a UniformTuckerTensorTrain -> packed to its N
''', '''        x=None,                               # the point it goes to: a UniformTuckerTensorTrain -> packed to its N
        junk=True,                            # junk in the packed members' padding
''')
edit('_fits.py', '''    if isinstance(x, ut3.UniformTuckerTensorTrain) and isinstance(batch.sample, (tuple, list)):
        return front.pack(N=x.N)
''', '''    if isinstance(x, ut3.UniformTuckerTensorTrain) and isinstance(batch.sample, (tuple, list)):
''' + log('frontend_batch', 8) + '''        packed = front.pack(N=x.N)
        if not junk:
            return packed
        return dataclasses.replace(packed, **{name: _hostile.packed_vectors(getattr(packed, name))
                                              for name in ('sample', 'y', 'full_weight')
                                              if isinstance(getattr(packed, name), ut3.PackedVectors)})
''')
edit('_derivative_data.py', 'import math\n', 'import math\nimport os\n\nimport _hostile\n')
edit('_derivative_data.py', '''def _packed(value, N, order=()):''', '''def _packed(value, N, order=(), junk=True):''')
edit('_derivative_data.py', '''    if isinstance(value, (tuple, list)):
        return ut3.PackedVectors.pack(value, N=N, order=order)
''', '''    if isinstance(value, (tuple, list)):
''' + log('_packed', 8) + '''        pv = ut3.PackedVectors.pack(value, N=N, order=order)
        return _hostile.packed_vectors(pv) if junk else pv
''')
edit('test_sampling_uniform.py', "W=(3,), seed=0, junk='finite', junk_in=None):",
     "W=(3,), seed=0, junk='hostile', junk_in=None):")
for name in ('test_without_the_directions_and_exit_masks_the_padding_is_not_zero',
             'test_without_the_sample_and_exit_masks_the_padding_is_not_zero'):     # m8: the controls alone keep finite
    p = os.path.join(tree, 'tests', 'test_sampling_uniform.py')                     # junk (the class's setUp does not)
    s = open(p).read()
    old = '    def %s(self):\n' % name
    assert s.count(old) == 1, name
    at = s.index(old)
    body = s.index('"""', s.index('"""', at) + 3) + 4                        # after the docstring's closing line
    s = s[:body] + ('        self.case = UniformCase(self.KIND, (2,), (), True, True, self.ORDER, self.F_IN, '
                    "'_manifold', seed=16,\n                                junk='finite')   # a negative control: "
                    'finite junk (K5 F8)\n') + s[body:]
    open(p, 'w').write(s)
print('design B applied to', tree)
