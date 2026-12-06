"""K4 part A's mutation pass (note §5.3, the rows on part A's code, plus part A's own branches): each mutant applied
to a scratch copy of t3toolbox/ and tests/ (the replacement asserted exactly once), the named tests run with
``python -B -m pytest -v``; a mutant is killed when the run has a FAILED or SUBFAILED line. The copy unmutated is run
first and must be green.

    python3 mutants_A.py REPO SCRATCH PYTHON [ID ...]
"""
import pathlib
import re
import shutil
import subprocess
import sys

UT = 't3toolbox/uniform_tucker_tensor_train.py'
UM = 't3toolbox/uniform_manifold.py'
FI = 't3toolbox/fitting.py'
CO = 't3toolbox/backend/common.py'
T = 'tests/test_packed_frontend.py::'
PV, EV, BA = T + 'TestPackedVectors::', T + 'TestEveryUniformMethod::', T + 'TestTheFrontendBatch::'

MUTANTS = [
    # note §5.3
    ('U4', UT, '    if value.mode_sizes != tuple(shape):\n', '    if False:\n', [EV + 'test_mode_sizes_and_width_compared']),
    ('U5', UT, '    if value.N != N:\n', '    if False:\n', [EV + 'test_mode_sizes_and_width_compared']),
    ('wrap-none', UT, '        return PackedVectors(z, self.shape) if packed else z\n',
     '        return PackedVectors(z, None) if packed else z\n', [EV + 'test_ut3_methods'], 1),
    ('wrap-wrong', UT, '        return PackedVectors(z, self.shape) if packed else z\n',
     '        return PackedVectors(z, tuple(self.shape)[:-1] + (self.shape[-1] - 1,)) if packed else z\n',
     [EV + 'test_ut3_methods'], 1),
    ('wrap-wrong-tangent', UM, '        return ut3.PackedVectors(z, self.shape) if packed else z\n',
     '        return ut3.PackedVectors(z, tuple(self.shape)[:-1] + (self.shape[-1] - 1,)) if packed else z\n',
     [EV + 'test_ut3tangent_methods']),
    ('pack-widths-N', UT, '        return cls(array, tuple(int(np.shape(v)[-1]) for v in vectors))\n',
     '        return cls(array, tuple(int(array.shape[-1]) for v in vectors))\n', [PV + 'test_pack_against_hand_padding']),
    ('validate-range', UT, '            if not 0 <= n <= N:\n', '            if False:\n', [PV + 'test_the_refusals']),
    ('B5', FI, '            if value.mode_sizes != ref.mode_sizes:\n', '            if False:\n', [BA + 'test_the_refusals']),
    ('E3', FI, '            if sizes is not None and sizes[0] != tuple(x.shape):', '            if False:',
     [BA + 'test_where_it_enters_packed']),
    ('take-no-sizes', FI, 'return LeastSquaresBatch._from_data(self.data.take(indices), None if sizes is None else sizes[0])',
     'return LeastSquaresBatch._from_data(self.data.take(indices), None)',
     [BA + 'test_take_n_measurements_and_data_metric']),
    ('B10', FI, "ut3._require_packed(r, 'r', who, 'the batch', sizes, N)", "ut3._accept_packed(r, 'r', who, 'the batch', "
     "sizes, N) if not isinstance(r, ut3.PackedVectors) else r.array", [BA + 'test_the_refusals']),
    ('check-skip-unpacked', FI, '        return self.unpack().data.check(shape, stack_shape)', '        return None',
     [BA + 'test_check_gives_one_verdict_for_a_batch_and_its_packed_form']),
    ('aux-identity', UT, '        lambda v: ((v.array,), v.mode_sizes),\n        lambda aux, children: common._rebuilt(PackedVectors, children, dict(array=children[0], mode_sizes=aux)),\n',
     '        lambda v: ((v.array,), (v.mode_sizes, id(v))),\n        lambda aux, children: common._rebuilt(PackedVectors, children, dict(array=children[0], mode_sizes=aux[0])),\n',
     [PV + 'test_jax']),
    ('sizes-a-child', UT, '        lambda v: ((v.array,), v.mode_sizes),\n        lambda aux, children: common._rebuilt(PackedVectors, children, dict(array=children[0], mode_sizes=aux)),\n',
     '        lambda v: ((v.array, v.mode_sizes), None),\n        lambda aux, children: common._rebuilt(PackedVectors, children[:1], dict(array=children[0], mode_sizes=children[1])),\n',
     [PV + 'test_jax', EV + 'test_mode_sizes_and_width_compared']),
    ('batch-aux-identity', FI, "(b.kind, b.order)),\n        lambda aux, children: common._rebuilt(LeastSquaresBatch, jax.tree_util.tree_leaves(children),\n                                              dict(zip(('kind', 'order') + _BATCH_FIELDS, aux + tuple(children)))))",
     "(b.kind, b.order, id(b))),\n        lambda aux, children: common._rebuilt(LeastSquaresBatch, jax.tree_util.tree_leaves(children),\n                                              dict(zip(('kind', 'order') + _BATCH_FIELDS, aux[:2] + tuple(children)))))",
     [BA + 'test_pytree']),
    # part A's own branches
    ('accept-unchecked', UT, '        return _require_packed(value, name, who, noun, shape, N, order)\n',
     '        return value.array\n', [EV + 'test_mode_sizes_and_width_compared']),
    ('allclose-reads-padding', UT, '        a = xnp.where(real, self.array[..., :width], xnp.zeros((), dtype=self.array.dtype))\n',
     '        a = self.array[..., :width]\n', [PV + 'test_allclose_is_the_norm_test_on_the_real_slots']),
    ('allclose-reads-padding-other', UT,
     '        b = xnp.where(real, other.array[..., :width], xnp.zeros((), dtype=other.array.dtype))\n',
     '        b = other.array[..., :width]\n', [PV + 'test_allclose_is_the_norm_test_on_the_real_slots']),
    ('U6', UT, '            if scales.ndim != 2:\n', '            if False:\n', [EV + 'test_mode_sizes_and_width_compared']),
    ('metric-padding', FI, '            m = xnp.where(ut3._real_slots(sizes, N, m.ndim), m, xnp.zeros((), dtype=m.dtype))',
     '            pass', [BA + 'test_take_n_measurements_and_data_metric']),
    ('pack-N-default', FI, '        if N is None and ragged:', '        if False:',
     [BA + 'test_jets_of_sizes_differing_by_mode_and_y_only']),
    ('B6', FI, '            if value.N != ref.N:\n', '            if False:\n', [BA + 'test_the_refusals']),
    ('E4', FI, '            if sizes is not None and sizes[1] != x.N:', '            if False:',
     [BA + 'test_where_it_enters_packed']),
    ('E5', FI, "        if form == 'packed' and not uniform:", '        if False:', [BA + 'test_where_it_enters_packed']),
    ('B11', FI, '        if isinstance(r, ut3.PackedVectors):  ', '        if False:  ', [BA + 'test_the_refusals']),
    ('B12', FI, '        if sizes is not None and sizes[0] != tuple(shape):', '        if False:',
     [BA + 'test_check_gives_one_verdict_for_a_batch_and_its_packed_form']),
    ('B0-who', FI, '        kind, order = fb._read_kind_and_order(kind, order, _WHO)',
     "        kind, order = fb._read_kind_and_order(kind, order, 'LeastSquaresBatch')", [BA + 'test_the_refusals']),
    ('pack-sizes-from-N', FI, '        sizes = tuple(int(np.shape(a)[-1]) for a in ragged[0]) if ragged else None',
     '        sizes = tuple(N or 6 for a in ragged[0]) if ragged else None',
     [BA + 'test_pack_against_hand_packing_and_unpack_round_trips']),
    # after the review (stepA5.py): the rule in backend/common.py; the check at entry
    ('rebuilt-never-checks', CO, '    if leaves and all(type(leaf) is object', '    if True or all(type(leaf) is object',
     [PV + 'test_vmap_reads_the_structure_and_a_real_rebuild_is_checked']),
    ('rebuilt-broad', CO, '    if leaves and all(type(leaf) is object',          # the rule as part A first built it
     "    if not all(leaf is None or isinstance(leaf, (int, float, complex)) or all(hasattr(leaf, a) for a in ('shape', "
     "'ndim', 'dtype')) for leaf in leaves) or all(type(leaf) is object",
     [PV + 'test_vmap_reads_the_structure_and_a_real_rebuild_is_checked']),
    ('rebuilt-no-pytreeleaf', CO, "type(leaf) is object or (type(leaf).__name__ == 'PytreeLeaf'",
     "type(leaf) is object or (type(leaf).__name__ == 'not PytreeLeaf'",
     [PV + 'test_an_in_axes_that_does_not_match_meets_jax_s_own_error']),
    ('E-checked-at-entry', FI, '            if check:\n                batch.check(tuple(x.shape), stack_shape=tuple(x.stack_shape))\n',
     '', [BA + 'test_where_it_enters_packed']),
    ('unpack-index', FI, '                return packing.unpack_index(value)\n', '                return value\n',
     [BA + 'test_entries_index']),
]


def run(tree, py, tests):
    out = subprocess.run([py, '-B', '-m', 'pytest', '-v', '-p', 'no:cacheprovider', *tests], cwd=tree,
                         env={'PYTHONPATH': str(tree), 'PATH': '/usr/bin:/bin'}, capture_output=True, text=True,
                         timeout=1200).stdout
    failed = len(re.findall(r'FAILED', out))                     # node and subtest failures, and the summary's
    sub = len(re.findall(r'SUBFAILED', out))
    passed = re.findall(r'^=+ (.*) in [\d.]+s', out, re.M)
    return failed, sub, (passed[-1] if passed else out[-400:])


def main():
    repo, scratch, py = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
    only = set(sys.argv[4:])
    tree = scratch / 'mut'

    def fresh():
        shutil.rmtree(tree, ignore_errors=True)
        for d in ('t3toolbox', 'tests'):
            shutil.copytree(repo / d, tree / d, ignore=shutil.ignore_patterns('__pycache__', '.claude'))
        shutil.copy(repo / 'pyproject.toml', tree / 'pyproject.toml')
    fresh()
    tests = sorted({t for m in MUTANTS for t in m[4]})
    if not only:
        print('BASELINE', run(tree, py, tests), flush=True)
    for m in MUTANTS:
        mid, rel, old, new, named = m[:5]
        if only and mid not in only:
            continue
        fresh()
        p = tree / rel
        t = p.read_text()
        count = m[5] if len(m) > 5 else t.count(old)
        assert t.count(old) >= 1, (mid, 'not found')
        if len(m) <= 5:
            assert t.count(old) == 1, (mid, t.count(old))
        p.write_text(t.replace(old, new, count))
        failed, sub, summary = run(tree, py, named)
        print('%-22s %s  failed-lines=%d subfailed=%d  %s  [%s]' % (mid, 'KILLED' if failed else 'SURVIVED', failed, sub,
                                                                  summary, ', '.join(n.split('::', 1)[1] for n in named)),
              flush=True)
    shutil.rmtree(tree, ignore_errors=True)


if __name__ == '__main__':
    main()
