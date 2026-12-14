"""K7 part ABC reviewer (Claude), 2026-12-05: every registry row's clean and junk outputs as crc32s (to compare two
trees' registries row by row), plus a check that building the Envs leaves the global np.random state as it was.
   PYTHONPATH=TREE python -B c_rows_crc.py TREE OUT.json"""
import sys, json, zlib, warnings, numpy as np
sys.path.insert(0, sys.argv[1] + '/tests')
import test_junk_coverage as J
np.random.seed(123); before = np.random.get_state()[1].copy(); pos = np.random.get_state()[2]
for k in ((None, None), ('hostile', 'hostile'), ('hostile', 'finite')):
    J.env(*k)
after = np.random.get_state()
print('global np.random state restored by Env:', bool(np.array_equal(before, after[1]) and pos == after[2]))
out = {}
for table in (J.CASES, J.FRONTEND):
    for name, rows in table.items():
        for k, row in enumerate(rows):
            with warnings.catch_warnings(), np.errstate(all='ignore'):
                warnings.simplefilter('ignore')
                a, b = row.call(J.env(None, None)), row.call(J.env('hostile', row.cores))
            crc = lambda v: [zlib.crc32(np.ascontiguousarray(np.asarray(x)).tobytes()) for x in J.leaves(v)]
            out['%s#%d' % (name, k)] = [crc(a), crc(b)]
json.dump(out, open(sys.argv[2], 'w'), indent=0)
print(len(out), 'rows')
