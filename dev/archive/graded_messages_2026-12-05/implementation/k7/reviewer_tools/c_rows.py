"""K7 part ABC reviewer (Claude), 2026-12-05: every registry row run clean and with junk; its leaves, pad kind, EQ/DIFF.
   PYTHONPATH=TREE python -B c_rows.py TREE   (a non-known DIFF is a leak)"""
import sys, numpy as np, warnings
sys.path.insert(0, sys.argv[1] + '/tests')
import test_junk_coverage as J
for table in ('CASES', 'FRONTEND'):
    for name, rows in sorted(getattr(J, table).items()):
        for k, row in enumerate(rows):
            with warnings.catch_warnings(), np.errstate(all='ignore'):
                warnings.simplefilter('ignore')
                a = row.call(J.env(None, None)); b = row.call(J.env('hostile', row.cores))
            la, lb = J.leaves(a), J.leaves(b)
            eq = all(np.array_equal(np.asarray(p), np.asarray(q)) for p, q in zip(la, lb))
            print(table[0], name, k, type(a).__name__, 'leaves=%d' % len(la), 'pad=%s' % row.pad,
                  'known' if row.known else '', 'EQ' if eq else 'DIFF',
                  [np.shape(x) for x in la][:4])
