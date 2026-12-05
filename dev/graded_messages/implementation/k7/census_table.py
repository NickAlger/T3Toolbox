"""K7 design: the census table.  python census_table.py RUNDIR   (RUNDIR/json/census_*.json from run_census.sh)

One line per public entry through which the suite reached the uniform engine: the calls, the tests that made them,
and how many of those tests gave some input junk in its padding (finite; non-finite)."""
import collections
import glob
import json
import os
import sys

run = sys.argv[1]
calls = collections.Counter()
tests = collections.defaultdict(set)
junk = collections.defaultdict(lambda: [set(), set()])
for path in glob.glob(os.path.join(run, 'json', 'census_*.json')):
    for entry, by_test in json.load(open(path)).items():
        for test, (n, finite, nonfinite) in by_test.items():
            calls[entry] += n
            tests[entry].add(test)
            if finite:
                junk[entry][0].add(test)
            if nonfinite:
                junk[entry][1].add(test)
print('%-62s %8s %6s %14s %14s' % ('entry', 'calls', 'tests', 'tests w/finite', 'tests w/nonfin'))
for entry in sorted(calls, key=lambda e: (e.split('.')[0], e)):
    print('%-62s %8d %6d %14d %14d' % (entry, calls[entry], len(tests[entry]), len(junk[entry][0]),
                                        len(junk[entry][1])))
