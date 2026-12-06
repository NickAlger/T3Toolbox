"""K7 design: the mutants' table.  python mutants_table.py SUMMARY.tsv
Per mutant and mode: failing reports (tests and subtests) beyond the unmutated tree's in the same mode."""
import re, sys, collections
rows = collections.OrderedDict()
for line in open(sys.argv[1]):
    parts = line.rstrip('\n').split('\t')
    if len(parts) != 3:
        continue
    m, mode, tail = parts
    failed = int(re.search(r'(\d+) failed', tail).group(1)) if 'failed' in tail else 0
    rows.setdefault(m, {})[mode] = failed
base = rows.get('none', {})
print('%-12s %8s %8s %8s   (failing reports beyond the unmutated tree, the dedicated junk tests deselected)'
      % ('mutant', 'off', 'door', 'build'))
for m, modes in rows.items():
    print('%-12s %8s %8s %8s' % (m, *[(modes[k] - base.get(k, 0)) if k in modes else '-' for k in ('off', 'door', 'build')]))
