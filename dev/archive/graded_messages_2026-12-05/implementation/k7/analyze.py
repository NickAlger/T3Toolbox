"""K7 design: the failures of a run_matrix.sh run, one line per failing test node.

    python analyze.py RUNDIR [BASEDIR]      # BASEDIR: a run whose failures are subtracted (e.g. the mode 'off' run)

Prints: file, node, the number of failing reports (a test and its subtests), the first message (one line). Then the
totals and the time per file.
"""
import collections
import glob
import os
import sys
import xml.etree.ElementTree as ET


def failures(run):
    out = collections.OrderedDict()
    for path in sorted(glob.glob(os.path.join(run, '*.xml'))):
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError:
            out[('PARSE', path)] = [1, 'unparsable xml (run cut?)']
            continue
        for tc in root.iter('testcase'):
            for child in tc:
                if child.tag in ('failure', 'error'):
                    key = (tc.get('classname'), tc.get('name'))
                    msg = (child.get('message') or child.text or '').strip().splitlines()
                    first = msg[0] if msg else ''
                    if key in out:
                        out[key][0] += 1
                    else:
                        out[key] = [1, first[:220]]
    return out


def main():
    run = sys.argv[1]
    got = failures(run)
    if len(sys.argv) > 2:
        base = failures(sys.argv[2])
        got = collections.OrderedDict((k, v) for k, v in got.items() if k not in base)
    by_file = collections.Counter()
    for (cls, name), (n, msg) in got.items():
        by_file[cls.rsplit('.', 1)[0]] += 1
        print('%s::%s\t%d\t%s' % (cls, name, n, msg))
    print('\n# failing nodes: %d' % len(got))
    for f, n in by_file.most_common():
        print('#   %-60s %d' % (f, n))
    times = os.path.join(run, 'times.tsv')
    if os.path.exists(times):
        total = 0
        for line in open(times):
            parts = line.rstrip('\n').split('\t')
            if len(parts) == 3:
                total += int(parts[1])
        print('# seconds, all files: %d' % total)


if __name__ == '__main__':
    main()
