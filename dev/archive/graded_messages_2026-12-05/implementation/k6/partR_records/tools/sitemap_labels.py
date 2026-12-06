import re, sys, collections, difflib
sys.path.insert(0, '/home/nick/repos/T3Toolbox/dev/graded_messages/implementation/k6/partT_records/tools')
import label_tally
T, R, LOG = sys.argv[1:4]
a, b = label_tally.read(LOG + '/partT_suite_v.log'), label_tally.read(LOG + '/partR_suite_v.log')
maps = {}
def mapping(rel):
    if rel not in maps:
        x = open(T + '/t3toolbox/' + rel).read().split('\n'); y = open(R + '/t3toolbox/' + rel).read().split('\n')
        m = {}
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, x, y, autojunk=False).get_opcodes():
            if tag == 'equal':
                for k in range(i2 - i1): m[i1 + k + 1] = j1 + k + 1
        maps[rel] = (m, x)
    return maps[rel]
for node in ('tests/test_contractions_interpreter.py::TestJetContractDerivedStrings::test_the_literal_call_sites_pass_the_record_and_the_form',
             'tests/test_contractions_interpreter.py::TestJetLiteralsStayInJetContract::test_every_P_literal_is_a_jet_contract_literal'):
    mapped, gone = collections.Counter(), []
    for (what, lab), n in a[node][1].items():
        mm = re.search(r"site=\"'([\w/]+\.py):(\d+)'\"", lab)
        f, line = mm.group(1), int(mm.group(2)); m, x = mapping(f)
        if line in m: mapped[(what, lab.replace('%s:%d' % (f, line), '%s:%d' % (f, m[line])))] += n
        else: gone.append((lab, n, x[line - 1].strip()[:80]))
    print(node.split('::', 1)[1]); print('  T labels mapped == R labels:', mapped == b[node][1])
    for g in gone: print('  gone:', g)
