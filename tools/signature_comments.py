"""The types the signatures state, read as type patterns (``tests/_signature_comments.py``): print them, keep the
ratchet's baseline, and report test mode.

    python tools/signature_comments.py corpus [--class read|words|unreadable] [FILE ...]
                                                     # each comment: where, its class, its reading or reason
    python tools/signature_comments.py counts        # the classes per folder; unreadable comments per file
    python tools/signature_comments.py write-baseline
                                                     # tests/signature_comment_baseline.json := today's counts
    python tools/signature_comments.py report FOLDER # merge test mode's records in FOLDER into
                                                     #   tool_reports/report.md and records.json
    python tools/signature_comments.py check-findings FOLDER
                                                     # fails on a finding of sections 2 and 3 of that report not
                                                     #   on tests/comment_test_mode_findings.json
    python tools/signature_comments.py write-findings FOLDER
                                                     # tests/comment_test_mode_findings.json := the findings in FOLDER
    python tools/signature_comments.py groups FOLDER # the group census of the run in FOLDER: tool_reports/groups.md
    python tools/signature_comments.py check-groups FOLDER
                                                     # fails on a gap of the census not on tests/group_census_gaps.json
    python tools/signature_comments.py write-groups FOLDER
                                                     # tests/group_census_gaps.json := the gaps in FOLDER
    python tools/signature_comments.py write-check-findings
                                                     # tests/comment_check_findings.json := today's findings of
                                                     #   the three static checks, keeping each status written
    python tools/signature_comments.py check-report  # tool_reports/check_report.md: their counts and findings

The reader is ``tests/_signature_comments.py``; test mode is ``tests/_comment_test_mode.py``, switched on by
running the tests with ``T3TOOLBOX_TYPE_TEST_MODE=FOLDER``; the static checks are ``tests/_comment_checks.py``. Run
from the repository root with ``PYTHONPATH=$PWD``. The reports go to ``tool_reports/`` at the repository root, made
when needed and ignored by git.
"""
import collections
import functools
import glob
import json
import os
import re
import sys
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'tests'))
import _signature_comments as reader      # noqa: E402

BASELINE = os.path.join(REPO, 'tests', 'signature_comment_baseline.json')
FINDINGS = os.path.join(REPO, 'tool_reports')
FOLDERS = ('base', 'algebra', 'sampling', 'optimization', 'reference', 'frontend')


def folder_of(file: str) -> str:
    parts = file.split('/')
    return parts[2] if parts[1] == 'backend' and len(parts) > 3 else 'frontend'


def corpus(args) -> None:
    only = args[args.index('--class') + 1] if '--class' in args else None
    files = [a for a in args if a.endswith('.py')]
    for c in reader.read_library():
        if (only and c.cls != only) or (files and c.file not in files):
            continue
        what = ' || '.join('%s%s' % (label + ': ' if label else '', text) for label, text in c.readings) \
            if c.cls == 'read' else (c.reason or '')
        extra = '  [%s]' % ', '.join(c.rewrites) if c.rewrites else ''
        print('%s:%d %s %s | %-10s | %s\n        %s%s' % (c.file, c.line, c.function, c.target, c.cls, c.written,
                                                        what, extra))


def counts(_args) -> None:
    comments = reader.read_library()
    table = collections.Counter((folder_of(c.file), c.cls) for c in comments)
    print('%-14s %7s %7s %11s' % ('folder', 'words', 'read', 'unreadable'))
    for f in FOLDERS:
        print('%-14s %7d %7d %11d' % (f, table[(f, 'words')], table[(f, 'read')], table[(f, 'unreadable')]))
    for file, n in reader.unreadable_counts(comments).items():
        print('%5d  %s' % (n, file))


def write_baseline(_args) -> None:
    counted = reader.unreadable_counts(reader.read_library())
    with open(BASELINE, 'w') as f:
        json.dump(counted, f, indent=1)
        f.write('\n')
    print('wrote %s: %d unreadable comments in %d files' % (BASELINE, sum(counted.values()), len(counted)))


###############################################################################
# The report of test mode.
###############################################################################

def merge(folder: str) -> dict:
    """The records of every process in ``folder``, merged: counts added, the first example kept."""
    calls, records, wrapped, not_reached, groups = collections.Counter(), {}, set(), {}, set()
    paths = sorted(glob.glob(os.path.join(folder, 'records_*.json')))
    if not paths:
        sys.exit('no records_*.json in %s: was the suite run with T3TOOLBOX_TYPE_TEST_MODE=%s?' % (folder, folder))
    for path in paths:
        with open(path) as f:
            data = json.load(f)
        calls.update({n: k for n, k in data['calls'].items() if n.startswith('t3toolbox')})
        wrapped.update(n for n in data['wrapped'] if n.startswith('t3toolbox'))
        not_reached.update(data['not_reached'])
        groups.update(tuple(s) for s in data.get('groups', ()) if s[0].startswith('t3toolbox'))
        for r in data['records']:
            if not r['function'].startswith('t3toolbox'):
                continue                             # the toy functions of the tools' own tests
            key = (r['function'], r['outcome'], r['first_line'])
            if key in records:
                records[key]['count'] += r['count']
            else:
                records[key] = dict(r)
    return {'calls': dict(calls), 'wrapped': sorted(wrapped), 'not_reached': not_reached,
            'groups': sorted(groups), 'records': [records[k] for k in sorted(records)]}


def held_elsewhere() -> dict:
    """The wrapped functions that a name test mode does not rebind still holds: a module's table, a partial, a
    default argument, a closure. Installs test mode in this process to find them."""
    import _comment_test_mode as mode
    mode.install()
    originals = {id(f.__wrapped__): name for name, f in _wrappers(mode).items()}
    out = collections.defaultdict(list)
    for module_name, module in list(sys.modules.items()):
        if not module_name.startswith('t3toolbox'):
            continue
        for attribute, value in vars(module).items():
            for holder, held in _held_by(value, '%s.%s' % (module_name, attribute)):
                if id(held) in originals:
                    out[originals[id(held)]].append(holder)
    return {name: sorted(set(holders)) for name, holders in out.items()}


def _wrappers(mode) -> dict:
    found = {}
    for module_name, module in list(sys.modules.items()):
        if module_name.startswith('t3toolbox'):
            for value in list(vars(module).values()) + [v for c in vars(module).values() if isinstance(c, type)
                                                        for v in vars(c).values()]:
                value = getattr(value, '__func__', getattr(value, 'fget', value))
                if getattr(value, '__t3toolbox_type_test_mode__', False):
                    found[value.__wrapped__.__module__ + ':' + value.__wrapped__.__qualname__] = value
    return found


def _held_by(value, where: str):
    """(holder, object) for what a module attribute holds that a name lookup would not see."""
    if isinstance(value, functools.partial):
        yield 'a partial at %s' % where, value.func
    elif isinstance(value, dict):
        for v in value.values():
            yield 'the table %s' % where, getattr(v, 'func', v)
    elif isinstance(value, (tuple, list)):
        for v in value:
            yield 'the sequence %s' % where, getattr(v, 'func', v)
    elif isinstance(value, types.FunctionType) and not getattr(value, '__t3toolbox_type_test_mode__', False):
        for v in (value.__defaults__ or ()) + tuple((value.__kwdefaults__ or {}).values()):
            yield 'a default argument of %s' % where, v
        for cell in value.__closure__ or ():
            try:
                yield 'the closure of %s' % where, cell.cell_contents
            except ValueError:
                pass


def _comments_by_function() -> dict:
    out = collections.defaultdict(dict)
    for c in reader.read_library():
        out['%s:%s' % (c.module, c.function)][c.target] = c
    return out


def _short(name: str) -> str:
    module, function = name.split(':')
    return '%s: %s' % (module.replace('t3toolbox.', '').replace('.', '/') + '.py', function)


def _cell(text) -> str:
    return '`%s`' % str(text).replace('|', '\\|').replace('`', "'") if text else ''


def _named(message: str, comments: dict) -> list:
    """The comments of the arguments a refusal names, in the order it names them."""
    first = message.split('\n')[0]
    named = []
    for word in re.findall(r'\b(returned(?:\[\d+\])*|\w+)', first.split(': ', 1)[-1]):
        target = '->' + word[8:] if word.startswith('returned') else word
        while target not in comments and target.endswith(']'):
            target = target[:target.rindex('[')]     # returned[0][1]: an element of the commented returned[0]
        if target in comments and comments[target] not in named:
            named.append(comments[target])
    return named


def _without_sizes(first_line: str) -> str:
    """A message with its shapes and numbers taken out."""
    return re.sub(r"\([^()]*\)|\d+", '#', first_line)


def _grouped(records, outcome: str) -> list:
    """The records of one outcome, one per function and message with its sizes taken out: (first record, calls,
    distinct messages)."""
    groups = collections.OrderedDict()
    for r in records:
        if r['outcome'] == outcome:
            groups.setdefault((r['function'], _without_sizes(r['first_line'])), []).append(r)
    return [(rs[0], sum(r['count'] for r in rs), len(rs)) for rs in groups.values()]


def _example(r: dict, by_function: dict) -> tuple:
    """(the comments the message names, the example's shapes, whether the function has a comment read weakly)."""
    comments = by_function.get(r['function'], {})
    named = _named(r['example'].get('message', ''), comments)
    shapes = '; '.join('%s %s' % (k, v) for k, v in list(r['example'].get('inputs', {}).items())[:4])
    if 'returned' in r['example']:
        shapes += '; returned ' + str(r['example']['returned'])[:120]
    return named, shapes, any(c.weak for c in comments.values())


def _finding_rows(records, outcome: str, by_function: dict) -> list:
    rows = []
    for r, calls, distinct in _grouped(records, outcome):
        named, shapes, weak = _example(r, by_function)
        rows.append('| %s%s | %d (%d) | %s | %s | %s | %s | %s |' % (
            _short(r['function']), ' (weak)' if weak else '', calls, distinct,
            '<br>'.join('%s %s' % (c.target, _cell(c.written)) for c in named),
            '<br>'.join(_cell(' \\| '.join(t for _, t in c.readings)) for c in named),
            '<br>'.join(', '.join(c.rewrites + tuple('weak ' + w for w in c.weak)) for c in named),
            _cell(shapes[:200]), _cell(r['first_line'][:220])))
    return rows


def _kind_of(first_line: str) -> str:
    """A message with its function, names and numbers taken out: what kind of refusal it is."""
    text = first_line.split(': ', 1)[-1]
    text = re.sub(r'\[[^\]]*\]$', '', text)
    text = re.sub(r"'[^']*'|\([^()]*\)|\d+", '#', text)
    return re.sub(r'^\S+', 'X', text)[:90]


def report(args) -> None:
    folder = args[0]
    merged = merge(folder)
    merged['held_elsewhere'] = held_elsewhere()
    os.makedirs(FINDINGS, exist_ok=True)
    with open(os.path.join(FINDINGS, 'records.json'), 'w') as f:
        json.dump(merged, f, indent=1)
    comments = reader.read_library()
    by_function = _comments_by_function()
    records, calls = merged['records'], merged['calls']
    outcomes = collections.Counter()
    for r in records:
        outcomes[r['outcome']] += r['count']
    lines = ['# Stage A2: the signature comments against the values the suite passes', '',
             '_Generated by `python tools/signature_comments.py report FOLDER` from the records of a run of the suite '
             'with `T3TOOLBOX_TYPE_TEST_MODE=FOLDER`; the merged records are `records.json` beside this page. The '
             'reader is `tests/_signature_comments.py`, test mode `tests/_comment_test_mode.py`._', '',
             '## 1. Totals', '', '| folder | words | read | of which weak | unreadable |', '|---|---|---|---|---|']
    table = collections.Counter((folder_of(c.file), c.cls) for c in comments)
    weak = collections.Counter(folder_of(c.file) for c in comments if c.weak)
    for f in FOLDERS:
        lines.append('| %s | %d | %d | %d | %d |' % (f, table[(f, 'words')], table[(f, 'read')], weak[f],
                                                     table[(f, 'unreadable')]))
    called = [n for n in merged['wrapped'] if calls.get(n)]
    lines += ['| all | %d | %d | %d | %d |' % (sum(table[(f, 'words')] for f in FOLDERS),
                                               sum(table[(f, 'read')] for f in FOLDERS), sum(weak.values()),
                                               sum(table[(f, 'unreadable')] for f in FOLDERS)), '',
              '| functions | count |', '|---|---|',
              '| wrapped (a read comment, reachable by name) | %d |' % len(merged['wrapped']),
              '| called by the suite | %d |' % len(called),
              '| never called | %d |' % (len(merged['wrapped']) - len(called)),
              '| with a read comment but not wrapped (section 7) | %d |' % len(merged['not_reached']), '',
              '| outcome of a call | calls |', '|---|---|']
    lines += ['| %s | %d |' % (k if k != 'unsplit' else 'of the fits, a block left unsplit', v)
              for k, v in outcomes.most_common()]
    header = ['| function | calls (distinct sizes) | comment as written | as read | rewrites | one example\'s shapes '
              '| its message |',
              '|---|---|---|---|---|---|---|']
    for number, outcome, title in ((2, 'returns refused', 'Return comments false of a value the suite passes'),
                                   (3, 'refused, returned', 'Functions whose accepted inputs differ from their '
                                                            'comments')):
        rows = _finding_rows(records, outcome, by_function)
        kinds = collections.Counter(_kind_of(r['first_line']) for r, _, _ in _grouped(records, outcome))
        lines += ['', '## %d. %s' % (number, title), '',
                  '%d functions, %d findings (one per function and message). The kinds of message, with the function, '
                  'the argument and the sizes taken out:' % (len({r['function'] for r in records
                                                                  if r['outcome'] == outcome}), len(rows)), '',
                  '| kind | findings |', '|---|---|'] + ['| %s | %d |' % (_cell(k), v) for k, v in
                                                        kinds.most_common(25)]
        lines += ['', 'Each finding, one row per function and message (the sizes taken out): the comments of the '
                      'arguments the message names, and one example. "(weak)": the function has a comment read '
                      'weakly (`[W]` both ways, or by kind), so a refusal may be of one reading among several.', ''] \
            + header + rows
    lines += ['', '## 4. Functions whose parse leaves a block of groups unsplit', '',
              '| function | calls | block | shapes |', '|---|---|---|---|']
    lines += ['| %s | %d | %s | %s |' % (_short(r['function']), calls, _cell(r['first_line']),
                                         _cell(str(r['example'].get('inputs', ''))[:160]))
              for r, calls, _ in _grouped(records, 'unsplit')]
    reasons = collections.defaultdict(list)
    for r in records:
        if r['outcome'] == 'not checkable':
            reasons[_kind_of(r['first_line'])].append(r)
    lines += ['', '## 5. Not checkable, by reason', '', '| reason | functions | calls | example |',
              '|---|---|---|---|']
    for kind, rs in sorted(reasons.items(), key=lambda kv: -len(kv[1])):
        lines.append('| %s | %d | %d | %s: %s |' % (_cell(kind), len({r['function'] for r in rs}),
                                                   sum(r['count'] for r in rs), _short(rs[0]['function']),
                                                   _cell(rs[0]['first_line'][:160])))
    by_reason = collections.defaultdict(list)
    for c in comments:
        if c.cls == 'unreadable':
            by_reason[c.reason.split(':')[0]].append(c)
    lines += ['', '## 6. Unreadable comments', '', '| reason | comments | example |', '|---|---|---|']
    for reason, cs in sorted(by_reason.items(), key=lambda kv: -len(kv[1])):
        lines.append('| %s | %d | %s:%d %s |' % (reason, len(cs), cs[0].file, cs[0].line, _cell(cs[0].written)))
    lines += ['', 'Per file (the ratchet\'s baseline, `tests/signature_comment_baseline.json`):', '',
              '| file | unreadable |', '|---|---|']
    lines += ['| %s | %d |' % (f, n) for f, n in reader.unreadable_counts(comments).items()]
    lines += ['', '## 7. What test mode could not wrap', '', '| function | why |', '|---|---|']
    lines += ['| %s | %s |' % (_short(n) if ':' in n else n, why) for n, why in sorted(merged['not_reached'].items())]
    lines += ['', 'Wrapped, but also held where a name lookup does not reach (calls through these are not seen):', '',
              '| function | held by |', '|---|---|']
    lines += ['| %s | %s |' % (_short(n), '<br>'.join(h)) for n, h in sorted(merged['held_elsewhere'].items())]
    lines += ['', '## 8. Never called by the suite (wrapped)', '',
              ', '.join(_short(n) for n in merged['wrapped'] if not calls.get(n)), '']
    with open(os.path.join(FINDINGS, 'report.md'), 'w') as f:
        f.write('\n'.join(lines))
    print('wrote %s (%d records)' % (os.path.join(FINDINGS, 'report.md'), len(records)))


###############################################################################
# Test mode's findings against a committed list.
###############################################################################

TEST_MODE_FINDINGS = os.path.join(REPO, 'tests', 'comment_test_mode_findings.json')
FINDING_KINDS = (('returns refused', 'a return comment false of a value the suite passes'),
                 ('refused, returned', 'the function accepted an input its comments do not state'),
                 ('returns not checkable', 'a return that is an object or writes a sum, whose sizes the call leaves open'))
WRITE_FINDINGS = 'PYTHONPATH=$PWD python tools/signature_comments.py write-findings FOLDER'


def findings_of_test_mode(folder: str) -> dict:
    """{outcome: {'module:function | message with its sizes taken out': its first record}}, for the two kinds of
    finding of sections 2 and 3 of the report."""
    records = merge(folder)['records']
    return {outcome: {'%s | %s' % (r['function'], _without_sizes(r['first_line'])): r
                      for r, _, _ in _grouped(records, outcome)} for outcome, _ in FINDING_KINDS}


def compare(found: dict, listed: dict) -> tuple:
    """(the findings not on the list: (outcome, key, record); the listed ones that did not occur: (outcome, key))."""
    new = [(o, k, r) for o, rs in found.items() for k, r in sorted(rs.items()) if k not in listed.get(o, ())]
    gone = [(o, k) for o, ks in listed.items() for k in ks if k not in found.get(o, {})]
    return new, gone


def check_findings(args) -> None:
    found = findings_of_test_mode(args[0])
    with open(TEST_MODE_FINDINGS, encoding='utf-8') as f:
        new, gone = compare(found, json.load(f))
    for outcome, key in gone:
        print('note: listed under "%s" and did not occur in this run: %s' % (outcome, key))
    by_function = _comments_by_function() if new else {}
    for outcome, key, r in new:
        named, shapes, weak = _example(r, by_function)
        print('\nNEW, %s: %s%s\n  key (under "%s"): %s\n  message: %s\n  example: %s' % (
            dict(FINDING_KINDS)[outcome], _short(r['function']), ' (weak: a comment read more than one way)'
            if weak else '', outcome, json.dumps(key), r['first_line'], shapes))
        for c in named:
            print('  %s written: %s\n  %s read as: %s' % (c.target, c.written, ' ' * len(c.target),
                                                      ' | '.join(t for _, t in c.readings)))
    if new:
        sys.exit('\n%d findings of test mode are not on %s. Correct the comment or the code; or, for a known finding '
                 'awaiting its slice, add its key to the list (or rewrite the list from a run: %s).'
                 % (len(new), os.path.relpath(TEST_MODE_FINDINGS, REPO), WRITE_FINDINGS))
    print('test mode: %d findings, all on the list' % sum(len(rs) for rs in found.values()))


def write_findings(args) -> None:
    found = findings_of_test_mode(args[0])
    with open(TEST_MODE_FINDINGS, 'w', encoding='utf-8') as f:
        json.dump({o: sorted(rs) for o, rs in found.items()}, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print('wrote %s: %s' % (TEST_MODE_FINDINGS, ', '.join('%d "%s"' % (len(rs), o) for o, rs in found.items())))


###############################################################################
# The group census: is every function called with each group of axes in its signature empty, and with each nonempty?
###############################################################################

GROUP_GAPS = os.path.join(REPO, 'tests', 'group_census_gaps.json')
NEVER = 'never called with the group %s'


def expected_groups(functions) -> list:
    """(function, group, case) for each case of a group that the signature of one of ``functions`` admits."""
    by_function = collections.defaultdict(list)
    for c in reader.read_library():
        by_function['%s:%s' % (c.module, c.function)].append(c)
    return [(f, group, case) for f in functions for group, cases in reader.admitted_groups(by_function[f]).items()
            for case in cases]


def group_gaps(merged: dict) -> dict:
    """{'never called with the group empty' | '... nonempty': {'module:function | group': the function's calls}}."""
    seen = {(f, group, case) for f, group, case, _ in merged['groups']}
    gaps = {NEVER % case: {} for case in reader.GROUP_CASES}
    for f, group, case in expected_groups(merged['wrapped']):
        if (f, group, case) not in seen:
            gaps[NEVER % case]['%s | %s' % (f, group)] = merged['calls'].get(f, 0)
    return gaps


def groups(args) -> None:
    merged = merge(args[0])
    gaps, expected = group_gaps(merged), expected_groups(merged['wrapped'])
    in_tests = {(f, group, case) for f, group, case, from_tests in merged['groups'] if from_tests}
    solved = {(f, group): case == 'unsplit' for f, group, case, _ in sorted(merged['groups'], key=lambda s: s[2])}
    missing = {(*key.split(' | '), case) for case in reader.GROUP_CASES for key in gaps[NEVER % case]}
    inside = [e for e in expected if e not in missing and e not in in_tests]
    lines = ['# The group census', '',
             '_Generated by `python tools/signature_comments.py groups FOLDER` from a run of the suite in test mode. A '
             'call counts if its inputs fit the signature and it returned._', '',
             '| group | case | functions that admit it | never called so | called so only from inside the library |',
             '|---|---|---|---|---|']
    admit = collections.Counter(group for _, group, _ in expected)
    names = sorted(admit, key=lambda name: ('WKCF'.find(name) if name in 'WKCF' else 4, -admit[name], name))
    lines += ['| %s | %s | %d | %d | %d |' % ((group, case) + tuple(
        sum(e[1:] == (group, case) for e in found) for found in (expected, missing, inside)))
        for group in names for case in reader.GROUP_CASES]
    lines += ['', '## Never called so', '', '"Unsplit": some call left this group in a block with its neighbour, so '
              'which of them was nonempty is not known. "Not solved": the function was called, and no call determined '
              'the group.', '', '| function | group | never | calls | |', '|---|---|---|---|---|']
    for f, group, case in expected:
        if (f, group, case) in missing:
            calls = merged['calls'].get(f, 0)
            why = {True: 'unsplit', False: '', None: 'not solved' if calls else ''}[solved.get((f, group))]
            lines.append('| %s | %s | %s | %d | %s |' % (_short(f), group, case, calls, why))
    lines += ['', '## Called so only from inside the library', '', '| function | group | case |', '|---|---|---|']
    lines += ['| %s | %s | %s |' % (_short(f), group, case) for f, group, case in inside]
    os.makedirs(FINDINGS, exist_ok=True)
    with open(os.path.join(FINDINGS, 'groups.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines[4:4 + 2 + len(names) * len(reader.GROUP_CASES)]))
    print('wrote %s' % os.path.join(FINDINGS, 'groups.md'))


def check_groups(args) -> None:
    gaps = group_gaps(merge(args[0]))
    with open(GROUP_GAPS, encoding='utf-8') as f:
        new, gone = compare(gaps, json.load(f))
    for never, key in gone:
        print('note: listed under "%s" and no longer a gap: %s' % (never, key))
    for never, key, calls in new:
        print('NEW, %s: %s (%d calls in all)' % (never, json.dumps(key), calls))
    if new:
        sys.exit('\n%d gaps of the group census are not on %s. Test the function with the group so; or add its key to the '
                 'list (or rewrite the list from a run of the whole suite: PYTHONPATH=$PWD python '
                 'tools/signature_comments.py write-groups FOLDER).' % (len(new), os.path.relpath(GROUP_GAPS, REPO)))
    print('group census: %d gaps, all on the list' % sum(len(keys) for keys in gaps.values()))


def write_groups(args) -> None:
    gaps = group_gaps(merge(args[0]))
    with open(GROUP_GAPS, 'w', encoding='utf-8') as f:
        json.dump({never: sorted(keys) for never, keys in gaps.items()}, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print('wrote %s: %s' % (GROUP_GAPS, ', '.join('%d "%s"' % (len(keys), never) for never, keys in gaps.items())))


###############################################################################
# The static checks.
###############################################################################

CHECK_FINDINGS = os.path.join(REPO, 'tests', 'comment_check_findings.json')
CHECK_REPORT = os.path.join(FINDINGS, 'check_report.md')
CHECKS = (('self_consistency', '1. A comment agrees with itself',
           'Its space against its shape, a registered sampling variable\'s name against the engine\'s table, its '
           'stacks in the order W, K, C. Counts are of comments.'),
          ('seam', '2. Families across the seam',
           'A function where an input binds a family no return uses, and a return uses a family of the same sort no '
           'input binds. Counts are of functions.'),
          ('flows', '3. Flow',
           'A value of a declared space passed directly where another is due: a name assigned from a call, or the '
           'call itself. Counts are of units (a function body, a module\'s top level, a doctest, a docs page) and of '
           'passes whose two spaces are both declared.'))


def run_checks() -> dict:
    import _comment_checks as checks
    comments = reader.read_library()
    return {name: getattr(checks, name)(comments) for name, _, _ in CHECKS}


def _statuses() -> dict:
    if not os.path.exists(CHECK_FINDINGS):
        return {}
    with open(CHECK_FINDINGS, encoding='utf-8') as f:
        return json.load(f)


def write_check_findings(_args) -> None:
    old, results = _statuses(), run_checks()
    out = {name: {f.key: old.get(name, {}).get(f.key, '') for f in results[name][0]} for name, _, _ in CHECKS}
    with open(CHECK_FINDINGS, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, ensure_ascii=False, sort_keys=True)
        f.write('\n')
    for name, found in out.items():
        print('%s: %d findings, %d without a status' % (name, len(found), sum(not s for s in found.values())))


def check_report(_args) -> None:
    results, statuses = run_checks(), _statuses()
    lines = ['# Stage A3: three static checks of the signature comments', '',
             '_Generated by `python tools/signature_comments.py check-report`. The checks are '
             '`tests/_comment_checks.py`; the test `tests/test_comment_checks.py` holds them to the committed list '
             '`tests/comment_check_findings.json`, whose statuses appear here._']
    for name, title, what in CHECKS:
        findings, counted = results[name]
        lines += ['', '## ' + title, '', what, '', '| count | |', '|---|---|']
        lines += ['| %s | %d |' % (k, v) for k, v in counted.items()]
        lines += ['', '| where | comment as written | as read | what disagrees | status |', '|---|---|---|---|---|']
        lines += ['| %s | %s | %s | %s | %s |' % (f.where, _cell(f.written), _cell(f.read), f.what.replace('|', '\\|'),
                                                 statuses.get(name, {}).get(f.key, '') or '**none written**')
                  for f in findings] or ['| | | | none | |']
    lost = [c for c in reader.read_library() if c.space_lost]
    lines += ['', '## Spaces the reader could not recover', '',
              'Written in prose, or two ways, or as a bare `Y:` that may name a matrix: the checks skip these %d '
              'comments for their space.' % len(lost), '', '| where | class | comment as written |', '|---|---|---|']
    lines += ['| %s:%d %s %s | %s | %s |' % (c.file, c.line, c.function, c.target, c.cls, _cell(c.written))
              for c in lost]
    os.makedirs(FINDINGS, exist_ok=True)
    with open(CHECK_REPORT, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('wrote %s' % CHECK_REPORT)


if __name__ == '__main__':
    commands = {'corpus': corpus, 'counts': counts, 'write-baseline': write_baseline, 'report': report,
                'check-findings': check_findings, 'write-findings': write_findings,
                'groups': groups, 'check-groups': check_groups, 'write-groups': write_groups,
                'write-check-findings': write_check_findings, 'check-report': check_report}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        print(__doc__)
        sys.exit(2)
    commands[sys.argv[1]](sys.argv[2:])
