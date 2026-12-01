"""Reviewer 5: the text of K1 part 2, read against the base (standard library only; reuses part1_textcheck's helpers).

    python3 part2_textcheck.py [--base a68a8989] [--new WORKTREE|REV] [--root REPO] units [--diff]
    python3 part2_textcheck.py [--base ...] [--new ...] rules
    python3 part2_textcheck.py [--base ...] [--new ...] prose
    python3 part2_textcheck.py [--base ...] [--new ...] files PATH ...

units: the four library modules part 2 touches (sampling_variables, sampling_steps, jets, fitting), unit by unit (a
    top-level def or class with decorators and docstring; the module docstring; the statements between). For every
    changed unit: ADDED/DELETED/CHANGED with the count of changed lines; for a def, the '#' columns of its signature
    before and after (a broken or re-aligned column shows); every new line over 120 characters; with --diff the hunks.
    Any unit outside the note's part-2 list is printed as OUTSIDE (a finding unless explained).
rules: every Rule(...) row of sampling_variables, parsed by ast, old against new: each must be identical but for
    'weight' -> 'block_weight', 'full_weight' in its reads (f, r_block_sumsq, w_tilde, Jp_norm_sq); the text of every
    other Rule line byte for byte; the four rewritten rows in the table's overflow form (reads at column 60, needs at
    91, the flag at 110 on the continuation line: prose_edits 3.4, review r2 point 2); _ARGUMENTS and _UNIFORM_MASKS;
    the module docstring's markdown table, row by row (only the reads cell of the five rows may change, the Type column
    kept).
prose: every block of prose_edits.md section 3, classified Before/After by the line that introduces it; each After
    block must be FOUND (whitespace-normalized; '...' and '<to be pasted ...>' match anything) in one of the four new
    modules, each Before block must be ABSENT from them (a stale text left behind is a finding).
files: as part1_textcheck's (tests): every changed hunk REFLOW / COMMENTS / CODE, and new lines over 120.
"""
import argparse
import ast
import difflib
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import part1_textcheck as p1  # noqa: E402

REPO = p1.REPO
MODULES = ['t3toolbox/backend/sampling_variables.py', 't3toolbox/backend/sampling_steps.py',
           't3toolbox/backend/jets.py', 't3toolbox/backend/fitting.py']
# the units part 2 is expected to touch (note §2.2 part 2, §4.2, §4.3; prose_edits §3)
EXPECTED = {
    'sampling_variables.py': {'<module docstring>', '<between, before Rule>', 'Rule', '<between, before _entries>',
                              '_RESIDUAL_ROWS', '_DOT_SUM_ROWS', 'HeldVariables', '_check_stacks',
                              '_check_data_space', '_check_y', '_check_full_weight', '_check_block_weight',
                              '_data_space_arrays', 'computed_names', 'sampling_variables', '_closure_facts',
                              '<between, before _STORES>', '_ARGUMENTS', '_UNIFORM_MASKS'},
    'sampling_steps.py': {'_modes', '_with_K', '_weighted_sum', 'Jp_norm_sq_step', 'w_tilde_step', 'f_step',
                          'r_block_sumsq_step', 'r_step'},
    'jets.py': {'_metric', '_omega_squared', 'data_metric'},
    'fitting.py': {'LeastSquaresOracle'},
}


def text_of(rev, path, root):
    return p1.show(rev, path, root)


def do_units(base, new, root, diff):
    for path in MODULES:
        old_t, new_t = text_of(base, path, root), text_of(new, path, root)
        uo, un = p1.units(old_t), p1.units(new_t)
        short = os.path.basename(path)
        print('== %s: %d units at %s, %d at %s' % (short, len(uo), base, len(un), new))
        for name in un:
            if name not in uo:
                print('ADDED    %s' % name)
        for name in uo:
            if name not in un:
                print('DELETED  %s' % name)
        for name, text in uo.items():
            if name not in un or un[name] == text:
                continue
            a, b = text.splitlines(), un[name].splitlines()
            n = sum(1 for line in difflib.unified_diff(a, b, lineterm='', n=0)
                    if line[:1] in '+-' and not line.startswith(('---', '+++')))
            tag = 'CHANGED ' if any(name == e or name.startswith(e) for e in EXPECTED.get(short, ())) else 'OUTSIDE '
            print('%s %s (%d lines)' % (tag, name, n))
            ca, cb = p1.sig_columns(text), p1.sig_columns(un[name])
            if ca != cb:
                print('         signature # columns %s -> %s' % (ca, cb))
            if diff:
                for line in difflib.unified_diff(a, b, lineterm='', n=1):
                    if not line.startswith(('---', '+++')):
                        print('    ' + line)
        old_lines = set(old_t.splitlines())
        for k, line in enumerate(new_t.splitlines()):
            if len(line) > 120 and line not in old_lines:
                print('LONG     %s:%d (%d) %s' % (short, k + 1, len(line), line.strip()[:90]))


def rules_of(text):
    tree = ast.parse(text)
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, 'id', None) == 'Rule':
            out.append((node.lineno, node.end_lineno, ast.unparse(node)))
    return sorted(out)


def do_rules(base, new, root):
    path = MODULES[0]
    old_t, new_t = text_of(base, path, root), text_of(new, path, root)
    ro, rn = rules_of(old_t), rules_of(new_t)
    print('Rule rows: %d at %s, %d at %s' % (len(ro), base, len(rn), new))
    sub = lambda s: s.replace("'weight')", "'block_weight', 'full_weight')")
    bad = 0
    for (lo, eo, a), (ln, en, b) in zip(ro, rn):
        if sub(a) != b:
            bad += 1
            print('RULE DIFFERS  %s\n          ->  %s' % (a, b))
    if len(ro) != len(rn):
        bad += 1
        print('RULE COUNT DIFFERS')
    print('rules differing beyond the intended substitution: %d' % bad)
    # the text: every Rule line not among the four rewritten rows is byte for byte
    olines, nlines = old_t.splitlines(), new_t.splitlines()
    rewritten = [(ln, en) for (ln, en, b), (_, _, a) in zip(rn, ro) if a != b]
    keep_new = [nlines[ln - 1:en] for ln, en in ((l, e) for l, e, _ in rn) if (ln, en) not in rewritten]
    keep_old = [olines[lo - 1:eo] for (lo, eo, a), (_, _, b) in zip(ro, rn) if a == b]
    print('unchanged Rule rows byte for byte: %s' % (keep_new == keep_old))
    for ln, en in rewritten:
        first, cont = nlines[ln - 1], nlines[ln:en]
        reads_col = first.find("('", first.find("('", first.find("('") + 1) + 1)
        print('REWRITTEN %d-%d: reads at col %d, len %d' % (ln, en, first.find("('r'") if "('r'" in first
                                                                else first.find("('Jp'"), len(first)))
        for c in cont:
            stripped = c.lstrip()
            print('          continuation: first token at col %d (%s); flag at col %d' % (
                len(c) - len(stripped), stripped.split(',')[0], c.rfind('True') if 'True' in c else c.rfind('False')))
    for name in ('_ARGUMENTS', '_UNIFORM_MASKS'):
        for label, t in (('old', old_t), ('new', new_t)):
            m = re.search(r'^%s = .*?(?=^\S)' % name, t, re.S | re.M)
            print('%s %s: %s' % (name, label, ' '.join(m.group(0).split())[:300] if m else 'NOT FOUND'))
    # the module docstring's tables
    od = ast.get_docstring(ast.parse(old_t), clean=False).splitlines()
    nd = ast.get_docstring(ast.parse(new_t), clean=False).splitlines()
    orows = [l for l in od if l.startswith('| `')]
    nrows = [l for l in nd if l.startswith('| `')]
    tsub = lambda l: l.replace('| `r`, `weight` |', '| `r`, `block_weight`, `full_weight` |').replace(
        '| `Jp`, `weight` |', '| `Jp`, `block_weight`, `full_weight` |')
    tbad = [(a, b) for a, b in zip(orows, nrows) if tsub(a) != b]
    print('docstring table rows: %d old, %d new, %d differing beyond the reads cell' % (len(orows), len(nrows),
                                                                                         len(tbad)))
    for a, b in tbad:
        print('   OLD %s\n   NEW %s' % (a, b))


def prose_blocks():
    text = open(p1.PROSE).read()
    s3 = text[text.index('## 3. Part 2'):text.index('## 4. Part 4')]
    s3 = s3[:s3.index('### 3.11')]                 # 3.11 is an account, not text for the code
    blocks, cur, mode, label, fenced, start = [], [], 'after', '', False, ''
    for line in s3.splitlines():
        if line.startswith('### '):
            if cur and not fenced:
                blocks.append((start, mode, cur))
                cur = []
            label, mode = line[4:], 'after'
            continue
        if line.startswith('```'):
            if fenced:
                blocks.append((start, 'after' if mode == 'pair' else mode, [l if l.strip() else '' for l in cur]))
                cur, fenced = [], False
            else:
                fenced, start = True, label
            continue
        if fenced:
            cur.append(line)
            continue
        if line.startswith('    ') or (cur and line == ''):
            if not cur:
                start = label
            cur.append(line)
            continue
        if cur:
            blocks.append((start, mode, cur))
            cur = []
        low = line.lower()
        ib, ia = low.rfind('before'), low.rfind('after')
        if re.search(r'before\s*/\s*after', low):
            mode = 'pair'
        elif ib >= 0 or ia >= 0:
            mode = 'after' if ia > ib else 'before'
    if cur:
        blocks.append((start, mode, cur))
    out = []
    for lab, mode, blk in blocks:                   # an indented block split at its blank lines; after an intro
        subs, cur = [], []                          # "before / after", the sub-blocks alternate before, after
        for line in blk + ['']:
            if line.strip():
                cur.append(line)
            elif cur:
                subs.append(cur)
                cur = []
        for k, sub in enumerate(subs):
            out.append((lab, ('before' if k % 2 == 0 else 'after') if mode == 'pair' else mode, sub))
    return out


def regex_of(blk):
    parts = []
    for line in blk:
        if re.match(r'\s*<to be pasted', line):
            parts.append(r'\S.*?')
        else:
            parts.append(r'.*?'.join(re.escape(p1.norm(p)) for p in p1.norm(line).split('...')))
    return re.compile(r'\s*'.join(parts))


def do_prose(new, root):
    texts = {os.path.basename(p): p1.norm(text_of(new, p, root)) for p in MODULES}
    counts = {'FOUND': 0, 'MISSING': 0, 'ABSENT': 0, 'STALE': 0}
    for label, mode, blk in prose_blocks():
        rx = regex_of(blk)
        where = [name for name, t in texts.items() if rx.search(t)]
        if mode == 'after':
            tag = 'FOUND' if where else 'MISSING'
        else:
            tag = 'STALE' if where else 'ABSENT'
        counts[tag] += 1
        print('%-7s %-6s %s: %s%s' % (tag, mode, label[:50], p1.norm(blk[0])[:70],
                                      (' [in %s]' % ', '.join(where)) if where else ''))
        if tag == 'MISSING':
            k = len(blk)
            while k > 0 and not any(regex_of(blk[:k]).search(t) for t in texts.values()):
                k -= 1
            print('        found through line %d of %d; departs at: %s' % (k, len(blk), blk[k] if k < len(blk) else ''))
    print('prose blocks of section 3: %s (after: FOUND/MISSING; before: ABSENT/STALE)' % counts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='a68a8989')
    ap.add_argument('--new', default='WORKTREE')
    ap.add_argument('--root', default=REPO)
    ap.add_argument('mode', choices=('units', 'rules', 'prose', 'files'))
    ap.add_argument('--diff', action='store_true')
    ap.add_argument('paths', nargs='*')
    args = ap.parse_args()
    if args.mode == 'units':
        do_units(args.base, args.new, args.root, args.diff)
    elif args.mode == 'rules':
        do_rules(args.base, args.new, args.root)
    elif args.mode == 'prose':
        do_prose(args.new, args.root)
    else:
        p1.do_files(args.base, args.root, args.paths)


if __name__ == '__main__':
    main()
