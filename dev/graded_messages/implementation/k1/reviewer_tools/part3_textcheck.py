"""Reviewer 7: the text of K1 part 3, read against the base (standard library only; part1_textcheck's helpers).

    python3 part3_textcheck.py [--base 367f3e3e] [--new WORKTREE|REV] [--root REPO] units [--diff]
    python3 part3_textcheck.py [--base ...] [--new ...] prose [-v]
    python3 part3_textcheck.py [--base ...] [--new ...] sigs
    python3 part3_textcheck.py [--base ...] [--new ...] kept
    python3 part3_textcheck.py [--base ...] [--new ...] files PATH ...

units: jets.py, backend/fitting.py and sampling_variables.py (ruling 50's carried annotation) unit by unit: ADDED,
    DELETED, CHANGED (inside part 3's list) or OUTSIDE (a finding unless explained); the signature '#' columns before
    and after; every new line over 120 characters. data_metric's docstring must be byte for byte the base's (prose
    2.0: its code changes, its text does not); so must every unit the texts do not name.
prose: every text block of prose_edits.md §2.0 to §2.7, classified Before/After by its introducing sentence; an After
    must be FOUND in the new jets.py / backend/fitting.py (whitespace-normalized; '...' matches anything; a doctest
    output is "to be pasted": a MISSING one is read by hand), a Before ABSENT (STALE is a finding), unless the same
    text is also an After (KEPT).
sigs: every `def` header of §2.2 to §2.5's fenced blocks found EXACTLY (columns and blank lines) in the new jets.py;
    `check_data`'s `y` comment pair exact.
kept: the module docstring's lines that §2.1 lists as unchanged (base line numbers) are present byte for byte, in
    order, in the new module docstring (92 of them); the module docstring's lines over 120; the blank line before
    every '>>>' block of jets.py that follows prose.
files: as part1_textcheck's (the tests): every changed hunk REFLOW / COMMENTS / CODE, and new lines over 120.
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
JETS, FIT, SV = 't3toolbox/backend/jets.py', 't3toolbox/backend/fitting.py', 't3toolbox/backend/sampling_variables.py'
NEW_FUNCS = ['probe_data_metric', 'apply_data_metric', 'entries_data_metric', 'probe_jet_to_dual_jet',
             'apply_jet_to_dual_jet', 'probe_dual_jet_to_jet', 'apply_dual_jet_to_jet',
             'derivative_block_weight_to_taylor', 'prepare_probe_derivative_data', 'prepare_apply_derivative_data']
EXPECTED = {
    'jets.py': {'<module docstring>', '_metric', '_omega_squared', 'data_metric', 'jet_to_dual_jet', 'dual_jet_to_jet',
                'derivatives_to_taylor', 'taylor_to_derivatives', 'prepare_derivative_data', 'check_sample',
                'check_data', 'check_weight', '_check_of_type_of_z', '<between, before'} | set(NEW_FUNCS),
    'fitting.py': {'LeastSquaresBatch'},
    'sampling_variables.py': {'computed_names', 'sampling_variables'},
}
UNCHANGED_MODULE_LINES = ('5-14, 16, 20-26, 28-30, 39-40, 45-50, 54, 62-63, 66-83, 85, 88, 91-92, 94-95, 97-98, 100, '
                          '104-106, 108-113, 118-126, 128-129, 131-132, 135-137, 142-145, 147-148, 152-153')


def text_of(rev, path, root):
    return p1.show(rev, path, root)


def do_units(base, new, root, diff):
    for path in (JETS, FIT, SV):
        old_t, new_t = text_of(base, path, root), text_of(new, path, root)
        uo, un = p1.units(old_t), p1.units(new_t)
        short = os.path.basename(path)
        print('== %s: %d units at %s, %d at %s' % (short, len(uo), base, len(un), new))
        for name in un:
            if name not in uo:
                print('ADDED    %s%s' % (name, '' if name in NEW_FUNCS or name.startswith('<') or name.startswith('_')
                                         else '   <- not a function part 3 adds: read'))
        for name in uo:
            if name not in un:
                print('DELETED  %s%s' % (name, '' if name in ('jet_to_dual_jet', 'dual_jet_to_jet', '_omega_squared')
                                         else '   <- part 3 deletes only the pair and _omega_squared: read'))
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
        for name in NEW_FUNCS if short == 'jets.py' else ():
            if name in un:
                print('NEW      %-36s signature # columns %s' % (name, p1.sig_columns(un[name])))
        if short == 'jets.py' and 'data_metric' in un:
            ds = lambda t: ast.get_docstring(ast.parse(t).body[0], clean=False)
            print('data_metric docstring byte for byte the base\'s: %s' % (ds(uo['data_metric']) == ds(un['data_metric'])))
        old_lines = set(old_t.splitlines())
        for k, line in enumerate(new_t.splitlines()):
            if len(line) > 120 and line not in old_lines:
                print('LONG     %s:%d (%d) %s' % (short, k + 1, len(line), line.strip()[:90]))
    # __all__
    for label, t in (('base', text_of(base, JETS, root)), ('new', text_of(new, JETS, root))):
        tree = ast.parse(t)
        for node in tree.body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', '') == '__all__':
                names = [e.value for e in node.value.elts]
                print('__all__ %s: %s' % (label, names))
                if label == 'new':
                    defs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
                    print('   missing from the module: %s; new functions not in __all__: %s' % (
                        sorted(set(names) - defs), sorted(set(NEW_FUNCS) - set(names))))


# ------------------------------------------------------------------------------------------------ the prose blocks
def section2():
    text = open(p1.PROSE).read()
    s2 = text[text.index('## 2. Part 3'):text.index('## 3. Part 2')]
    return s2[:s2.index('### 2.8')]                 # 2.8 and 2.9 are accounts, not text for the code


def mode_of(paragraph):
    '''Before / After from the introducing paragraph: its last sentence's first before/after word; else its first;
    else 'after' (a new function's text: "**`name`:**", "The headers ...").'''
    para = ' '.join(paragraph.split())
    sentences = re.split(r'(?<=[.;])\s+(?=[A-Z`(])', para)
    for chunk in (sentences[-1], para):
        m = re.search(r'\b(before|after|Before|After)\b', chunk)
        if m:
            return m.group(1).lower()
    return 'after'


def prose_blocks():
    out, cur, para, fenced, label, mode = [], [], [], False, '', 'after'
    lines = section2().splitlines()
    for line in lines + ['']:
        if line.startswith('### '):
            label, para = line[4:], []
            continue
        if line.startswith('```'):
            if fenced:
                out.append((label, mode, 'fence', cur))
                cur, fenced = [], False
            else:
                fenced, cur = True, []
                mode = mode_of('\n'.join(para)) if para else 'after'
                para = []
            continue
        if fenced:
            cur.append(line)
            continue
        if line.startswith('    '):
            if not cur:
                mode = mode_of('\n'.join(para)) if para else 'after'
                para = []
            cur.append(line)
            continue
        if line.strip() == '' and cur:
            cur.append('')
            continue
        if cur:
            out.append((label, mode, 'indent', cur))
            cur = []
        if line.strip():
            para.append(line)
        elif para and not cur:
            pass
    blocks = []
    for label, mode, kind, blk in out:              # split each block at its blank lines (paragraphs)
        sub = []
        for line in blk + ['']:
            if line.strip():
                sub.append(line)
            elif sub:
                blocks.append((label, mode, kind, sub))
                sub = []
    return blocks


def regex_of(blk):
    parts = []
    for line in blk:
        line = re.sub(r'\(the line to be pasted[^)]*\)', '...', line)
        parts.append(r'.*?'.join(re.escape(p1.norm(p)) for p in p1.norm(line).split('...')))
    return re.compile(r'\s*'.join(parts), re.S)


def do_prose(new, root, verbose):
    texts = {os.path.basename(p): p1.norm(text_of(new, p, root)) for p in (JETS, FIT)}
    blocks = prose_blocks()
    afters = [p1.norm(' '.join(b)) for _, m, _, b in blocks if m == 'after']
    counts = {}
    for label, mode, kind, blk in blocks:
        rx = regex_of(blk)
        where = [name for name, t in texts.items() if rx.search(t)]
        if mode == 'after':
            tag = 'FOUND' if where else 'MISSING'
        else:
            normb = p1.norm(' '.join(blk))
            tag = ('KEPT' if any(normb in a for a in afters) else 'STALE') if where else 'ABSENT'
        counts[tag] = counts.get(tag, 0) + 1
        if verbose or tag in ('MISSING', 'STALE'):
            print('%-7s %-6s %-30s %s%s' % (tag, mode, label[:30], p1.norm(blk[0])[:60],
                                            (' [in %s]' % ', '.join(where)) if where else ''))
        if tag == 'MISSING':
            k = len(blk)
            while k > 0 and not any(regex_of(blk[:k]).search(t) for t in texts.values()):
                k -= 1
            print('        found through line %d of %d; departs at: %s' % (k, len(blk), blk[k] if k < len(blk) else ''))
    print('prose blocks of section 2.0 to 2.7: %s (after: FOUND/MISSING; before: ABSENT/STALE/KEPT)' % counts)


def do_sigs(new, root):
    t = text_of(new, JETS, root)
    n_ok = n = 0
    text = section2()
    for fence in re.findall(r'```python\n(.*?)```', text, re.S):
        if 'def ' not in fence:
            continue
        for chunk in re.split(r'\n(?=def )', fence.strip('\n')):
            chunk = chunk.rstrip('\n')
            name = chunk.split('(')[0][4:]
            if not chunk.startswith('def ') or name not in NEW_FUNCS:     # 2.0's _metric fences are fragments
                continue
            n += 1
            ok = chunk in t
            n_ok += ok
            print('%-5s %s' % ('EXACT' if ok else 'DIFF', name))
            if not ok:
                mm = re.search(r'^def %s\(.*?^\)[^\n]*:\n' % re.escape(name), t, re.S | re.M)
                built = mm.group(0).rstrip('\n') if mm else '(not found)'
                for line in difflib.unified_diff(chunk.splitlines(), built.splitlines(), 'prose', 'built', lineterm='',
                                                 n=0):
                    print('      ' + line)
    # check_data's y comment (two lines)
    y2 = ("        y:            typ.Any,                  # Y*, z's shape, only its C axes may be 1: probe len=d (or "
          "(d,)+...),\n                                                #   elm_shape=F+W+C+(Ni,); apply F+W+C; entries W+C")
    print('check_data y comment pair exact: %s' % (y2 in t))
    print('signatures exact: %d of %d' % (n_ok, n))


def do_kept(base, new, root):
    old_lines = text_of(base, JETS, root).splitlines()
    new_t = text_of(new, JETS, root)
    mod = ast.parse(new_t).body[0]
    new_doc = new_t.splitlines()[mod.lineno - 1:mod.end_lineno]
    wanted = []
    for part in UNCHANGED_MODULE_LINES.split(','):
        a, _, b = part.strip().partition('-')
        wanted += list(range(int(a), int(b or a) + 1))
    seq = [old_lines[k - 1] for k in wanted]
    pos, missing = 0, []
    for k, line in zip(wanted, seq):
        try:
            pos = new_doc.index(line, pos) + 1
        except ValueError:
            missing.append(k)
    print('module docstring: %d lines listed unchanged; found in order: %d; missing: %s' % (len(wanted),
                                                                                            len(wanted) - len(missing),
                                                                                            missing))
    print('module docstring lines over 120: %s' % [i + mod.lineno for i, l in enumerate(new_doc) if len(l) > 120])
    lines = new_t.splitlines()
    bad, state = [], 'prose'                        # 'example': after a >>> line, until a blank line
    quotes = ('"' * 3, "'" * 3)
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith('>>>'):
            if state == 'prose' and i > 0 and lines[i - 1].strip() and set(lines[i - 1].strip()) != {'-'}:
                bad.append(i + 1)
            state = 'example'
        elif not stripped or stripped.startswith(quotes) or stripped.endswith(quotes):
            state = 'prose'
    print('a >>> line right after a prose line (no blank line between): %s' % bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='367f3e3e')
    ap.add_argument('--new', default='WORKTREE')
    ap.add_argument('--root', default=REPO)
    ap.add_argument('mode', choices=('units', 'prose', 'sigs', 'kept', 'files'))
    ap.add_argument('--diff', action='store_true')
    ap.add_argument('-v', action='store_true')
    ap.add_argument('paths', nargs='*')
    a = ap.parse_args()
    if a.mode == 'units':
        do_units(a.base, a.new, a.root, a.diff)
    elif a.mode == 'prose':
        do_prose(a.new, a.root, a.v)
    elif a.mode == 'sigs':
        do_sigs(a.new, a.root)
    elif a.mode == 'kept':
        do_kept(a.base, a.new, a.root)
    else:
        p1.do_files(a.base, a.root, a.paths)


if __name__ == '__main__':
    main()
