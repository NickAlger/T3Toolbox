#!/usr/bin/env python3
"""K3 reviewer: an audit of the converted tests, by class -- a mechanical conversion (the same check through
`tuple(index)`, a literal of another container, an exception type moved by the rule of 85c) against a weakened test.

    python3 k3_conversion_audit.py BASE_ROOT NEW_ROOT [--files tests/a.py ...] [--show OTHER|ALL]

BASE_ROOT: a `git archive` of the tree before K3 (t3toolbox/ tests/); NEW_ROOT: the tree under review.
Two independent readings:

 1. Per test function (ast, `Class::name`): the number of assertions (self.assert*, np.testing.*, `assert`,
    assertRaises / assertRaisesRegex context managers), of subTest calls and of loop iterations' literal cases
    (elements of tuple/list literals iterated by a `for` in the test), before and after. A test deleted, renamed, or
    with fewer assertions / subTests / literal cases is FLAGGED; so is an assertRaises whose type became broader
    (Exception, BaseException) or whose regex was dropped.
 2. Per changed line (difflib over each file, paired lines of a replaced block): both sides normalized -- the
    container calls dropped (`tuple(`, `list(`, `np.array(`, `np.asarray(`, `np.stack(`, `jnp.*` likewise, and the
    matching `)`), `[`/`]` read as `(`/`)`, TypeError and ValueError read as one EXC -- and compared token by token.
    Equal after normalization: MECHANICAL (with the normalizations it took). Otherwise OTHER, printed for reading.
Exit 0; the output is the record.
"""
import argparse
import ast
import collections
import difflib
import io
import os
import tokenize

CONTAINERS = {'tuple', 'list', 'array', 'asarray', 'stack', 'unpack_index'}
ASSERT_PREFIXES = ('assert',)


def test_functions(path):
    if not os.path.exists(path):
        return {}
    tree = ast.parse(open(path, encoding='utf-8').read())
    out = {}
    for cls in [n for n in tree.body if isinstance(n, ast.ClassDef)] + [tree]:
        body = cls.body if isinstance(cls, ast.ClassDef) else [n for n in tree.body]
        for fn in body:
            if isinstance(fn, ast.FunctionDef) and fn.name.startswith('test'):
                key = '%s::%s' % (cls.name if isinstance(cls, ast.ClassDef) else '', fn.name)
                out[key] = profile(fn)
    return out


def profile(fn):
    p = collections.Counter()
    raises = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Assert):
            p['assert'] += 1
        elif isinstance(node, ast.Call):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, 'id', '')
            if name.startswith(ASSERT_PREFIXES) or (isinstance(node.func, ast.Attribute)
                                                    and ast.unparse(node.func).startswith('np.testing')):
                p['assert'] += 1
            if name in ('assertRaises', 'assertRaisesRegex'):
                exc = ast.unparse(node.args[0]) if node.args else '?'
                regex = ast.unparse(node.args[1]) if name == 'assertRaisesRegex' and len(node.args) > 1 else None
                raises.append((exc, regex))
            if name == 'subTest':
                p['subTest'] += 1
        elif isinstance(node, ast.For) and isinstance(node.iter, (ast.Tuple, ast.List)):
            p['literal cases'] += len(node.iter.elts)
    p['raises'] = len(raises)
    return p, raises


def norm_tokens(line):
    try:
        toks = [t for t in tokenize.generate_tokens(io.StringIO(line.strip() + '\n').readline)
                if t.type not in (tokenize.NEWLINE, tokenize.NL, tokenize.ENDMARKER, tokenize.COMMENT,
                                  tokenize.INDENT, tokenize.DEDENT)]
    except (tokenize.TokenError, IndentationError):
        return None, set()
    out, used, skip_close = [], set(), []
    depth = 0
    i = 0
    while i < len(toks):
        t = toks[i]
        s = t.string
        if t.type == tokenize.NAME and s in CONTAINERS and i + 1 < len(toks) and toks[i + 1].string == '(':
            if out and out[-1] == '.':                  # np.array( -> drop 'np' '.' too
                out.pop()
                if out and out[-1] in ('np', 'jnp', 'numpy'):
                    out.pop()
            used.add(s)
            depth += 1
            skip_close.append(depth)
            i += 2
            continue
        if s in ('(', '['):
            depth += 1
            out.append('(')
        elif s in (')', ']'):
            if skip_close and skip_close[-1] == depth:
                skip_close.pop()
            else:
                out.append(')')
            depth -= 1
        elif s in ('TypeError', 'ValueError'):
            out.append('EXC')
            used.add('exc-type')
        else:
            out.append(s)
        i += 1
    return out, used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('base')
    ap.add_argument('new')
    ap.add_argument('--files', nargs='*')
    ap.add_argument('--show', default='OTHER')
    args = ap.parse_args()
    files = args.files
    if not files:
        files = []
        for root in (args.base, args.new):
            for dp, _, fs in os.walk(os.path.join(root, 'tests')):
                files += [os.path.relpath(os.path.join(dp, f), root) for f in fs if f.endswith('.py')]
        files = sorted(set(files))
    flags, classes = [], collections.Counter()
    for rel in files:
        a_path, b_path = os.path.join(args.base, rel), os.path.join(args.new, rel)
        a_text = open(a_path, encoding='utf-8').read() if os.path.exists(a_path) else ''
        b_text = open(b_path, encoding='utf-8').read() if os.path.exists(b_path) else ''
        if a_text == b_text:
            continue
        # 1. per test function
        A, B = test_functions(a_path), test_functions(b_path)
        for key in sorted(set(A) | set(B)):
            if key not in B:
                flags.append('%s %s: DELETED (or renamed)' % (rel, key))
                continue
            if key not in A:
                flags.append('%s %s: new' % (rel, key))
                continue
            (pa, ra), (pb, rb) = A[key], B[key]
            for what in ('assert', 'subTest', 'literal cases', 'raises'):
                if pb[what] < pa[what]:
                    flags.append('%s %s: fewer %s (%d -> %d)' % (rel, key, what, pa[what], pb[what]))
            for (ea, xa), (eb, xb) in zip(ra, rb):
                if eb in ('Exception', 'BaseException') and ea not in ('Exception', 'BaseException'):
                    flags.append('%s %s: assertRaises broadened %s -> %s' % (rel, key, ea, eb))
                if xa is not None and xb is None:
                    flags.append('%s %s: regex dropped (%s)' % (rel, key, xa))
                if ea != eb:
                    classes['exception type changed'] += 1
        # 2. per changed line
        al, bl = a_text.split('\n'), b_text.split('\n')
        sm = difflib.SequenceMatcher(None, al, bl, autojunk=False)
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op == 'equal':
                continue
            if op == 'replace' and (i2 - i1) == (j2 - j1):
                for a, b in zip(al[i1:i2], bl[j1:j2]):
                    na, ua = norm_tokens(a)
                    nb, ub = norm_tokens(b)
                    if na is not None and na == nb:
                        classes['MECHANICAL ' + '+'.join(sorted(ua | ub))] += 1
                        if args.show == 'ALL':
                            print('MECH  %s:%d\n   - %s\n   + %s' % (rel, j1 + 1, a.strip(), b.strip()))
                    else:
                        classes['OTHER replaced line'] += 1
                        if args.show in ('OTHER', 'ALL'):
                            print('OTHER %s:%d\n   - %s\n   + %s' % (rel, j1 + 1, a.strip(), b.strip()))
            else:
                classes['OTHER %s block' % op] += 1
                if args.show in ('OTHER', 'ALL'):
                    print('OTHER %s %s:%d-%d / %d-%d' % (op, rel, i1 + 1, i2, j1 + 1, j2))
                    for a in al[i1:i2]:
                        print('   - %s' % a.strip())
                    for b in bl[j1:j2]:
                        print('   + %s' % b.strip())
    print('== flags (%d)' % len(flags))
    for f in flags:
        print('FLAG', f)
    print('== line classes')
    for k, n in sorted(classes.items()):
        print('   %5d  %s' % (n, k))


if __name__ == '__main__':
    main()
