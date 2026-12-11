#!/usr/bin/env python3
"""Paste the texts of k4/prose_edits.md §4 into a tree (or, with --before, print the current docstrings they replace).

    python3 prose4_apply.py TREE                 # applies every DOC and PAIR block of §4; each PAIR's OLD exactly once
    python3 prose4_apply.py --before REPO        # the DOC targets' current docstrings (the "before" texts), markdown
    python3 prose4_apply.py TREE --proto         # on the prototype: a PAIR whose OLD the prototype already changed is
                                                 #   skipped and named

Blocks: '<!-- DOC file::Class.method -->' then a ```text fence: the docstring as it reads, dedented; it replaces the
object's docstring (found by ast), re-indented to the body, closed with its quotes on a line of their own when it has
more than one paragraph. '<!-- PAIR file -->' then a ```text fence: OLD, a line '=== NEW', NEW.
"""
import ast
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROSE = os.path.join(HERE, 'prose_edits.md')


def blocks():
    text = open(PROSE).read()
    sec = text[text.index('## 4. The other texts that change'):text.index('## 5. The ways of asking for entries')]
    for m in re.finditer(r'<!-- (DOC|PAIR) (\S+) -->\n```text\n(.*?)\n```\n', sec, re.S):
        yield m.group(1), m.group(2), m.group(3)


def find(tree, qual):
    node, parts = tree, qual.split('.')
    for name in parts:
        node = next(n for n in ast.iter_child_nodes(node)
                    if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name)
    return node


def doc_span(src, qual):
    tree = ast.parse(src)
    node = find(tree, qual)
    first = node.body[0]
    assert isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str)
    return first.lineno, first.end_lineno, first.col_offset


def apply(tree_root):
    for kind, target, body in blocks():
        if kind == 'DOC':
            path, qual = target.split('::')
            p = os.path.join(tree_root, path)
            src = open(p).read()
            try:
                a, b, col = doc_span(src, qual)
            except StopIteration:                         # a new object: its code step brings it with this text
                print('prose4_apply: no object yet (new; pasted with its code):', target)
                continue
            lines = src.split('\n')
            ind = ' ' * col
            text = body.split('\n')
            out = [ind + '"""' + text[0]] + [(ind + l) if l.strip() else '' for l in text[1:]]
            if len(text) > 1 and '' in text:
                out.append(ind + '"""')
            else:
                out[-1] += '"""'
            lines[a - 1:b] = out
            open(p, 'w').write('\n'.join(lines))
        else:
            p = os.path.join(tree_root, target)
            old, new = body.split('\n=== NEW\n')
            src = open(p).read()
            if PROTO and src.count(old) == 0:
                print('prose4_apply: skipped on the prototype (its own edit is there):', target, old.split(chr(10))[0][:80])
                continue
            assert src.count(old) == 1, (target, src.count(old), old[:100])
            open(p, 'w').write(src.replace(old, new))
    print('prose4_apply: done')


def before(repo):
    for kind, target, body in blocks():
        if kind != 'DOC':
            continue
        path, qual = target.split('::')
        src = open(os.path.join(repo, path)).read()
        try:
            a, b, col = doc_span(src, qual)
        except StopIteration:
            print('### %s\n\n(new: no docstring before)\n' % target)
            continue
        old = '\n'.join(l[col:] if l.startswith(' ' * col) else l for l in src.split('\n')[a - 1:b])
        print('### %s (`%s:%d-%d`)\n\n```text\n%s\n```\n' % (target, path, a, b, old))


PROTO = '--proto' in sys.argv
if sys.argv[1] == '--before':
    before(os.path.abspath(sys.argv[2]))
else:
    apply(os.path.abspath(sys.argv[1]))
