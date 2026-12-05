#!/usr/bin/env python3
"""The `typ.Any`s K1 leaves in the signatures it touched (`K_BRIEF.md` §5): for every top-level function, method and
dataclass field of the library modules K1 changed whose header (verbatim, comments included) differs from K1's
starting tree `282b46a9`, or is new, each parameter, field and return element annotated with `typ.Any` (bare, or
inside `Optional`/`Union`/a container). `backend/sampling_definitions.py` is exempt (the maintainer). Standard library only; reads the old tree with
`git show`.

    python3 any_table.py [REPO] [--base 282b46a9]
"""
import ast
import pathlib
import subprocess
import sys

ARGS = [a for a in sys.argv[1:] if not a.startswith('--')]
REPO = pathlib.Path(ARGS[0]) if ARGS else pathlib.Path(__file__).resolve().parents[4]
BASE = sys.argv[sys.argv.index('--base') + 1] if '--base' in sys.argv else '282b46a9'
EXEMPT = {'t3toolbox/backend/sampling_definitions.py'}


def changed_modules():
    out = subprocess.run(['git', 'diff', '--name-only', BASE, '--', 't3toolbox'], cwd=REPO, capture_output=True,
                         text=True, check=True).stdout.split()
    return [p for p in out if p.endswith('.py') and p not in EXEMPT and (REPO / p).exists()]


def headers(source):
    '''{qualname: (header text, [(name, annotation text)])} for every function and method, and for each dataclass's
    annotated fields (as one pseudo-signature named Class.<fields>).'''
    tree = ast.parse(source)
    lines = source.splitlines()
    out = {}

    def raw(node):                  # the header verbatim, comments included: the def line to the line before the body
        return '\n'.join(lines[node.lineno - 1:node.body[0].lineno - 1])

    def visit(node, prefix):
        for child in getattr(node, 'body', []):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                q = prefix + child.name
                a = child.args
                params = [(p.arg, ast.unparse(p.annotation) if p.annotation else '')
                          for p in a.posonlyargs + a.args + a.kwonlyargs]
                if a.vararg:
                    params.append(('*' + a.vararg.arg, ast.unparse(a.vararg.annotation) if a.vararg.annotation else ''))
                ret = ast.unparse(child.returns) if child.returns else ''
                params.append(('return', ret))
                out[q] = (raw(child), params)
            elif isinstance(child, ast.ClassDef):
                anns = [c for c in child.body if isinstance(c, ast.AnnAssign) and isinstance(c.target, ast.Name)]
                fields = [(c.target.id, ast.unparse(c.annotation)) for c in anns]
                if fields:
                    out[prefix + child.name + '.<fields>'] = ('\n'.join(lines[c.lineno - 1] for c in anns), fields)
                visit(child, prefix + child.name + '.')
    visit(tree, '')
    return out


def main():
    rows = []
    for rel in changed_modules():
        new = headers((REPO / rel).read_text())
        try:
            old_src = subprocess.run(['git', 'show', '%s:%s' % (BASE, rel)], cwd=REPO, capture_output=True,
                                     text=True, check=True).stdout
            old = headers(old_src)
        except subprocess.CalledProcessError:
            old = {}
        for q, (text, params) in new.items():
            if q in old and old[q][0] == text:
                continue                                    # untouched by K1
            status = 'new' if q not in old else 'changed'
            for name, ann in params:
                if 'Any' in ann:
                    rows.append((rel, q, status, name, ann))
    print('typ.Any in the signatures K1 touched (k1/any_table.py, base %s): %d' % (BASE, len(rows)))
    print('| module | signature | new/changed | parameter | annotation |')
    print('|---|---|---|---|---|')
    for rel, q, status, name, ann in rows:
        print('| `%s` | `%s` | %s | `%s` | `%s` |' % (rel.replace('t3toolbox/', ''), q, status, name, ann))


if __name__ == '__main__':
    main()
