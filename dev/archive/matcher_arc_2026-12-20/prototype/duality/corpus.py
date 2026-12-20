"""Re-extract the signature comments of the CURRENT tree, and pull the algebraic type out of each.

Reuses the extractor of ``dev/validator/tools/extract_signature_comments.py`` (imported, its ``main`` not run, so
``survey/signature_corpus.jsonl`` is not overwritten). Read-only over the library.

    python corpus.py            # writes typed_comments.txt here
"""
import ast
import collections
import importlib.util
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
TOOLS = os.path.join(REPO, 'dev', 'validator', 'tools')

# The type vocabulary of the comments (glossary "Symbols"; signature_style.md "Types, in the sampling signatures").
TYPE_ATOM = r'(?:[PVXYE](?:_in_i|_i)?\*?|ℝ|index\^d)'
TYPE_RE = re.compile(r'%s(?:⊗%s)*' % (TYPE_ATOM, TYPE_ATOM))
# A type is the comment's first comma/semicolon-delimited token, or the token right after a role ("z: P⊗V_i*, ...").
HEAD_RE = re.compile(r'^\s*(?:(?P<role>[^:,;=()|]{1,60}?)\s*:\s*)?(?P<type>%s)\s*(?:[,;]|$)' % TYPE_RE.pattern)


class _Namespace:
    def __init__(self, d):
        self.__dict__.update(d)


def _load_extractor():
    '''The extractor's classes and helpers, WITHOUT running it. Its module ended in a bare ``main()`` (no
    ``__name__`` guard) that writes ``survey/signature_corpus.jsonl``; importing it once did exactly that (see
    I_duality_lint.md, "An incident"). A guard was added at 16:36 by someone else. Either way its source is executed
    under a module name that is not ``'__main__'``, with a bare trailing ``main()`` removed, and ``OUT`` pointed at a
    path that is never written; any other ending is refused.'''
    src = open(os.path.join(TOOLS, 'extract_signature_comments.py'), encoding='utf-8').read()
    lines = src.rstrip().splitlines()
    if lines[-1] == 'main()':                                   # the old form: a bare call at column 0
        body = lines[:-1]
    elif lines[-1].strip() == 'main()' and lines[-2].startswith('if __name__ =='):   # the guarded form
        body = lines
    else:
        raise RuntimeError('the extractor changed: refusing to execute it')
    namespace = {'__name__': '_extract_sig_no_main', '__file__': os.path.join(TOOLS, 'x.py')}
    argv, sys.argv = sys.argv, [sys.argv[0], REPO]
    try:
        exec(compile('\n'.join(body) + '\n', 'extract_signature_comments.py', 'exec'), namespace)
    finally:
        sys.argv = argv
    namespace['OUT'] = os.devnull
    return _Namespace(namespace)


def extract(repo=REPO):
    '''Every signature comment of t3toolbox/ in the tree as it is now: a list of records.'''
    ex = _load_extractor()
    recs, funcs = [], []
    base = os.path.join(repo, 't3toolbox')
    for dp, dn, fn in os.walk(base):
        dn[:] = sorted(d for d in dn if d != '__pycache__')
        for f in sorted(fn):
            if f.endswith('.py'):
                path = os.path.join(dp, f)
                src = open(path, encoding='utf-8').read()
                ex.V(os.path.relpath(path, repo), src, ex.comment_map(src), recs, funcs).visit(ast.parse(src))
    return recs


def algebraic_type(comment):
    '''(role, type) of a comment, or (role, None). The type is a string such as ``P*⊗V_i``, ``Y*``, ``X``.'''
    if not comment:
        return None, None
    m = HEAD_RE.match(comment)
    if not m:
        return None, None
    return (m.group('role') or None), m.group('type')


def typed_records(recs):
    out = []
    for r in recs:
        role, ty = algebraic_type(r['comment'])
        if ty is not None:
            out.append(dict(r, role=role, type=ty))
    return out


def main():
    recs = extract()
    typed = typed_records(recs)
    by_file = collections.Counter(r['file'] for r in typed)
    lines = ['# typed signature comments in the current tree: %d of %d comments (%d records)'
             % (len(typed), sum(1 for r in recs if r['comment']), len(recs)), '']
    for f, n in by_file.most_common():
        lines.append('%4d  %s' % (n, f))
    lines.append('')
    for r in typed:
        lines.append('%s:%d  %s  %s %s  [%s]  %s' % (r['file'], r['line'], r['qualname'], r['kind'], r['name'],
                                                    r['type'], r['comment']))
    with open(os.path.join(HERE, 'typed_comments.txt'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines[:3 + len(by_file)]))


if __name__ == '__main__':
    main()
