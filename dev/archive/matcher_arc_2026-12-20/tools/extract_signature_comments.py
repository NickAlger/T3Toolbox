#!/usr/bin/env python
"""Extract signature contract comments from every .py under t3toolbox/.

Output: dev/validator/survey/signature_corpus.jsonl (one record per param / return element / field).
Read-only over the library. Usage: python extract_signature_comments.py [repo_root]
"""
import ast, io, json, sys, tokenize, collections, os

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
OUT = os.path.join(ROOT, 'dev', 'validator', 'survey', 'signature_corpus.jsonl')


def comment_map(src):
    """line -> (col, text_without_hash, comment_only)"""
    out = {}
    lines = src.splitlines()
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT:
                ln, col = tok.start
                before = lines[ln - 1][:col]
                out[ln] = (col, tok.string[1:].strip(), before.strip() == '')
    except tokenize.TokenError:
        pass
    return out


def trailing_comment(cm, line, end_limit):
    """Comment on `line`, plus following comment-only continuation lines (up to end_limit)."""
    if line not in cm or cm[line][2]:
        return None, False
    col, text, _ = cm[line]
    parts = [text]
    ln = line + 1
    cont = False
    while ln <= end_limit and ln in cm and cm[ln][2] and cm[ln][0] >= col:
        parts.append(cm[ln][1])
        cont = True
        ln += 1
    return ' '.join(parts), cont


class V(ast.NodeVisitor):
    def __init__(self, path, src, cm, recs, funcs):
        self.path, self.src, self.cm, self.recs, self.funcs = path, src, cm, recs, funcs
        self.stack = []  # (kind, name)
        self.lines = src.splitlines()

    def seg(self, node):
        if node is None:
            return None
        # (ast col offsets are utf-8 byte offsets; lines here are str -> encode for exactness)
        L = self.lines
        if node.lineno == node.end_lineno:
            b = L[node.lineno - 1].encode()
            return b[node.col_offset:node.end_col_offset].decode()
        first = L[node.lineno - 1].encode()[node.col_offset:].decode()
        last = L[node.end_lineno - 1].encode()[:node.end_col_offset].decode()
        return '\n'.join([first] + L[node.lineno:node.end_lineno - 1] + [last])

    def qual(self, name):
        return '.'.join([n for _, n in self.stack] + [name])

    def visit_ClassDef(self, node):
        decos = [self.seg(d) for d in node.decorator_list]
        bases = [self.seg(b) for b in node.bases]
        is_dc = any('dataclass' in (d or '') for d in decos) or any('NamedTuple' in (b or '') for b in bases)
        for st in node.body:
            if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
                c, cont = trailing_comment(self.cm, st.end_lineno, st.end_lineno + 5)
                if c is not None:
                    self.recs.append(dict(file=self.path, qualname=self.qual(node.name), line=st.lineno, kind='field',
                                          name=st.target.id, annotation=self.seg(st.annotation),
                                          default=self.seg(st.value), comment=c, continued=cont, nested=False,
                                          is_dataclass_or_namedtuple=is_dc))
        self.stack.append(('class', node.name))
        self.generic_visit(node)
        self.stack.pop()

    def visit_FunctionDef(self, node):
        nested = any(k == 'func' for k, _ in self.stack)
        qn = self.qual(node.name)
        self.funcs.append((self.path, qn, node.lineno, nested))
        a = node.args
        defaults = {}
        pos = a.posonlyargs + a.args
        for arg, d in zip(pos[len(pos) - len(a.defaults):], a.defaults):
            defaults[id(arg)] = d
        for arg, d in zip(a.kwonlyargs, a.kw_defaults):
            if d is not None:
                defaults[id(arg)] = d
        allargs = [(x, 'pos') for x in pos] + ([(a.vararg, '*')] if a.vararg else []) + \
                  [(x, 'kwonly') for x in a.kwonlyargs] + ([(a.kwarg, '**')] if a.kwarg else [])
        ret_start = node.returns.lineno if node.returns else None
        sig_end = node.body[0].lineno - 1
        # end of signature: line of the colon = returns.end_lineno or last arg end
        for arg, how in allargs:
            d = defaults.get(id(arg))
            end = d.end_lineno if d is not None else arg.end_lineno
            c, cont = trailing_comment(self.cm, end, sig_end)
            self.recs.append(dict(file=self.path, qualname=qn, line=arg.lineno, kind='param', name=arg.arg,
                                  annotation=self.seg(arg.annotation), default=self.seg(d), comment=c,
                                  continued=cont, nested=nested, argkind=how, def_line=node.lineno))
        if node.returns is not None:
            r0, r1 = node.returns.lineno, node.returns.end_lineno
            got = False
            ln = r0
            while ln <= r1:
                if ln in self.cm and not self.cm[ln][2]:
                    c, cont = trailing_comment(self.cm, ln, r1 + 0)
                    code = self.lines[ln - 1][:self.cm[ln][0]].strip()
                    self.recs.append(dict(file=self.path, qualname=qn, line=ln, kind='return', name='->',
                                          annotation=code, default=None, comment=c, continued=cont, nested=nested, def_line=node.lineno))
                    got = True
                ln += 1
            # comment after the closing colon of a multi-line return annotation
            if not got:
                self.recs.append(dict(file=self.path, qualname=qn, line=r0, kind='return', name='->',
                                      annotation=self.seg(node.returns), default=None, comment=None,
                                      continued=False, nested=nested, def_line=node.lineno))
        self.stack.append(('func', node.name))
        self.generic_visit(node)
        self.stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef


def main():
    recs, funcs = [], []
    base = os.path.join(ROOT, 't3toolbox')
    files = []
    for dp, dn, fn in os.walk(base):
        dn[:] = [d for d in dn if d != '__pycache__']
        for f in fn:
            if f.endswith('.py'):
                files.append(os.path.join(dp, f))
    files.sort()
    for f in files:
        rel = os.path.relpath(f, ROOT)
        src = open(f, encoding='utf-8').read()
        cm = comment_map(src)
        V(rel, src, cm, recs, funcs).visit(ast.parse(src))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w') as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + '\n')
    nf = collections.Counter(p for p, *_ in funcs)
    npar = collections.Counter(); ncm = collections.Counter(); nret = collections.Counter(); nrc = collections.Counter()
    for r in recs:
        if r['kind'] == 'param':
            npar[r['file']] += 1
            ncm[r['file']] += r['comment'] is not None
        elif r['kind'] == 'return':
            nret[r['file']] += 1
            nrc[r['file']] += r['comment'] is not None
    print(f"{'file':55s} funcs params p+cmt rets r+cmt")
    for f in sorted(nf):
        print(f"{f:55s} {nf[f]:5d} {npar[f]:6d} {ncm[f]:5d} {nret[f]:4d} {nrc[f]:5d}")
    print('TOTAL functions', len(funcs), '(nested:', sum(1 for x in funcs if x[3]), ')',
          'params', sum(npar.values()), 'params_with_comment', sum(ncm.values()),
          'return_records', sum(nret.values()), 'returns_with_comment', sum(nrc.values()),
          'fields', sum(1 for r in recs if r['kind'] == 'field'))


if __name__ == '__main__':      # importing this module must not rewrite survey/signature_corpus.jsonl
    main()
