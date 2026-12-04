#!/usr/bin/env python
"""Census of the shape-comment language, from survey/signature_corpus.jsonl.

Writes survey/census_data.json and survey/A_census_auto.md (tables), prints headline numbers.
"""
import json, re, os, collections, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
SURV = os.path.join(ROOT, 'dev', 'validator', 'survey')
R = [json.loads(l) for l in open(os.path.join(SURV, 'signature_corpus.jsonl'))]

# --------------------------------------------------------------------------------------
# Rough "as-written" grammar for shape expressions
#   expr  := term ('+' term)*
#   term  := '...' | '[' IDENT ']' | '(' [elem (',' elem)* [',']] ')' | atom
#   elem  := arith | '.' | '...'
#   arith := atom (('+'|'-'|'*'|'/') atom)*
#   atom  := NUMBER | IDENT ['(' arith (',' arith)* ')'] | '(' arith ')'
# --------------------------------------------------------------------------------------
IDENT = re.compile(r"[A-Za-zα-ωΑ-Ω_][A-Za-z_0-9'α-ωΑ-Ω]*")
NUM = re.compile(r"\d+")


class P:
    def __init__(self, s, i=0):
        self.s, self.i = s, i
        self.groups, self.axes, self.syn = [], [], []   # collected vocabulary

    def ws(self):
        while self.i < len(self.s) and self.s[self.i] == ' ':
            self.i += 1

    def peek(self, t):
        return self.s.startswith(t, self.i)

    def eat(self, t):
        if self.peek(t):
            self.i += len(t)
            return True
        return False

    def atom(self, ctx):
        self.ws()
        m = NUM.match(self.s, self.i)
        if m:
            self.i = m.end(); self.axes.append(m.group()) if ctx == 'tuple' else None
            return True
        m = IDENT.match(self.s, self.i)
        if m:
            self.i = m.end()
            name = m.group()
            if self.peek('('):
                save = self.i
                self.i += 1
                args = self.arith_list(')')
                if args and self.eat(')'):
                    self.syn.append('call')
                    if ctx == 'tuple': self.axes.append(name + '(..)')
                    return True
                self.i = save
                return False
            (self.axes if ctx == 'tuple' else self.groups).append(name)
            return True
        if self.peek('('):
            self.i += 1
            if self.arith(ctx) and self.eat(')'):
                self.syn.append('paren-arith')
                return True
            return False
        return False

    def arith_list(self, closer):
        ok = self.arith('arg')
        if not ok: return False
        while True:
            self.ws()
            if self.peek(','):
                self.i += 1
                self.ws()
                if self.peek(closer): return True
                if not self.arith('arg'): return False
            else:
                return True

    def arith(self, ctx):
        if not self.atom(ctx): return False
        while True:
            self.ws()
            if self.i < len(self.s) and self.s[self.i] in '+-*/×':
                op = self.s[self.i]
                save = self.i
                self.i += 1
                self.ws()
                if not self.atom(ctx):
                    self.i = save
                    return True
                self.syn.append('op' + op)
            else:
                return True

    def elem(self):
        self.ws()
        if self.eat('...'):
            self.syn.append('...'); return True
        if self.peek('.') and not self.peek('..'):
            self.i += 1; self.syn.append('.-wild'); return True
        if self.peek('?'):
            self.i += 1; return True
        return self.arith('tuple')

    def term(self):
        self.ws()
        if self.eat('...'):
            self.syn.append('...'); return True
        if self.peek('['):
            self.i += 1
            m = IDENT.match(self.s, self.i)
            if not m: return False
            self.i = m.end()
            if not self.eat(']'): return False
            self.groups.append('[' + m.group() + ']'); self.syn.append('[G]')
            return True
        if self.peek('(') :
            save = self.i
            self.i += 1
            self.ws()
            if self.eat(')'):
                self.syn.append('()'); return True
            if self.elem():
                n = 1
                self.ws()
                trailing = False
                while self.peek(','):
                    self.i += 1; self.ws()
                    if self.peek(')'):
                        trailing = True; break
                    if not self.elem():
                        self.i = save; return False
                    n += 1; self.ws()
                if self.eat(')'):
                    self.syn.append('tuple%d' % n if n < 3 else 'tuple3+')
                    if trailing and n == 1: self.syn.append('(a,)')
                    return True
            self.i = save
            return False
        # bare IDENT / number at top level (a group symbol or a scalar-shape name)
        return self.atom('top')

    def expr(self):
        if not self.term(): return False
        while True:
            self.ws()
            save = self.i
            if self.peek('+') or self.peek('×') or self.peek('x '):
                self.i += 1
                self.ws()
                if not self.term():
                    self.i = save
                    return True
            else:
                return True


def parse_prefix(s):
    p = P(s)
    ok = p.expr()
    return ok, p


# --------------------------------------------------------------------------------------
# Comment-level classification
# --------------------------------------------------------------------------------------
RX = dict(
    len_elm=re.compile(r"\blen\s*=.*\belm_shape\s*="),
    elm_only=re.compile(r"\belm_shape\s*="),
    shape_kw=re.compile(r"(?<![a-z_])shape\s*="),
    len_only=re.compile(r"\blen\s*=|\blen-"),
    stack_eq=re.compile(r"\bstack_shape\s*="),
    alg=re.compile(r"[⊗⊕ℝ]|^(?:\w+:\s*)?(?:P|X|Y|E|Vc|V_i|P_in_i)\*?\s*[,:]|index\^d"),
    role=re.compile(r"^(?!(?:True|False|None)\b)[A-Za-z_][\w ]{0,30}?[.:](?:\s|$)"),
    tag=re.compile(r"\bHOST\b|\bstatic\b|\bdtype=|\bbool\b(?! array)"),
    enum=re.compile(r"'[^']*'\s*\|\s*'[^']*'|\bNone\s*\|\s*|\|.*\|"),
    numcon=re.compile(r"\d\s*(<=|>=|<|>)|(<=|>=)\s*\w"),
    bare=re.compile(r"(?:\b[CWKFP]\b|stack_shape|\([^()]*,\s*\)|\([\w ,.+*()\-]*\))\s*\+|\+\s*(?:\(|\[|[CWKFP]\b|stack_shape)|\(d[+-]?\d*,\)"),
)

def classify(c):
    """Return (primary, features set)."""
    f = set()
    if c is None or c.strip() == '': return 'none', f
    for k in ('alg', 'role', 'tag', 'enum', 'numcon', 'stack_eq'):
        if RX[k].search(c): f.add(k)
    if RX['len_elm'].search(c): prim = 'len+elm_shape'
    elif RX['elm_only'].search(c): prim = 'elm_shape (no len)'
    elif RX['shape_kw'].search(c): prim = 'shape='
    elif RX['bare'].search(c): prim = 'bare shape expr (no keyword)'
    elif RX['len_only'].search(c): prim = 'len= only'
    elif 'enum' in f and "'" in c: prim = 'enumeration'
    elif 'numcon' in f: prim = 'numeric constraint'
    elif 'tag' in f: prim = 'tag only'
    else: prim = 'prose only'
    return prim, f


def shape_exprs(c):
    """Extract (keyword, expression text start index) for each shape expression in comment c."""
    out = []
    for m in re.finditer(r"(?:elm_shape|(?<![a-z_])shape|stack_shape)\s*=\s*", c):
        out.append(('kw:' + m.group().split('=')[0].strip(), m.end()))
    if not out:
        # bare: skip role prefix / algebraic prefix, find first spot where an expression starts
        m = RX['bare'].search(c)
        if m:
            # back up to the start of the token containing the match
            i = m.start()
            while i > 0 and (c[i - 1] not in ' ,:;'):
                i -= 1
            out.append(('bare', i))
    return out


def strict_parse_comment(c):
    """Whole-comment strict grammar:  [role ':'|'.'] [algtype ','] [len '=' lenexpr ','] (shape|elm_shape '=')? expr [',' tags]"""
    s = c.strip()
    s = re.sub(r"^[A-Za-z_][\w ]{0,30}?[.:]\s+", '', s, count=1)                      # role
    s = re.sub(r"^(?:P_in_i|P|X|Y|E|Vc|V_i)\*?(?:⊗V_i\*?|⊗\w+\*?)?\s*,\s*", '', s, count=1)  # algtype
    s = re.sub(r"^len\s*=\s*[\w+\-*() ]+?\s*,\s*", '', s, count=1)
    s = re.sub(r"^(?:elm_)?shape\s*=\s*", '', s, count=1)
    ok, p = parse_prefix(s)
    if not ok: return False, s
    rest = s[p.i:].strip()
    rest = re.sub(r"^[,;.]\s*", '', rest)
    tail_ok = rest == '' or re.fullmatch(r"(HOST )?(bool|int|float)?(, ?static)?", rest) is not None
    return tail_ok, rest


def lenient_parse_comment(c):
    exprs = shape_exprs(c)
    if not exprs: return None
    allok = True
    for kw, i in exprs:
        ok, p = parse_prefix(c[i:])
        if not ok: allok = False
    return allok


# --------------------------------------------------------------------------------------
SHAPE_PRIMS = {'len+elm_shape', 'elm_shape (no len)', 'shape=', 'bare shape expr (no keyword)'}
ARR = re.compile(r"\bNDArray\b")
XREF = re.compile(r"\bsame (?:as|\w+ as)\b|\bof the type of\b|\bin \w+'s form\b|\bagrees?\b|\bmatch(?:es)?\b|\bas (?:in|for) \w+|\blike \w+\b|\bexactly\b|\bthe type of\b|\bits twin\b|\bas _?\w+$|\bidentical\b|\bconsistent\b|\bbroadcast", re.I)


def loc(r):
    return '%s:%d' % (r['file'].replace('t3toolbox/', ''), r['line'])


def md_table(rows, head):
    o = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    for r in rows:
        o.append('| ' + ' | '.join(str(x).replace('|', '\\|') for x in r) + ' |')
    return '\n'.join(o)


def main():
    out = []
    W = out.append
    R_ = [r for r in R if not (r['kind'] == 'param' and r['name'] in ('self', 'cls'))]
    for r in R_:
        r['prim'], f = classify(r['comment'])
        r['feats'] = sorted(f)
    # ---------------- (a) forms
    W('## (a) Counts by comment form\n')
    W('Corpus: `survey/signature_corpus.jsonl` (self/cls excluded). Each comment gets ONE primary form '
      '(first match in the order listed) plus orthogonal feature flags.\n')
    order = ['len+elm_shape', 'elm_shape (no len)', 'shape=', 'bare shape expr (no keyword)', 'len= only',
             'enumeration', 'numeric constraint', 'tag only', 'prose only', 'none']
    kinds = ['param', 'return', 'field']
    cnt = collections.Counter((r['kind'], r['prim']) for r in R_)
    rows = []
    for p in order:
        rows.append([p] + [cnt[(k, p)] for k in kinds] + [sum(cnt[(k, p)] for k in kinds)])
    rows.append(['**total**'] + [sum(cnt[(k, p)] for p in order) for k in kinds] + [len(R_)])
    W(md_table(rows, ['primary form', 'param', 'return', 'field', 'all']))
    W('\nNotes: "none" for a `field` is not counted (fields are only emitted when they carry a comment). '
      '"return" records are one per commented return line plus one empty record for an uncommented annotated return.\n')
    fc = collections.Counter(); 
    for r in R_:
        for f in r['feats']: fc[(r['kind'], f)] += 1
    names = {'alg': 'algebraic-type prefix / symbols (`P*⊗V_i,` `X*` `ℝ` ...)',
             'role': 'role-name prefix (`mus.` `z:` `left.`) -- regex; includes some false positives like "True: ..."',
             'tag': 'dtype/placement tag (`HOST`, `static`, `dtype=`, `bool`)',
             'enum': 'enumeration / alternatives with `|`',
             'numcon': 'numeric/ordering constraint (`1 <= .. <=`, `>= `)',
             'stack_eq': '`stack_shape = ...` style (shape stated as an equation)'}
    W('\nOrthogonal feature flags (a comment can carry several; counted over all commented records):\n')
    W(md_table([[names[f]] + [fc[(k, f)] for k in kinds] + [sum(fc[(k, f)] for k in kinds)] for f in names],
               ['feature', 'param', 'return', 'field', 'all']))
    # Specific counts
    def cnt_rx(rx, kinds_=('param', 'return', 'field')):
        rr = re.compile(rx)
        return sum(1 for r in R_ if r['comment'] and r['kind'] in kinds_ and rr.search(r['comment']))
    W('\nSelected micro-forms (all kinds):\n')
    micro = [('`len=` followed by `, elm_shape=` (comma form)', r"\blen\s*=[^,;]*,\s*elm_shape"),
             ('`len=` followed by `. elm_shape=` (period form)', r"\blen\s*=[^,;.]*\.\s*elm_shape"),
             ('`len=...  elm_shape` with only a space', r"\blen\s*=[\w+\-()*]+\s+elm_shape"),
             ('`shape =` (spaces around =)', r"(?<![a-z_])shape = "),
             ('`shape=` (no spaces)', r"(?<![a-z_])shape="),
             ('`elm_shapes` (plural, a list of per-element shapes)', r"\belm_shapes\b"),
             ('`ith elm_shape` / `[i]. shape=`', r"\bith elm_shape|\[i\]\.? shape="),
             ('`; None ...` / `None =` null convention', r"\bNone\b"),
             ('leading dtype `HOST int,` / `HOST bool,` before the shape', r"^(?:HOST )?(?:bool|int)\b.*,\s*(?:shape|C\+|\(d)"),
             ('trailing tag `HOST bool, static`', r"HOST bool, static"),
             ('trailing `static`', r"\bstatic\b"),
             ('`dtype=` form', r"\bdtype="),
             ('unicode math (⊗ ⊕ ℝ ⟨ ᵀ ρ ω)', r"[⊗⊕ℝ⟨ᵀρω−]")]
    W(md_table([[a, cnt_rx(b)] for a, b in micro], ['micro-form', 'comments']))
    # NDArray params without shape comment
    W('\n### NDArray-typed parameters with no shape comment\n')
    arr = [r for r in R_ if r['kind'] == 'param' and r['annotation'] and ARR.search(r['annotation'])]
    nosh = [r for r in arr if r['prim'] not in SHAPE_PRIMS]
    nocm = [r for r in arr if not r['comment']]
    W('NDArray-annotated params (annotation contains `NDArray`, incl. `Sequence[NDArray]`, `Tuple[NDArray,...]`, `Union`): **%d**. '
      'With a shape-bearing comment: **%d** (%.1f%%). With NO shape comment: **%d** (%.1f%%), of which NO comment at all: **%d**, '
      'a comment that carries no shape (role/prose/len-only): **%d**.\n' % (
          len(arr), len(arr) - len(nosh), 100 * (len(arr) - len(nosh)) / len(arr), len(nosh), 100 * len(nosh) / len(arr),
          len(nocm), len(nosh) - len(nocm)))
    pub = [r for r in nosh if not r['qualname'].split('.')[-1].startswith('_')]
    W('Excluding private (`_name`) functions: %d of %d NDArray params lack a shape comment.\n' % (
        len(pub), len([r for r in arr if not r['qualname'].split('.')[-1].startswith('_')])))
    byf = collections.Counter(r['file'] for r in nosh)
    totf = collections.Counter(r['file'] for r in arr)
    W(md_table([[f.replace('t3toolbox/', ''), n, totf[f]] for f, n in byf.most_common(15)],
               ['file', 'NDArray params w/o shape comment', 'NDArray params']))
    W('\nWhat the shape-less NDArray params look like (first-word of comment, or "(none)"):\n')
    W('Top uncommented names: ' + ', '.join('`%s` x%d' % (n, c) for n, c in collections.Counter(r['name'] for r in nocm).most_common(15)) + '\n')
    # ---------------- (b) vocabulary
    G = collections.Counter(); A = collections.Counter(); Y = collections.Counter()
    lenx = collections.Counter(); tags = collections.Counter()
    nexpr = 0; fails = []
    pexpr = collections.Counter()
    for r in R_:
        c = r['comment']
        if not c: continue
        for m in re.finditer(r"\blen\s*=\s*([^,;]+?)(?=,|;|$|\.\s)", c):
            lenx[m.group(1).strip()] += 1
        for m in re.finditer(r"\bHOST\b|\bstatic\b|\bdtype=\w+|\bbool\b|\bint\b|\bfloat\b", c):
            tags[m.group()] += 1
        for kw, i in shape_exprs(c):
            ok, p = parse_prefix(c[i:])
            nexpr += 1
            if ok:
                G.update(p.groups); A.update(p.axes); Y.update(p.syn)
                pexpr[c[i:i + p.i].strip()] += 1
            else:
                fails.append((r, c[i:i + 40]))
    W('\n## (b) Vocabulary actually used inside shape expressions\n')
    W('Extracted with the rough parser in `census.py` from every shape expression (after `elm_shape=` / `shape=` / `stack_shape =`, or a bare expression): %d expressions, %d parse. Top-level identifiers are "group" symbols (zero or more axes); identifiers inside `( ... )` tuples are single-axis symbols.\n' % (nexpr, nexpr - len(fails)))
    W('### Group symbols (top level of `+` concatenation)\n')
    W(md_table([[k, v] for k, v in G.most_common(45)], ['symbol', 'count']))
    W('\nSymbols appearing once or twice are mostly prose words caught by the bare-expression parser (`broadcastable`, `common`, `relative` ...).\n')
    W('\n### Single-axis symbols (inside tuples)\n')
    W(md_table([[k, v] for k, v in A.most_common(90)], ['symbol', 'count']))
    W('\n(`rR(..)`, `r(..)`, `N(..)` etc. are the offset forms `rR(i+1)`, `r(i+1)`, `N(d-1)`; the argument is `i+1`, `d-1`.)\n')
    W('\n### Syntax / operators\n')
    W(md_table([[k, v] for k, v in Y.most_common()], ['construct', 'count']))
    W('\nLegend: `tupleN` = parenthesised axis tuple with N elements; `(a,)` = trailing-comma singleton such as `(Ni,)`; `[G]` = optional group `[K]`, `[W]`; `call` = function-call or offset form `rL(i+1)`, `min(F_in_i, F)`; `op+/-/*` = arithmetic inside a tuple/call.\n')
    W('\n### Length expressions (`len=...`)\n')
    W(md_table([[k, v] for k, v in lenx.most_common(25)], ['len expression', 'count']))
    W('\n### dtype / placement tags (word-level counts, all comments)\n')
    W(md_table([[k, v] for k, v in tags.most_common(12)], ['token', 'count']))
    W('\n### The 40 most common whole shape expressions (as written)\n')
    W(md_table([['`%s`' % k, v] for k, v in pexpr.most_common(40)], ['expression', 'count']))
    # ---------------- (c) variants (counts only here; prose appended by hand)
    W('\n## (c-auto) Variant counters\n')
    def ex_rx(rx, n=3, kinds_=('param', 'return', 'field')):
        rr = re.compile(rx)
        hits = [r for r in R_ if r['comment'] and r['kind'] in kinds_ and rr.search(r['comment'])]
        return len(hits), hits[:n]
    variants = [
        ('stack as `stack_shape`', r"\bstack_shape\b"),
        ('stack as `C` (group letter)', r"(?<![\w])C\s*\+|\+\s*C\b"),
        ('stack as prose "stack" / "leading stack"', r"\b(?:leading )?stack\b(?!_)"),
        ('stack as `...` ellipsis', r"\(\.\.\.,|\.\.\.\+|^\.\.\."),
        ('stack as `lead`', r"\blead\b"),
        ('stack as `K+C` / `W+K+C` product written literally', r"\bK\+C\b|\bW\+K\+C\b"),
        ('optional group `[K]`/`[W]`', r"\[[KW]\]"),
        ('jet box `F`', r"\bF\+|\+F\b|\bF\b"),
        ('jet box `F_in_i` / `F_in`', r"\bF_in"),
        ('P as jet group', r"\bP\+|\(P,|\bP\b(?!\*)"),
        ('mode index written `i` in name (`Ni`, `nDi`)', r"\b[nNr][A-Za-z]?i\b"),
        ('mode index written `_i` (`r_i`, `n_i`, `M_j`)', r"\b[nNrM]_[ij]\b"),
        ('mode index `[i]` subscript on array name', r"\w\[i\]"),
        ('offset `(i+1)` written `r(i+1)`', r"\w\(i\+1\)"),
        ('offset written `r_{i+1}` / `ri+1` / `i1`', r"_\{i\+1\}|\bri\+1|\bi1\b"),
        ('`d` leading stacked axis `(d,)+...`', r"\(d,\)\s*\+|\(d\+1,\)\s*\+"),
        ('dots as wildcard axes `(.., r)` / `(...,N,M)` / `(., xi, .)`', r"\(\.\.?\.?,|,\s*\.\.?\.?\)|\(\., "),
        ('prose "scalar unstacked" / "0-d when unstacked"', r"unstacked|0-d"),
        ('prose "any layout"/"any shape"/"anything"', r"\bany (?:layout|shape|stack)|\barbitrary\b"),
        ('`HOST` tag before shape vs after', r"^HOST"),
        ('Unicode in comments (⊗ ℝ ᵀ ⟨ ...)', r"[⊗⊕ℝ⟨ᵀ]"),
    ]
    rows = []
    for name, rx in variants:
        n, h = ex_rx(rx)
        rows.append([name, n, '; '.join('%s `%s`' % (loc(x), x['comment'][:60].replace('`', "'")) for x in h)])
    W(md_table(rows, ['variant', 'comments', 'examples (file:line  comment)']))
    # cross-arg prose
    W('\n### Cross-argument statements written as prose\n')
    xs = [r for r in R_ if r['comment'] and XREF.search(r['comment'])]
    W('%d comments contain a cross-reference phrase (regex `same as|of the type of|in r\'s form|agree|match|exactly|broadcast|...`). First 40 distinct:\n' % len(xs))
    seen = set(); k = 0
    for r in xs:
        if r['comment'] in seen: continue
        seen.add(r['comment']); k += 1
        if k > 40: break
        W('- %s `%s`  -- `%s`' % (loc(r), r['name'], r['comment'][:200]))
    # ---------------- (d) parse rate
    W('\n## (d) Could a formal grammar parse these AS WRITTEN?\n')
    sc = [r for r in R_ if r['comment'] and shape_exprs(r['comment'])]
    strict = []; delim = []; lenient = []; rest_cnt = collections.Counter()
    for r in sc:
        c = r['comment']
        ok, rest = strict_parse_comment(c)
        r['strict'] = ok
        # every expression parses and ends at a delimiter / end
        good = True; anyfail = False
        for kw, i in shape_exprs(c):
            ok2, p = parse_prefix(c[i:])
            if not ok2: good = False; anyfail = True; break
            tail = c[i + p.i:]
            if tail.strip() and not re.match(r"\s*(?:[,;.:)]|--|\()|\s+\w", tail) and not tail[0] in ' ,;.:)':
                good = False
        r['delim'] = good
        r['lenient'] = not anyfail
        strict.append(ok); delim.append(good); lenient.append(not anyfail)
    ns = len(sc)
    W('Denominator: **%d** comments (params + returns + fields) that contain a recognisable shape expression (a `shape=`/`elm_shape=`/`stack_shape =` keyword or a bare `C+(...)`-style expression). '
      '(Comments with a shape stated only in prose, e.g. "same as x", are NOT in the denominator; see the cross-ref list in (c).)\n' % ns)
    W(md_table([
        ['A. whole comment matches `[role] [alg-type,] [len=..,] [shape=]expr [, tags]` with nothing left over (strict)', sum(strict), '%.1f%%' % (100 * sum(strict) / ns)],
        ['B. every shape expression parses AND is followed by a delimiter / end / prose (the expression itself is machine-readable; surrounding text is decoration)', sum(delim), '%.1f%%' % (100 * sum(delim) / ns)],
        ['C. the first shape expression at least parses a prefix (weak)', sum(lenient), '%.1f%%' % (100 * sum(lenient) / ns)]],
        ['tier', 'comments', 'rate']))
    W('\nSo: the *shape expressions themselves* are overwhelmingly regular (tier B/C), but the *comments around them* are free prose mixed with them; fully clean parse of the whole comment (tier A) is the minority. A formal language would parse the expression and move everything else to an explicit `note`/free-text slot or tokens like `;` alternatives. Expressions that do not parse at all (%d): \n' % len(fails))
    for r, t in fails[:15]:
        W('- %s `%s`' % (loc(r), r['comment'][:140]))
    # also: array params whose shape is not stated in an expression at all
    W('\n### Leftover text after tier-A parse (what stops strict parsing), top 30\n')
    rc = collections.Counter()
    for r in sc:
        if not r['strict']:
            ok, rest = strict_parse_comment(r['comment'])
            rc[rest[:50]] += 1
    W(md_table([['`%s`' % k.replace('`', "'"), v] for k, v in rc.most_common(30)], ['leftover (first 50 chars)', 'count']))
    # awkward 30
    def awk_score(c):
        s = 0
        s += len(c) // 40
        s += 2 * len(re.findall(r";", c))
        s += 3 if XREF.search(c) else 0
        s += 2 if re.search(r"[⊗⊕ℝ⟨ᵀ]", c) else 0
        s += 2 if re.search(r"\bor\b|\|", c) else 0
        s += 2 if re.search(r"\(\.\.?\.?,|\(\., ", c) else 0
        s += 2 if re.search(r"\bNone\b", c) else 0
        s += 2 if re.search(r"elm_shapes|ith elm_shape|\[i\]", c) else 0
        s += 3 if re.search(r"[^\x00-\x7f]\s*-- |\ba tangent|per stack element", c) else 0
        return s
    cand = sorted([r for r in sc if not r['strict']], key=lambda r: -awk_score(r['comment']))
    picked = []; seen = set(); perfile = collections.Counter()
    for r in cand:
        if r['comment'] in seen: continue
        if perfile[r['file']] >= 3: continue
        seen.add(r['comment']); perfile[r['file']] += 1; picked.append(r)
        if len(picked) == 30: break
    W('\n### The 30 most awkward shape comments (verbatim; heuristic score = length + `;` alternatives + cross-refs + unicode + `or`/`|` + wildcards + None + per-element lists; max 3 per file)\n')
    for n, r in enumerate(picked, 1):
        W('%d. %s (`%s`, %s)\n   `%s`' % (n, loc(r), r['name'], r['kind'], r['comment'].replace('`', "'")))
    # ---------------- (f) per-file table
    W('\n## (f) Per-file table\n')
    funcs = collections.defaultdict(list)
    for r in R_:
        if r['kind'] == 'param': funcs[(r['file'], r['qualname'], r['def_line'])].append(r)
    allf = {}
    for r in R_:
        if r['kind'] in ('param', 'return') and 'def_line' in r:
            allf.setdefault((r['file'], r['qualname'], r['def_line']), [])
    # zero-param functions are missing from `funcs`; take counts from extraction_totals
    perfile = collections.defaultdict(lambda: collections.Counter())
    for key in allf:
        f = key[0]
        ps = funcs.get(key, [])
        ap = [p for p in ps if p['annotation'] and ARR.search(p['annotation'])]
        perfile[f]['functions(with records)'] += 1
        if not ap: perfile[f]['no NDArray params'] += 1
        else:
            k = sum(1 for p in ap if p['prim'] in SHAPE_PRIMS)
            if k == len(ap): perfile[f]['full'] += 1
            elif k == 0: perfile[f]['zero'] += 1
            else: perfile[f]['partial'] += 1
    totals = {}
    for l in open(os.path.join(SURV, 'extraction_totals.txt')):
        m = re.match(r"(t3toolbox/\S+)\s+(\d+)", l)
        if m: totals[m.group(1)] = int(m.group(2))
    rows = []; T = collections.Counter()
    for f in sorted(totals):
        c = perfile[f]
        rows.append([f.replace('t3toolbox/', ''), totals[f], c['no NDArray params'], c['full'], c['partial'], c['zero']])
        T['f'] += totals[f]; T['n'] += c['no NDArray params']; T['full'] += c['full']; T['p'] += c['partial']; T['z'] += c['zero']
    rows.append(['**total**', T['f'], T['n'], T['full'], T['p'], T['z']])
    W('"full" = function has >=1 NDArray-typed param and ALL of them carry a shape-bearing comment; "partial" = some; "zero" = has NDArray params and none carries a shape comment; "no NDArray" = no NDArray-annotated param (scalars, trees, objects). Functions: includes nested and methods; `self` excluded. (Functions that have no params at all are in the first column only.)\n')
    W(md_table(rows, ['file', 'functions', 'no NDArray params', 'full', 'partial', 'zero']))
    open(os.path.join(SURV, 'A_census_auto.md'), 'w').write('\n'.join(out) + '\n')
    print('\n'.join(out[:60]))
    print('...wrote A_census_auto.md; expr', nexpr, 'tiers', sum(strict), sum(delim), sum(lenient), 'of', ns)


main()
