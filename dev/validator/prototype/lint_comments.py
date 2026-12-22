"""PROTOTYPE (dev/validator; not library code). The COMMENT level of GRAMMAR_DRAFT.md, as a lint over the corpus.

    comment := [role ':'] [type ','] alts [';' note]  |  note
    alts    := alt ('|' alt)*          alt := [label ':'] contract | 'None'

The contract level is `shapespec.parse_spec` (imported, unmodified), plus a few STRICT checks of the draft that
parse_spec is lax about (`len=` needs `elm_shape=`; a bare single name must be a known group; no `K` + letters
axis sizes).  Every comment of survey/signature_corpus.jsonl is put in exactly one class:

    PARSES    a contract, parsed as written
    PROSE     no shape contract in it
    FIXABLE   a contract that parses after named mechanical rewrites (the minimal set is kept)
    HARD      a contract that no mechanical rewrite fixes (bucketed)

Run:  python lint_comments.py [--write]      (--write: survey/F_comment_lint.{md,jsonl})
"""
import re
import sys
import json
import os
import collections

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import shapespec                                   # noqa: E402
from shapespec import parse_spec, _Group, _Axis    # noqa: E402

ROOT = os.path.dirname(HERE)      # dev/validator
CORPUS = os.path.join(ROOT, 'survey', 'signature_corpus.jsonl')

KNOWN_GROUPS = {'C', 'W', 'K', 'F', 'F_in', 'F_in_i', 'P', 'Q', 'lead', 'X'}
LABELS = ('probe', 'apply', 'entries', 'ragged', 'packed')
KINDS = ('probe', 'apply', 'entries')
TYPE_ATOM = r'(?:[PVXYE](?:_in_i|_i)?\*?|ℝ|index\^d)'
TYPE_RE = re.compile(r'%s(?:⊗%s)*' % (TYPE_ATOM, TYPE_ATOM))
TAGWORDS = r'(?:HOST|bool|int|float|static|broadcast)'


class Lint(Exception):
    def __init__(self, code, msg=''):
        super().__init__('%s: %s' % (code, msg))
        self.code, self.msg = code, msg


# ------------------------------------------------------------------------------------------------ helpers

def split_top(s, sep):
    out, depth, cur = [], 0, ''
    for ch in s:
        if ch in '([':
            depth += 1
        elif ch in ')]':
            depth -= 1
        if ch == sep and depth <= 0:
            out.append(cur)
            cur = ''
        else:
            cur += ch
    out.append(cur)
    return out


def first_top(s, ch):
    depth = 0
    for i, c in enumerate(s):
        if c in '([':
            depth += 1
        elif c in ')]':
            depth -= 1
        elif c == ch and depth <= 0:
            return i
    return -1


# ------------------------------------------------------------------------------------------------ the comment parser

STRUCTS = {
    ('tucker_cores', 'tt_cores'): 'T3', ('B', 'G'): 'T3', ('tucker', 'tt'): 'UT3',
    ('D', 'U', 'L', 'R'): 'FRAME', ('V', 'H'): 'VARIATIONS',
    ('tucker_weights', 'tt_weights'): 'T3WEIGHTS', ('tucker_dirs', 'tt_dirs'): 'VARIATIONS',
    ('down', 'up', 'left', 'right'): 'FRAME', ('B_sc', 'G_sc', 'shape', 'masks'): 'UT3',
    ('down', 'up', 'left', 'right', 'shape', 'masks'): 'UFRAME',
}
STRUCT_NAMES = set(STRUCTS.values())


class StructRef:
    is_seq, items, text = False, (), ''

    def __init__(self, name):
        self.name, self.text = name, name


def check_contract(ctext):
    """parse_spec plus the strict checks of the draft. Returns the Spec; raises Lint."""
    if ctext in STRUCT_NAMES:
        return StructRef(ctext)
    body = re.sub(r'\|\s*None\s*$', '', ctext).strip()
    fields = [f for f in split_top(body, ',') if f.strip()]
    shapef = [f.strip() for f in fields if not f.strip().startswith('len=')
              and not all(t in shapespec._TAGS for t in f.split())]
    if len(shapef) > 1:
        raise Lint('stray-field', shapef[0][:40])
    if len(shapef) == 1 and not re.match(r'(?:elm_)?shape=', shapef[0]):
        m = re.fullmatch(r'\(\s*([\w\s,]+?)\s*\)', shapef[0])
        if m:
            names = tuple(x.strip() for x in m.group(1).split(',') if x.strip())
            part = r'[DULRVHBG]|\w+_(?:dot|sc|cores|dirs|weights|variations)|tucker|tt|down|up|left|right|shape|masks|tkv|ttv'
            if len(names) > 1 and (names in STRUCTS or all(re.fullmatch(part, x) for x in names)):
                raise Lint('struct-listing', shapef[0])
    try:
        spec = parse_spec(ctext)
    except SyntaxError as e:
        msg = str(e)
        if 'no shape' in msg:
            raise Lint('no-shape', ctext) from None
        raise Lint('contract-syntax', msg) from None
    has_elm = re.search(r'\belm_shape\s*=', ctext) is not None
    if spec.is_seq and not has_elm:
        if re.search(r'\bshape\s*=', ctext):
            raise Lint('len-with-shape-kw', ctext)
        raise Lint('len-without-elm_shape-kw', ctext)
    if has_elm and not spec.is_seq:
        raise Lint('elm_shape-without-len', ctext)
    kw = re.search(r'\b(elm_shape|shape)\s*=', ctext) is not None
    groups = [it for it in spec.items if isinstance(it, _Group)]
    if not kw:
        for g in groups:
            if g.key not in KNOWN_GROUPS and g.key != '...':
                raise Lint('bare-unknown-name', g.key)
    for g in groups:
        if g.key != '...' and not re.match(r'[A-Z]', g.key) and g.key not in ('lead',):
            raise Lint('lowercase-group', g.key)
    for it in spec.items:
        if isinstance(it, _Axis) and it.kind == 'sym' and re.fullmatch(r'K[a-z][0-9]*|K[0-9]+', str(it.key)):
            raise Lint('K-as-axis-size', str(it.key))
    return spec


def role_of(head):
    """(role, rest): a role is free text before the first top-level ':' (not a label, not a contract)."""
    i = first_top(head, ':')
    if i < 0:
        return None, head
    prefix = head[:i].strip()
    if prefix in LABELS or not prefix or not re.search(r'[A-Za-z]', prefix):
        return None, head
    if re.search(r'[+=|]', re.sub(r'\bi[+-]1\b', 'i', prefix)) or re.search(r'\([^()]*,[^()]*\)', prefix):
        return None, head
    if re.fullmatch(r'%s(?:[ ,]+%s)*' % (TAGWORDS, TAGWORDS), prefix):
        return None, head
    return prefix, head[i + 1:].strip()


def full_parse(text):
    """Parse a whole comment at the comment level. Returns dict(role, type, alts, note, has_contract)."""
    text = text.strip()
    segs = split_top(text, ';')
    head, note = segs[0].strip(), '; '.join(s.strip() for s in segs[1:])
    if re.match(r'(probe|apply|entries)\s+(?!:)', note):
        raise Lint('unlabeled-kind-alts', text)
    if note.startswith('|'):
        raise Lint('alt-in-note', text)
    if re.match(r'or\s+(?:packed|HOST|bool|int|float|\(d|len|shape)', note):
        raise Lint('or-alternative-in-note', text)
    role, rest = role_of(head)
    if role is not None and TYPE_RE.fullmatch(split_top(role, ',')[0].strip()) and len(split_top(role, ',')) > 1:
        raise Lint('type-before-role', text)
    typ_ = None
    toks = split_top(rest, ',')
    if TYPE_RE.fullmatch(toks[0].strip()):
        typ_ = toks[0].strip()
        rest = ','.join(toks[1:]).strip()
    if not rest:
        raise Lint('no-contract', 'type/role only' if (typ_ or role) else 'empty')
    alts = []
    if not any(a.strip() == 'None' for a in split_top(rest, '|')) and (
            re.search(r'(?:^|;)\s*None\s*(?:=|->|→|:|means)', text) or re.search(r'\bor None\b', text)):
        raise Lint('None-not-declared', text)
    for a in split_top(rest, '|'):
        a = a.strip()
        m = re.match(r'(probe|apply|entries|ragged|packed)\s*:\s*(.*)', a)
        label, body = (m.group(1), m.group(2).strip()) if m else (None, a)
        if body == 'None':
            alts.append((label, None, None))
            continue
        if not body:
            raise Lint('empty-alt', a)
        alts.append((label, body, check_contract(body)))
    return dict(role=role, type=typ_, alts=alts, note=note)


INDICATOR = re.compile(r'''
      \b(?:shape|elm_shapes?|len)\s*=            # keyword
    | \blen-                                     # len-d
    | \(\s*d\s*[+-]?\s*\d*\s*,\s*\)              # (d,) (d+1,)
    | (?<![\w.])(?:W|C|K|F|F_in_i|F_in|P|X|stack_shape|stack|lead|\[K\]|\[W\])\s*\+\s*[(\[A-Za-z]
    | [)\]]\s*\+\s*(?:W|C|K|F|F_in_i|F_in|X|stack_shape|stack|lead|\[K\]|\[W\])\b
    | \bstack_shape\b
    ''', re.X)
BARE_TUPLE = re.compile(r'(?:^|:\s*|,\s*)\((?:[^()]|\([^()]*\))*,(?:[^()]|\([^()]*\))*\)\s*(?:$|[;,.:+])')


def has_contract(text):
    if INDICATOR.search(text):
        return True
    role, rest = role_of(text.strip())
    toks = split_top(rest, ',')
    if TYPE_RE.fullmatch(toks[0].strip()):
        rest = ','.join(toks[1:]).strip()
    rest = rest.split(';')[0].strip()
    if rest in KNOWN_GROUPS or rest in ('[K]', '[W]', '[K]+C', '[W]+C'):
        return True
    return BARE_TUPLE.search(rest) is not None and re.search(r'\(\s*[A-Za-z0-9_+\-() ]+,', rest) is not None \
        and not re.search(r'\b(?:e\.g\.|tucker_cores|\bV, H\b)', rest)


# ------------------------------------------------------------------------------------------------ the rewrite rules
# each rule: text -> text (identity when it does not apply). Applied in the order of RULES.

def r_trailing(t):
    return re.sub(r'\s*[,.]\s*$', '', t)


def r_stack(t):
    t = re.sub(r'(shape\s*=\s*)stack\b(?![\w(])', r'\1C', t)
    t = re.sub(r'(?:\b(?:the|full|leading|variation|frame|supercore)\s+)*\bstack\s*=?\s*((?:K\s*\+\s*)?C|K)\b', r'\1', t)
    t = re.sub(r'\bstack_shape\b', 'C', t)
    t = re.sub(r'(?<=\+)(\s*)stack\b(?!\s*[_a-z])', r'\1C', t)
    t = re.sub(r'\bstack\b(?=\s*\+)', 'C', t)
    return t


def r_shape_eq_space(t):
    return re.sub(r'\b(elm_shapes?|shape|len)\s+=\s*', lambda m: m.group(1) + '=', t)


def r_len_hyphen(t):
    t = re.sub(r'\blen-\(([^()]*)\)', r'len=\1', t)
    return re.sub(r'\blen-(\w[\w+\-]*)', r'len=\1', t)


def r_dtype_eq(t):
    return re.sub(r'\bdtype=(bool|int|float)\b', r'\1', t)


def r_ith(t):
    return re.sub(r'\bith\s+(elm_shape)', r'\1', t)


def r_wildcard(t):
    """`(.., r)` `(...,N,M)` `(., xi, .)` `(...)` -> `...+(r,)`, `...+(N,M)`, `(_, xi, _)`, `...`."""
    def tup(m):
        toks = [x.strip() for x in split_top(m.group(1), ',')]
        if toks and toks[-1] == '':
            toks = toks[:-1]
        wild = [x for x in toks if x in ('...', '..', '.', '')]
        if not toks or not all(re.fullmatch(r'\.{1,3}|[A-Za-z0-9_]+(?:\([^()]*\))?', x) for x in toks):
            return m.group(0)
        if not wild and not any(x == '.' for x in toks):
            return m.group(0)
        if any(re.fullmatch(r'[A-Za-z]+[01]|[A-Za-z]+\(d[-+]1\)|[A-Za-z]+d|[A-Za-z]+1', x) for x in toks if x not in ('.', '..', '...')) \
                and any(x in ('..', '...') for x in toks) and len([x for x in toks if x not in ('..', '...')]) >= 2 \
                and re.search(r'\d|d\b', ' '.join(toks)):
            return m.group(0)                    # (N1,...,Nd): an enumeration of sizes, not a wildcard
        if toks == ['...'] or toks == ['..']:
            return '...'
        parts, run = [], []
        for x in toks:
            if x in ('..', '...'):
                if run:
                    parts.append('(' + ','.join(run) + ',)' if len(run) == 1 else '(' + ','.join(run) + ')')
                    run = []
                parts.append('...')
            else:
                run.append('_' if x == '.' else x)
        if run:
            parts.append('(' + ','.join(run) + ',)' if len(run) == 1 else '(' + ','.join(run) + ')')
        return '+'.join(parts)
    out = re.sub(r'\(((?:[^()]|\([^()]*\))*)\)', tup, t)
    return out


def r_broadcastable(t):
    m = re.search(r'(?:\bshape\s*=\s*)?\bbroadcastable to\s+((?:[A-Za-z_][\w\[\]]*|\((?:[^()]|\([^()]*\))*\)|\.\.\.)(?:\s*\+\s*(?:[A-Za-z_][\w\[\]]*|\((?:[^()]|\([^()]*\))*\)|\.\.\.))*)', t)
    if not m:
        return t
    return t[:m.start()] + 'broadcast, shape=' + m.group(1) + t[m.end():]


def r_tag_comma(t):
    return re.sub(r'^((?:%s)(?:[,\s]+%s)*)(?<![,\s])\s+(?=[(\[~]|len\b|shape\b|[A-Z]\w*\s*\+|\.\.\.)' % (TAGWORDS, TAGWORDS),
                  r'\1, ', t)


def r_missing_elm_kw(t):
    """`len=d, <bare shape>` -> `len=d, elm_shape=<bare shape>`; `len=d, shape=` -> `len=d, elm_shape=`."""
    t = re.sub(r'(\blen=[\w+\-]+\s*,\s*)shape\s*=', r'\1elm_shape=', t)
    return re.sub(r'(\blen=[\w+\-]+\s*,\s*)(?=(?:\(|\[|~|\.\.\.|[A-Z]\w*\s*\+|[A-Z]\w*\s*(?:[;,|]|$))(?!elm_shape))',
                  r'\1elm_shape=', t)


def r_struct(t):
    """`(tucker_cores, tt_cores), elm_shapes A, B`  ->  `T3` (the Struct is named; its parts are A, B)."""
    names = {('tucker_cores', 'tt_cores'): 'T3', ('V', 'H'): 'VARIATIONS', ('D', 'U', 'L', 'R'): 'FRAME'}
    m = re.search(r'\(\s*((?:\w+\s*,\s*)+\w+)\s*\)\s*,?\s*elm_shapes?\s*=?\s*', t)
    if not m:
        return t
    parts = tuple(x.strip() for x in m.group(1).split(','))
    if parts not in names:
        return t
    rest = t[m.end():]
    shapes = [x.strip() for x in split_top(rest.split(';')[0], ',') if x.strip()]
    # shapes split at top level by ',' (tuples protect their commas); a part's shape is bare `C+(..)`
    tail_note = ''
    if ';' in rest:
        tail_note = ';' + ';'.join(rest.split(';')[1:])
    # tolerate a trailing `, or None` / `or None`
    opt = ''
    if shapes and re.fullmatch(r'or None|None', shapes[-1]):
        shapes, opt = shapes[:-1], ' | None'
    if len(shapes) != len(parts):
        return t
    return t[:m.start()] + names[parts] + opt + tail_note


def r_struct_name(t):
    """A listing of the parts of a Struct, `(D, U, L, R)`, at the start of a contract -> its name `FRAME`."""
    def sub(m):
        names = tuple(x.strip() for x in m.group(2).split(','))
        return m.group(1) + STRUCTS[names] if names in STRUCTS else m.group(0)
    return re.sub(r'((?:^|:\s*|,\s*|\|\s*))\(\s*([\w]+(?:\s*,\s*[\w]+)+)\s*\)(?=\s*(?:$|[;,.:|(]|\s))', sub, t, count=1)


def r_type_role(t):
    """`Y*, the data: probe ...`  ->  `the data: Y*, probe ...`  (role, then type)."""
    m = re.match(r'(%s(?:⊗%s)*)\s*,\s*([^:=|;+()]*[A-Za-z][^:=|;+()]*?)\s*:\s*(?!:)(.*)' % (TYPE_ATOM, TYPE_ATOM), t)
    if not m:
        return t
    return '%s: %s, %s' % (m.group(2).strip(), m.group(1), m.group(3).strip())


KIND_START = r'(?:probe|apply|entries)\s+(?!:)(?=\S)'
CONTRACT_START = r'(?:len\s*=|shape\s*=|elm_shape\s*=|\(|\[|~|[A-Z]\w*\s*(?:\+|[,;]|$)|\.\.\.)'


def r_K_axis(t):
    """`C+(Ka, nT)`: an axis SIZE named with the group letter K  ->  lowercase `ka`."""
    return re.sub(r'\([^()]*\)', lambda m: re.sub(r'(?<![A-Za-z_])K([a-z][0-9]*|[0-9]+)(?![A-Za-z_(])',
                                                    lambda n: 'k' + n.group(1), m.group(0)), t)


def r_kind_alts(t):
    """`probe A; apply B; entries C` / `probe A, apply B`  ->  `probe: A | apply: B | entries: C`."""
    # tokens: top-level pieces split at ';' and ',' (remembering the separator)
    pieces, depth, cur, seps = [], 0, '', []
    for ch in t:
        if ch in '([':
            depth += 1
        elif ch in ')]':
            depth -= 1
        if ch in ';,' and depth <= 0:
            pieces.append(cur)
            seps.append(ch)
            cur = ''
        else:
            cur += ch
    pieces.append(cur)
    # the first piece with a kind word at its start, or right after a role colon
    k0 = None
    for k, p in enumerate(pieces):
        if re.match(r'\s*(?:.*?:\s*)?%s' % KIND_START, p) and not re.match(r'\s*(?:probe|apply|entries)\s+(?:and|or|a|the|one)\b', p):
            k0 = k
            break
    if k0 is None:
        return t
    m = re.match(r'(\s*(?:.*?:\s*)?)((?:probe|apply|entries)\s+.*)', pieces[k0], re.S)
    pre, first = m.group(1), m.group(2)
    alts, tail, k = [[first.strip()]], [], k0 + 1
    in_tail = False
    while k < len(pieces):
        p = pieces[k].strip()
        sep_before = seps[k - 1]
        if not in_tail and re.match(KIND_START, p):
            alts.append([p])
        elif not in_tail and sep_before == ',':
            alts[-1].append(p)
        else:
            in_tail = True
            tail.append(p)
        k += 1
    if len(alts) == 1 and not re.match(r'(?:probe|apply|entries)\s+' + CONTRACT_START, alts[0][0]):
        return t
    out = []
    for a in alts:
        mm = re.match(r'(probe|apply|entries)\s+(.*)', a[0], re.S)
        out.append('%s: %s' % (mm.group(1), ', '.join([mm.group(2).strip()] + a[1:])))
    head = (pieces[:k0] and ', '.join(x.strip() for x in pieces[:k0]) + ', ' or '') + pre.strip() + (' ' if pre.strip() else '') + ' | '.join(out)
    head = head.replace(':  ', ': ')
    return head + ('; ' + '; '.join(tail) if tail else '')


def r_or_packed(t):
    t2 = re.sub(r'\s*[;,]?\s*\bor packed\b[,:]?\s*', ' | packed: ', t)
    return t2


def r_or_alt(t):
    """`..., or HOST int (d,)+C`  ->  `... | HOST int, (d,)+C` (an alternative introduced by `or`)."""
    return re.sub(r'\s*[;,]?\s+or\s+(?=(?:%s\b|len\s*=|shape\s*=|\(d)|\(\s*d)' % TAGWORDS, ' | ', t)


def r_none(t):
    segs = split_top(t, ';')
    head = segs[0]
    if re.search(r'\|\s*None\s*$', head) and not re.search(r'\bor None\b', t):
        return t
    m = re.search(r'\s*,?\s*\bor None\b', head)
    if m:
        segs[0] = head[:m.start()] + ' | None' + head[m.end():]
        return ';'.join(segs) if len(segs) > 1 else segs[0]
    for k in range(1, len(segs)):
        if re.fullmatch(r'\s*or None\s*', segs[k]):
            segs[0] = head.rstrip() + ' | None'
            return ';'.join(segs[:k] + segs[k + 1:])
        if re.match(r'\s*None\s*(?:=|->|→|:|means)', segs[k]):
            segs[0] = head.rstrip() + ' | None'
            return ';'.join(segs)
    return t


def _cut_prefix(head, accept):
    """The longest prefix of `head` that `accept` takes, cut at a top-level delimiter. Returns (prefix, rest) or None."""
    if accept(head):
        return head, ''
    cands, depth = [], 0
    for i, ch in enumerate(head):
        if ch in '([':
            if depth == 0 and i > 0 and head[i - 1] == ' ':
                cands.append(i)
            depth += 1
        elif ch in ')]':
            depth -= 1
        elif depth == 0 and (ch in ' ,.:' or head.startswith('--', i)):
            cands.append(i)
    for j in sorted(set(cands), reverse=True):
        pre = head[:j].rstrip(' ,.:-—')
        post = head[j:]
        if pre and re.search(r'[A-Za-z]', post) and not re.search(r'[+=]$', pre) and accept(pre):
            return pre, post.strip(' ,.:-—')
    return None


def _ok(s):
    try:
        full_parse(s)
        return True
    except Lint:
        return False


def r_role_sep(t):
    """`mus. len=d, ...` / `singular values, shape=(n,)` -> `mus: ...` (the role's separator is not a colon)."""
    head = split_top(t, ';')
    h0 = head[0]
    if _ok(h0) or re.match(r'\s*(?:%s)' % '|'.join(LABELS), h0):
        return t
    if role_of(h0)[0] is not None and first_top(h0, ':') < first_top(h0 + '|', '|'):
        # already has a role colon: nothing to do
        pass
    for m in re.finditer(r'(?<=[A-Za-z0-9_\]\)])\s*[.,]\s+|\s+(?=(?:len\s*=|shape\s*=|elm_shape\s*=))', h0):
        if split_top(h0[:m.start()], '~') and (h0[:m.start()].count('(') != h0[:m.start()].count(')')
                                              or h0[:m.start()].count('[') != h0[:m.start()].count(']')):
            continue
        pre, post = h0[:m.start()].strip(), h0[m.end():]
        if not pre or re.search(r'[+=|]', pre) or len(pre.split()) > 8 or ':' in pre:
            continue
        if TYPE_RE.fullmatch(pre) or re.fullmatch(r'%s(?:[ ,]+%s)*' % (TAGWORDS, TAGWORDS), pre):
            continue
        if _cut_prefix(post.strip(), _ok_contract) is not None:
            return '; '.join([pre + ': ' + post.strip()] + [s.strip() for s in head[1:]])
    return t


def _ok_contract(s):
    try:
        r = full_parse(s)
        return any(a[1] is not None for a in r['alts'])
    except Lint:
        return False


def r_note_sep(t):
    """Contract followed by a note with no `;` (after `.`, `:`, ` -- `, `,`, a parenthesis, or a space)."""
    segs = split_top(t, ';')
    h0 = segs[0]
    tailnone = ''
    m0 = re.search(r'\s*\|\s*None\s*$', h0)
    if m0:
        h0, tailnone = h0[:m0.start()], ' | None'
    if _ok_contract(h0 + tailnone):
        return t
    cut = _cut_prefix(h0, lambda x: _ok_contract(x + tailnone))
    if cut is None:
        return t
    pre, post = cut
    pre = pre + tailnone
    note = post.strip()
    if note.startswith('(') and note.endswith(')') and note.count('(') == 1:
        note = note[1:-1]
    return '; '.join([pre, note] + [s.strip() for s in segs[1:]])


RULES = [
    ('trailing_punct',    r_trailing),          # a trailing `,` or `.` after the contract
    ('stack',             r_stack),             # stack_shape / stack  ->  the group C
    ('shape_eq_space',    r_shape_eq_space),    # `shape =`  ->  `shape=`
    ('len_hyphen',        r_len_hyphen),        # `len-d`  ->  `len=d`
    ('dtype_eq',          r_dtype_eq),          # `dtype=bool`  ->  the tag `bool`
    ('ith_elm_shape',     r_ith),               # `ith elm_shape=`  ->  `elm_shape=`
    ('K_axis_size',       r_K_axis),            # `(Ka, nT)`  ->  `(ka, nT)`: K is the tangent-stack group
    ('wildcard',          r_wildcard),          # `(.., r)` `(.)`  ->  `...+(r,)` `_`
    ('broadcastable',     r_broadcastable),     # `broadcastable to X`  ->  `broadcast, shape=X`
    ('tag_comma',         r_tag_comma),         # `HOST int (d,)+C`  ->  `HOST int, (d,)+C`
    ('struct_elm_shapes', r_struct),
    ('struct_name',       r_struct_name),       # `(D, U, L, R)`  ->  `FRAME`            # `(tucker_cores, tt_cores), elm_shapes A, B`  ->  `T3`
    ('type_before_role',  r_type_role),         # `Y*, the data: ...`  ->  `the data: Y*, ...`
    ('kind_alts',         r_kind_alts),         # `probe A; apply B`  ->  `probe: A | apply: B`
    ('or_packed',         r_or_packed),         # `or packed X`  ->  `| packed: X`
    ('or_alt',            r_or_alt),            # `or HOST int X`  ->  `| HOST int, X`
    ('none_alt',          r_none),              # `or None` / `; None = ones`  ->  `| None`
    ('missing_elm_kw',    r_missing_elm_kw),    # `len=d, X`  ->  `len=d, elm_shape=X`
    ('role_sep',          r_role_sep),          # `mus. ...` `role, ...`  ->  `mus: ...`
    ('note_sep',          r_note_sep),          # contract then a note, no `;`  ->  `; note`
]
RULE_FN = dict(RULES)


def apply_rules(text, names):
    for n, fn in RULES:
        if n in names:
            text = fn(text)
    return text


def note_subkind(orig_head, rewritten):
    """What separated the note (for the note_sep sub-count): period, colon, dash, paren, comma, space."""
    return None


# ------------------------------------------------------------------------------------------------ classification

BUCKETS = [
    ('len-only',        'len= only: a sequence with no element shape (a sequence of non-arrays, or the shape unstated)'),
    ('dependent',       'shape stated by reference to another argument ("of the type of z", "in r\'s form", "as given")'),
    ('size-enum',       'enumeration of the d mode sizes, (N0,...,N(d-1)): a per-mode tuple (no slot)'),
    ('call',            'a call or arithmetic inside the shape: min(F_in_i,F), rL*rR, c_(i+1), n+1 (no slot)'),
    ('arg-union',       'alternatives labelled by argument or by prose, not by kind: "ww (..) | index (entries)"'),
    ('struct-parts',    'a Struct listed by its parts with no registered name ((B_dot, G_dot), (D_dot, L_dot)), or with per-part contracts positionally: (a len=d, b len=d+1)'),
    ('ith-element',     'the shape of the i-th element only: `z[i]. ...`, "at bond i" (no sequence length)'),
    ('elm-no-len',      'elm_shape= with no len= (a sequence of unstated length)'),
    ('packed-prose',    'ragged-or-packed written as a parenthetical or in prose'),
    ('enum-value',      'enumeration value / flag description that quotes a shape in prose ("False: keep the sample stack W (W+K tangents)")'),
    ('map',             'a map `A -> B` (input shape to output shape) or a recurrence'),
    ('dtype',           'dtype tag outside the vocabulary (complex128, ...)'),
    ('math-role',       'a formula as the role ("m(p) = f + <g, Pi p> + pT H p, shape K+C")'),
    ('prose-axes',      'descriptive words as axes or as a tuple: (core axes), (pass index, cores, ...), "(4 masks)"'),
    ('group-alias',     'a word for a group, not a group letter: "variation stack", "common stack_shape", "t.stack_shape", "tree"'),
    ('prose-in-slot',   'prose words in a contract slot (a role/type/note with no separator, a word where a group or axis should be)'),
    ('none',            'None declared only in prose, with another blocker'),
    ('other',           'other'),
]
BUCKET_TEXT = dict(BUCKETS)


def hard_bucket(orig, text, err):
    o, code = orig, (err.code if err else 'no-contract')
    if re.search(r'\blen\s*[=-]', o) and not re.search(r'\b(?:elm_)?shape\s*=', o) \
            and not re.search(r'len=[\w+\-]+\s*[,;]\s*(?:[A-Z]\w*\+|\()', o):
        return 'len-only'
    if re.search(r"of the type of|in [a-z_]+'s form|z's shape exactly|as given|same (?:shapes?|structure)|like batch", o):
        return 'dependent'
    if re.search(r'\bN0\b|\bN\(d|\bnD0\b|\(N1', o) and re.search(r'\.\.', o):
        return 'size-enum'
    if re.search(r'\bmin\(|\bmax\(|[A-Za-z]\*[A-Za-z]|\bc_\(|\bn\+1\)', o):
        return 'call'
    if re.search(r'\bww \(|\| index\b', o):
        return 'arg-union'
    if code == 'struct-listing' or re.search(r'\(\w+_dot\b|\btkv\b|stacked_tt_cores|\(tucker_cores, tt_cores\)|\(D, L, R', o):
        return 'struct-parts'
    if re.search(r'\(\w+ len=|\)\s*;\s*C\+\(|\bC\s*;\s*C\b|\bat core i\b|\bat site i\b', o):
        return 'struct-parts'
    if re.search(r'\w\[i\]\s*[.:,]|\bat bond i\b', o) or (code == 'elm_shape-without-len' and re.search(r'\[i\]', o)):
        return 'ith-element'
    if code == 'elm_shape-without-len':
        return 'elm-no-len'
    if re.search(r'\(or packed|\(or a mode|\bor packed\b|\bor a packed|\(read mode|\bpacked\b', o):
        return 'packed-prose'
    if re.match(r'\s*(?:True|False)\b|\bkeep the\b|joins the stack', o):
        return 'enum-value'
    if re.search(r'->|→', o):
        return 'map'
    if re.search(r'complex\d+', o):
        return 'dtype'
    if re.search(r'[⟨⟩ᵀΠ½]|<M J|\bm\(p\)|\^\{', o):
        return 'math-role'
    if re.search(r'\((?:core|pass|next|the sum|one coeff|every|4 )[^()]*\)|\+\(core|\(a0\+|\*n_core', o):
        return 'prose-axes'
    if re.search(r'\b(?:common|variation|tree|t\.stack|does not include|ranks\.shape)\b|\bbox\b|\bsizes\b', o):
        return 'group-alias'
    if code in ('None-not-declared',):
        return 'none'
    if code in ('stray-field', 'contract-syntax', 'lowercase-group', 'bare-unknown-name', 'no-shape', 'no-contract',
                'unlabeled-kind-alts', 'empty-alt', 'alt-in-note', 'or-alternative-in-note', 'type-before-role',
                'len-with-shape-kw', 'len-without-elm_shape-kw', 'K-as-axis-size', 'struct-listing'):
        return 'prose-in-slot'
    return 'other'


def classify(rec):
    c = rec['comment']
    out = dict(cls=None, rules=[], rewritten=None, bucket=None, err=None, parsed=None)
    try:
        p = full_parse(c)
        out.update(cls='PARSES', parsed=p)
        return out
    except Lint as e:
        err0 = e
    if not has_contract(c):
        out['cls'] = 'PROSE'
        return out
    if err0.code != 'no-contract' or has_contract(c):
        pass
    allr = [n for n, _ in RULES]
    t = c
    applied = []
    for n, fn in RULES:
        t2 = fn(t)
        if t2 != t:
            applied.append(n)
        t = t2
    try:
        p = full_parse(t)
        if not any(a[1] is not None for a in p['alts']):
            raise Lint('no-contract', 'none')
        # shrink to the necessary rules
        need = list(applied)
        for n in list(applied):
            trial = [x for x in need if x != n]
            try:
                p2 = full_parse(apply_rules(c, set(trial)))
                if any(a[1] is not None for a in p2['alts']):
                    need = trial
            except Lint:
                pass
        rew = apply_rules(c, set(need))
        out.update(cls='FIXABLE', rules=need, rewritten=rew, parsed=full_parse(rew))
        return out
    except Lint as e:
        out.update(cls='HARD', rewritten=t if t != c else None, err=str(e),
                   bucket=hard_bucket(c, t, e))
        return out


def note_kind(orig, rewritten):
    """For a note_sep rewrite: the separator that was replaced by `;`."""
    try:
        segs = split_top(orig, ';')
        h0 = segs[0]
        cut = _cut_prefix(h0, _ok_contract)
        if cut is None:
            return '?'
        pre, post = cut
        gap = h0[len(pre):len(h0) - len(post.strip(' ,.:-—'))] if post else ''
        g = gap.strip()
        if re.search(r'^\(', post.strip()):
            return 'paren'
        if '--' in gap or '—' in gap:
            return 'dash'
        if ':' in g:
            return 'colon'
        if '.' in g:
            return 'period'
        if ',' in g:
            return 'comma'
        return 'space'
    except Exception:
        return '?'


# ------------------------------------------------------------------------------------------------ the consistency lints

def alt_specs(parsed):
    return [(a[0], a[2]) for a in parsed['alts'] if a[2] is not None]


def lint_type_vs_shape(parsed):
    """(a): returns a list of violation strings."""
    ty = parsed['type']
    if not ty:
        return []
    atoms = ty.split('⊗')
    bad = []
    for label, spec in alt_specs(parsed):
        items = list(spec.items)
        if spec.is_seq is False and items and isinstance(items[0], _Axis) and items[0].kind == 'sym' \
                and re.fullmatch(r'd', str(items[0].key)):
            items = items[1:]                        # the packed leading (d,)
        gkeys = [it.key for it in items if isinstance(it, _Group)]
        first = items[0] if items else None
        last = items[-1] if items else None
        for a in atoms:
            a0 = a.rstrip('*')
            if a0 == 'P':
                if not (isinstance(first, _Group) and first.key == 'F'):
                    bad.append('P needs leading F: alt %s -> %s' % (label or '-', spec.text))
            elif a0 == 'P_in_i':
                if not (isinstance(first, _Group) and first.key in ('F_in_i', 'F_in')):
                    bad.append('P_in_i needs leading F_in_i: alt %s -> %s' % (label or '-', spec.text))
            elif a0 == 'V_i':
                nm = None
                if isinstance(last, _Axis):
                    nm = str(last.key)
                if not (nm in ('N_i', 'Ni', 'N')):
                    bad.append('V_i needs last axis Ni (N packed): alt %s -> %s' % (label or '-', spec.text))
            elif a0 == 'ℝ':
                axes = [str(it.key) for it in items if isinstance(it, _Axis)]
                if any(x in ('N_i', 'Ni', 'N') for x in axes):
                    bad.append('ℝ has a mode axis: alt %s -> %s' % (label or '-', spec.text))
                if 'F' in gkeys and 'P' not in [x.rstrip('*') for x in atoms]:
                    bad.append('ℝ has F without P: alt %s -> %s' % (label or '-', spec.text))
    return bad


def families(parsed):
    """Per-mode family names (without the glued i) used in the comment: ('r_i', 'rL_i', ...)."""
    out = []
    for _, spec in alt_specs(parsed):
        for it in spec.items:
            if isinstance(it, _Axis) and it.kind == 'fam':
                out.append(str(it.key))
    return out


def lint_vocab(parsed):
    unknown = []
    for _, spec in alt_specs(parsed):
        for it in spec.items:
            if isinstance(it, _Group) and it.key not in KNOWN_GROUPS and it.key != '...':
                unknown.append(it.key)
    return unknown


# ------------------------------------------------------------------------------------------------ run

def load():
    recs = [json.loads(l) for l in open(CORPUS)]
    out = []
    for n, r in enumerate(recs):
        if r.get('comment'):
            r['id'] = '%s:%d:%s:%s#%d' % (r['file'].replace('t3toolbox/', ''), r['line'], r['kind'], r['name'], n)
            out.append(r)
    return out


def run():
    res = []
    for r in load():
        c = classify(r)
        c['rec'] = r
        res.append(c)
    return res


def bucket_rewritten_ok(res):
    return res


if __name__ == '__main__':
    R = run()
    cnt = collections.Counter(x['cls'] for x in R)
    print(cnt)
    rc = collections.Counter(r for x in R if x['cls'] == 'FIXABLE' for r in x['rules'])
    print(rc)
    if '--show-hard' in sys.argv:
        for x in R:
            if x['cls'] == 'HARD':
                print(x['rec']['file'].replace('t3toolbox/', ''), x['rec']['line'], '|', x['bucket'], '|', x['rec']['comment'][:150])
    if '--write' in sys.argv:
        import lint_report
        lint_report.write(R)
