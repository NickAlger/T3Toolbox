"""Rewrite the uniform `Spec`s of files from `len=, elm_shape=` to the uniform notation: `python convert_uniform.py FILE ...`.

Which `Spec`s are uniform is read from the syntax tree: those beside `NDArray`, or beside a uniform class. Each block of lines is
aligned as a table again. What is not converted is printed. `back(text)` turns a pattern's text into the old notation, for
comparing the patterns of every function before and after."""
import ast
import re
import sys

UNIFORM = re.compile(r'^_?(UT3\w*|Uniform\w*|PackedVectors)$')
FIELDS = ('name', 'space', 'tags', 'len', 'shape', 'elm_shape', 'real', 'value', 'elm_value')


def _split(s, sep):
    out, depth, start = [], 0, 0
    for k, ch in enumerate(s):
        depth += (ch in '([') - (ch in ')]')
        if ch == sep and depth == 0:
            out.append(s[start:k].strip()); start = k + 1
    return out + [s[start:].strip()]


def _word(axis, width):
    """An axis of the old notation, as a padded width, or as an entry of real=."""
    if width:
        return re.sub(r'\[i(?:\+1)?\]', '', axis)
    masked = re.sub(r'\b([A-Za-z_]\w*)(?=\[)', lambda m: m[1] if m[1][0] in 'NM' else 'm' + m[1], axis)
    return masked.replace('*', '⊗').replace(']+', ']⊕')


def converted(fields):
    """The fields of a Spec in the new notation, or None if it is not of a form this converts."""
    f = dict(fields)
    if 'elm_shape' not in f:
        return None
    terms = _split(f['elm_shape'], '+')
    lead, leg = '(%s,)' % f['len'], []
    if re.fullmatch(r'\[\(\w+\[d\],\)\]', terms[-1]):       # a right leg after the mode axis
        terms, leg = terms[:-1], terms[-1:]
    if terms == ['()']:
        shape, last = lead, None
    elif re.fullmatch(r'\(.*\)', terms[-1]) and 'i' in terms[-1]:
        last = [a for a in _split(terms[-1][1:-1], ',') if a]
        if not all(re.fullmatch(r'(?:\w+\[i(?:\+1)?\][+*]?)+', a) for a in last):
            return {**_out(f), 'shape': re.sub(r'\[i\]', '', '+'.join([lead] + terms))}      # an axis that is no edge: (Ka, N)
        shape = '+'.join([lead] + terms[:-1] + ['(%s%s)' % (', '.join(_word(a, True) for a in last), ',' if len(last) == 1 else '')] + leg)
    else:
        shape, last = '+'.join([lead] + terms), None
    new = {**_out(f), 'shape': shape}
    if last is not None and 'bool' in f.get('tags', ''):
        if len(last) != 1 or last[0][0] in 'NM':
            return None
        new['value'] = _word(last[0], False).replace('[i]', '')
    elif last is not None:
        new['real'] = '(%s%s)' % (', '.join(_word(a, False) for a in last), ',' if len(last) == 1 else '')
    return new


def _out(f):
    return {k: v for k, v in f.items() if k not in ('len', 'elm_shape')}


def uniform_specs(tree):
    """(the Spec calls beside NDArray or a uniform class)."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and getattr(node.value, 'id', getattr(node.value, 'attr', None)) == 'Annotated':
            parts = node.slice.elts if isinstance(node.slice, ast.Tuple) else node.slice.value.elts
            base = parts[0]
            name = base.value if isinstance(base, ast.Constant) else getattr(base, 'id', getattr(base, 'attr', ''))
            name = str(name).split('.')[-1]
            if name == 'NDArray' or UNIFORM.match(name):
                yield from (p for p in parts[1:] if isinstance(p, ast.Call) and getattr(p.func, 'id', '') == 'Spec')


LINE = re.compile(r"^(?P<pre>\s*(?:[^#']*[^#'\w])?)Spec\((?P<args>[^#]*?)\)(?P<post>[\])},:]*(?:\s*=\s*[\w.()\[\]']+)?,?)(?P<note>\s*#.*)?$")


def _row(line):
    """Whether a line is a row of a table: one Spec whose fields are all known here (not frame=, properties=)."""
    m = LINE.match(line)
    return m is not None and line.count('Spec(') == 1 and re.fullmatch(r"(?:(?:%s)='[^']*'(?:,\s*)?)+" % '|'.join(FIELDS), m['args'])


def table(lines, touched):
    """Align a run of Spec lines: each field in a column, then the notes."""
    rows = []
    for l in lines:
        m = LINE.match(l)
        fields = re.findall(r"(\w+)=('(?:[^'])*'|\"[^\"]*\")", m['args'])
        rows.append((m['pre'], fields, m['post'], (m['note'] or '').strip()))
    used = [k for k in FIELDS if any(k == n for r in rows for n, _ in r[1])]
    used = [k for k in used if k not in ('real', 'value')] + (['last'] if {'real', 'value'} & set(used) else [])
    column = lambda n: 'last' if n in ('real', 'value') and 'last' in used else n
    cells = [{column(n): '%s=%s' % (n, v) for n, v in r[1]} for r in rows]
    first = {k: max(len(c.get(k, '')) for c in cells) for k in used[:1]}            # the names, over the whole block
    sort = lambda c: tuple(k for k in used if k in c)          # the other columns, among the rows of the same fields
    width = {t: {k: max(len(c[k]) for c in cells if sort(c) == t) for k in t} for t in set(map(sort, cells))}
    bodies = []
    for (p, _, post, _), c in zip(rows, cells):
        ks = sort(c)
        pad = lambda k: first[k] if k in first else width[ks][k]
        out = ''.join(c[k] + (',' + ' ' * (pad(k) - len(c[k]) + 1) if k != ks[-1] else '') for k in ks)
        bodies.append(p + 'Spec(' + out + ')' + post)
    notes = [r[3] for r in rows]
    at = max([len(b) for b, n in zip(bodies, notes) if n] or [0])
    return [b + (' ' * (at - len(b) + 2) + n if n else '') for b, n in zip(bodies, notes)]


def convert(path):
    src = open(path, encoding='utf-8').read()
    lines, left, touched = src.split('\n'), [], set()
    for spec in uniform_specs(ast.parse(src)):
        fields = [(k.arg, k.value.value) for k in spec.keywords]
        new = converted(fields)
        if new is None:
            if 'elm_shape' in dict(fields):
                left.append('%s:%d %s' % (path, spec.lineno, ast.unparse(spec)))
            continue
        if spec.lineno != spec.end_lineno:
            left.append('%s:%d on several lines' % (path, spec.lineno)); continue
        k = spec.lineno - 1
        raw = lines[k].encode()
        text = 'Spec(%s)' % ', '.join("%s='%s'" % (n, new[n]) for n in FIELDS if n in new)
        lines[k] = (raw[:spec.col_offset] + text.encode() + raw[spec.end_col_offset:]).decode()
        touched.add(k)
    k = 0
    while k < len(lines):                              # runs of lines of one indentation, one Spec each
        if _row(lines[k]):
            e, indent = k, len(lines[k]) - len(lines[k].lstrip())
            while e < len(lines) and _row(lines[e]) and len(lines[e]) - len(lines[e].lstrip()) == indent:
                e += 1
            if touched & set(range(k, e)):
                lines[k:e] = table(lines[k:e], touched)
            k = e
        else:
            k += 1
    open(path, 'w', encoding='utf-8').write('\n'.join(lines))
    return len(touched), left


def back(text):
    """A pattern's text with its uniform parts in the old notation."""
    def one(m):
        if m['len'][0] != 'd' and not m['said']:
            return m[0]                                # no mode axis: (a,)
        lead, rest, said, what = m['len'], m['rest'], m['said'], m['kind']
        terms = _split(rest, '+') if rest else ['()']
        at = -2 if re.fullmatch(r'\[\(\w+\[d\],\)\]', terms[-1]) else -1
        if said and what == 'value':
            axes = re.sub(r'\bm(\w+)(\[i\+1\])?', lambda a: a[1] + (a[2] or '[i]'), said).replace('⊕', '+').replace('⊗', '*')
            terms[at] = '(%s,)' % axes
        elif said:
            terms[at] = re.sub(r'\bm(\w+)\[', r'\1[', said).replace('⊕', '+').replace('⊗', '*')
        return 'uniform, len=%s, elm_shape=%s' % (lead, '+'.join(terms))
    return re.sub(r"shape=\((?P<len>d(?:\+1)?|[a-z](?:\+1)?),\)(?:\+(?P<rest>(?:[^,(){}|\[]|\([^)]*\)|\[(?:[^\[\]]|\[[^\]]*\])*\])+))?"
                  r"(?:, (?P<kind>real|value)=(?P<said>\((?:[^()])*\)|[^\s,}|]+))?", one, text)


if __name__ == '__main__':
    for path in sys.argv[1:]:
        n, left = convert(path)
        print('%-60s %4d converted' % (path, n)); [print('   left:', l) for l in left]
