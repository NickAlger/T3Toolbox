"""The helpers of K4 part A's build scripts (copied from k3/steps/_edit.py): read the prose's fenced texts, replace with each occurrence asserted,
re-fill one paragraph from a changed line to its end. A script collects its files' new texts and writes them only
after every assertion has passed (``Files.write``)."""
import ast
import pathlib
import re
import textwrap

IMPL = pathlib.Path(__file__).resolve().parents[2]
PROSE = (IMPL / 'k4/prose_edits.md').read_text()


def fence(marker, k=0, after=None):
    '''The k-th fenced block after the first occurrence of ``marker`` in the prose (after ``after`` if given).'''
    start = PROSE.index(after) if after else 0
    i = PROSE.index(marker, start)
    blocks = re.findall(r'```(?:python|text)\n(.*?)```', PROSE[i:], re.S)
    return blocks[k]


def sub(t, old, new, what='', count=1):
    n = t.count(old)
    assert n == count, (what, old[:100], n)
    return t.replace(old, new)


def header(t, name, cls=None):
    '''The header of def ``name`` (a method of ``cls`` if given): from its ``def`` line to the line before its body.'''
    tree = ast.parse(t)
    scope = tree.body if cls is None else next(n for n in tree.body if isinstance(n, ast.ClassDef)
                                                and n.name == cls).body
    node = next(n for n in scope if isinstance(n, ast.FunctionDef) and n.name == name)
    lines = t.splitlines(True)
    return ''.join(lines[node.lineno - 1:node.body[0].lineno - 1])


def _stop(line):
    s = line.strip()
    return not s or s.startswith('>>>') or s.startswith("'''") or s.startswith('"""')


def refill(t, old, new, width=120, first=False, keep_literals=False):
    '''Replace ``old`` by ``new``, where ``old`` occurs once in the text of one paragraph read with its line breaks as
    spaces (it may cross lines), and re-fill the paragraph from the line where ``old`` starts to the paragraph's end
    (a blank line, a doctest line, or the closing quotes), keeping that line's indentation. ``keep_literals``: never
    break a line inside a ````literal```` (step 4 on; steps 2 and 3 were built without it and keep their output).'''
    lines = t.split('\n')
    hits = []
    i = 0
    while i < len(lines):
        if _stop(lines[i]):
            i += 1
            continue
        j = i
        while (j + 1 < len(lines) and not _stop(lines[j + 1])
               and not lines[j].rstrip().endswith(("'''", '"""'))):       # a docstring's last line ends it
            j += 1
        joined, starts = '', []
        for line in lines[i:j + 1]:
            starts.append(len(joined) + (1 if joined else 0))
            joined += (' ' if joined else '') + line.strip()
        n = joined.count(old)
        if n:
            pos = joined.index(old)
            hits.append((i + max(m for m, s in enumerate(starts) if s <= pos), j, n))
        i = j + 1
    assert (first and hits) or (len(hits) == 1 and hits[0][2] == 1), ('refill', old[:100], hits)
    k, end, _ = hits[0]
    indent = re.match(r'^\s*', lines[k]).group(0)
    para = ' '.join(l.strip() for l in lines[k:end + 1])
    assert para.count(old) == 1, ('refill: old starts before its line', old[:100])
    para = para.replace(old, new)
    wrapped = wrap(para, width - len(indent), keep_literals)
    lines[k:end + 1] = [indent + w for w in wrapped]
    return '\n'.join(lines)


def wrap(text, width, keep_literals=False, **kw):
    '''``textwrap.wrap`` with no broken words or hyphens; ``keep_literals``: no break inside a ````literal````.'''
    if keep_literals:
        text = re.sub(r'``[^`]*``', lambda m: m.group(0).replace(' ', '\x01'), text)
    lines = textwrap.wrap(text, width, break_long_words=False, break_on_hyphens=False, **kw)
    return [line.replace('\x01', ' ') for line in lines]


class Files:
    '''Read the tree's files once, edit in memory, write all at the end (nothing written if an assertion fails).'''

    def __init__(self, root):
        self.root = pathlib.Path(root)
        self.text = {}

    def __getitem__(self, rel):
        if rel not in self.text:
            self.text[rel] = (self.root / rel).read_text()
        return self.text[rel]

    def __setitem__(self, rel, value):
        self.text[rel] = value

    def write(self):
        for rel, t in self.text.items():          # every new line within 120 columns (old long lines are not ours)
            old = set((self.root / rel).read_text().split('\n'))
            for i, line in enumerate(t.split('\n')):
                assert len(line) <= 120 or line in old, (rel, i + 1, len(line))
        for rel, t in self.text.items():
            (self.root / rel).write_text(t)
        print('written:', ', '.join(sorted(self.text)))


def block(target, kind='DOC', k=0):
    '''The text of the k-th ``<!-- KIND target -->`` block of the prose's §4 (as ``k4/prose4_apply.py`` reads them):
    a DOC block's docstring text (dedented), or a PAIR block's ``(old, new)``.'''
    sec = PROSE[PROSE.index('## 4. The other texts that change'):PROSE.index('## 5. The ways of asking for entries')]
    found = [m.group(1) for m in re.finditer(r'<!-- %s %s -->\n```text\n(.*?)\n```\n' % (kind, re.escape(target)),
                                             sec, re.S)]
    text = found[k]
    return tuple(text.split('\n=== NEW\n')) if kind == 'PAIR' else text


def docstring(text, indent):
    '''A DOC block as a docstring at ``indent`` spaces: the quotes closed on their own line when it has more than one
    paragraph (``prose4_apply.py``'s rule).'''
    lines = text.split('\n')
    ind = ' ' * indent
    out = [ind + '"""' + lines[0]] + [(ind + l) if l.strip() else '' for l in lines[1:]]
    if len(lines) > 1 and '' in lines:
        out.append(ind + '"""')
    else:
        out[-1] += '"""'
    return '\n'.join(out) + '\n'


def rewrap_for(text, width):
    '''A DOC block's prose paragraphs re-wrapped to ``width`` (its indent taken off 120); a paragraph that starts with
    ``>>>`` (a doctest, with its output) is left as it is. The words are unchanged.'''
    out = []
    for k, para in enumerate(text.split('\n\n')):
        if para.lstrip().startswith('>>>'):
            out.append(para)
        else:
            quotes = '\x03' * 3 if k == 0 else ''            # the first line also holds the opening quotes
            lines = wrap(quotes + ' '.join(l.strip() for l in para.split('\n')), width, True)
            out.append('\n'.join(lines)[len(quotes):])
    return '\n\n'.join(out)


def fit_long(fenced, width=120):
    '''A fenced docstring text (indented, with its quotes) whose paragraphs keep their lines unless one passes
    ``width``: such a paragraph alone is re-wrapped at its indentation (the opening quotes counted), words unchanged.'''
    paras = fenced.rstrip('\n').split('\n\n')
    out = []
    for para in paras:
        lines = para.split('\n')
        if max(len(l) for l in lines) <= width or lines[0].lstrip().startswith('>>>'):
            out.append(para)
            continue
        indent = re.match(r'^\s*', lines[0]).group(0)
        joined = ' '.join(l.strip() for l in lines)
        lines = wrap(joined, width - len(indent), True)
        if max(len(l) for l in lines) > width - len(indent):     # a literal longer than a line: break inside it
            lines = wrap(joined, width - len(indent))
        out.append('\n'.join(indent + w for w in lines))
    return '\n\n'.join(out) + '\n'
