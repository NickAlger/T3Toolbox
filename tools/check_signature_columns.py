"""Report signatures whose columns are not straight. A prototype; it changes nothing.

    python tools/check_signature_columns.py FILE.py ...            # every multi-line signature in the files
    python tools/check_signature_columns.py --changed FILE.py ...  # only signatures with uncommitted changes

A signature is read as the table the style page describes (`docs/contributor/signature_style.md`): names,
annotations and trailing `#` comments, each in a column. The script does not decide what a block is. A block is
whatever the author made: a run of lines with no blank line in it (the arguments and the return are separate
tables). The lines inside a type that spans several lines are a block of their own, apart from the arguments
around them. It checks two things and nothing else:

- every argument's annotation starts in the same column, across the whole signature, but for a type that spans
  several lines (an object written part by part), whose table is inside it;
- within a block, every trailing comment starts in the same column.

So splitting a long signature into blocks to keep the comments on the page is the author's call, and the script
accepts any split. It says nothing about what a comment contains.
"""
import ast
import collections
import io
import re
import subprocess
import sys
import tokenize

ARGUMENT = re.compile(r'^(\s*)(\*{0,2}[A-Za-z_]\w*)(\s*:\s*)(?=\S)')


def comment_columns(source):
    """Line number -> column of the line's `#` comment (strings holding a `#` are not comments), and line number ->
    how many brackets are open where the line's code starts."""
    columns, depths, depth = {}, {}, 0
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT:
            columns[token.start[0]] = token.start[1]
        elif token.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER):
            depths.setdefault(token.start[0], depth)
            if token.type == tokenize.OP and token.string in '([{':
                depth += 1
            elif token.type == tokenize.OP and token.string in ')]}':
                depth -= 1
    return columns, depths


def signatures(tree):
    """(name, first line, last line) of every function's signature that spans more than one line."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            last = node.body[0].lineno - 1
            if isinstance(node.body[0], ast.Expr) and isinstance(getattr(node.body[0], 'value', None), ast.Constant):
                last = node.body[0].lineno - 1                       # the docstring's first line starts the body
            if last > node.lineno:
                yield node.name, node.lineno, last


def changed_lines(path):
    diff = subprocess.run(['git', 'diff', '-U0', 'HEAD', '--', path], capture_output=True, text=True).stdout
    lines = set()
    for start, count in re.findall(r'^@@ -\S+ \+(\d+)(?:,(\d+))? @@', diff, flags=re.M):
        lines.update(range(int(start), int(start) + int(count or 1)))
    return lines


def mode(values):
    return collections.Counter(values).most_common(1)[0][0]


def check(path, only_changed):
    source = open(path).read()
    lines = source.split('\n')
    comments, depths = comment_columns(source)
    touched = changed_lines(path) if only_changed else None
    findings = []
    for name, first, last in signatures(ast.parse(source)):
        if touched is not None and not touched & set(range(first, last + 1)):
            continue
        annotation = {}                                              # line -> column where the annotation starts
        table, run = collections.defaultdict(list), 0                # (run, bracket depth) -> its commented lines
        base = depths.get(first, 0) + 1                              # the depth of the arguments themselves
        for number in range(first + 1, last + 1):
            line = lines[number - 1]
            if not line.strip():                                     # a blank line: the author's block boundary
                run += 1
                continue
            depth = depths.get(number, base)
            if line.lstrip().startswith(')') and depth == base:      # `) -> ...:` ends the arguments' table
                run += 1
            match = ARGUMENT.match(line)
            if match and depth == base and depths.get(number + 1, base) == base:   # a type that spans lines starts
                annotation[number] = match.end()                                   #   where its author put it
            if number in comments and line[:comments[number]].strip():          # a trailing comment, not a
                table[run, depth].append(number)                                #   comment-only line
        blocks = list(table.values())
        if len(annotation) > 1:
            column = mode(annotation.values())
            for number, got in annotation.items():
                if got != column:
                    findings.append('%s:%d: %s: annotation starts in column %d, the others in %d'
                                    % (path, number, name, got + 1, column + 1))
        for block in blocks:
            if len(block) > 1:
                column = mode(comments[number] for number in block)
                for number in block:
                    if comments[number] != column:
                        findings.append('%s:%d: %s: comment starts in column %d, its block (lines %d to %d) in %d'
                                        % (path, number, name, comments[number] + 1, block[0], block[-1], column + 1))
    return findings


if __name__ == '__main__':
    arguments = sys.argv[1:]
    only_changed = '--changed' in arguments
    found = [finding for path in arguments if not path.startswith('--') for finding in check(path, only_changed)]
    print('\n'.join(found) if found else 'every signature checked has straight columns')
    sys.exit(1 if found else 0)
