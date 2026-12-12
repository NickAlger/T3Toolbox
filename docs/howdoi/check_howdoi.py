"""Drift guard for the "How do I ..." pages in this folder.

A how-do-I page is plain markdown, and the page is the single source of truth:

* A link to ``../../examples/howdoi/<name>.py`` starts a standalone program. Every
  ```` ```python ```` block after it, up to the next such link, belongs to that program, in page
  order.
* A ```` ```text ```` block directly after a python block is that block's expected output
  (``...`` matches anything, as in doctest's ELLIPSIS).

This script checks, for every page given:

1. each program runs (in a subprocess, as a user would run it);
2. each block prints exactly what the page shows, block by block;
3. the checked-in ``examples/howdoi/<name>.py`` equals the code on the page;
4. every API link, ``[text](#t3toolbox.module.name)``, names something that imports, by the name
   of the place it is defined (the name the API reference indexes);
5. every relative markdown link points at a file that exists, and a link to a section of this
   page or of another page in this folder (``#anchor``, ``page.md#anchor``) names a heading there;
6. when every page of the folder is given, no program file is left that no page links to.

A program that imports an optional package (jax, scipy, optax) which is not importable here is
skipped, with a line saying so: its file is still compared with the page, but it is not run.

(The Sphinx build, run with ``-W``, also fails on an API link or a heading anchor with no target.)

Usage, from the repository root, with the library importable (``PYTHONPATH=$PWD``)::

    python docs/howdoi/check_howdoi.py docs/howdoi/*.md            # check
    python docs/howdoi/check_howdoi.py --update docs/howdoi/*.md   # rewrite outputs + programs from a real run

How to write a page: docs/contributor/howdoi_pages.md.

Standard library only.
"""
import argparse
import dataclasses as dc
import importlib
import inspect
import os
import re
import subprocess
import sys
import tempfile
import typing as typ
from pathlib import Path

FENCE = re.compile(r'^```\s*(\S*)\s*$')
PROGRAM_LINK = re.compile(r'\]\(((?:\.\./)+examples/howdoi/([A-Za-z0-9_]+)\.py)\)')
API_LINK = re.compile(r'\]\(#(t3toolbox[\w.]*)\)')
API_ROLE = re.compile(r'\{py:[a-z]+\}`([^`]+)`')
PAGE_URL = 'https://nickalger.github.io/T3Toolbox/howdoi/{}.html'
MD_LINK = re.compile(r'\]\(([^)\s]+)\)')
HEADING = re.compile(r'^(#{1,6})\s+(.*?)\s*$')
SENTINEL = '@@howdoi-block-{}@@'
OPTIONAL_PACKAGES = ('jax', 'scipy', 'optax')
IMPORT_LINE = re.compile(r'^\s*(?:import|from)\s+([A-Za-z_]\w*)', flags=re.MULTILINE)
_importable: typ.Dict[str, bool] = {}


@dc.dataclass
class Block:
    code: str                        # the python source, no fences
    first_line: int                  # index of the opening fence in the page's lines
    last_line: int                   # index of the closing fence
    heading: typ.Optional[str]       # nearest heading above the block, if it is new since the last block
    out_span: typ.Optional[typ.Tuple[int, int]] = None  # (opening fence, closing fence) of the output block
    expected: str = ''


def parse(lines: typ.List[str]) -> typ.Tuple[typ.Dict[str, typ.List[Block]], typ.Dict[str, str], typ.List[str]]:
    """Split a page into programs. Returns ({program name: blocks}, {program name: linked path}, errors)."""
    programs: typ.Dict[str, typ.List[Block]] = {}
    paths: typ.Dict[str, str] = {}
    errors: typ.List[str] = []
    current: typ.Optional[str] = None
    pending_heading: typ.Optional[str] = None
    last_block: typ.Optional[Block] = None      # a python block that may still receive an output block
    i = 0
    while i < len(lines):
        line = lines[i]
        m = FENCE.match(line)
        if m:
            info = m.group(1)
            j = i + 1
            while j < len(lines) and not FENCE.match(lines[j]):
                j += 1
            if j == len(lines):
                errors.append(f'line {i + 1}: unclosed code fence')
                break
            body = '\n'.join(lines[i + 1:j])
            if info == 'python':
                if current is None:
                    errors.append(f'line {i + 1}: python block before any link to a program')
                else:
                    last_block = Block(body, i, j, pending_heading)
                    pending_heading = None
                    programs[current].append(last_block)
            elif info == 'text' and last_block is not None:
                last_block.out_span = (i, j)
                last_block.expected = body
                last_block = None
            else:
                last_block = None
            i = j + 1
            continue
        if line.strip():
            last_block = None            # prose between a block and a text block: not its output
        h = HEADING.match(line)
        if h:
            pending_heading = h.group(2)
        for path, name in PROGRAM_LINK.findall(line):
            if name not in programs:
                programs[name] = []
                paths[name] = path
                current = name
        i += 1
    for name, blocks in programs.items():
        if not blocks:
            errors.append(f'program {name}.py is linked but has no python blocks')
    return programs, paths, errors


def tangle(page: Path, title: str, name: str, blocks: typ.List[Block]) -> str:
    """The standalone program: the page's blocks in order, headings as comments."""
    header = (
        f'"""{title}\n\n'
        f'A complete program from the documentation page\n'
        f'{PAGE_URL.format(page.stem)}\n'
        f'(source: docs/howdoi/{page.name}). GENERATED from that page; edit the page, not this file.\n'
        f'"""\n'
    )
    parts = [header]
    for b in blocks:
        if b.heading:
            parts.append(f'# --- {b.heading} ---\n')
        parts.append(b.code.rstrip() + '\n')
    return '\n'.join(parts)


def run_blocks(blocks: typ.List[Block]) -> typ.Tuple[typ.Optional[typ.List[str]], str]:
    """Run the program with a sentinel printed after each block. Returns (per-block stdout, error text)."""
    src = ''
    for k, b in enumerate(blocks):
        src += b.code.rstrip() + '\n' + f'print({SENTINEL.format(k)!r}, flush=True)\n'
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / 'program.py'
        script.write_text(src)
        proc = subprocess.run(
            [sys.executable, str(script)], cwd=tmp, capture_output=True, text=True, timeout=600,
        )
    if proc.returncode != 0:
        return None, proc.stderr.strip()
    outs, rest = [], proc.stdout
    for k in range(len(blocks)):
        out, _, rest = rest.partition(SENTINEL.format(k) + '\n')
        outs.append(out)
    return outs, ''


def missing_packages(blocks: typ.List[Block]) -> typ.List[str]:
    """The optional packages a program imports that cannot be imported here."""
    wanted = {m for b in blocks for m in IMPORT_LINE.findall(b.code)} & set(OPTIONAL_PACKAGES)
    for m in wanted - set(_importable):
        proc = subprocess.run([sys.executable, '-c', f'import {m}'], capture_output=True, timeout=600)
        _importable[m] = proc.returncode == 0
    return sorted(m for m in wanted if not _importable[m])


def normalize(s: str) -> str:
    return '\n'.join(ln.rstrip() for ln in s.strip('\n').split('\n')).strip('\n')


def output_matches(expected: str, actual: str) -> bool:
    expected, actual = normalize(expected), normalize(actual)
    if '...' not in expected:
        return expected == actual
    pattern = '.*'.join(re.escape(piece) for piece in expected.split('...'))
    return re.fullmatch(pattern, actual, flags=re.DOTALL) is not None


def _inherited_from_a_private_base(target: str, defined: str) -> bool:
    """True if ``target`` (``module.Class.member``) names a member that ``Class`` inherits from a private base class
    (``module._Base.member``): the API reference documents such a member on the public class."""
    module, _, rest = target.rpartition('.')
    owner_path, member = module, rest
    defined_owner, _, defined_member = defined.rpartition('.')
    if defined_member != member or not defined_owner.rpartition('.')[2].startswith('_'):
        return False
    owner_module, _, owner_name = owner_path.rpartition('.')
    try:
        owner = getattr(importlib.import_module(owner_module), owner_name)
    except Exception:
        return False
    return isinstance(owner, type) and any(
        f'{b.__module__}.{b.__qualname__}' == defined_owner for b in owner.__mro__[1:])


def check_api(target: str) -> typ.Optional[str]:
    """None if a target such as 't3toolbox.manifold.T3Tangent.to_t3' imports under the name of the
    place it is defined; otherwise what is wrong with it."""
    target = target.strip()
    if '<' in target:                                   # a role's 'title <dotted.name>'
        target = target[target.index('<') + 1:target.rindex('>')]
    target = target.lstrip('~!')
    parts = target.split('.')
    for k in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module('.'.join(parts[:k]))
        except Exception:                               # not a module at this depth
            continue
        for attr in parts[k:]:
            if isinstance(obj, type):
                try:
                    obj = inspect.getattr_static(obj, attr)     # do not run properties
                except AttributeError:
                    if any(attr in vars(k).get('__annotations__', {}) for k in obj.__mro__):
                        return None                             # a dataclass field, its own or inherited
                    return f'API link does not resolve: {target}'
            elif hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                return f'API link does not resolve: {target}'
        for wrapped in ('fget', 'func', '__func__'):            # property, cached_property, classmethod
            obj = getattr(obj, wrapped, obj)
        if inspect.ismodule(obj) or not hasattr(obj, '__qualname__'):
            return None
        defined = f'{obj.__module__}.{obj.__qualname__}'
        if defined != target and _inherited_from_a_private_base(target, defined):
            return None                                 # documented on the public class (docs/conf.py)
        if defined != target:
            return f'API link {target} is defined as {defined}: link to that name'
        return None
    return f'API link does not resolve: {target}'


def heading_anchors(lines: typ.List[str]) -> typ.Set[str]:
    """The link anchors of a page's headings, as MyST makes them (levels 1 to 3)."""
    anchors, seen, in_fence = set(), {}, False
    for line in lines:
        if FENCE.match(line):
            in_fence = not in_fence
        h = None if in_fence else HEADING.match(line)
        if h and len(h.group(1)) <= 3:
            slug = re.sub(r'[^\w\- ]', '', h.group(2).strip().lower()).replace(' ', '-')
            n = seen.get(slug, 0)
            seen[slug] = n + 1
            anchors.add(slug if n == 0 else f'{slug}-{n}')
    return anchors


def check_links(page: Path, lines: typ.List[str]) -> typ.List[str]:
    errors, in_fence = [], False
    anchors = {'': heading_anchors(lines)}                 # '' is this page
    for n, line in enumerate(lines, 1):
        if FENCE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        for target in API_LINK.findall(line) + API_ROLE.findall(line):
            problem = check_api(target)
            if problem:
                errors.append(f'line {n}: {problem}')
        for target in MD_LINK.findall(line):
            if re.match(r'[a-z]+:', target) or target.startswith('#t3toolbox'):
                continue                                # external link, or an API link (checked above)
            path, _, anchor = target.partition('#')
            if PROGRAM_LINK.search(f']({target})'):
                continue                                # checked with the programs
            if path and not (page.parent / path).exists():
                errors.append(f'line {n}: linked file does not exist: {path}')
                continue
            if anchor and '/' not in path and (not path or path.endswith('.md')):
                if path not in anchors:                 # another page in this folder
                    anchors[path] = heading_anchors((page.parent / path).read_text().split('\n'))
                if anchor not in anchors[path]:
                    errors.append(f'line {n}: no heading with the anchor #{anchor} in {path or page.name}')
    return errors


def check_page(page: Path, update: bool, program_files: typ.Set[Path]) -> typ.List[str]:
    lines = page.read_text().split('\n')
    title = next((HEADING.match(ln).group(2) for ln in lines if HEADING.match(ln)), page.stem)
    programs, paths, errors = parse(lines)
    errors += check_links(page, lines)
    edits: typ.List[typ.Tuple[int, int, typ.List[str]]] = []    # (first line, one past last, replacement)
    for name, blocks in programs.items():
        program_files.add((page.parent / paths[name]).resolve())
        if not name.startswith(page.stem + '_'):
            errors.append(f'program {name}.py: name it {page.stem}_<layer>.py, after its page')
        if not blocks:
            continue
        program_file = (page.parent / paths[name]).resolve()
        source = tangle(page, title, name, blocks)
        missing = missing_packages(blocks)
        if missing:
            print(f'{page}: {name}.py skipped, not run (needs {", ".join(missing)})')
            if not program_file.exists() or program_file.read_text() != source:
                errors.append(f'{program_file} is missing or out of date, and cannot be regenerated '
                              f'here without {", ".join(missing)}')
            continue
        outs, err = run_blocks(blocks)
        if outs is None:
            errors.append(f'{name}.py failed to run:\n{err}')
            continue
        for b, actual in zip(blocks, outs):
            if output_matches(b.expected, actual):
                continue
            if update:
                new = ['```text'] + normalize(actual).split('\n') + ['```'] if actual.strip() else []
                if b.out_span is not None:
                    first, last = b.out_span
                    while not new and first > 0 and not lines[first - 1].strip():
                        first -= 1                       # drop the blank line that preceded a removed block
                    edits.append((first, last + 1, new))
                else:
                    edits.append((b.last_line + 1, b.last_line + 1, [''] + new))
            else:
                errors.append(
                    f'{name}.py, block at line {b.first_line + 1}: output differs.\n'
                    f'--- page shows ---\n{normalize(b.expected)}\n--- program prints ---\n{normalize(actual)}'
                )
        if update:
            program_file.parent.mkdir(parents=True, exist_ok=True)
            if not program_file.exists() or program_file.read_text() != source:
                program_file.write_text(source)
                print(f'wrote {program_file}')
        elif not program_file.exists():
            errors.append(f'{program_file} is missing (run with --update)')
        elif program_file.read_text() != source:
            errors.append(f'{program_file} is out of date with the page (run with --update)')
    if update and edits:
        for first, stop, new in sorted(edits, reverse=True):
            lines[first:stop] = new
        page.write_text('\n'.join(lines))
        print(f'updated outputs in {page}')
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('pages', nargs='+', type=Path)
    ap.add_argument('--update', action='store_true', help='rewrite output blocks and programs from a real run')
    args = ap.parse_args()
    failed = False
    program_files: typ.Set[Path] = set()
    for page in args.pages:
        errors = check_page(page, args.update, program_files)
        for e in errors:
            failed = True
            print(f'{page}: {e}\n')
        if not errors:
            print(f'{page}: ok')
    given = {page.resolve() for page in args.pages}
    for folder in {page.resolve().parent for page in args.pages}:
        if set(folder.glob('*.md')) <= given:           # every page of the folder was checked
            for program_dir in {f.parent for f in program_files}:
                for stray in sorted(set(program_dir.glob('*.py')) - program_files):
                    failed = True
                    print(f'{stray}: no page links to this program (delete it)\n')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
