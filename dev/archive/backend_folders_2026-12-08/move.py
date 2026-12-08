"""Move the backend modules into folders by stratum, and rewrite every reference to them.

The record of how the change of 2026-12-06 was made (plan: ``PLAN.md`` beside this file). Run from the
repository root on a clean tree::

    python dev/backend_folders/move.py            # move the files, write the __init__ files, rewrite references
    python dev/backend_folders/move.py --check    # change nothing; list what is left for a person to read

It is not a general tool: the module lists below are the backend as it stood on that day, and the script
refuses to run if the tree does not match them.
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / 't3toolbox' / 'backend'

FOLDERS = {
    'base': 'common contractions linalg corewise',
    'algebra': ('t3_constructors t3_conversions t3_operations t3_linalg t3_orthogonalization t3_svd '
                'tt_operations tt_orthogonalization tv_operations fv_conversions fv_operations '
                'ranks stacking sharing padded_frames '
                'ut3_constructors ut3_conversions ut3_linalg ut3_masking ut3_operations ut3_orthogonalization ut3_svd '
                'utv_operations ufv_conversions ufv_masking ufv_operations uniform_padded_frames'),
    'sampling': ('jets packing data_preparation sampling_steps sampling_variables '
                 'probing apply entries ut3_sampling utv_sampling'),
    'optimization': 'geometry optimizers fitting uniform_fitting regularization optimizer_display',
    'reference': 'sampling_definitions',
}
FOLDER_OF = {module: folder for folder, modules in FOLDERS.items() for module in modules.split()}
MODULES = '|'.join(sorted(FOLDER_OF, key=len, reverse=True))        # longest first; the lookaheads below do the rest

HEADER = ('# Authors: Nick Alger and Blake Christierson\n'
          '# Copyright: MIT License (2026)\n'
          '# Github: https://github.com/NickAlger/T3Toolbox\n'
          '# Documentation: https://nickalger.github.io/T3Toolbox/index.html\n')

DOCSTRINGS = {
    '': ('The backend: functions on raw core tuples and supercores.\n\n'
         'It is in five folders, each importing only from those before it: ``base``, ``algebra``, ``sampling``,\n'
         '``optimization``, ``reference``. Nothing is re-exported here: import the module you need, e.g.\n'
         '``from t3toolbox.backend.sampling import probing``. Each module carries its own ``__all__``, and module\n'
         'names follow the prefix grammar in ``docs/naming_conventions.md``.\n'),
    'base': ('Supporting utilities shared by the other folders: array-library dispatch and small helpers (``common``),\n'
             'the grouped-einsum interpreter (``contractions``), linear algebra on plain arrays (``linalg``), arithmetic\n'
             'on trees of arrays (``corewise``). The library\'s subject matter starts in ``algebra``. Imports nothing else\n'
             'from the library.\n'),
    'algebra': ('The tensor algebra: mathematical functions on arrays, tuples of arrays and integers, for Tucker tensor\n'
                'trains, tensor trains, frames and tangent vectors, in ragged form (``t3_``, ``tt_``, ``tv_``, ``fv_``) and\n'
                'uniform form (``ut3_``, ``utv_``, ``ufv_``). Each function aims to be as close as possible to the\n'
                'mathematical function it computes. Imports from ``base``.\n'),
    'sampling': ('Sampling a tensor without forming it (entries, apply, probe), with jets, tangent forms and transposes,\n'
                 'and the handling of sample data. The public functions (``probing``, ``apply``, ``entries``,\n'
                 '``ut3_sampling``, ``utv_sampling``) are thin: each makes one call to the engine (``sampling_variables``,\n'
                 'built from ``sampling_steps``). Imports from ``base`` and ``algebra``.\n'),
    'optimization': ('Optimization, whose main purpose is fitting Tucker tensor trains to sampling data: geometries, the\n'
                     'least-squares objective, regularizers and the optimizers. The classes bind parameters to functions of\n'
                     'the folders before this one; the optimizers are iterative algorithms built on those classes. Imports\n'
                     'from ``base``, ``algebra`` and ``sampling``.\n'),
    'reference': ('Dense definitions of the sampling quantities, written to be read and used as test oracles. The rest of\n'
                  'the library does not import it.\n'),
}

SCOPE_DIRS = ['t3toolbox', 'tests', 'docs', 'examples', 'README.md']
SCOPE_SUFFIXES = {'.py', '.md', '.rst', '.tex'}

# --- the rewrite rules ---------------------------------------------------------------------------------------------

DOTTED = re.compile(r'(?<![\w.])t3toolbox\.backend\.(%s)(?!\w)' % MODULES)       # t3toolbox.backend.probing[.f]
COREWISE = re.compile(r'(?<![\w.])t3toolbox\.corewise(?!\w)')                    # t3toolbox.corewise[.f]
BARE = re.compile(r'(?<![\w./])backend\.(%s)(?!\w)' % MODULES)                   # backend.probing (prose, comments)
FILE = re.compile(r'(?<!\w)backend/(%s)\.py(?!\w)' % MODULES)                    # backend/probing.py
COREWISE_FILE = re.compile(r'(?<![\w/])t3toolbox/corewise\.py(?!\w)')
FROM_BACKEND = re.compile(r'^(?P<prefix>\s*(?:(?:>>>|\.\.\.) )?)from t3toolbox\.backend import '
                          r'(?P<names>[\w ,]+?)(?P<trail>\s*(?:#.*)?)$')
FROM_TOP = re.compile(r'^(?P<prefix>\s*(?:(?:>>>|\.\.\.) )?)from t3toolbox import '
                      r'(?P<names>[\w ,]+?)(?P<trail>\s*(?:#.*)?)$')


def _split_import(match, package):
    '''``from <package> import a, b as c`` -> one line per destination, in the order the names first appear.
    Returns None when the line names nothing that moves.'''
    items = [item.strip() for item in match.group('names').split(',')]
    groups, moved = {}, False
    for item in items:
        name = item.split(' as ')[0].strip()
        if package == 't3toolbox.backend':
            if name not in FOLDER_OF:
                return None                                    # an unknown name: left for a person (reported by --check)
            target, moved = 't3toolbox.backend.' + FOLDER_OF[name], True
        elif name == 'corewise':
            target, moved = 't3toolbox.backend.base', True
        else:
            target = 't3toolbox'
        groups.setdefault(target, []).append(item)
    if not moved:
        return None
    prefix = match.group('prefix')
    lines = ['%sfrom %s import %s' % (prefix, target, ', '.join(names)) for target, names in groups.items()]
    lines[0] += match.group('trail')
    return '\n'.join(lines)


def rewrite(text):
    out = []
    for line in text.split('\n'):
        for pattern, package in ((FROM_BACKEND, 't3toolbox.backend'), (FROM_TOP, 't3toolbox')):
            match = pattern.match(line)
            if match:
                new = _split_import(match, package)
                if new is not None:
                    line = new
                break
        out.append(line)
    text = '\n'.join(out)
    text = DOTTED.sub(lambda m: 't3toolbox.backend.%s.%s' % (FOLDER_OF[m.group(1)], m.group(1)), text)
    text = COREWISE.sub('t3toolbox.backend.base.corewise', text)
    text = BARE.sub(lambda m: 'backend.%s.%s' % (FOLDER_OF[m.group(1)], m.group(1)), text)
    text = FILE.sub(lambda m: 'backend/%s/%s.py' % (FOLDER_OF[m.group(1)], m.group(1)), text)
    text = COREWISE_FILE.sub('t3toolbox/backend/base/corewise.py', text)
    return text


# --- what a person still has to read ---------------------------------------------------------------------------------

OLD_FORMS = re.compile(r'(?<![\w.])t3toolbox\.backend\.(%s)(?!\w)|(?<![\w.])t3toolbox\.corewise(?!\w)'
                       r'|(?<![\w./])backend\.(%s)(?!\w)|(?<!\w)backend/(%s)\.py(?!\w)|t3toolbox/corewise\.py'
                       r'|from t3toolbox\.backend import|from t3toolbox import .*\bcorewise\b'
                       % (MODULES, MODULES, MODULES))
GLOBS = re.compile(r'backend[/.]\w*[{*]|backend/\*|glob\(.*backend|/ .backend.')        # globs, brace lists, listings
NEAR = re.compile(r'\bbackend\b.*\b(%s)\b|\b(%s)\b.*\bbackend\b' % (MODULES, MODULES))  # a module named near "backend"
NEW_FORMS = re.compile(r'backend[./](base|algebra|sampling|optimization|reference)\b')


def scope_files():
    listed = subprocess.run(['git', 'ls-files', '--'] + SCOPE_DIRS, cwd=ROOT, capture_output=True, text=True,
                            check=True).stdout.split('\n')
    return [ROOT / name for name in listed if name and Path(name).suffix in SCOPE_SUFFIXES and (ROOT / name).exists()]


def check():
    '''Old forms that are left (there should be none), and the lines a person reads: globs and listings of the
    backend folder, and lines that name a moved module near the word "backend" without a new-style path.'''
    left, globs, near = [], [], []
    for path in scope_files():
        for number, line in enumerate(path.read_text().split('\n'), 1):
            where = '%s:%d: %s' % (path.relative_to(ROOT), number, line.strip()[:150])
            if OLD_FORMS.search(line):
                left.append(where)
            elif GLOBS.search(line):
                globs.append(where)
            elif NEAR.search(line) and not NEW_FORMS.search(line):
                near.append(where)
    for title, rows in (('OLD FORMS LEFT', left), ('GLOBS AND LISTINGS', globs), ('A MODULE NAMED NEAR "backend"', near)):
        print('\n== %s (%d) ==' % (title, len(rows)))
        print('\n'.join(rows))
    return len(left)


def move():
    present = {path.stem for path in BACKEND.glob('*.py')} - {'__init__'}
    expected = set(FOLDER_OF) - {'corewise'}
    if present != expected or not (ROOT / 't3toolbox' / 'corewise.py').exists():
        sys.exit('the backend does not match the lists in this script: %s' % sorted(present ^ expected))
    for folder in FOLDERS:
        (BACKEND / folder).mkdir()
        (BACKEND / folder / '__init__.py').write_text('%s"""%s"""\n' % (HEADER, DOCSTRINGS[folder]))
    for module, folder in FOLDER_OF.items():
        source = 't3toolbox/corewise.py' if module == 'corewise' else 't3toolbox/backend/%s.py' % module
        subprocess.run(['git', 'mv', source, 't3toolbox/backend/%s/%s.py' % (folder, module)], cwd=ROOT, check=True)
    (BACKEND / '__init__.py').write_text('"""%s"""\n' % DOCSTRINGS[''])     # this file never had the header
    changed = 0
    for path in scope_files() + [BACKEND / folder / '__init__.py' for folder in FOLDERS]:
        if path.parent.parent == BACKEND and path.name == '__init__.py':
            continue
        old = path.read_text()
        new = rewrite(old)
        if new != old:
            path.write_text(new)
            changed += 1
    print('moved %d modules; rewrote references in %d files' % (len(FOLDER_OF), changed))


if __name__ == '__main__':
    if '--check' in sys.argv:
        sys.exit(1 if check() else 0)
    move()
