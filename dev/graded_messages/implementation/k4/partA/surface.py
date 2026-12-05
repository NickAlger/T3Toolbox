#!/usr/bin/env python3
"""K4 part A (K2's, with the two uniform frontend modules added; K2: a copy of reviewer 10's K1 tool, with `packing`, `common` and the modules K2 touches): the public surface,
before and after.

    PYTHONPATH=<tree> python -B surface.py OUT.json        # record the surface of one tree
    python3 surface.py --diff OLD.json NEW.json             # what was added, removed, or changed

For every module K1 touches (and the top-level package): each name of `__all__` (or, with no `__all__`, each public
module-level function and class defined there), with its kind, `inspect.signature`, the first line of its docstring,
and, for a re-export, the module it is defined in. Classes list their public methods and properties the same way
(dataclass fields as the `__init__` signature). Names re-exported by `t3toolbox.fitting` and `t3toolbox` are marked
with the object's home module, so a re-export of a deleted name is visible.
"""
import importlib
import inspect
import json
import sys

MODULES = (
    't3toolbox',
    't3toolbox.fitting',
    't3toolbox.optimizers',
    't3toolbox.backend.jets',
    't3toolbox.backend.fitting',
    't3toolbox.backend.uniform_fitting',
    't3toolbox.backend.sampling_variables',
    't3toolbox.backend.sampling_steps',
    't3toolbox.backend.sampling_definitions',
    't3toolbox.backend.optimizers',
    't3toolbox.backend.optimizer_display',
    't3toolbox.backend.ut3_operations',
    't3toolbox.backend.packing',
    't3toolbox.backend.common',
    't3toolbox.uniform_tucker_tensor_train',
    't3toolbox.uniform_manifold',
)


def _first_line(obj):
    doc = inspect.getdoc(obj) or ''
    return doc.strip().split('\n')[0] if doc else ''


def _sig(obj):
    try:
        return str(inspect.signature(obj))
    except (TypeError, ValueError):
        return None


def _describe(obj):
    out = {'home': getattr(obj, '__module__', None), 'doc': _first_line(obj)}
    if inspect.isclass(obj):
        out['kind'] = 'class'
        out['sig'] = _sig(obj)
        members = {}
        for name, member in inspect.getmembers(obj):
            if name.startswith('_') and name not in ('__init__',):
                continue
            raw = inspect.getattr_static(obj, name)
            if isinstance(raw, property):
                members[name] = {'kind': 'property', 'doc': _first_line(raw)}
            elif isinstance(raw, (staticmethod, classmethod)) or inspect.isfunction(raw):
                f = raw.__func__ if isinstance(raw, (staticmethod, classmethod)) else raw
                defined = getattr(f, '__qualname__', '').split('.')[0]
                if defined != obj.__name__ and name != '__init__':
                    continue                                   # inherited from a base: not this class's surface
                members[name] = {'kind': type(raw).__name__, 'sig': _sig(f), 'doc': _first_line(f)}
            elif not callable(raw) and not name.startswith('_'):
                members[name] = {'kind': 'attribute', 'value': repr(raw)[:120]}
        out['members'] = members
    elif callable(obj):
        out['kind'] = 'function'
        out['sig'] = _sig(obj)
    elif inspect.ismodule(obj):
        out['kind'] = 'module'
    else:
        out['kind'] = 'value'
        out['value'] = repr(obj)[:120]
    return out


def record(path):
    surface = {}
    for modname in MODULES:
        try:
            mod = importlib.import_module(modname)
        except ModuleNotFoundError:                     # packing, before K2
            surface[modname] = {'source': 'absent', 'names': {}}
            continue
        if hasattr(mod, '__all__'):
            names, source = list(mod.__all__), '__all__'
        else:
            names = [n for n, v in vars(mod).items() if not n.startswith('_') and getattr(v, '__module__', None)
                     == modname and (inspect.isfunction(v) or inspect.isclass(v))]
            source = 'defined'
        entries = {}
        for name in names:
            if not hasattr(mod, name):
                entries[name] = {'kind': 'MISSING (in __all__, not defined)'}
                continue
            entries[name] = _describe(getattr(mod, name))
        surface[modname] = {'source': source, 'names': entries}
    with open(path, 'w') as f:
        json.dump(surface, f, indent=1, sort_keys=True)
    print('%s: %s' % (path, {m: len(v['names']) for m, v in surface.items()}))


def diff(a, b):
    A, B = json.load(open(a)), json.load(open(b))
    for mod in MODULES:
        ea, eb = A.get(mod, {}).get('names', {}), B.get(mod, {}).get('names', {})
        lines = []
        for name in sorted(set(ea) - set(eb)):
            lines.append('  - REMOVED %s  %s%s' % (name, ea[name].get('sig') or '', _home(mod, ea[name])))
        for name in sorted(set(eb) - set(ea)):
            lines.append('  + ADDED   %s  %s%s' % (name, eb[name].get('sig') or '', _home(mod, eb[name])))
            if eb[name].get('doc'):
                lines.append('            "%s"' % eb[name]['doc'])
        for name in sorted(set(ea) & set(eb)):
            x, y = ea[name], eb[name]
            if x.get('sig') != y.get('sig'):
                lines.append('  ~ SIG     %s\n      before %s\n      after  %s' % (name, x.get('sig'), y.get('sig')))
            if x.get('home') != y.get('home'):
                lines.append('  ~ HOME    %s: %s -> %s' % (name, x.get('home'), y.get('home')))
            if x.get('doc') != y.get('doc'):
                lines.append('  ~ DOC     %s\n      before "%s"\n      after  "%s"' % (name, x.get('doc'), y.get('doc')))
            ma, mb = x.get('members', {}), y.get('members', {})
            for m in sorted(set(ma) - set(mb)):
                lines.append('  - MEMBER  %s.%s (%s) %s' % (name, m, ma[m]['kind'], ma[m].get('sig') or ''))
            for m in sorted(set(mb) - set(ma)):
                lines.append('  + MEMBER  %s.%s (%s) %s' % (name, m, mb[m]['kind'], mb[m].get('sig') or ''))
            for m in sorted(set(ma) & set(mb)):
                if ma[m].get('sig') != mb[m].get('sig') or ma[m]['kind'] != mb[m]['kind']:
                    lines.append('  ~ MEMBER  %s.%s\n      before %s %s\n      after  %s %s' % (
                        name, m, ma[m]['kind'], ma[m].get('sig'), mb[m]['kind'], mb[m].get('sig')))
        if lines:
            print('== %s' % mod)
            print('\n'.join(lines))


def _home(mod, entry):
    home = entry.get('home')
    return '   [from %s]' % home if home and home != mod else ''


if __name__ == '__main__':
    if sys.argv[1] == '--diff':
        diff(sys.argv[2], sys.argv[3])
    else:
        record(sys.argv[1])
