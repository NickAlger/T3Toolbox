"""The proposed defaults, put on today's library from outside: every function that returns an object, and the geometry, gets
left_boundary = right_boundary = None (open) as its default; functions that return values keep 'ones'."""
import importlib, inspect, pkgutil
import t3toolbox

VALUES = {'tv_project_dense_onto_tangent_space', 'to_dense', 'sum', 't3_to_dense', 'squash_tails', 't3_squash_tails'}
def is_value(mod, qual):
    name = qual.split('.')[-1]
    if '.sampling' in mod or name in VALUES or 'squash' in name or 'to_dense' in name or name.endswith('_sum'): return True
    if any(w in name for w in ('apply', 'entries', 'probe')) : return True
    if name in ('inner', 'norm', 'allclose') and 'Geometry' not in qual: return True
    return any(w in name for w in ('t3_inner', 't3_norm', 'inner_product')) and not name.startswith(('tv_', 'utv_', 'fv_', 'ufv_'))
def functions():
    seen = set()
    for m in pkgutil.walk_packages(t3toolbox.__path__, 't3toolbox.'):
        try: mod = importlib.import_module(m.name)
        except ImportError: continue
        for o in list(vars(mod).values()):
            things = [o] if inspect.isfunction(o) else list(vars(o).values()) if inspect.isclass(o) else []
            for f in things:
                f = getattr(f, '__func__', f); f = f.fget if isinstance(f, property) else f
                f = inspect.unwrap(f) if callable(f) else f
                if inspect.isfunction(f) and f.__module__.startswith('t3toolbox') and id(f) not in seen:
                    seen.add(id(f)); yield f
def apply():
    changed, kept = [], []
    for f in functions():
        ps = list(inspect.signature(f).parameters.values())
        hit = [p.name for p in ps if p.name in ('left_boundary', 'right_boundary') and isinstance(p.default, str) and p.default == 'ones']
        if not hit: continue
        name = f.__module__.replace('t3toolbox.', '') + '.' + f.__qualname__
        if is_value(f.__module__, f.__qualname__): kept.append(name); continue
        if f.__defaults__:
            pos = [p for p in ps if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is not p.empty]
            f.__defaults__ = tuple(None if p.name in hit else p.default for p in pos)
        if f.__kwdefaults__: f.__kwdefaults__ = {k: None if k in hit else v for k, v in f.__kwdefaults__.items()}
        changed.append(name)
    return changed, kept
if __name__ == '__main__':
    c, k = apply(); print(len(c), 'open:'); print(*c, sep='\n'); print(len(k), 'ones:'); print(*k, sep='\n')
