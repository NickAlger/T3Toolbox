"""K7 part ABC reviewer (Claude), 2026-12-05: a measuring pytest plugin (`-p c_helper_log`, its folder on PYTHONPATH):
which test calls which of the four shared helpers, with which `junk`, and whether junk landed (a `_hostile.dirty` call
that changed its input, counted per test). Nothing is changed in what a helper returns. $C_HELPER_LOG: the log (TSV:
test, helper, junk, n calls; and test, 'dirty', kind, n writes).  Summarize with `python -B c_helper_log.py LOG`."""
import collections
import functools
import os
import sys

_COUNTS = collections.Counter()
_PATCHED = []


def _test():
    return os.environ.get('PYTEST_CURRENT_TEST', '').rsplit(' (', 1)[0]


def _wrap(mod, name, junk_default, label):
    f = getattr(mod, name)

    @functools.wraps(f)
    def g(*a, **k):
        _COUNTS[(_test(), label, repr(k.get('junk', junk_default)))] += 1
        return f(*a, **k)
    setattr(mod, name, g)


def _patch():
    if _PATCHED:
        return
    _PATCHED.append(1)
    import _fits
    import _derivative_data
    import _hostile
    _wrap(_fits, 'uniform', True, '_fits.uniform')
    _wrap(_fits, 'frontend_batch', True, '_fits.frontend_batch')
    _wrap(_derivative_data, '_packed', True, '_derivative_data._packed')
    d = _hostile.dirty

    def dirty(x, real, kind, generator=None):
        out = d(x, real, kind, generator)
        if kind is not None and out is not x:
            _COUNTS[(_test(), '_hostile.dirty', kind)] += 1
        return out
    _hostile.dirty = dirty
    for m in list(sys.modules.values()):                      # every module that holds UniformCase (one class)
        cls = getattr(m, 'UniformCase', None)
        if isinstance(cls, type) and not getattr(cls, '_c_logged', False):
            init = cls.__init__

            def __init__(self, *a, _init=init, **k):
                _init(self, *a, **k)
                _COUNTS[(_test(), 'UniformCase', repr(self.junk))] += 1
            cls.__init__, cls._c_logged = __init__, True


def pytest_collection_finish(session):
    _patch()


def pytest_unconfigure(config):
    with open(os.environ['C_HELPER_LOG'], 'a') as f:
        for (t, h, j), n in sorted(_COUNTS.items()):
            f.write('%s\t%s\t%s\t%d\n' % (t, h, j, n))


if __name__ == '__main__':
    by = collections.defaultdict(set)
    nojunk = []
    rows = [l.rstrip('\n').split('\t') for l in open(sys.argv[1])]
    dirt = {t for t, h, j, n in rows if h == '_hostile.dirty'}
    for t, h, j, n in rows:
        if h != '_hostile.dirty':
            by[(h, j)].add(t)
            if h != 'UniformCase' and j == 'True' and t not in dirt:
                nojunk.append((t, h))
    for (h, j), ts in sorted(by.items()):
        files = collections.Counter(t.split('::')[0] for t in ts)
        print('%-26s junk=%-9s %4d tests  %s' % (h, j, len(ts), dict(files)))
    print('tests calling a junk=True helper with no junk written:', len(nojunk), sorted(set(nojunk))[:20])
