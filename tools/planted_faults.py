# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Do the tests notice when a function is wrong, and do they leave alone what is free to change?

    python tools/planted_faults.py TARGET TEST [TEST ...] [-k EXPRESSION]

``TARGET`` is a function or a method of the library by its dotted name, ``t3toolbox.uniform.tucker_tensor_train.norm`` or
``t3toolbox.uniform.manifold.UT3ManifoldGeometry.retract``. Each ``TEST`` is a file or a node id, as pytest takes it; ``-k`` is passed on.

The function is changed in one way at a time, and the tests are run in a new process. Nothing is written to the library:
the function is wrapped where it is held by name, for that process only.

Changes that are faults. The tests should turn RED:

    ignore:<p>   the argument ``p`` is replaced by its default; one for every parameter that has a default
    forget:<p>   a masks argument without a default is replaced by ``None``, every slot real
    force:<p>=v  an option is replaced by another of its values: ``True`` or ``False`` by the other, one word of a choice by each other word

Changes that are allowed. The tests should stay GREEN:

    nudge        every floating number the function computes and returns is changed by a few units of rounding in its own precision
    junk         the padding of a uniform T3 the function returns, next to its masks, is filled with junk

What a line of the table says, and what it does not:

- A fault that stays green: no test notices that argument. If the count beside it is 0, the change never changed an argument: no test gives it another
  value. Where the default is the more careful of two algorithms, ``ignore`` is no fault, and ``force`` to the other one is the fault that tells.
- An allowed change that turns red: a test looks at bits or at padding. Or its tolerance is too tight for what it computes from the result: a
  difference of two nearly equal numbers loses digits. Look before judging.
- These are the faults a script can plant. A function wrong in another way (wrong masks returned, a check dropped) is not planted here.
"""
import ast
import atexit
import dataclasses
import functools
import importlib
import inspect
import os
import subprocess
import sys
import tempfile
import time
import typing

import numpy as np

_COUNT = [0]              # the calls in which the change changed something


def _resolve(target):
    """The object that holds the target (a module or a class), the target's name there, and the function."""
    parts = target.split('.')
    for k in range(len(parts) - 1, 0, -1):
        try:
            owner = importlib.import_module('.'.join(parts[:k]))
            break
        except ImportError:
            continue
    else:
        raise ValueError('no module in %r' % target)
    for name in parts[k:-1]:
        owner = getattr(owner, name)
    raw = vars(owner)[parts[-1]]
    return owner, parts[-1], getattr(raw, '__func__', raw)


def _rebind(original, wrapper):
    """Put the wrapper wherever the library holds the function by name: in its modules and in its classes."""
    for name, module in list(sys.modules.items()):
        if module is None or not name.startswith('t3toolbox'):
            continue
        for attribute, value in list(vars(module).items()):
            if value is original:
                setattr(module, attribute, wrapper)
            elif isinstance(value, type) and value.__module__.startswith('t3toolbox'):
                for a, raw in list(vars(value).items()):
                    if getattr(raw, '__func__', raw) is original:
                        type.__setattr__(value, a, type(raw)(wrapper) if isinstance(raw, (staticmethod, classmethod)) else wrapper)


def _differs(value, default):
    if default is None or value is None:
        return value is not default
    if isinstance(value, (bool, int, float, str, tuple)) and isinstance(default, (bool, int, float, str, tuple)):
        return value != default
    return True


def _parts(value, found):
    """The ids of ``value`` and of everything in it, collected in ``found``."""
    found.add(id(value))
    if isinstance(value, (tuple, list)):
        for v in value:
            _parts(v, found)
    elif isinstance(value, dict):
        for v in value.values():
            _parts(v, found)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for f in dataclasses.fields(value):
            _parts(getattr(value, f.name), found)
    return found


def _map_floats(nudge, value, given=frozenset()):
    """``value`` with ``nudge`` applied to every numpy floating array and number in it; what is not one, or holds none, is returned as it is. So is
    whatever is in ``given``, by identity: an argument that the function hands back is not a number it computed."""
    if id(value) in given:
        return value
    if isinstance(value, np.ndarray):
        return nudge(value) if value.dtype.kind == 'f' else value
    if isinstance(value, (np.floating, float)):
        return type(value)(nudge(np.asarray(value)))
    if isinstance(value, (tuple, list)) and type(value) in (tuple, list):
        return type(value)(_map_floats(nudge, v, given) for v in value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = {f.name: getattr(value, f.name) for f in dataclasses.fields(value) if f.init}
        new = {name: _map_floats(nudge, v, given) for name, v in fields.items()}
        return value if all(new[name] is fields[name] for name in fields) else dataclasses.replace(value, **new)
    return value


def _junk_pairs(value, rng):
    """``value`` with junk in the padding of every numpy ``UT3Supercores`` that stands directly before its ``UT3Masks`` in a tuple."""
    import t3toolbox.uniform as ut3
    from _uniform_reference import real_slots
    if not isinstance(value, tuple) or type(value) is not tuple:
        return value
    out = list(value)
    for k in range(len(out) - 1):
        x, masks = out[k], out[k + 1]
        if isinstance(x, ut3.UT3Supercores) and isinstance(masks, ut3.UT3Masks) and all(isinstance(A, np.ndarray) for A in x.supercores + masks.data):
            cores = tuple(np.where(real, A, (1e3 * rng.standard_normal(A.shape)).astype(A.dtype)) for A, real in zip(x.supercores, real_slots(x.shape, x.N, masks)))
            out[k] = ut3.UT3Supercores(*cores, x.shape)
            _COUNT[0] += 1
    return tuple(out)


def plant(target, change):
    """Wrap the target, in this process, so that it has the change. Called in the process that then runs the tests."""
    import t3toolbox                                         # noqa: F401  (every module that holds the function by name is loaded first)
    import t3toolbox.uniform                                 # noqa: F401
    _, _, original = _resolve(target)
    signature = inspect.signature(original)
    kind, _, p = change.partition(':')
    name, _, forced = p.partition('=')
    forced = ast.literal_eval(forced) if kind == 'force' else None
    rng = np.random.default_rng(0)

    def nudge(a):
        _COUNT[0] += 1
        return (a * (1.0 + 4.0 * np.finfo(a.dtype).eps * rng.uniform(-1.0, 1.0, a.shape))).astype(a.dtype)

    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        if kind == 'force':
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            if _differs(bound.arguments[name], forced):
                _COUNT[0] += 1
            bound.arguments[name] = forced
            return original(*bound.args, **bound.kwargs)
        if kind in ('ignore', 'forget'):
            bound = signature.bind(*args, **kwargs)
            default = None if kind == 'forget' else signature.parameters[p].default
            if p in bound.arguments and _differs(bound.arguments[p], default):
                _COUNT[0] += 1
            if kind == 'forget':
                bound.arguments[p] = None
            else:
                bound.arguments.pop(p, None)
            return original(*bound.args, **bound.kwargs)
        result = original(*args, **kwargs)
        return _map_floats(nudge, result, _parts((args, kwargs), set())) if kind == 'nudge' else _junk_pairs(result, rng)

    _rebind(original, wrapper)
    count_file = os.environ.get('PLANTED_FAULTS_COUNT_FILE')
    if count_file:
        atexit.register(lambda: open(count_file, 'w').write(str(_COUNT[0])))


def changes(target):
    """The changes to try for a target: ``(change, 'red' or 'green')``."""
    _, _, original = _resolve(target)
    for name, parameter in inspect.signature(original).parameters.items():
        if name in ('self', 'cls') or parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        if parameter.default is not parameter.empty:
            yield 'ignore:' + name, 'red'
            if isinstance(parameter.default, bool):
                yield 'force:%s=%r' % (name, not parameter.default), 'red'
            elif typing.get_origin(parameter.annotation) is typing.Literal:
                for value in typing.get_args(parameter.annotation):
                    if value != parameter.default:
                        yield 'force:%s=%r' % (name, value), 'red'
        elif name == 'masks' or name.endswith('_masks'):
            yield 'forget:' + name, 'red'
    yield 'nudge', 'green'
    yield 'junk', 'green'


def run(target, change, pytest_arguments):
    """Run the tests with one change (``None``: with none) in a new process: ``('red' | 'green' | 'error', count, seconds, the output's end)``."""
    here = os.path.dirname(os.path.abspath(__file__))
    with tempfile.NamedTemporaryFile(suffix='.count', delete=False) as f:
        count_file = f.name
    plant_line = '' if change is None else 'import planted_faults; planted_faults.plant(%r, %r); ' % (target, change)
    code = 'import sys; %simport pytest; sys.exit(pytest.main(%r))' % (plant_line, list(pytest_arguments) + ['-q', '-rfE', '-p', 'no:cacheprovider', '--no-header'])
    root = os.path.dirname(here)                                     # the script lives in tools/, the reference module in tests/
    env = dict(os.environ, PLANTED_FAULTS_COUNT_FILE=count_file, COLUMNS='400',
               PYTHONPATH=os.pathsep.join([here, os.path.join(root, 'tests'), root, os.environ.get('PYTHONPATH', '')]))
    start = time.time()
    done = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env)
    seconds = time.time() - start
    try:
        count = int(open(count_file).read() or 0)
    except (OSError, ValueError):
        count = 0
    os.unlink(count_file)
    outcome = {0: 'green', 1: 'red'}.get(done.returncode, 'error')
    if outcome == 'red':                                    # an expected failure that passes is no test noticing a fault
        failed = [line for line in done.stdout.splitlines() if line.startswith(('FAILED ', 'SUBFAILED', 'ERROR '))]
        if failed and all('Unexpected success' in line for line in failed):
            outcome = 'green*'
    return outcome, count, seconds, (done.stdout + done.stderr)[-1500:]


def main(arguments):
    if len(arguments) < 2:
        print(__doc__)
        return 2
    target, pytest_arguments = arguments[0], arguments[1:]
    print('target: %s\ntests:  %s' % (target, ' '.join(pytest_arguments)))
    outcome, _, seconds, tail = run(target, None, pytest_arguments)
    print('  %-36s %-6s %5.1f s' % ('unchanged', outcome, seconds))
    if outcome != 'green':
        print('the tests do not pass on the function as it is:\n' + tail)
        return 2
    unexpected = 0
    for change, wanted in changes(target):
        outcome, count, seconds, tail = run(target, change, pytest_arguments)
        if outcome == 'error':
            verdict = 'the run broke:\n' + tail
        elif wanted == 'red':
            verdict = 'seen' if outcome == 'red' else 'NOT SEEN (it changed an argument in %d calls)' % count
        else:
            verdict = ('ok' if count else 'nothing to change') if outcome.startswith('green') else 'A TEST DEPENDS ON IT'
        if outcome == 'green*':
            verdict += '; an expected failure passed, which is not counted'
        unexpected += outcome.rstrip('*') != wanted
        print('  %-36s %-6s %5.1f s   wanted %-6s %s' % (change, outcome, seconds, wanted, verdict))
    return 1 if unexpected else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
