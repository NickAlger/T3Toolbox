# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Test mode: while the ordinary suite runs, every library function's arguments and returns are matched against the
types its own signature states, as ``_signature_comments.py`` reads them. A test helper (not a test file), switched on in ``tests/conftest.py`` by the environment
variable ``T3TOOLBOX_TYPE_TEST_MODE``, whose value is the folder the records go to.

:py:func:`install` replaces every function and method of ``t3toolbox`` that has a record of class "read"
(``_signature_comments.py``) by a wrapper, in every module and class that holds that same function object. The
wrapper binds the call's arguments by name and

1. matches the inputs the caller passed (a default is the function's own value, not an input), in one
   ``match_types`` call;
2. calls the function;
3. if it returned, matches the inputs and the stated returns together, so that a return's sizes are compared with
   the inputs';
4. asks a returned object for the frame and the properties its type states (``_properties.py``), in the first
   :py:data:`_MAX_ASKED` calls of each function.

A function with ``typing.overload`` stubs has one case for each: its call is matched, as above, against the first
case whose parameters fit it as well (an object fits a parameter that names its class), and a call that fits none is
refused. It records and never raises: whatever the function returns or raises passes through untouched. Beyond the
arguments it supplies: each boolean parameter that a guard names, as a flag of its own name; ``left_open`` and
``right_open`` from the boundary arguments (``left_boundary``, ``incoming_left``, ...) when their types are not matched; ``F`` from
``order`` (``tuple(n + 1 for n in order)``), an argument or the field of a batch; ``()`` for each group that an equation of the
signature, ``C=()``, says is empty. A weak reading (``[W]``, kinds) passes if any of its readings fits; the
readings of one call take one kind. Outcomes, keyed by function and the first line of the message:

| outcome | meaning |
|---|---|
| ``fit`` | inputs fit, returns fit |
| ``raised`` | inputs fit, the function raised |
| ``refused, raised`` | inputs refused, and the function raised too: the signature and the code agree |
| ``refused, returned`` | inputs refused, the function returned: the stated type is false or stricter than the code |
| ``returns refused`` | inputs fit, returns refused: a return's stated type (or an input's) is false |
| ``not checkable`` | a pattern could not be used, or a value it needs was not supplied: why |
| ``returns not checkable`` | as ``not checkable``, where a return is an object or writes a sum: its claim goes unchecked |
| ``unsplit`` | (beside ``fit``) the parse left a block of groups unsplit |

Results are remembered by function and by what the matcher reads of the values (containers, shapes, dtype kinds,
integers), so a call on shapes seen before costs a lookup.

**The group census.** Of each call whose inputs fit and which returned, it also records whether each group of axes in the
signature (the stacks ``W``, ``K``, ``C``, the jet axes ``F``, ...) was empty, as the match solved it, and whether a file under
``tests/`` made the call or the library did. ``tools/signature_comments.py`` compares that with what the signature admits (``_signature_comments.admitted_groups``).

:py:func:`write_records` writes both at the end of a session, one file per process.
"""
import collections
import dataclasses
import functools
import importlib
import inspect
import itertools
import json
import os
import pkgutil
import re
import sys
import types
import typing as typ

import numpy as np

import _signature_comments
import t3toolbox.manifold as t3m
from t3toolbox import safety
from t3toolbox.backend.base.type_patterns import (Alternatives, BOUNDARY_ARGUMENTS, Parts, Sum, _class_fields, _Fields, _fields_of, _leaves, _object_of,
                                                  _terms, empty_groups, is_asked_for, match_types, signature_statements, signature_ties, tied_members, type_pattern)

ENV = 'T3TOOLBOX_TYPE_TEST_MODE'
MAX_COMBINATIONS = 64
_TESTS = os.path.dirname(os.path.abspath(__file__)) + os.sep
_SKIP_MODULES = ('t3toolbox.backend.base.type_patterns',)           # the matcher itself
_UNDETERMINED = ('do not determine', 'which of', 'depends on the number of axes')

_RECORDS: typ.Dict[typ.Tuple[str, str, str], list] = {}            # (function, outcome, first line) -> [count, example]
_CALLS: typ.Counter = collections.Counter()                         # function -> calls
_INPUTS: typ.Dict = {}                                              # (function, key) -> (status, message, ...)
_JOINT: typ.Dict = {}                                               # (function, key) -> (status, message, unsplit, groups)
_GROUPS: typ.Set[typ.Tuple[str, str, str, bool]] = set()            # (function, group, case, called from tests/)
WRAPPED: typ.Dict[str, '_Spec'] = {}                                # function -> its spec
NOT_REACHED: typ.Dict[str, str] = {}                                # function -> why it was not wrapped


class _Spec(typ.NamedTuple):
    """What the wrapper of one function needs."""
    name:        str                                                # 'module:qualname'
    who:         str                                                # the qualname, for the matcher's messages
    signature:   inspect.Signature
    inputs:      typ.Dict[str, _signature_comments.Comment]         # parameter -> its read comment
    returns:     typ.Tuple[_signature_comments.Comment, ...]        # the read comments of the return, by target
    guards:      typ.Tuple[str, ...]                                # boolean parameters that a guard names
    case:        typ.Optional[int] = None                           # of a typing.overload stub: its place
    groups:      typ.Tuple[str, ...] = ()                           # the names of the signature's groups of axes
    empty:       typ.Callable = lambda values: ()                   # a call's arguments -> the groups its equations, C=(), say are empty


###############################################################################
# Installing the wrappers.
###############################################################################

def _modules() -> typ.Dict[str, types.ModuleType]:
    import t3toolbox
    out = {'t3toolbox': t3toolbox}
    for info in pkgutil.walk_packages(t3toolbox.__path__, 't3toolbox.'):
        try:
            out[info.name] = importlib.import_module(info.name)
        except Exception as e:                       # noqa: BLE001 (a module that cannot be imported is listed)
            NOT_REACHED[info.name + ':*'] = 'the module cannot be imported: %s' % e
    return out


def _resolve(module: types.ModuleType, qualname: str):
    """(the raw attribute: a function, staticmethod, classmethod or property, or another object; its owner)."""
    owner, parts = module, qualname.split('.')
    for part in parts[:-1]:
        owner = owner.__dict__.get(part)
        if not isinstance(owner, type):
            return None, None
    return owner.__dict__.get(parts[-1]), owner


def _function_of(raw):
    if isinstance(raw, (staticmethod, classmethod)):
        return raw.__func__
    if isinstance(raw, property):
        return raw.fget
    return raw


def install(comments: typ.Optional[typ.List[_signature_comments.Comment]] = None) -> None:
    """Wrap every function of the library with a read comment, everywhere it is held by name."""
    comments = _signature_comments.read_library() if comments is None else comments
    by_function = collections.defaultdict(list)
    for c in comments:
        if c.cls == 'read':
            by_function[(c.module, c.function, c.nested)].append(c)
    modules = _modules()
    wrappers = {}                                    # id(original) -> wrapper
    for (module_name, qualname, nested), found in sorted(by_function.items()):
        name = '%s:%s' % (module_name, qualname)
        if nested:
            NOT_REACHED[name] = 'a nested function (a closure, or a scan body)'
            continue
        if module_name in _SKIP_MODULES or module_name not in modules:
            NOT_REACHED[name] = 'the matcher itself' if module_name in _SKIP_MODULES else 'its module was not imported'
            continue
        raw, _ = _resolve(modules[module_name], qualname)
        func = _function_of(raw)
        if not isinstance(func, types.FunctionType) or func.__code__.co_name != qualname.split('.')[-1] \
                or not func.__code__.co_filename.endswith(found[0].file):
            NOT_REACHED[name] = 'the name is bound to %s (a decorator\'s result)' % type(raw).__name__
            continue
        wrappers[id(func)] = wrap(func, found)
    for module in modules.values():                  # every name bound to a wrapped function, classes included
        for attribute, value in list(vars(module).items()):
            if id(value) in wrappers and isinstance(value, types.FunctionType):
                setattr(module, attribute, wrappers[id(value)])
            elif isinstance(value, type) and value.__module__.startswith('t3toolbox'):
                _rebind_class(value, wrappers)


def _rebind_class(cls: type, wrappers: typ.Dict[int, typ.Callable]) -> None:
    for attribute, raw in list(vars(cls).items()):
        func = _function_of(raw)
        if id(func) not in wrappers or not isinstance(func, types.FunctionType):
            continue
        wrapper = wrappers[id(func)]
        if isinstance(raw, staticmethod):
            new = staticmethod(wrapper)
        elif isinstance(raw, classmethod):
            new = classmethod(wrapper)
        elif isinstance(raw, property):
            new = property(wrapper, raw.fset, raw.fdel, raw.__doc__)
        else:
            new = wrapper
        type.__setattr__(cls, attribute, new)


###############################################################################
# The wrapper.
###############################################################################

def wrap(func: typ.Callable, comments: typ.List[_signature_comments.Comment]) -> typ.Callable:
    """The wrapper of one function, given its comments (only the read ones are used). The definition's own comments
    are matched on every call; where the function has typing.overload stubs, the first stub that fits the call is
    matched as well (:py:func:`_case`)."""
    name = '%s:%s' % (comments[0].module, comments[0].function)
    comments = [c for c in comments if c.cls == 'read']
    signature, groups = inspect.signature(func), tuple(_signature_comments.admitted_groups(comments))

    def spec_of(case):
        found = [c for c in comments if c.case == case]
        guards = {g for c in found for _, r in c.readings for g in re.findall(r'\bif (?:not )?(\w+)', r)}
        return _Spec(name, comments[0].function, signature, {c.target: c for c in found if c.target[:2] != '->'},
                     tuple(c for c in found if c.target[:2] == '->'), tuple(p for p in signature.parameters
                                                                            if p in guards), case, groups,
                     lambda values: empty_groups(func, values, comments[0].function))

    cases = [spec_of(k) for k in sorted({c.case for c in comments if c.case is not None})]
    checks = [(spec, functools.partial(_before, spec)) for spec in [spec_of(None)] if spec.inputs or spec.returns]
    checks += [(cases[0], functools.partial(_case, cases))] if cases else []
    WRAPPED[name] = checks[0][0]

    stated = _stated_of_returns(func)

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if _ASKING[0]:                               # a call of the tool's own, while it asks for a property
            return func(*args, **kwargs)
        _CALLS[name] += 1
        states = []
        for spec, before in checks:
            try:
                states.append(before(args, kwargs))
            except Exception as e:                   # noqa: BLE001 (the tool never raises)
                states.append((spec, None))
                _record(spec, 'not checkable', 'the tool failed: %s: %s' % (type(e).__name__, e), None)
        try:
            result = func(*args, **kwargs)
        except BaseException:
            for spec, state in states:
                _after(spec, state, raised=True)
            raise
        from_tests = sys._getframe(1).f_code.co_filename.startswith(_TESTS)
        for spec, state in states:
            _GROUPS.update((name, group, case, from_tests) for group, case in _after(spec, state, result=result))
        if stated:
            _ask_properties(func, checks[0][0] if checks else spec_of(None), stated, args, kwargs, result)
        _ask_ties(func, checks[0][0] if checks else spec_of(None), args, kwargs, result)
        return result

    wrapper.__t3toolbox_type_test_mode__ = True
    return wrapper


_ASKING = [False]
_ASKED: typ.Counter = collections.Counter()          # function -> the calls whose return was asked for its properties
_MAX_ASKED = 100                                     # for each function and process: the numbers of a call cost more than its shapes


def _stated_of_returns(func) -> typ.Dict[str, typ.Tuple]:
    """What the signature states of the return as an object, by element: frames and properties."""
    try:
        return {target: found for target, found in signature_statements(func).items() if target.startswith('return')}
    except (SyntaxError, NameError, AttributeError):
        return {}


def _ask_ties(function, spec: _Spec, args, kwargs, result) -> None:
    """That the members of a return that its signature says are tied, ``tied_by=``, have equal numbers. Not asked where :py:func:`_ask_properties` is not."""
    try:
        ties = [tie for tie in signature_ties(function) if tie.argument == 'return']
        if not ties or safety.current_safety() is None:
            return
        bound = spec.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        for tie in ties:
            for i, j, a, b in tied_members(result, tie, bound.arguments[tie.labels]):
                if safety.is_tracing(a, b):
                    return
                a, b = np.asarray(a), np.asarray(b)
                scale = max(1.0, float(np.max(np.abs(a), initial=0.0))) if a.dtype.kind == 'f' else 1.0
                if a.shape != b.shape or not np.allclose(a, b, rtol=0.0, atol=scale * (1e-3 if a.dtype.itemsize < 8 else 1e-7), equal_nan=True):
                    _record(spec, 'returns refused', '%s: members %d and %d of %s are not equal, and are tied by %s' % (spec.who, i, j, tie.text, tie.labels), None)
    except Exception as e:                           # noqa: BLE001 (the tool never raises)
        _record(spec, 'returns not checkable', 'the tool cannot ask what is tied: %s: %s' % (type(e).__name__, e), None)


def _leaves_of(value):
    if isinstance(value, (tuple, list)):
        for v in value:
            yield from _leaves_of(v)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        yield from _leaves_of([getattr(value, f.name) for f in dataclasses.fields(value)])
    elif hasattr(value, 'dtype'):
        yield value


def _ask_properties(function, spec: _Spec, stated, args, kwargs, result) -> None:
    """Each property that the signature states of the return (``_properties.holds``), and that it is at the frame of the argument
    with its letter. Not asked: in unsafe mode, where the arguments may break their own types; under a trace; of numbers that
    are not finite."""
    if _ASKED[spec.name] >= _MAX_ASKED or safety.current_safety() is None:
        return
    _ASKING[0] = True
    try:
        import _properties
        bound = spec.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        values = bound.arguments
        arrays = [a for a in _leaves_of([result] + list(values.values())) if getattr(a.dtype, 'kind', '') == 'f']
        if safety.is_tracing(*arrays) or not all(np.all(np.isfinite(np.asarray(a))) for a in arrays):
            return
        tolerance = 1e-3 if any(a.dtype.itemsize < 8 for a in arrays) else 1e-7
        sharing = values.get('sharing', getattr(values.get('self'), 'sharing', None))
        groups = getattr(values.get('shared_data'), 'groups', None)
        if sharing is None and groups is not None:   # the companion of a shared frame says which modes are tied
            sharing = [next(k for k, group in enumerate(groups) if i in group) for i in range(sum(map(len, groups)))]
        size = max([1.0] + [float(np.max(np.abs(np.asarray(a)), initial=0.0)) for a in _leaves_of(list(values.values()))
                            if getattr(a.dtype, 'kind', '') == 'f'])           # what rounding in the answer is relative to
        flags = {'sharing': sharing, **values}
        at = {}                                      # frame letter -> the frame of an argument
        call = [(p, values[name]) for name, c in spec.inputs.items() if name in values for p in c.patterns]
        call += [(p, _element(result, c.target)) for c in spec.returns for p in c.patterns]
        call = [(p, _properties.taken_apart(v)) for p, v in call]

        def frame_with_masks(x, comment):           # its frame, one that holds its masks: where they are another argument, with them
            x = _properties.taken_apart(x, comment.patterns if comment else (), call)
            return getattr(x, 'frame', x)

        def is_coordinates(comment):                 # a pair (V, H), by the names its signature gives the parts
            return any(isinstance(p.body, Parts) and len(p.body.names) == 2 and not p.body.names[0].startswith(('tucker_core', 'tucker_supercore'))
                       for p in (comment.patterns if comment else ()))

        def has(p, x, comment):
            word = p.word
            index = set(re.findall(r'[a-z]\w*', word[word.index('['):])) - set(values) if word.startswith('orthogonal(') else ()
            sizes = {name for pattern in (comment.patterns if comment else ()) for name, kind in pattern.names if kind == 'size'}
            if sizes and not sizes.issuperset(index):                      # orthogonal(tt[d-1]) of a piece whose length is e
                raise LookupError('%s: the type of this object has no length %s' % (word, ', '.join(sorted(index - sizes))))
            x = _properties.taken_apart(x, comment.patterns if comment else (), call)
            if p.sizes is not None:                  # masks, with the mode sizes named beside the word
                x = _properties.masks_at_shape(x, _properties.shape_named(p.sizes, call))
            if word == 'tied' and isinstance(x, (tuple, list)) and is_coordinates(comment):
                raise LookupError('tied coordinates are those their shared geometry leaves alone: ask with the base point')
            if isinstance(x, (tuple, list)):         # raw data: the object it is, on the slots that real= names
                for pattern in comment.patterns if comment else ():
                    x = _properties.with_its_masks(x, pattern, call, values.get('shape'))
                frame = next((v for name, v in values.items() if isinstance(v, tuple) and 'masks' not in name
                              and (len(v) == 6 or len(v) == 4 and (isinstance(v[0], tuple) or name in ('frame', 'new_frame')))), None)
                named = next((name for name in ('frame', 'new_frame') if frame is not None and frame is values.get(name)), None)
                for p in spec.inputs[named].patterns if named else ():
                    frame = _properties.with_its_masks(frame, p, call, values.get('shape'))
                if word == 'gauged' and frame is None:
                    raise LookupError('coordinates are gauged at a frame, and no argument is one')
                x = _properties.as_object(x, frame if word == 'gauged' else None)
            if word == 'tied' and sharing is None:
                raise LookupError('tied: no argument says which modes share')
            if word == 'tied' and hasattr(x, 'frame') and not hasattr(getattr(x, 'x', x), 'centers'):         # a tangent: projecting it changes nothing
                name, point = next((name, v) for name, v in values.items() if hasattr(v, 'centers'))
                geometry, pairs = values['self'], [(point, x)]
                if isinstance(x, _properties.Uniform):                       # by the ragged geometry, element by element: of K + C, the points over C
                    points = _properties.elements(_properties.taken_apart(point, spec.inputs[name].patterns, call))
                    geometry = t3m.shared(t3m.MANIFOLD, sharing)
                    pairs = [(points[k % len(points)], v) for k, v in enumerate(_properties.elements(x))]
                largest = lambda v: float(np.max(np.asarray(v.coordinate_norm())))
                return all(largest(geometry.project_tied(p, v) - v) <= tolerance * (1.0 + largest(v)) for p, v in pairs)
            return _properties.holds(word, x, sharing, tolerance * (size if word == 'gauged' else 1.0), values.get('ii'))

        for name, found in signature_statements(function).items():
            for classes, statement in found if not name.startswith('return') else ():
                if isinstance(values.get(name), classes):
                    at.setdefault(statement.frame, (getattr(values[name], 'frame', values[name]), frame_with_masks(values[name], spec.inputs.get(name))))
        _ASKED[spec.name] += 1
        for target, found in stated.items():
            y = _element(result, '->' + target[6:])
            for classes, statement in found:
                if not isinstance(y, classes):
                    continue
                if statement.frame in at and statement.frame is not None:
                    frame = getattr(y, 'frame', y)
                    given, with_masks = at[statement.frame]
                    if frame is not given and not _properties.same_frame(frame_with_masks(y, next((c for c in spec.returns if c.target == '->' + target[6:]), None)), with_masks):
                        _record(spec, 'returns refused', '%s: %s is not at the frame %s' % (spec.who, target, statement.frame), None)
                for p in statement.properties:
                    given = flags.get(p.condition)
                    if p.asked is not None and given is None:
                        continue
                    if p.asked is not None or not p.negated and (hasattr(given, 'data') or hasattr(given, 'supercores') or hasattr(given, 'coordinates') or hasattr(given, 'frame')
                                          or isinstance(given, tuple) and p.condition != 'sharing'):   # it has it if the argument has
                        if not has(p.asked or p, given, spec.inputs.get(p.condition)):
                            continue
                    elif not is_asked_for(p, flags, spec.who, target):
                        continue
                    if not has(p, y, next((c for c in spec.returns if c.target == '->' + target[6:]), None)):
                        _record(spec, 'returns refused', '%s: %s does not have what its type states: %s'
                                % (spec.who, target, p.word if p.asked is None else '%s if %s is %s' % (p.word, p.condition, p.asked.word)), None)
    except Exception as e:                           # noqa: BLE001 (the tool never raises)
        _record(spec, 'returns not checkable', 'the tool cannot ask a stated property: %s: %s' % (type(e).__name__, e), None)
    finally:
        _ASKING[0] = False


def _key(value):
    """What the matcher reads of a value, as a hashable key."""
    kind = type(value)
    if kind in (tuple, list, _Fields):
        return (kind.__name__, tuple(_key(v) for v in value))
    if value is None or kind in (bool, int, str):
        return (kind.__name__, value)
    if isinstance(value, np.generic):
        return (kind.__name__, value.item() if value.dtype.kind in 'iub' else None)
    if kind is np.ndarray and value.dtype == bool:   # a mask: which slots are real
        return ('mask', value.shape, value.tobytes())
    shape = getattr(value, 'shape', None)
    if isinstance(shape, tuple):
        values = tuple(value.tolist()) if kind is np.ndarray and value.ndim == 1 and value.dtype.kind in 'iu' \
            and value.size <= 64 else None
        return (kind.__name__, shape, getattr(getattr(value, 'dtype', None), 'kind', None), values)
    return kind.__name__


def _combinations(arguments: typ.Dict[str, _signature_comments.Comment],
                  kind: typ.Optional[str] = None) -> typ.List[typ.Tuple[typ.Optional[str], typ.Dict[str, str]]]:
    """The ways to read a call's arguments together, one reading each, all of one kind (and of ``kind`` if given):
    [(the kind or None, {argument: its pattern, as the library reads an annotation's, or as text})]."""
    names, out = list(arguments), []
    labelled = lambda c: [(label, p) for (label, _), p in zip(c.readings, c.patterns)] if c.patterns else c.readings  # noqa: E731
    for choice in itertools.product(*[labelled(arguments[n]) for n in names]):
        labels = {label for label, _ in choice if label is not None} | ({kind} if kind else set())
        if len(labels) <= 1:
            out.append((next(iter(labels), None), {n: text for n, (_, text) in zip(names, choice)}))
        if len(out) >= MAX_COMBINATIONS:
            break
    return out


def _match(spec: _Spec, given, arguments) -> typ.Tuple[str, str, typ.Any]:
    """('fit', '', TypeMatch) | ('refused' | 'open' | 'not checkable', message, None)."""
    try:
        return 'fit', '', match_types(spec.who, given=given, **arguments)
    except SyntaxError as e:
        return 'not checkable', 'the pattern cannot be used: %s' % e, None
    except (TypeError, ValueError) as e:
        message = str(e)
        first = message.split('\n')[0]
        if any(word in first for word in _UNDETERMINED):
            return 'open', message, None
        return 'refused', message, None


def _case(cases: typ.List[_Spec], args, kwargs):
    """(the first case whose inputs fit the call, its state): an object fits a parameter that names its class, and
    any other value one that names none; then the patterns decide, as :py:func:`_before` matches them. Where none
    fits, the state says so, or is None if an argument is an object of a class whose fields state no types (the parse
    passes it over, and a stub that names only such classes has no records)."""
    refusals = []
    for spec in cases:
        try:
            arguments = spec.signature.bind(*args, **kwargs).arguments
        except TypeError as e:
            return spec, ('unbound', str(e))
        wrong = [n for n, c in spec.inputs.items() if n in arguments and dataclasses.is_dataclass(arguments[n])
                 and not isinstance(arguments[n], type) and type(arguments[n]).__name__ not in c.classes]
        if wrong:
            refusals.append('%s is a %s' % (wrong[0], type(arguments[wrong[0]]).__name__))
            continue
        _, state = _before(spec, args, kwargs)
        if _INPUTS[state[1]][0] == 'fit':
            return spec, state
        refusals.append(_INPUTS[state[1]][1].split('\n')[0].replace(spec.who + ': ', '', 1))
    if any(dataclasses.is_dataclass(v) and not _class_fields(type(v)) for v in arguments.values()):
        return cases[0], None
    return cases[0], ('no case', '%s: fits none of its %d cases: %s' % (cases[0].who, len(cases), ' | '.join(refusals)))


def _before(spec: _Spec, args, kwargs):
    """Bind the call, match its inputs; (the spec, the state the matching after the call needs)."""
    try:
        bound = spec.signature.bind(*args, **kwargs)
    except TypeError as e:
        return spec, ('unbound', str(e))
    passed = {name: _fields(value, spec.inputs.get(name)) for name, value in bound.arguments.items()}
    bound.apply_defaults()
    values = bound.arguments
    given = {name: values[name] for name in spec.guards if type(values.get(name)) is bool}
    batch = next((v for v in values.values() if type(v).__name__.endswith('Batch')), None)
    order = values.get('order', getattr(batch, 'order', None))
    if isinstance(order, (tuple, list)) and all(type(n) is int for n in order):
        given['F'] = tuple(n + 1 for n in order)
    given.update(dict.fromkeys(spec.empty(values), ()))
    used = {name: _of_class(c, values[name]) for name, c in spec.inputs.items() if name in passed and name != 'cls'
            and spec.signature.parameters[name].kind not in (inspect.Parameter.VAR_POSITIONAL,
                                                             inspect.Parameter.VAR_KEYWORD)}
    for name, end in ((name, end + '_open') for name, end in BOUNDARY_ARGUMENTS.items()):
        if name in values and name not in used:
            given[end] = (isinstance(values[name], str) and values[name] == 'open')
    kind = values.get('kind') if isinstance(values.get('kind'), str) else None
    kind = kind if kind in _signature_comments.KINDS else None
    used = {n: c for n, c in used.items() if _speaks_of(c, kind)}
    combos = _combinations(used, kind)
    key = (spec.name, spec.case, tuple((n, _key(passed[n])) for n in used),
           tuple((n, _key(v)) for n, v in given.items()))
    if key not in _INPUTS:
        results = [_match(spec, given, {n: (passed[n], text) for n, text in combo.items()}) for _, combo in combos]
        fitting = [k for k, r in enumerate(results) if r[0] == 'fit'] + \
            [k for k, r in enumerate(results) if r[0] == 'open']          # the combinations that fit, the open after
        if any(r[0] == 'fit' for r in results) and not spec.returns:
            s = next(r[2] for r in results if r[0] == 'fit')
            unsplit = tuple(sorted(name for name in s.sizes if '+' in name))
            _INPUTS[key] = ('fit', '', fitting, unsplit, _groups_of(spec, s))
        elif fitting:
            _INPUTS[key] = ('fit', '', fitting, None, _groups_of(spec, results[fitting[0]][2]))
        else:                                        # refused only if every reading is refused
            worst = next((r for r in results if r[0] != 'refused'), results[0])
            _INPUTS[key] = (worst[0], worst[1], [], None, ())
    return spec, ('bound', key, combos, given, {n: passed[n] for n in used}, kind)


def _groups_of(spec: _Spec, s) -> typ.Tuple[typ.Tuple[str, str], ...]:
    """(name, 'empty' | 'nonempty') of each group that a match solved (None: no match). A group inside a block that
    the arguments do not split is (name, 'unsplit'); one per mode, ``F_in[i]``, is empty if it is ``()`` in every mode."""
    sizes = {} if s is None else s.sizes
    blocks = {name for block in sizes if '+' in block for name in block.split('+')}
    return tuple((name, 'unsplit' if name in blocks else 'nonempty' if any(axes not in ((), None) for axes in sizes[name]) else 'empty')
                 for name in spec.groups if name in sizes or name in blocks)


def _fields(value, comment: typ.Optional[_signature_comments.Comment] = None):
    """An object of a class whose fields state their types, as ``match_types(f, locals())`` takes it apart: the tuple of
    those fields, an object in a field taken apart in turn; any other value as it is. Where the comment's ``Union`` also
    takes a sequence, the fields are marked as an object's, as the library marks them."""
    if isinstance(value, type) or not _class_fields(type(value)):
        return value
    marked = any(isinstance(p.body, Alternatives) and p.body.cls == type(value).__name__
                 for p in (comment.patterns if comment else ()))
    return _fields_of(value, _object_of(type(value), True, (), marked), 'value', 'value')


def _of_class(comment: _signature_comments.Comment, value) -> _signature_comments.Comment:
    """The comment with only the readings of the value's class, where its readings are of several classes (a ``Union`` of
    them): the value is matched against the pattern of its own class, as ``match_types`` matches it."""
    own = [k for k, cls in enumerate(comment.classes) if cls is not None and cls == type(value).__name__]
    return comment._replace(readings=tuple(comment.readings[k] for k in own),
                            patterns=tuple(comment.patterns[k] for k in own)) if own else comment


def _speaks_of(comment: _signature_comments.Comment, kind: typ.Optional[str]) -> bool:
    """Whether a comment says something of a call of this kind (None: the call's kind is not known). A comment that
    states some kinds only says nothing of the others, nor of a call whose kind is not known."""
    labels = {label for label, _ in comment.readings}
    if kind is not None:
        return bool(labels & {None, kind})
    return labels <= {None} or set(_signature_comments.KINDS) <= labels


def _element(value, target: str):
    """The part of a returned value a return comment describes: '->' the whole, '->[0][1]' an element."""
    for index in target[2:].strip('[]').split('][') if target != '->' else ():
        if not isinstance(value, (tuple, list)) or int(index) >= len(value):
            raise LookupError('the return has no element %s' % target[2:])
        value = value[int(index)]
    return value


def _after(spec: _Spec, state, raised: bool = False, result=None) -> typ.Tuple[typ.Tuple[str, str], ...]:
    """Record the outcome of a call; the groups (:py:func:`_groups_of`) of one whose inputs fit and which returned."""
    try:
        if state is None:
            return ()
        if state[0] == 'unbound':
            _record(spec, 'not checkable', 'the call does not bind: %s' % state[1], None)
            return ()
        if state[0] == 'no case':
            _record(spec, 'refused, raised' if raised else 'refused, returned', state[1], None)
            return ()
        _, key, combos, given, values, kind = state
        if not values and not spec.returns:
            _record(spec, 'nothing to check', '', None)    # only defaults met the commented parameters
            return ()
        status, message, fitting, unsplit, groups = _INPUTS[key]
        example = lambda: {'inputs': {n: _describe(v) for n, v in values.items()}}   # noqa: E731
        if status == 'not checkable':
            _record(spec, status, message, example)
        elif status == 'refused':
            _record(spec, 'refused, raised' if raised else 'refused, returned', message, example)
        elif raised:
            _record(spec, 'raised', '', None)
        elif isinstance(result, types.GeneratorType):
            _record(spec, 'not checkable', 'the function returns a generator', None)
        elif unsplit is not None:                    # no return is commented: the inputs decide
            _record(spec, 'fit', '', None)
            if unsplit:
                _record(spec, 'unsplit', ', '.join(unsplit), example)
            return groups
        else:                                        # the return may settle what the inputs leave open
            return _check_returns(spec, key, combos, given, values, fitting, result, kind) or groups
    except Exception as e:                           # noqa: BLE001 (the tool never raises)
        _record(spec, 'not checkable', 'the tool failed: %s: %s' % (type(e).__name__, e), None)
    return ()


def _check_returns(spec, key, combos, given, values, fitting, result, kind) -> typ.Tuple[typ.Tuple[str, str], ...]:
    returns, claims = {}, False                      # claims: a return is an object, or writes a sum
    for c in spec.returns:
        if not _speaks_of(c, kind):
            continue
        try:
            value = _element(result, c.target)
            c = _of_class(c, value)
            fields = _fields(value, c)                                        # an object: its fields
            returns[c.target] = (fields, c)
            claims = claims or fields is not value or _has_sum(c)
        except LookupError as e:
            _record(spec, 'returns refused', '%s: %s' % (spec.who, e), lambda: {'returned': _describe(result)})
            return ()
    if not returns and not values:
        _record(spec, 'nothing to check', '', None)        # the comments state other kinds only
        return ()
    joint_key = (key, tuple((t, _key(v)) for t, (v, _) in returns.items()))
    if joint_key not in _JOINT:
        out = ('not checkable', 'the inputs leave a count undetermined, and no return is commented', (), ())
        readings = {'returned' + t[2:]: c for t, (_, c) in returns.items()}
        for k in fitting:                            # refused only if every reading is refused
            label, inputs = combos[k]
            for _, extra in _combinations(readings, label or kind) if readings else [(None, {})]:
                arguments = {n: (values[n], text) for n, text in inputs.items()}
                arguments.update({n: (returns['->' + n[8:]][0], text) for n, text in extra.items()})
                status, message, s = _match(spec, given, arguments)
                if status == 'fit':
                    out = ('fit', '', tuple(sorted(name for name in s.sizes if '+' in name)), _groups_of(spec, s))
                    break
                if status != 'refused' or out[0] != 'not checkable' or out[1].startswith('the inputs leave'):
                    out = ('returns refused' if status == 'refused' else 'not checkable', message, (), ())
            if out[0] == 'fit':
                break
        _JOINT[joint_key] = out
    status, message, unsplit, groups = _JOINT[joint_key]
    if status == 'not checkable' and claims:
        status = 'returns not checkable'             # a claim that is never checked: a finding
    example = lambda: {'inputs': {n: _describe(v) for n, v in values.items()},          # noqa: E731
                       'returned': {t: _describe(v) for t, (v, _) in returns.items()}}
    _record(spec, status, message, example if status != 'fit' else None)
    if unsplit:
        _record(spec, 'unsplit', ', '.join(unsplit), example)
    return groups


def _has_sum(comment: _signature_comments.Comment) -> bool:
    """Whether a return comment writes a size worked out from others (``n[i]+n_other[i]``)."""
    return any(isinstance(term, Sum) for _, text in comment.readings for leaf in _leaves(type_pattern(text).body)
               for term in _terms(leaf))


def _describe(value, depth: int = 0) -> str:
    """A short description of a value: its container and shapes."""
    if isinstance(value, (tuple, list)):
        inner = ', '.join(_describe(v, depth + 1) for v in value[:6]) + (', ...' if len(value) > 6 else '')
        return ('(%s)' if isinstance(value, tuple) else '[%s]') % inner if depth < 3 else '%s of %d' % (
            type(value).__name__, len(value))
    shape = getattr(value, 'shape', None)
    if isinstance(shape, tuple):
        return '%s%s %s' % ('' if type(value) is np.ndarray else type(value).__name__ + ' ', shape,
                            getattr(value, 'dtype', ''))
    return repr(value)[:40] if value is None or isinstance(value, (bool, int, float, str)) else type(value).__name__


def _record(spec: _Spec, outcome: str, message: str, example) -> None:
    key = (spec.name, outcome, message.split('\n')[0][:300])
    entry = _RECORDS.get(key)
    if entry is None:
        details = example() if example is not None else {}
        details['message'] = message[:2000]
        _RECORDS[key] = [1, details]
    else:
        entry[0] += 1


###############################################################################
# The records.
###############################################################################

def write_records(folder: str) -> str:
    """Write this process's records to ``folder``; returns the file's path."""
    os.makedirs(folder, exist_ok=True)
    worker = os.environ.get('PYTEST_XDIST_WORKER', 'main')
    path = os.path.join(folder, 'records_%s.json' % worker)
    with open(path, 'w') as f:
        json.dump({'worker': worker,
                   'calls': dict(_CALLS),
                   'wrapped': sorted(WRAPPED),
                   'not_reached': NOT_REACHED,
                   'groups': sorted(_GROUPS),
                   'records': [{'function': fn, 'outcome': outcome, 'first_line': first, 'count': count,
                                'example': example}
                               for (fn, outcome, first), (count, example) in sorted(_RECORDS.items())]}, f, indent=0)
    return path
