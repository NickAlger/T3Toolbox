# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The transformation laws read from the signature comments: a test helper (not a test file).

A signature comment may declare a space, and a space says how a value moves under the two laws of
``_typing_laws.py``. :py:func:`declared_spaces` reads the spaces of one function's comments (through
``_signature_comments.py``); :py:func:`mover` turns a space and a law into the function that moves a value. So a
law can be applied to a function with nothing written by hand but its comments.

| A space with | the jet law ``s_j -> ell_j s_j``                | the input law ``w_i -> Delta_i w_i``              |
|--------------|-------------------------------------------------|---------------------------------------------------|
| ``P``        | slot ``k`` times ``ell^k``                      | fixed                                             |
| ``P*``       | times ``ell^-k``; ``flipped``, ``ell^-(n-k)``   | fixed                                             |
| ``V_i``      | fixed                                           | ``Delta_i`` on the mode axis                      |
| ``V_i*``     | fixed                                           | ``Delta_i^-1`` on the mode axis                   |
| ``X``        | fixed                                           | ``Delta_i^-1`` on the mode axis of its first part |
| ``X*``       | fixed                                           | ``Delta_i`` on the mode axis of its first part    |
| ``E``        | fixed                                           | ``Delta_i^-1`` on every mode of the dense tensor  |
| ``E*``       | fixed                                           | ``Delta_i`` on every mode of the dense tensor     |
| ``ℝ``        | fixed                                           | fixed                                             |
| ``index^d``  | fixed                                           | fixed                                             |

``Y*`` and ``Y`` are the measurements and their dual, by the kind: probe ``P⊗V_i*`` and ``P*⊗V_i``, apply ``P`` and
``P*``. An entries measurement has no jets and is divided by ``prod_i Delta_i[n_i]`` at its index, its dual
multiplied by it: its mover needs the index, which no space carries.

**The space says which law; where the axes are is convention, not read from the comment's shape.** A value of a
space with ``V_i`` or ``V_i*`` is per mode: mode ``i`` is member ``i`` of a tuple or a list, or slice ``i`` of one
array (the uniform form, where ``Delta_i`` is padded with ones). The jet axes lead each mode's array, or the one array
of a space that is not per mode. The mode axis is the last one (so every end is closed: an open right end puts a leg
after it). The first part of an ``X`` or an ``X*`` holds the mode axes (the Tucker cores, a frame's down store, the
``V`` coordinates: the tuple orders of the project guide), its other parts none. The static checks of
``_comment_checks.py`` hold the shape of a comment that can be read to the same conventions.

Not covered: the block weight of a probe, ``(d,)+F``, whose first axis is the mode although its space has no ``V_i``.
It needs the place of the jet block read from the shape.

Homogeneity tests: necessary, not sufficient. The dense oracles stay the primary tests.
"""
import functools
import os
import sys

import numpy as np

from t3toolbox.backend.base.type_patterns import SPACES

import _signature_comments as reader
from _comment_checks import Y_OF
from _typing_laws import JetLaw


@functools.lru_cache(maxsize=None)
def _comments(file):
    with open(os.path.join(reader.REPO, file), encoding='utf-8') as f:
        return reader.read_source(file, f.read())


def declared_spaces(function):                # {target: space}
    """The spaces the signature comments of a library function declare, by target: a parameter's name, ``'->'`` the
    return. A return commented element by element, every commented element of one space, is of that space."""
    file = os.path.relpath(sys.modules[function.__module__].__file__, reader.REPO)
    spaces = {c.target: c.space for c in _comments(file) if c.function == function.__qualname__ and c.space}
    elements = {space for target, space in spaces.items() if target.startswith('->[')}
    if '->' not in spaces and len(elements) == 1:
        spaces['->'] = elements.pop()
    return spaces


def _fixed(value):
    return value


def _on_the_mode_axis(value, deltas, power):
    """``Delta_i**power`` on the last axis of mode ``i``: member ``i`` of a tuple or a list, or slice ``i`` of one
    array, where ``Delta_i`` is padded with ones."""
    if isinstance(value, (tuple, list)):
        return tuple(np.asarray(array) * delta ** power for array, delta in zip(value, deltas))
    value = np.asarray(value)
    padded = np.ones((len(deltas), value.shape[-1]))
    for i, delta in enumerate(deltas):
        padded[i, :len(delta)] = delta ** power
    return value * padded.reshape((len(deltas),) + (1,) * (value.ndim - 2) + (value.shape[-1],))


def mover(
        space,           # 'P⊗V_i*', 'X', 'Y flipped', ...: a space as a comment declares it
        law,             # a JetLaw or an InputLaw of _typing_laws
        kind=None,       # 'probe' | 'apply' | 'entries': what Y* and Y are
        index=None,      # the index of an entries measurement, len=d or shape=(d,)+W
):                       # value -> the value moved
    """How a value of ``space`` moves under ``law``: the table of the module docstring."""
    base, flipped = (space[:-len(' flipped')], True) if space.endswith(' flipped') else (space, False)
    if base in ('Y*', 'Y'):
        if kind == 'entries':
            if isinstance(law, JetLaw):
                return _fixed
            move = law.entries if base == 'Y*' else law.entries_dual
            return lambda value: move(value, index)
        if kind not in Y_OF:
            raise ValueError('%s is by kind (probe, apply, entries); got kind=%r' % (space, kind))
        base = Y_OF[kind][base == 'Y']
    factors = base.split('⊗')
    if not all(factor in SPACES for factor in factors):
        raise ValueError('%r is not a space of the vocabulary' % space)
    if isinstance(law, JetLaw):
        scale = (law.P_star_flipped if flipped else law.P_star) if 'P*' in factors else law.P if 'P' in factors \
            else None
        if scale is None:
            return _fixed
        per_mode = 'V_i' in factors or 'V_i*' in factors
        return lambda value: scale(value, lead=int(per_mode and not isinstance(value, (tuple, list))))
    for factor, power in (('V_i', 1), ('V_i*', -1)):
        if factor in factors:
            return lambda value: _on_the_mode_axis(value, law.deltas, power)
    for factor, power in (('X', -1), ('X*', 1)):
        if factor in factors:
            return lambda value: (_on_the_mode_axis(value[0], law.deltas, power),) + tuple(value[1:])
    return law.dense if 'E' in factors else law.ambient if 'E*' in factors else _fixed

