# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
"""Settings shared by every test file: the ``subTest`` label guard, and two settings that make the jax tests cheaper
(compiled programs kept on disk between runs; jax's in-memory caches released when a test process grows large).

**``subTest`` labels must be builtins.** CI's floor leg runs pytest-xdist with pytest-subtests on numpy 1.x, which
sends each subtest's ``msg`` and keyword labels to the controller through execnet. execnet serializes by exact type,
and only the builtin types below, so a numpy scalar (``numpy.int64``, ``numpy.bool_``, ``numpy.float64``), an array
or a dtype as a label fails the test there, and only there: neither pytest 9 nor a run without xdist shows it. It bit
the 2026.5.0 release and three tests of the graded-messages arc. This guard makes the mistake fail everywhere, at
the ``subTest`` call, with a message that says what to write instead (``repr(value)``).
"""

import ctypes
import gc
import os
import sys
import unittest

import pytest

_SENDABLE = (type(None), bool, int, float, complex, str, bytes)     # execnet's save_<type> methods, by exact type
_CONTAINERS = (tuple, list, set, frozenset)


def _unsendable(
        value,                      # a subTest label, or a part of one
):                                  # -> the qualified type name of its first part execnet cannot send, or None
    kind = type(value)
    if kind in _SENDABLE:
        return None
    if kind in _CONTAINERS:
        return next((bad for bad in map(_unsendable, value) if bad is not None), None)
    if kind is dict:
        return next((bad for bad in map(_unsendable, [*value.keys(), *value.values()]) if bad is not None), None)
    return kind.__module__ + '.' + kind.__qualname__


_unchecked_subTest = unittest.TestCase.subTest


def _subTest_with_builtin_labels(self, *args, **params):
    for name, value in [('msg', a) for a in args] + list(params.items()):
        bad = _unsendable(value)
        if bad is not None:
            raise TypeError(
                f"subTest label {name}={value!r} holds a {bad}: CI's floor leg (pytest-xdist on numpy 1.x) cannot "
                f"send it, and the test fails there only. Use builtins, e.g. {name}=repr(...) "
                f"(tests/conftest.py).")
    return _unchecked_subTest(self, *args, **params)


unittest.TestCase.subTest = _subTest_with_builtin_labels


# ---------------------------------------------------------------- jax: compiled programs are kept on disk
#
# Over half of the suite's time is jax compiling, and most runs compile what the run before compiled. jax can keep
# each compiled program in a folder, keyed by the traced program: a later run still traces every function (so a stray
# numpy call on a tracer still raises) and compiles only what changed. Measured 2026-12-07: the suite 37 -> 14 minutes
# with the memory release below and 4 workers; the first run into an empty folder takes about 25.
#
#   T3TOOLBOX_JAX_CACHE_DIR   the folder (default ~/.cache/t3toolbox-jax); set it empty to turn the cache off.
#                             Off by default under CI, where no folder survives the run.
#
# The folder's own path is part of jax's key, so moving it empties it. It is safe to delete at any time.

_JAX_CACHE_LIMIT_MB = 400       # the folder is trimmed to 3/4 of this when a session starts above it
_JAX_CACHE_DIR = os.environ.get('T3TOOLBOX_JAX_CACHE_DIR',
                                '' if os.environ.get('CI') else os.path.join(os.path.expanduser('~'), '.cache', 't3toolbox-jax'))


def _trim_jax_cache(
        folder:    str,     # the cache folder
        limit_mb:  float,   # trim when the files together exceed this
) -> None:
    """Delete the least recently used cache files until the folder is at 3/4 of the limit."""
    try:
        entries = [(e.stat().st_atime, e.stat().st_size, e.path) for e in os.scandir(folder) if e.is_file()]
    except OSError:
        return
    total = sum(size for _, size, _ in entries)
    if total <= limit_mb * 2**20:
        return
    for _, size, path in sorted(entries):
        try:
            os.remove(path)
        except OSError:
            continue
        total -= size
        if total <= 0.75 * limit_mb * 2**20:
            break


if _JAX_CACHE_DIR and 'JAX_COMPILATION_CACHE_DIR' not in os.environ and 'jax' not in sys.modules:
    os.environ['JAX_COMPILATION_CACHE_DIR'] = _JAX_CACHE_DIR                    # read by jax when it is imported
    os.environ.setdefault('JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS', '0')    # keep every program: most are small,
    os.environ.setdefault('JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES', '-1')    #   and there are thousands of them
    if 'PYTEST_XDIST_WORKER' not in os.environ:                                 # once a session, not once a worker
        _trim_jax_cache(_JAX_CACHE_DIR, _JAX_CACHE_LIMIT_MB)


# ---------------------------------------------------------------- jax: memory is released when a process grows large
#
# jax keeps every function it has traced for the life of the process, about 2 MB each, and the suite traces
# thousands: a test process climbed to 4 GB, which held the suite to 2 workers on a 13 GB machine. Clearing jax's
# caches after a test, once the process is above a limit, bounds it (the largest single test needs about 2.7 GB).
# Clearing after EVERY test also works and is slower: tests then trace again what they share.
#
#   T3TOOLBOX_JAX_RELEASE_ABOVE_MB   the limit in MB (default 1500); 0 never releases.

_JAX_RELEASE_ABOVE_MB = float(os.environ.get('T3TOOLBOX_JAX_RELEASE_ABOVE_MB', '1500'))


def _resident_mb() -> float:    # this process's resident memory in MB; 0.0 where /proc is absent (then nothing is released)
    try:
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0.0


@pytest.fixture(autouse=True)
def _release_jax_memory_above_the_limit():
    yield
    jax = sys.modules.get('jax')
    if jax is None or not _JAX_RELEASE_ABOVE_MB or _resident_mb() < _JAX_RELEASE_ABOVE_MB:
        return
    jax.clear_caches()
    gc.collect()
    try:
        ctypes.CDLL('libc.so.6').malloc_trim(0)     # hand the freed memory back to the system (glibc only)
    except (OSError, AttributeError):
        pass


# ---------------------------------------------------------------- test mode: the signature comments against the values
#
# With T3TOOLBOX_TYPE_TEST_MODE set to a folder, every library function's arguments and returns are matched against
# its own signature comments while the tests run, and the outcomes are written to that folder, one file per process
# (tests/_comment_test_mode.py; the report: python tools/signature_comments.py report FOLDER). It records and never
# raises. Unset, it does nothing at all.

_TYPE_TEST_MODE = os.environ.get('T3TOOLBOX_TYPE_TEST_MODE', '')
if _TYPE_TEST_MODE:
    import _comment_test_mode
    _comment_test_mode.install()

    def pytest_sessionfinish(session):
        _comment_test_mode.write_records(_TYPE_TEST_MODE)
