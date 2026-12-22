"""pytest plugin for an experiment: release jax's caches after a test only when the worker holds more than a limit."""
import ctypes, gc, os, sys
import pytest
_LIMIT_MB = float(os.environ.get('T3_JAX_RELEASE_ABOVE_MB', '1500'))

def _rss_mb():
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith('VmRSS'): return int(line.split()[1]) / 1024
    return 0.0

@pytest.fixture(autouse=True)
def _release_jax_caches_above_limit():
    yield
    jax = sys.modules.get('jax')
    if jax is None or _rss_mb() < _LIMIT_MB: return
    jax.clear_caches(); gc.collect()
    try: ctypes.CDLL('libc.so.6').malloc_trim(0)
    except OSError: pass
