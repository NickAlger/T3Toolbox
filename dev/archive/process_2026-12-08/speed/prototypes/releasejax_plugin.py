"""pytest plugin for an experiment: release jax's caches after every test."""
import ctypes, gc
import pytest

@pytest.fixture(autouse=True)
def _release_jax_caches():
    yield
    import sys
    jax = sys.modules.get('jax')
    if jax is None: return
    jax.clear_caches(); gc.collect()
    try: ctypes.CDLL('libc.so.6').malloc_trim(0)
    except OSError: pass
