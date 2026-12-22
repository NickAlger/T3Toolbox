"""K7 revision 2 (S3): a measuring pytest plugin (`-p r2_seed_check`): every junk written by tests/_hostile.py is
logged as (the test, a crc32 of the junked array), to compare one file run in two orders.  $K7_SEED_LOG: the log."""
import os
import zlib


def pytest_configure(config):
    import _hostile
    original = _hostile.dirty

    def dirty(x, real, kind, generator=None):
        out = original(x, real, kind, generator)
        if kind is not None and out is not x:
            test = os.environ.get('PYTEST_CURRENT_TEST', '').rsplit(' (', 1)[0]
            with open(os.environ['K7_SEED_LOG'], 'a') as f:
                f.write('%s\t%08x\n' % (test, zlib.crc32(out.tobytes())))
        return out
    _hostile.dirty = dirty
