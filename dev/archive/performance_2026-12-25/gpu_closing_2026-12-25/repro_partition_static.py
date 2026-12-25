"""The smallest reproduction, numpy only: an array handed to partition_static outlives its last name until Python's collector runs."""
import gc, weakref
import numpy as np
from t3toolbox.backend.base.common import partition_static, rebuild_static
class Array(np.ndarray): pass                                          # a plain ndarray subclass, so that a weak reference is allowed
def lives(use):
    gc.collect(); gc.disable()
    a = np.zeros(3).view(Array); r = weakref.ref(a)
    out = use((a, (1, 2))); del a, out
    before = r() is not None; gc.collect(); gc.enable()
    return 'still alive, %s after gc.collect()' % ('alive' if r() is not None else 'freed') if before else 'freed at once'
print('partition_static:                   ', lives(partition_static))
print('partition_static, then rebuild_static:', lives(lambda t: rebuild_static(*partition_static(t))))
