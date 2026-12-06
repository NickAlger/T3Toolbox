#!/usr/bin/env python3
"""K4 prototype, round 3 (prose §4): run after proto_edit.py, _r1, _r2. Adds PackedVectors.allclose and
corewise_equal (decision 117), so that the doctests of prose §4 run.

    python3 proto_edit_r3.py TREE
"""
import os
import sys

p = os.path.join(os.path.abspath(sys.argv[1]), 't3toolbox/uniform_tucker_tensor_train.py')
t = open(p).read()
old = "    def unpack(self) -> Tuple[NDArray, ...]:      # len=d, elm_shape=lead+(Ni,): the padding cut off\n"
assert t.count(old) == 1
new = '''    def allclose(self, other, rtol=None, atol=None) -> bool:
        """placeholder"""
        if not isinstance(other, PackedVectors):
            raise TypeError('PackedVectors.allclose: other is a PackedVectors; got %s' % _given_where_packed(other))
        if other.mode_sizes != self.mode_sizes:
            raise ValueError('PackedVectors.allclose: other has the mode sizes %s, where this has %s'
                             % (other.mode_sizes, self.mode_sizes))
        if tuple(other.array.shape[:-1]) != tuple(self.array.shape[:-1]):
            raise ValueError("PackedVectors.allclose: other's array has shape %s but its width, where this has %s"
                             % (tuple(other.array.shape), tuple(self.array.shape)))
        a, b = self.unpack(), other.unpack()
        if rtol is None:
            rtol = safety.comparison_rtol(tuple(a) + tuple(b))
        atol = 0.0 if atol is None else atol
        diff = float(np.sqrt(sum(float(np.sum((np.asarray(x) - np.asarray(y)) ** 2)) for x, y in zip(a, b))))
        na = float(np.sqrt(sum(float(np.sum(np.asarray(x) ** 2)) for x in a)))
        nb = float(np.sqrt(sum(float(np.sum(np.asarray(y) ** 2)) for y in b)))
        return bool(diff <= atol + rtol * max(na, nb))

    def corewise_equal(self, other) -> bool:
        """placeholder"""
        return (type(other) is type(self) and other.mode_sizes == self.mode_sizes
                and tuple(other.array.shape) == tuple(self.array.shape)
                and bool(np.array_equal(np.asarray(other.array), np.asarray(self.array))))

'''
open(p, 'w').write(t.replace(old, new + old))
print('proto_edit_r3: done')
