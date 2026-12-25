#!/bin/bash
# A scratch copy of the library in which the two recursive helpers let go of the arrays, to test the diagnosis. The library itself is not touched.
rm -rf /root/work/lib_fixed; cp -r /root/work/T3Toolbox /root/work/lib_fixed
/root/work/venv/bin/python - <<'P'
f = '/root/work/lib_fixed/t3toolbox/backend/base/common.py'; s = open(f).read()
a = "    return tuple(dynamic), StaticSkeleton(skeleton)\n"
assert s.count(a) == 1; s = s.replace(a, "    leaves = tuple(dynamic)\n    dynamic.clear()                        # walk refers to itself and to the list: a cycle\n    return leaves, StaticSkeleton(skeleton)\n")
b = "    return walk(skeleton.tree)\n"
assert s.count(b) == 1; s = s.replace(b, "    tree = walk(skeleton.tree)\n    for _ in it: pass                      # an exhausted iterator lets go of the leaves\n    return tree\n")
open(f, 'w').write(s)
P
