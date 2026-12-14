"""K5, second reviewer: validation of r2_witness.py on hand conversions of one backend test.

    python3 r2_validate.py BASE_TREE OUT_DIR

Makes OUT_DIR/v<k>/ (the base library, its tests, test_sampling_functions.py's TestTheTwins::test_the_point_twins
converted by hand in five ways) and prints the command lines to run. The conversions (the 'ragged' subtests of the
point twins, whose sample is a tuple handed to ut3_*):
  v0  mechanical: the sample packed at the call (pack_vectors(s, N, len_P=len(order))), a probe c packed, the probe
      results unpacked with packing.unpack_vectors(got, xu[2]) and compared as before            -> SAME expected
  v1  other samples: the uniform call gets a sample drawn again                                  -> DIFFER
  v2  another W: the uniform call gets the sample's first W slice only                           -> DIFFER
  v3  the padding compared: the probe results compared packed (assert_vectors' packed branch,
      padding == 0) instead of unpacked                                                         -> DIFFER (unpack-out)
  v4  junk in the padding of the packed sample (the engine masks it today: the test passes)      -> DIFFER (raw)
  v5  unpacked at the wrong sizes (one width too many)                                           -> DIFFER (unpack-out)
"""
import os
import shutil
import sys

BASE, OUT = sys.argv[1], sys.argv[2]
F = 'tests/test_sampling_functions.py'
OLD_P = "                        self.assert_vectors(kind, getattr(ut3s, 'ut3_%s' % kind)(xu, s, **kw), z, packed)\n"
OLD_J = ("                        self.assert_vectors(kind, getattr(ut3s, 'ut3_%s_corewise_tangent' % kind)"
         "(xu, s, self.du.data[:2], **kw),\n                                            J, packed)\n")
OLD_C = "                        cu = packed_with_garbage(c, self.N) if (packed and kind == 'probe') else c\n"
OLD_BASE = "                        base = tuple(s) if not packed else self._ragged_of(s, order)\n"
HEAD = "import t3toolbox.backend.ut3_sampling as ut3s\n"


def variant(k):
    src = open(os.path.join(BASE, F)).read()
    for old in (OLD_P, OLD_J, OLD_C, OLD_BASE, HEAD):
        assert src.count(old) >= 1, old
    src = src.replace(HEAD, HEAD + "import t3toolbox.backend.packing as packing_v\n", 1)
    pos = src.index('    def test_the_point_twins')
    head, body = src[:pos], src[pos:]
    end = body.index('    def test_the_tangent_twins')
    body, tail = body[:end], body[end:]
    # the uniform sample: packed at the call for the ragged rows
    su = {0: "packing_v.pack_vectors(s, self.N, len_P=len(order))",
          1: "packing_v.pack_vectors(jet_sample(kind, np.random.default_rng(99), order), self.N, len_P=len(order))",
          2: "packing_v.pack_vectors([a[..., :1, :] for a in s], self.N, len_P=len(order))",
          3: "packing_v.pack_vectors(s, self.N, len_P=len(order))",
          4: "packed_with_garbage(s, self.N, len(order))",
          5: "packing_v.pack_vectors(s, self.N, len_P=len(order))"}[k]
    body = body.replace(OLD_BASE, OLD_BASE + (
        "                        su = s if (packed or kind == 'entries') else %s\n" % su), 1)
    unpack = {0: "packing_v.unpack_vectors(%s, xu[2])", 1: "packing_v.unpack_vectors(%s, xu[2])",
              2: "packing_v.unpack_vectors(%s, xu[2])", 3: "%s",
              4: "packing_v.unpack_vectors(%s, xu[2])",
              5: "packing_v.unpack_vectors(%s, [n + 1 for n in xu[2]])"}[k]
    pk = "True" if k == 3 else "packed"
    got_p = "getattr(ut3s, 'ut3_%s' % kind)(xu, su, **kw)"
    got_j = "getattr(ut3s, 'ut3_%s_corewise_tangent' % kind)(xu, su, self.du.data[:2], **kw)"
    new_p = ("                        g_ = %s\n" % got_p +
             "                        self.assert_vectors(kind, %s if (kind == 'probe' and not packed) else g_, z, "
             "packed if kind != 'probe' else (%s))\n" % (unpack % 'g_', pk))
    new_j = ("                        j_ = %s\n" % got_j +
             "                        self.assert_vectors(kind, %s if (kind == 'probe' and not packed) else j_, J, "
             "packed if kind != 'probe' else (%s))\n" % (unpack % 'j_', pk))
    body = body.replace(OLD_P, new_p, 1).replace(OLD_J, new_j, 1)
    body = body.replace(OLD_C, "                        cu = packed_with_garbage(c, self.N) if (packed and kind == "
                        "'probe') else (packing_v.pack_vectors(c, self.N) if kind == 'probe' else c)\n", 1)
    body = body.replace("(\n                                xu, s, cu,", "(\n                                xu, su, cu,")
    assert body.count('xu, su, cu,') == 2, body.count('xu, su, cu,')
    d = os.path.join(OUT, 'v%d' % k)
    if os.path.exists(d):
        shutil.rmtree(d)
    shutil.copytree(os.path.join(BASE, 't3toolbox'), os.path.join(d, 't3toolbox'))
    shutil.copytree(os.path.join(BASE, 'tests'), os.path.join(d, 'tests'))
    open(os.path.join(d, F), 'w').write(head + body + tail)
    return d


for k in range(6):
    print(variant(k))
