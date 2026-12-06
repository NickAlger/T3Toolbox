"""K7 part D, step 10: ``tests/test_packed_frontend.py`` (K7_DESIGN_NOTE.md §5, m3; prose_edits.md §1.9).

``TestPackedVectors.test_pickle`` is rewritten to compare what a round trip must keep whatever the padding holds: the
mode sizes, the stored bytes and the real slots, on a ``PackedVectors`` with ``inf``, ``-inf`` and ``nan`` in its
padding; and it pins what ``corewise_equal``'s docstring now says: the stored arrays compared by numpy's rule for
``nan``, so that object is not corewise-equal even to itself, while with finite junk the round trip is.

    python3 -B stepD10_tests_packed_frontend.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 'tests/test_packed_frontend.py'
F[P] = sub(F[P], '''    def test_pickle(self):
        p = junked(PackedVectors.pack(self.y))
        q = pickle.loads(pickle.dumps(p))
        self.assertTrue(p.corewise_equal(q))
''', '''    def test_pickle(self):
        """A round trip keeps the mode sizes, the stored bytes and the real slots, whatever the padding holds
        (``inf``, ``-inf`` and ``nan`` here). ``corewise_equal`` compares the stored arrays by numpy's rule for
        ``nan`` (K7, its docstring): with ``nan`` in the padding an object is not corewise-equal even to itself; with
        finite junk the round trip is corewise-equal."""
        p = PackedVectors.pack(self.y, N=8)
        a = np.array(p.array, copy=True)
        for i, n in enumerate(p.mode_sizes):
            a[i, ..., n:] = np.resize([np.inf, -np.inf, np.nan], a[i, ..., n:].size).reshape(a[i, ..., n:].shape)
        p = PackedVectors(a, p.mode_sizes)
        q = pickle.loads(pickle.dumps(p))
        self.assertEqual(q.mode_sizes, p.mode_sizes)
        self.assertEqual(np.asarray(q.array).tobytes(), a.tobytes())
        for u, v in zip(q.unpack(), self.y):
            self.assertTrue(np.array_equal(u, v))
        self.assertFalse(p.corewise_equal(p))
        self.assertFalse(p.corewise_equal(q))
        finite = junked(PackedVectors.pack(self.y))
        self.assertTrue(finite.corewise_equal(pickle.loads(pickle.dumps(finite))))
''', 'test_pickle')
F.write()
