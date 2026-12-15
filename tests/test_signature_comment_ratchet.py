# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
"""The ratchet of the signature comments: per file of ``t3toolbox/``, the number of comments that claim a shape and
cannot be read as a type pattern (``_signature_comments.py``, class "unreadable") may only go down.

The baseline, ``signature_comment_baseline.json`` beside this file, states the present: the test fails when a file
has more unreadable comments than its baseline, and also when it has fewer, so that each improvement is recorded as
a deliberate change of one line. A file absent from the baseline has baseline 0. To rewrite the baseline:

    PYTHONPATH=$PWD python tools/signature_comments.py write-baseline
"""
import json
import os
import unittest

import _signature_comments

BASELINE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'signature_comment_baseline.json')
REWRITE = 'PYTHONPATH=$PWD python tools/signature_comments.py write-baseline'


class TestUnreadableSignatureComments(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        with open(BASELINE) as f:
            cls.baseline = json.load(f)
        cls.comments = _signature_comments.read_library()
        cls.counts = _signature_comments.unreadable_counts(cls.comments)

    def test_no_file_has_more_unreadable_comments_than_its_baseline(self):
        for file, n in self.counts.items():
            with self.subTest(file=file):
                if n > self.baseline.get(file, 0):
                    new = [c for c in self.comments if c.file == file and c.cls == 'unreadable']
                    self.fail('%s has %d signature comments that claim a shape and cannot be read, where its baseline '
                              'is %d. Write them in the language of docs/type_patterns.md; the unreadable ones:\n%s'
                              % (file, n, self.baseline.get(file, 0), '\n'.join(
                                  '  line %d, %s %s: %r (%s)' % (c.line, c.function, c.target, c.written, c.reason)
                                  for c in new)))

    def test_the_baseline_states_the_present(self):
        for file, n in self.baseline.items():
            with self.subTest(file=file):
                if self.counts.get(file, 0) < n:
                    self.fail('%s has %d unreadable signature comments, fewer than its baseline %d: record the '
                              'improvement with  %s' % (file, self.counts.get(file, 0), n, REWRITE))


if __name__ == '__main__':
    unittest.main()
