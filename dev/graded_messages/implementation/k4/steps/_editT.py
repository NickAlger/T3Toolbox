"""Part T's variant of ``_edit.Files``: the same reading, asserting and writing, but a step may name how many of its
new lines pass 120 columns (``write(long_lines=n)``), each printed. Part T converts calls inside lines that already
pass 120 columns (the oracle sweeps' one-line checks): re-flowing them would change unchanged code (K3's part T left
such lines as they were, ``K3_partT_HANDOVER.md`` §3.3). The count is asserted exactly, so no other line slips
through."""
from _edit import Files as _Files, sub  # noqa: F401  (sub re-exported for the steps)


class Files(_Files):

    def write(self, long_lines=0):
        found = []
        for rel, t in self.text.items():
            old = set((self.root / rel).read_text().split('\n'))
            for i, line in enumerate(t.split('\n')):
                if len(line) > 120 and line not in old:
                    found.append((rel, i + 1, len(line)))
        assert len(found) == long_lines, ('new lines over 120 columns', found)
        for rel, i, n in found:
            print('long line (accepted):', rel, i, n)
        for rel, t in self.text.items():
            (self.root / rel).write_text(t)
        print('written:', ', '.join(sorted(self.text)))
