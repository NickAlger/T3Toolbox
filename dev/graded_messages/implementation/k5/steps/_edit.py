"""K5 part T's step helpers (from k4/steps/_edit.py and _editT.py, the prose reader left out: part T writes no
prose): replace with each occurrence asserted; read every file of a step once, edit in memory, write all at the end
(nothing written if an assertion fails); every new line within 120 columns unless the step names how many pass it."""
import pathlib


def sub(t, old, new, what='', count=1):
    n = t.count(old)
    assert n == count, (what, old[:100], n)
    return t.replace(old, new)


class Files:
    '''Read the tree's files once, edit in memory, write all at the end.'''

    def __init__(self, root):
        self.root = pathlib.Path(root)
        self.text = {}

    def __getitem__(self, rel):
        if rel not in self.text:
            self.text[rel] = (self.root / rel).read_text()
        return self.text[rel]

    def __setitem__(self, rel, value):
        self.text[rel] = value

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
