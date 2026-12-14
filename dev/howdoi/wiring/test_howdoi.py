"""DRAFT of tests/test_howdoi.py: run the "How do I ...?" drift guard under pytest.

Not active here: copy to tests/test_howdoi.py when the wiring is applied (see README.md in this
folder). One test per page, so pytest-xdist spreads them over the workers; one more for program
files that no page links to.
"""
import importlib.util
import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
HOWDOI = REPO / 'docs' / 'howdoi'
PAGES = sorted(HOWDOI.glob('*.md'))

_spec = importlib.util.spec_from_file_location('check_howdoi', HOWDOI / 'check_howdoi.py')
check_howdoi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_howdoi)


@pytest.fixture(autouse=True)
def _library_on_the_path(monkeypatch):
    # The guard runs each program in a subprocess from a temporary folder, as a user would; make
    # the library importable there whether or not it is installed.
    monkeypatch.setenv('PYTHONPATH', os.pathsep.join(filter(None, [str(REPO), os.environ.get('PYTHONPATH')])))


@pytest.mark.parametrize('page', PAGES, ids=lambda p: p.stem)
def test_page(page):
    errors = check_howdoi.check_page(page, update=False, program_files=set())
    assert not errors, '\n\n'.join(errors)


def test_no_stray_programs():
    linked = set()
    for page in PAGES:
        _, paths, _ = check_howdoi.parse(page.read_text().split('\n'))
        linked |= {(page.parent / p).resolve() for p in paths.values()}
    stray = sorted(set((REPO / 'examples' / 'howdoi').glob('*.py')) - linked)
    assert not stray, f'program files that no page links to: {[s.name for s in stray]}'
