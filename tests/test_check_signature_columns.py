# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
"""``tools/check_signature_columns.py`` on small sources: a table is checked, and nothing is aligned across a broken
argument or return, the comment on its closing bracket included."""
import importlib.util
import os
import tempfile
import unittest

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools', 'check_signature_columns.py')
_spec = importlib.util.spec_from_file_location('check_signature_columns', _PATH)
columns = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(columns)


def findings(source):
    with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False) as f:
        f.write(source)
    try:
        return columns.check(f.name, False)
    finally:
        os.remove(f.name)


class TestColumns(unittest.TestCase):

    def test_a_table_with_a_comment_out_of_column_is_reported(self):
        source = '''
def f(
        a:   Annotated[NDArray, Spec(shape='C+(n,)')],  # one
        bb:  Annotated[NDArray, Spec(shape='C')],      # two
) -> NDArray:
    pass
'''
        self.assertEqual(len(findings(source)), 1)

    def test_a_remark_after_the_closing_bracket_of_a_return_is_aligned_with_nothing(self):
        source = '''
def f(
        a: Annotated[NDArray, Spec(shape='C+(n,)')],
) -> Tuple[
    Annotated[NDArray, Spec(name='x', shape='C+(n,)')],  # the first
    Annotated[NDArray, Spec(name='y', shape='C')],       # the second
]:  # a remark on the whole return
    pass
'''
        self.assertEqual(findings(source), [])

    def test_the_comment_on_the_closing_bracket_of_a_broken_argument_is_aligned_with_nothing(self):
        source = '''
def f(
        frame: Union[
            Tuple[NDArray, NDArray],  # one form
            Tuple[NDArray],           # the other
        ],  # a remark on the argument
        b: int = 0,
) -> NDArray:
    pass
'''
        self.assertEqual(findings(source), [])

    def test_inside_a_broken_argument_the_comments_are_still_a_table(self):
        source = '''
def f(
        frame: Union[
            Tuple[NDArray, NDArray],  # one form
            Tuple[NDArray],        # the other
        ],  # a remark on the argument
) -> Annotated[NDArray, Spec(shape='C')]:
    pass
'''
        self.assertEqual(len(findings(source)), 1)


if __name__ == '__main__':
    unittest.main()
