"""K7 revision 1 (S5): a pytest plugin that records every caller of sampling_variables.frame_form (the function the
caller's frame belongs to, with its module), and, for the pinned test, the stack of library functions above it.
    PYTHONPATH=<tree>:k7 python -B -m pytest -p frame_form_trace <files>      (writes $K7_TRACE_OUT, a text table)"""
import collections
import os
import sys

CALLERS = collections.Counter()
PINNED = collections.Counter()
_node = ['']


def pytest_configure(config):
    import t3toolbox.backend.sampling_variables as sv
    import t3toolbox.backend.geometry as bgeo
    original = sv.frame_form

    def traced(frame):
        f = sys._getframe(1)
        CALLERS['%s.%s' % (f.f_globals.get('__name__'), f.f_code.co_name)] += 1
        if 'sequence_of_cores' in _node[0]:
            chain, g = [], f
            while g is not None:
                if g.f_globals.get('__name__', '').startswith('t3toolbox'):
                    chain.append('%s.%s' % (g.f_globals['__name__'].split('.')[-1], g.f_code.co_name))
                g = g.f_back
            PINNED[' <- '.join(chain)] += 1
        return original(frame)
    sv.frame_form = traced
    bgeo.frame_form = traced


def pytest_runtest_setup(item):
    _node[0] = item.nodeid


def pytest_unconfigure(config):
    with open(os.environ.get('K7_TRACE_OUT', 'frame_form_trace.txt'), 'w') as out:
        out.write('# callers of frame_form (the calling function), calls\n')
        for k, v in CALLERS.most_common():
            out.write('%s\t%d\n' % (k, v))
        out.write('\n# the pinned test (test_a_store_given_as_a_sequence_of_cores): the library chain of each call\n')
        for k, v in PINNED.most_common():
            out.write('%s\t%d\n' % (k, v))
