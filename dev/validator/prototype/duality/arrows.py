"""The arrow declarations a duality lint needs, written once. Everything here is a hand declaration.

A LEG is ``(edge, offset, basis, sign)``:

- ``edge``: ``'bond'`` (a TT bond), ``'tucker'`` (a Tucker edge), ``'mode'`` (a mode edge);
- ``offset``: which edge, relative to the site ``i`` of the step: ``0`` for bond ``i`` / Tucker edge ``i`` / mode ``i``,
  ``1`` for bond ``i + 1``;
- ``basis``: ``'L'`` or ``'R'`` on a bond, ``'D'`` or ``'U'`` on a Tucker edge, ``'N'`` on a mode edge (one basis);
- ``sign``: ``'+'`` where the edge's arrow ENTERS the array, ``'-'`` where it LEAVES (TYPE_CATALOG.md section 9; target
  decision 9.5: ``+`` is a dual index, ``-`` a plain one).

A contraction over a leg is well typed iff its two ends are the same ``(edge, offset, basis)`` with opposite signs.

Sources: the core rows are TYPE_CATALOG.md section 9 (the maintainer gave L and R on 2026-11-15; D, U, V, H are
Claude's continuation, and the checker of that section and gauge_arrow_check.py confirm them); the naming rule is
SAMPLE_VARIABLES.md sections 2 and 7 ("a variable whose name carries a basis travels against the arrows").
"""

LETTERS = {                         # letter -> (edge, its usual basis): SAMPLE_VARIABLES.md section 2
    'mu': ('bond', 'L'),
    'nu': ('bond', 'R'),
    'xi': ('tucker', 'D'),
    'eta': ('tucker', 'U'),
}
BASES = ('L', 'R', 'D', 'U')

# ---- 1. the cores: ten rows (per-core leg tables) --------------------------------------------------------------
_D = (('tucker', 0, 'D', '-'), ('mode', 0, 'N', '+'))
_L = (('bond', 0, 'L', '+'), ('tucker', 0, 'D', '+'), ('bond', 1, 'L', '-'))
_R = (('bond', 0, 'R', '-'), ('tucker', 0, 'D', '+'), ('bond', 1, 'R', '+'))
_U = (('bond', 0, 'L', '+'), ('tucker', 0, 'U', '-'), ('bond', 1, 'R', '+'))
_V = (('tucker', 0, 'U', '+'), ('mode', 0, 'N', '+'))                       # a hole: every arrow enters
_H = (('bond', 0, 'L', '+'), ('tucker', 0, 'D', '+'), ('bond', 1, 'R', '+'))  # a hole
CORES = {
    'D': _D, 'L': _L, 'R': _R, 'U': _U, 'V': _V, 'H': _H,
    'D_dot': _D, 'L_dot': _L,       # a raw core direction has the type of its core
    'Vc': _V, 'Hc': _H,             # the centers sit in the hole
}


def flip(legs):
    return tuple((e, o, b, '+' if s == '-' else '-') for e, o, b, s in legs)


# The blocks have the legs of the core they stand for, every sign flipped (TYPE_CATALOG.md section 9).
BLOCKS_MANIFOLD = {'V_tilde': flip(_V), 'H_tilde': flip(_H), 'V_tilde_dot': flip(_D), 'H_tilde_dot': flip(_L)}
BLOCKS_COREWISE = {'V_tilde': flip(_D), 'H_tilde': flip(_L), 'V_tilde_dot': flip(_D), 'H_tilde_dot': flip(_L)}

# ---- 2. the exterior: what crosses the network's boundary --------------------------------------------------------
# 'in': a jet that may enter the ring product; 'out': a jet read at the exterior, in forward order (TYPE_CATALOG 9).
W_LEG = ('mode', 0, 'N', '-')                            # w points in
Z_LEG = ('mode', 0, 'N', '+')                            # z, r, y and Jp point out
EXTERIOR = {
    'w': ((W_LEG,), 'in'), 'index': ((W_LEG,), 'in'),    # index stands for the basis vectors e_index
    'w_tilde': ((W_LEG,), 'in'),                         # the seed: the residual after the Riesz map and the turn
    'z': ((Z_LEG,), 'out'), 'r': ((Z_LEG,), 'out'), 'y': ((Z_LEG,), 'out'), 'Jp': ((Z_LEG,), 'out'),
}
EXTERIOR_NO_EDGE = {'apply', 'entries'}                  # their z, r, Jp, w_tilde have no mode edge


class T:
    '''The type of one array in a step: its legs, its order factor and its grades.'''
    def __init__(self, legs, order='in', tilde=False, dot=False, name=''):
        self.legs, self.order, self.tilde, self.dot, self.name = tuple(legs), order, tilde, dot, name

    def __repr__(self):
        g = ('~' if self.tilde else '') + ('.' if self.dot else '')
        return '%s[%s; %s%s]' % (self.name, ', '.join(show(l) for l in self.legs), self.order, (' ' + g) if g else '')


def show(leg):
    e, o, b, s = leg
    where = {'bond': 'bond i' if o == 0 else 'bond i+1', 'tucker': 'Tucker i', 'mode': 'mode i'}[e]
    return '%s/%s%s' % (where, b, s)


def parse_name(name):
    '''(letter, basis or None, tilde, dot) of a variable name of the grammar ``<letter>[_<basis>][_tilde][_dot]``;
    the private prefixes (``_Jp.``, ``_frame.``, ``_raw.``) and the short form's ``_top`` are dropped.'''
    base = name.split('.', 1)[-1].lstrip('_')
    if base.endswith('_top'):
        base = base[:-len('_top')]
    parts = base.split('_')
    letter, rest = parts[0], parts[1:]
    basis = rest.pop(0) if rest and rest[0] in BASES else None
    tilde = 'tilde' in rest
    dot = 'dot' in rest
    leftover = [p for p in rest if p not in ('tilde', 'dot')]
    return letter, basis, tilde, dot, leftover


def variable_type(name, offset_for_bond):
    '''The type of an engine variable, from its name alone (SAMPLE_VARIABLES.md section 7, "The arrows"):
    the letter gives the edge and the usual basis, a basis in the name overrides it, and a variable travels WITH
    the arrows (sign '-') iff its name carries no basis. ``offset_for_bond`` places a bond variable at bond i (0)
    or bond i+1 (1); it comes from the driver.'''
    letter, basis, tilde, dot, leftover = parse_name(name)
    if letter not in LETTERS or leftover:
        return None
    edge, usual = LETTERS[letter]
    sign = '+' if basis is not None else '-'
    leg = (edge, offset_for_bond if edge == 'bond' else 0, basis or usual, sign)
    return T((leg,), 'in', tilde, dot, name)
