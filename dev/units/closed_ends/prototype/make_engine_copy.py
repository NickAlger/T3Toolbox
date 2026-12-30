"""Apply the change "a closed end's vector is contracted into the end site's cores first" to the copy of the library in
lib_engine/. Every replacement must occur exactly once. Run from the prototype folder: python explore/make_engine_copy.py"""
import pathlib

root = pathlib.Path('lib_engine/t3toolbox/backend')


def edit(path, replacements):
    text = path.read_text()
    for old, new in replacements:
        assert text.count(old) == 1, (path.name, text.count(old), old[:70])
        text = text.replace(old, new)
    path.write_text(text)


# ------------------------------------------------------------------ the engine
HELPERS = '''class _Ends(NamedTuple):
    \'\'\'The ends of a uniform chain whose closing vector is contracted into the end site's cores before the rows run
    (``close_ends_first``): an end closed by one vector ``b`` for every sample, with no outgoing message wanted there. Each is the
    pair ``(b, e)``, ``e`` with ``b . e = 1``; ``None`` for an end that runs as the other sites do.

    At such an end every vector the engine has on the leg is a multiple of ``b``, a different one for each sample: the plain start is ``b``,
    a seeded start is the seed times ``b``, and the dot and tilde starts are zero. So ``b`` goes into the cores of the end site,
    whose leg then has size 1, and a vector on the leg is its multiple, read with ``e``. The step through the end site costs
    ``W n r`` where it cost ``W r n r``. What is returned keeps the leg: a chain's entry on it is as before, and a block of
    the end core is ``b`` times the block of the core with its leg closed.\'\'\'
    left:   Optional[Tuple[NDArray, NDArray]] = None
    right:  Optional[Tuple[NDArray, NDArray]] = None


_TT_READS = ('U', 'L', 'R', 'G', 'H', 'G_dot')          # what a row reads with the legs of a TT core: bond i, Tucker edge, bond i + 1


def _closed_end(
        boundary:  Any,              # a boundary argument, checked; a message's parts are a tuple
        size:      int,              # the leg's width
        wanted:    bool,             # an outgoing message is wanted at this end: a vector on the leg
        dtype:     Any,
        xnp,
) -> Optional[Tuple[NDArray, NDArray]]:  # (b, e), or None
    \'\'\'An end of :py:class:`_Ends`: ``'ones'`` or one vector for all samples, and nothing wanted on the leg.\'\'\'
    one_for_all = boundary == 'ones' if isinstance(boundary, str) else (is_ndarray(boundary) and np.ndim(boundary) == 1)
    if wanted or not one_for_all:
        return None
    b = xnp.ones((size,), dtype=dtype) if isinstance(boundary, str) else xnp.asarray(boundary, dtype=dtype)
    bb = xnp.sum(b * b)
    return b, b / xnp.where(bb > 0, bb, 1.0)             # b = 0: the end cores are zero, and any e will do


def _on_axis(
        x:     NDArray,
        v:     Annotated[NDArray, Spec(shape='(r,)')],  # cut or widened with zeros to the axis, as a boundary vector is
        axis:  int,                                     # counted from the end
        xnp,
) -> NDArray:  # x with that axis contracted with v, and kept at size 1
    v = sampling_steps._at_width(v, np.shape(x)[axis], xnp)
    shape = [1] * np.ndim(x)
    shape[axis] = -1
    return xnp.sum(x * xnp.reshape(v, shape), axis=axis, keepdims=True)


def _at_site(
        name:  str,       # what a row reads
        x:     NDArray,   # its slice at site i
        i:     int,
        d:     int,
        ends:  _Ends,
        xnp,
) -> NDArray:
    \'\'\'A row's read at site ``i``, an end's closing vector taken out of it: a TT core's leg on bond 0 or ``d`` contracted with
    ``b``, a chain's entry on that bond with ``e``. Anything else, and any site that is not such an end, as it is.\'\'\'
    if name in _TT_READS:
        if i == 0 and ends.left is not None:
            x = _on_axis(x, ends.left[0], -3, xnp)
        if i == d - 1 and ends.right is not None:
            x = _on_axis(x, ends.right[0], -1, xnp)
    elif _letter(name) in _BOND_OFFSET:                   # a chain: its entry i is on bond i (mu), or i + 1 (nu)
        bond = i + _BOND_OFFSET[_letter(name)]
        if bond == 0 and ends.left is not None:
            x = _on_axis(x, ends.left[1], -1, xnp)
        if bond == d and ends.right is not None:
            x = _on_axis(x, ends.right[1], -1, xnp)
    return x


def _run(
        rule:           Rule,
        values:         Dict[str, Any],         # every variable made or held so far, the stores and the arguments
        lens:           contractions.GroupLengths,
        setting:        _Setting,
        form:           Literal['loop', 'scan'],
        first_pairs:    Tuple[Tuple[str, Tuple[int, int]], ...],
        sites_at_once:  bool,                   # True only on the uniform layout with jax arrays
        dtype:          Any,
        xnp, xmap, xscan,
        ends:           _Ends = _Ends(),        # the ends whose closing vector goes into the end cores first
) -> Any:
    driver, step_name = rule.step
    args = _in_the_points_width(rule, [values[name] for name in rule.reads], setting, xnp)
    order, d = setting.order, setting.d
    at = lambda i, names, arrays: tuple(_at_site(name, x[i], i, d, ends, xnp) for name, x in zip(names, arrays))
    if driver == 'whole':
        if ends.right is not None and step_name == 'close_step':            # its first read left the end site on a leg of size 1
            args = [args[0], xnp.ones(np.shape(args[1])[:-1] + (1,), dtype=dtype)]
        elif ends.right is not None and step_name == 'mu_close_step':       # the step through the last site, then closed
            args = [[x] for x in at(d - 1, rule.reads[:3], args[:3])] + [xnp.ones(np.shape(args[3])[:-1] + (1,), dtype=dtype)]
        return getattr(sampling_steps, step_name)(*args, lens=lens, order=order, form=form, first_pairs=first_pairs,
                                                  kind=setting.kind)
    if driver == 'site':
        keep_W = setting.keep_W if _is_block(rule.name, setting.kind) else None     # a block row: summed or not
        body = _site_body(step_name, lens, order, form, first_pairs, keep_W)
        over = lambda reads: (_at_all_sites(body)(reads) if sites_at_once else xmap(body, reads))[0]
        # an end site runs on its own only where the row reads something on that end's bond: a TT core, or a chain's entry there
        on_bond = lambda offset: any(name in _TT_READS or _BOND_OFFSET.get(_letter(name)) == offset for name in rule.reads)
        end_sites = sorted({i for i, end, offset in ((0, ends.left, 0), (d - 1, ends.right, 1)) if end is not None and on_bond(offset)})
        if not end_sites:
            return over(tuple(args))
        core = _entry(rule.name, setting.kind)[2] if _is_block(rule.name, setting.kind) else None
        bonds = {'H': ('rL', 'rR'), 'HG': ('rG', 'rG')}.get(core)           # a block with the legs of a TT core

        def at_end(i):                                                      # the row at an end site, its block on the whole leg
            out = body(at(i, rule.reads, args))[0]
            if bonds is not None and i == 0 and ends.left is not None:
                out = out * xnp.reshape(sampling_steps._at_width(ends.left[0], setting.sizes[bonds[0]][0], xnp), (-1, 1, 1))
            if bonds is not None and i == d - 1 and ends.right is not None:
                out = out * sampling_steps._at_width(ends.right[0], setting.sizes[bonds[1]][d], xnp)
            return out[None]

        lo, hi = (1 if 0 in end_sites else 0), (d - 1 if d - 1 in end_sites else d)
        parts = ([at_end(0)] if 0 in end_sites else []) + ([over(tuple(x[lo:hi] for x in args))] if hi > lo else []) \\
            + ([at_end(d - 1)] if d - 1 in end_sites and d > 1 else [])
        return parts[0] if len(parts) == 1 else xnp.concatenate(parts)
    if driver in ('last', 'first'):                         # one step beyond a chain: args[0] is the chain
        site = d - 1 if driver == 'last' else 0
        carry, *others = at(site, rule.reads, args)
        return _sweep_body(step_name, lens, order, form, first_pairs)(carry, tuple(others))[0]
    store = args[0]                                         # a sweep's first read: the TT store it sweeps through
    at_start = driver == 'left'
    size = np.shape(store[0])[-3] if at_start else np.shape(store[-1])[-1]
    stacks = setting.W + (setting.K if rule.carries_K else ()) + tuple(np.shape(store[0])[:-3])     # W + [K] + C
    *node, b = [values[name] for name in rule.start]        # (b,), or (node, b): a node times it; checked at import
    if b is None:
        start = sampling_steps.start_zeros(setting.box, setting.W, stacks[len(setting.W):], size, dtype, xnp)
    elif node:
        start = sampling_steps.start_seeded(node[0], b, stacks, lens, size, order, form, first_pairs, xnp)
    else:
        start = sampling_steps.start_vector(b, setting.box, stacks, size, lens, dtype, xnp)
    body = _sweep_body(step_name, lens, order, form, first_pairs)        # d - 1 steps: the one beyond is a row of its own (_OUT)
    one = start[None] if setting.uniform else (start,)
    if d == 1:
        return one
    end = ends.left if at_start else ends.right
    if end is not None:                                     # the first step on the end site's own cores, then the others
        site = 0 if at_start else d - 1
        first = body(_on_axis(start, end[1], -1, xnp), at(site, rule.reads, args))[0]
        if at_start:
            rest = [xscan(body, first, tuple(arg[1:-1] for arg in args))[1][0]] if d > 2 else []
            return xnp.concatenate([start[None], first[None]] + rest)
        rest = [xscan(body, first, tuple(arg[-2:0:-1] for arg in args))[1][0][::-1]] if d > 2 else []
        return xnp.concatenate(rest + [first[None], start[None]])
    if at_start:
        return xprepend(start, xscan(body, start, tuple(arg[:-1] for arg in args))[1][0])
    return xappend(xscan(body, start, tuple(arg[:0:-1] for arg in args))[1][0][::-1], start)
'''

path = root / 'sampling' / 'sampling_variables.py'
text = path.read_text()
start, end = text.index('def _run(\n'), text.index('def _leaves(value: Any)')
assert text.count('def _run(\n') == 1
text = text[:start] + HELPERS + '\n\n' + text[end:]
path.write_text(text)

edit(path, [
    # the module docstring
    ('''stay sequential. The values are the same to rounding.

**Samples in sequence**''',
     '''stay sequential. The values are the same to rounding.

**A closed end first** (``close_ends_first``, on the uniform layout). An end of the chain that is closed by one vector ``b`` for
every sample, ``'ones'`` included, has ``b`` contracted into the cores of its site before the rows run, so that the site has a leg
of size 1 and a step through it costs ``W n r`` where it cost ``W r n r`` (:py:class:`_Ends`). Not at an end that is open, closed by a vector
for each sample or by a message, or where an outgoing message is wanted. The values are the same to rounding, and what is returned
keeps the leg. ``False`` runs the end sites as the others: the compiled program is then smaller, since every row has one body for all sites.

**Samples in sequence**'''),
    # computed_names takes an engine call's arguments
    ('''        sites_at_once:  bool = False,                              # not read
        compiled:       bool = True,                               # not read
) -> FrozenSet[str]:''',
     '''        sites_at_once:  bool = False,                              # not read
        compiled:       bool = True,                               # not read
        close_ends_first:  bool = True,                            # not read
) -> FrozenSet[str]:'''),
    # the entry's signature and docstring
    ('''        compiled:       bool = True,  # the plain call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Tuple[Any, ...]:''',
     '''        compiled:       bool = True,  # the plain call on jax arrays as one program, or operation by operation; elsewhere no change
        close_ends_first:  bool = True,  # on the uniform layout: a closed end's vector goes into the end site's cores first
) -> Tuple[Any, ...]:'''),
    ('''        ``nu``) go site by site either way. On the ragged layout, whose sites differ in shape, and on numpy it changes nothing.
    compiled: bool''',
     '''        ``nu``) go site by site either way. On the ragged layout, whose sites differ in shape, and on numpy it changes nothing.
    close_ends_first: bool
        On the uniform layout, whose end cores are as wide as the others: an end closed by one vector for every sample (``'ones'``
        included) has that vector contracted into the cores of its site first, so that a step through the site costs ``W n r``
        where it cost ``W r n r``. ``False`` runs the end sites as the others, in a smaller compiled program. On the ragged layout it
        changes nothing. The values are the same to rounding.
    compiled: bool'''),
    # a call in parts, or compiled, makes the same call on each part
    ('''first_pairs=first_pairs, over_orders=over_orders, sites_at_once=bool(sites_at_once),
                               **words,''',
     '''first_pairs=first_pairs, over_orders=over_orders, sites_at_once=bool(sites_at_once),
                               close_ends_first=bool(close_ends_first), **words,'''),
    # the run
    ('''    form = over_orders or ('scan' if uniform else 'loop')   # over the orders
    for rule in rules:
        values[rule.name] = _run(rule, values, lens if rule.carries_K else lens_no_K, inner, form, first_pairs,
                                 bool(sites_at_once and uniform and use_jax), dtype, xnp, xmap, xscan)''',
     '''    form = over_orders or ('scan' if uniform else 'loop')   # over the orders
    ends = _Ends()
    if uniform and close_ends_first:
        ends = _Ends(*(_closed_end(boundary, size, outgoing in want, dtype, xnp)
                       for boundary, size, outgoing in zip(boundaries, sizes, ('outgoing_left', 'outgoing_right'))))
    for rule in rules:
        values[rule.name] = _run(rule, values, lens if rule.carries_K else lens_no_K, inner, form, first_pairs,
                                 bool(sites_at_once and uniform and use_jax), dtype, xnp, xmap, xscan, ends)'''),
])

# ------------------------------------------------------------------ the plan of a fit
edit(root / 'optimization' / 'fitting.py', [
    ('''    sites_at_once:  bool = False
    compiled:       bool = True''',
     '''    sites_at_once:  bool = False
    close_ends_first:  bool = True   # the engine's argument of this name: a closed end's vector goes into its site's cores first
    compiled:       bool = True'''),
    ('''                    sites_at_once=plan.sites_at_once, compiled=plan.compiled, mesh=plan.mesh)''',
     '''                    sites_at_once=plan.sites_at_once, compiled=plan.compiled, mesh=plan.mesh,
                    close_ends_first=plan.close_ends_first)'''),
])
print('done')
