# Shape contracts: the draft grammar (working note for the prototype)

Draft of 2026-12-03. The prototype `shapespec.py` implements the *contract* level; the *comment* level is what the
lint (`lint_comments.py`) is to implement on top of it.

## The idea

A shape contract is a Python tuple expression with free variables. `C+(ri, ni, r(i+1))` says: there are a tuple `C`
and integers `r[i]`, `n[i]`, `r[i+1]` with `array.shape == C + (r[i], n[i], r[i+1])`. Matching the arguments of a call
against their contracts is solving for the variables; a variable that appears in several arguments has one value.

## Contract (what `match_shapes` takes; one per argument)

```
contract  :=  [tags ','] body [',' tags] ['|' 'None']
body      :=  'len=' length ',' 'elm_shape=' shape      a tuple or a list of arrays (the ragged form)
           |  ['shape='] shape                           one array
length    :=  NAME | INT | NAME ('+'|'-') INT            len=d, len=d+1, len=3
shape     :=  term ('+' term)*
term      :=  GROUP | '~' GROUP | '[' GROUP ']' | '...' | '(' [axis (',' axis)* [',']] ')'
axis      :=  NAME | INT | '_' | NAME ('+'|'-') INT | FAMILY
FAMILY    :=  NAME '_i' | NAME 'i' (in an elm_shape only: Ni, rLi, nDi) | NAME '(i+1)' | NAME '_(i+1)'
GROUP     :=  NAME                                       a term outside parentheses: zero or more axes
tags      :=  any of  HOST  bool  int  float  static  broadcast
```

- **A term outside parentheses is a group** (a tuple of zero or more axes): `C`, `W`, `K`, `F`, `lead`. A group whose
  name ends in `_i` is per-mode (`F_in_i`: one tuple per element, all of one length).
- **A name inside parentheses is one axis** (an integer). In an `elm_shape`, a name ending in `i` or `_i`, or followed
  by `(i+1)`, is a per-mode family indexed by the element's position: `Ni` at element 2 is `N[2]`, `r(i+1)` is
  `r[3]`. Outside an `elm_shape` a name is a plain integer (`N`, the padded width, is not `Ni`).
- `~G`: this occurrence of `G` has `G`'s number of axes, each of `G`'s size or 1 (one pattern per argument).
- `[G]`: the group `G`, absent (zero axes) for some variables or settings; matched as `G`.
- `...`: an anonymous group, any axes. `_`: an anonymous axis.
- `len=d` and an axis `(d,)` are the same variable `d` (a packed array has the axis, a ragged sequence the length).
- tags: `HOST` (a host numpy array, never jax), a dtype kind (`bool`, `int`, `float`), `static` (not checked),
  `broadcast` (the whole array numpy-broadcasts to the shape: fewer axes allowed, each axis the size or 1).
- `| None`: the argument may be `None` (then it is not matched).

The numbers of axes of the groups are solved from the numbers of axes of the arrays, never from sizes; where they do
not determine a split, the caller gives `len_G` (in `given`), or the undetermined groups are compared together and
their split is not read.

## Comment (what a signature's trailing `#` holds; the lint's level)

```
comment   :=  [role ':'] [type ','] alts [';' note]      a comment with a contract
           |  note                                        a comment with none (prose, a constraint, an enumeration)
alts      :=  alt ('|' alt)*
alt       :=  [label ':'] contract | 'None'
label     :=  'probe' | 'apply' | 'entries' | 'ragged' | 'packed'
role      :=  free text without ':' (a return's name, "the point", "input jets")
type      :=  an algebraic type: P, P*, P_in_i, V_i, V_i*, X, X*, Y, Y*, E, E*, ℝ, index^d, joined by ⊗
note      :=  free text
```

A Struct argument (a tuple of named parts, such as `(tucker_cores, tt_cores)`) is written in a comment by its name
(`T3`, `FRAME`, `VARIATIONS`, ...) or, today, as `(tucker_cores, tt_cores), elm_shapes C+(nDi,Ni), C+(ri,nDi,r(i+1))`.
