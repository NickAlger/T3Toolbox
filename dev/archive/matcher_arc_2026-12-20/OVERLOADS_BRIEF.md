# `+`, `-`, `*` say their ranks: one `typing.overload` stub for each kind of operand

_2026-12-18, by the orchestrator. The maintainer's go-ahead: "Yes, good idea. Please use overload." (OUTCOMES, "2026-12-18, later"). It follows
`RETURNS_BRIEF.md`, whose rules and way of working apply._

**Why.** What `x + other` returns depends on what `other` is, so one signature cannot state it, and today the rule is a comment that nothing checks.
The maintainer asked for exactly this to be visible: "the ranks add, and the boundary ranks of the result are not squashed".

**What.** Above the real method, one stub for each case, each stating its return exactly; the real method keeps the union and the body:

    @overload
    def __add__(self, other: Annotated['TuckerTensorTrain', Spec(... n_other ...), Spec(... r_other ...)]) -> Annotated[
        'TuckerTensorTrain',
        Spec(name='tucker_cores', len='d', elm_shape='C+(n[i]+n_other[i], N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='C+(r[i]+r_other[i], n[i]+n_other[i], r[i+1]+r_other[i+1])')
    ]: ...
    @overload
    def __add__(self, other: Annotated[Union[float, NDArray], Spec(shape='() | C')]) -> <a T3 with ranks n[i]+1, r[i]+1>: ...
    @overload
    def __add__(self, other: Annotated[NDArray, Spec(shape='C+(N[0],...,N[d-1])')]) -> Annotated[NDArray, Spec(shape='C+(N[0],...,N[d-1])')]: ...

Check each rule in the code before writing it (what `t3_add`, `t3_plus_scalar`, `t3_mult`/`t3m` really return at the boundary bonds; `x * y` goes through
`t3m`, which may truncate and squashes the ends: then new letters and a comment, as `t3m` has). The same for `__sub__`, `__mul__`, `__rmul__` and their
kin where they exist, on `TuckerTensorTrain` and on `UniformTuckerTensorTrain` (on a padded axis a sum is stated and not checked).

**The tools.**
- `tests/_signature_comments.py` skips `overload` stubs today. Record them as the cases of the function that follows; test mode
  (`tests/_comment_test_mode.py`) takes, for a call, the first case whose parameters fit the call's values (the class of an object; for arrays, the
  alternatives as the parser tells them apart), and checks the return of that case. A call that fits no case is a finding. Two array cases that cannot
  be told apart by number of axes (`C` against `C+(N...)` when `C` is empty or not) are told apart by trying each in turn; if that is not small, say so.
- Whether `match_types` itself should read overloads (so that the explicit calls in these methods can go) is a second question: answer it in the report,
  and build it only if it is small and removes more than it adds.
- The docs build shows a function's cases if autoapi gives them (`obj.overloads` in the templates): look at one rendered page and say what it shows.
- `manifold.py` has stubs already, by layer; they should be read by the same rule, and say what the suite then finds.

**Holds it**: for each kind of case, one false claim tried and found; the whole suite in test mode with no new finding; `docs-check`; a line in
`docs/contributor/signature_style.md` and `docs/type_patterns.md` on cases. Scratch files in `/media/nick/Expansion/t3toolbox_work/overloads`.
