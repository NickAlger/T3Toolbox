import ast
import functools
import pathlib
import re
import textwrap
import tomllib

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

# -- Project information -----------------------------------------------------
project = 'T3Toolbox'
copyright = '2026, Nick Alger and Blake Christierson'
author = 'Nick Alger and Blake Christierson'

# Single-sourced from pyproject.toml. tomllib needs py>=3.11: fine, because conf.py runs only
# where the DOCS are built (maintainer machine + CI) -- it places no constraint on the library.
with open(_REPO_ROOT / 'pyproject.toml', 'rb') as _f:
    release = tomllib.load(_f)['project']['version']
version = release

# -- General configuration ---------------------------------------------------
extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'autoapi.extension',
    'myst_parser',
    'sphinx.ext.githubpages',
]

exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store', '_templates/autoapi']

add_module_names = False
typehints_fully_qualified = False
python_use_unqualified_type_names = True
toc_object_entries_show_parents = 'hide'

autodoc_typehints = 'description'

html_favicon = 'favicon.ico'

# -- MyST (markdown design docs under docs/) ----------------------------------
myst_heading_anchors = 3  # so cross-doc links to ## / ### headings resolve

# -- AutoAPI configuration ---------------------------------------------------
autoapi_dirs = ['../t3toolbox']
autoapi_template_dir = '_templates/autoapi'
autoapi_type = 'python'

autoapi_own_page_level = 'method'
autoapi_add_toctree_entry = False  # placed explicitly by api_reference.rst

# The rendered reference covers the whole validated surface (frontend AND backend; backend users
# are first-class). Excluded: only the unvalidated surface -- OLD_* strays. (The old parked weighted
# layer was retired in the weighted-tensor-network build; the new layer lives in the documented modules.)
autoapi_ignore = ['*OLD*']

# No 'imported-members': each object is documented once, in its defining module (kills the
# duplicate-cross-reference-target noise from the curated __init__ re-exports and the backend's
# internal star-imports; the curated package surface is presented by the hand-written API landing
# page instead). No 'private-members': underscore-prefixed helpers stay out of the reference.
autoapi_options = [
    'members',
    'undoc-members',
    'inherited-members',      # kept only from a private base class: see _inherited_from_a_public_class below
    'show-inheritance',
    'show-module-summary',
    'special-members',
]

# -- Options for HTML output -------------------------------------------------
html_theme = 'pydata_sphinx_theme'

# -- Verbatim source signatures ----------------------------------------------
# A signature that states no Spec may say what its arguments are in trailing `#` comments
# (docs/contributor/signature_style.md) -- but autoapi regenerates signatures from the parsed AST, where
# comments no longer exist. So the function/method templates (docs/_templates/autoapi/) call the
# `verbatim_signature` filter below to pull each object's signature -- comments, alignment and
# all -- straight out of the source file, and render it as a literal code block on the page. A signature
# whose annotations carry Specs is not shown so: see "Types from the annotations" below.


@functools.lru_cache(maxsize=None)
def _parsed_source(py_path):
    text = py_path.read_text()
    return text.splitlines(), ast.parse(text)


def _find_def(tree, qual_parts):
    """Walk nested ClassDef/FunctionDef scopes by name; return the final node or None."""
    node, scope = None, tree
    for part in qual_parts:
        found = [child for child in getattr(scope, 'body', [])
                 if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and child.name == part]
        if not found:
            return None
        node = scope = found[-1]             # the last: a definition follows its typing.overload stubs
    return node


def _overload_stubs(tree, qual_parts):
    """The typing.overload stubs of a function, in order (FunctionDef nodes); [] if it has none."""
    scope = _find_def(tree, qual_parts[:-1]) if len(qual_parts) > 1 else tree
    return [child for child in getattr(scope, 'body', [])
            if isinstance(child, ast.FunctionDef) and child.name == qual_parts[-1]
            and any(getattr(d, 'id', getattr(d, 'attr', None)) == 'overload' for d in child.decorator_list)]


def _source_of(obj):
    """(the lines, the tree, the qualified name's parts) of the module that defines an autoapi object; None if not found."""
    full_name = obj.obj.get('full_name') or obj.id
    qual_name = obj.obj.get('qual_name') or full_name.rsplit('.', 1)[-1]
    if not full_name.endswith('.' + qual_name):
        return None
    mod_rel = pathlib.Path(*full_name[: -(len(qual_name) + 1)].split('.'))
    for cand in (_REPO_ROOT / mod_rel.with_suffix('.py'), _REPO_ROOT / mod_rel / '__init__.py'):
        if cand.is_file():
            return _parsed_source(cand) + (qual_name.split('.'),)
    return None


def overload_cases(obj):
    """The typing.overload stubs of a function exactly as written, one after another: each states one kind of argument
    and what comes back for it. '' if the function has none, or anything is unavailable."""
    try:
        lines, tree, parts = _source_of(obj)
        stubs = _overload_stubs(tree, parts)
        return '\n'.join(textwrap.dedent('\n'.join(lines[s.lineno - 1: s.end_lineno])).rstrip() for s in stubs)
    except Exception:
        return ''


def verbatim_signature(obj):
    """The object's signature exactly as written in the source (trailing comments included).

    Returns '' whenever anything is unavailable -- the template then just omits the block.
    """
    try:
        full_name = obj.obj.get('full_name') or obj.id
        qual_name = obj.obj.get('qual_name') or full_name.rsplit('.', 1)[-1]
        if not full_name.endswith('.' + qual_name):
            return ''
        mod_rel = pathlib.Path(*full_name[: -(len(qual_name) + 1)].split('.'))
        for cand in (_REPO_ROOT / mod_rel.with_suffix('.py'), _REPO_ROOT / mod_rel / '__init__.py'):
            if cand.is_file():
                lines, tree = _parsed_source(cand)
                node = _find_def(tree, qual_name.split('.'))
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    return ''
                end = node.body[0].lineno - 1 if node.body else node.end_lineno
                end = max(end, node.lineno)  # one-line defs
                text = textwrap.dedent('\n'.join(lines[node.lineno - 1: end])).rstrip()
                return '' if 'Spec(' in text else text    # its types are in its parameters' descriptions
        return ''
    except Exception:
        return ''


# -- Duplicate-binding dedup -------------------------------------------------
# backend/base/common.py deliberately rebinds several names under ``if jax_available:`` (numpy
# fallback first, jax-aware rebinding second). astroid records every top-level binding, so
# autoapi would document such names twice on the module page (duplicate object descriptions +
# duplicated toctree entries). Keep the first binding, skip the rest -- the twins are
# undocumented stubs with identical signatures, so nothing is lost. A global seen-set is safe
# here: ``display`` is cached per object, so the skip event fires exactly once per object.
_seen_member_ids = set()


# -- Inherited members --------------------------------------------------------
# A public class whose members live on a private base class (T3Tangent and T3Cotangent on _CoordinatesAtFrame)
# documents those members as its own: the base is not public, so its members have no page of their own. A member
# inherited from a public class (ExplicitEquality, a library class) stays on that class's page.
def _inherited_from_a_public_class(obj) -> bool:
    if not getattr(obj, 'inherited', False):
        return False
    base = obj.obj.get('inherited_from') or {}
    return not base.get('name', '').startswith('_')


def _skip_duplicate_bindings(app, what, name, obj, skip, options):
    if skip:
        return skip
    if _inherited_from_a_public_class(obj):
        return True
    if name in _seen_member_ids:
        return True
    _seen_member_ids.add(name)
    return None


# -- Module context for type cross-references on the per-object pages -----------
# autoapi writes a same-module annotation bare (``-> LocalModel``), relying on Sphinx to resolve it against
# the current module. The per-object pages (autoapi_own_page_level = 'method') set no module context, so
# Sphinx resolves the type references (the signature's, and the "Return type" / parameter-type fields)
# by a fuzzy search over every module: fine while the name is unique, ambiguous once two modules define
# it (``fitting.LocalModel`` and ``backend.optimization.fitting.LocalModel``, the frontend/backend twin pair). This
# post-transform gives each such reference the module (and class) of the object it describes -- the scope
# the source resolves the name in. Only the fuzzy-searched type references (those carrying
# ``refspecific``) that have no module are touched; displayed text and object ids are unchanged.
from sphinx import addnodes as _addnodes
from sphinx.transforms.post_transforms import SphinxPostTransform


class _ObjectModuleContext(SphinxPostTransform):
    default_priority = 5          # before the ReferencesResolver (priority 10)

    def run(self, **kwargs):
        modules = self.env.domains['py'].modules
        for desc in reversed(list(self.document.findall(_addnodes.desc))):   # innermost objects first
            if desc.get('domain') != 'py':
                continue
            sig = next(iter(desc.findall(_addnodes.desc_signature)), None)
            if sig is None or sig.get('module') or not sig.get('fullname'):
                continue
            parts = sig['fullname'].split('.')
            cut = next((k for k in range(len(parts) - 1, 0, -1) if '.'.join(parts[:k]) in modules), None)
            if cut is None:
                continue
            modname, clsname = '.'.join(parts[:cut]), '.'.join(parts[cut:-1]) or None
            for ref in desc.findall(_addnodes.pending_xref):
                if ref.get('refdomain') == 'py' and ref.hasattr('refspecific') and not ref.get('py:module'):
                    ref['py:module'] = modname
                    if clsname and not ref.get('py:class'):
                        ref['py:class'] = clsname


# -- Types from the annotations -------------------------------------------------
# A signature states its types in its annotations, Annotated[<Python type>, Spec(...)] (docs/type_patterns.md). The
# page shows the Python type where sphinx shows a type (the signature, a parameter's type, an attribute's), and each
# Spec, spelled as the language writes it, at the head of the description of its parameter, return or attribute.
# A function whose annotations carry Specs is not shown verbatim. Sphinx sees no Spec, so it looks for no links in one.
def _spec(call):
    """'name: space, tags, body' for one Spec(...) call: the language's spelling (name, space and tags if given). What holds of
    an object as a whole stands in a Spec of its own: 'frame=F; properties=orthonormal frame, tied; limitations=squashed'."""
    fields = {keyword.arg: ast.literal_eval(keyword.value) for keyword in call.keywords}
    body = ', '.join('%s=%s' % (k, fields[k]) for k in ('shape', 'real', 'len', 'elm_shape', 'value', 'elm_value', 'bounds', 'tied_by') if k in fields)
    whole = '; '.join('%s=%s' % (k, fields[k]) for k in ('frame', 'point', 'properties', 'limitations') if k in fields)
    return ('%s: ' % fields['name'] if 'name' in fields else '') + whole + ', '.join(
        field for field in (fields.get('space'), fields.get('tags'), body) if field)


def _bare(node):
    """A name, or the last part of a dotted one: autoapi writes a name a module has from a star import with that
    module's path (t3toolbox.backend.base.common.Annotated, now that common imports the typing names bare)."""
    return getattr(node, 'id', None) or getattr(node, 'attr', None)


class _WithoutSpecs(ast.NodeTransformer):
    """Annotated[T, Spec(...), ...] -> T, the Specs kept in the order they are written."""
    def __init__(self):
        self.specs = []

    def visit_Subscript(self, node):
        if _bare(node.value) == 'Annotated':
            specs = [_spec(spec) for spec in node.slice.elts[1:] if isinstance(spec, ast.Call)]
            node = node.slice.elts[0]
            if len(specs) == 1 and specs[0].endswith(': '):      # a name alone, of a tuple of parts: 'masks.tt_edge_mask: ...'
                parts = _WithoutSpecs()
                node = parts.visit(node)
                self.specs += [specs[0][:-2] + '.' + part for part in parts.specs]
                return node
            self.specs += specs
        elif _bare(node.value) == 'Union':
            return self._union(node)
        return self.generic_visit(node)

    def _union(self, node):
        """Where several alternatives have Specs, each Spec says whose it is: 'NDArray: shape=C'; 'T3Weights.tt_weights: ...'."""
        found, types = [], []
        for member in node.slice.elts:
            self.specs, before = [], self.specs
            types.append(self.visit(member))
            found.append(self.specs)
            self.specs = before
        several = sum(map(bool, found)) > 1
        for python_type, specs in zip(types, found):
            whose = ast.unparse(python_type).strip("'")               # a class may be written as text
            whose = re.sub(r'\b(?:\w+\.)+(\w+)', r'\1', whose).replace('Ellipsis', '...')    # a label, not a link
            self.specs += ['%s%s%s' % (whose, '.' if len(specs) > 1 else ': ', spec) for spec in specs] if several else specs
        node.slice.elts = types
        return node


def _types(text):
    """(the Python type, the Specs) of an annotation written as text."""
    if 'Spec(' not in (text or ''):
        return text, []
    reader = _WithoutSpecs()
    return ast.unparse(reader.visit(ast.parse(text, mode='eval'))), reader.specs


def _python_types(text):
    """A signature's arguments, or one annotation, with the Python types alone."""
    if 'Spec(' not in (text or ''):
        return text
    try:
        return _types(text)[0]                       # one annotation
    except SyntaxError:                              # the arguments of a signature
        function = ast.parse('def f(%s): pass' % text).body[0]
    for argument in ast.walk(function.args):
        if isinstance(argument, ast.arg) and argument.annotation is not None:
            argument.annotation = _WithoutSpecs().visit(argument.annotation)
    return ast.unparse(function.args)


def _spec_nodes(specs):
    """One Spec as a literal; several (the parts of an object) as a list of them."""
    from docutils import nodes
    if len(specs) == 1:
        return [nodes.paragraph('', '', nodes.literal(text=specs[0]))]
    return [nodes.bullet_list('', *[nodes.list_item('', nodes.paragraph('', '', nodes.literal(text=spec)))
                                    for spec in specs])]


def _record_specs(app, env, docnames):
    """Before reading: each Spec of each function's annotations kept aside, and the Python types left to sphinx."""
    env.t3toolbox_specs = {}
    for name, annotations in getattr(env, 'autoapi_annotations', {}).items():
        for argument, text in annotations.items():
            annotations[argument], specs = _types(text)
            if specs:
                env.t3toolbox_specs[name, argument] = specs


def _write_specs(app, domain, objtype, contentnode):
    """Each recorded Spec at the head of its parameter's or return's description (after autodoc adds the fields)."""
    from docutils import nodes
    signature = contentnode.parent[0]
    name = '.'.join(part for part in (signature.get('module'), signature.get('fullname')) if part)
    specs = {argument: found for (owner, argument), found in getattr(app.env, 't3toolbox_specs', {}).items()
             if owner == name}
    for field_list in [n for n in contentnode if isinstance(n, nodes.field_list)][:1]:
        bodies = {field[0].astext(): field[1] for field in field_list}
        for argument, found in specs.items():
            title = 'returns' if argument == 'return' else 'param ' + argument
            if title not in bodies:
                field_list += nodes.field('', nodes.field_name('', title), nodes.field_body())
                bodies[title] = field_list[-1][1]
            body = bodies[title]
            if len(body) and isinstance(body[0], nodes.paragraph) and not body[0].astext().strip():
                del body[0]                              # autodoc's empty description
            body[0:0] = _spec_nodes(found)               # alone in the body, one Spec reads inline after the type


def _attribute_specs(app, what, name, obj, skip, options):
    """An attribute (a dataclass field) or a property: its Python type in :type:, its Specs before its docstring."""
    if what in ('attribute', 'property', 'data') and 'Spec(' in (getattr(obj, 'annotation', None) or ''):
        obj.annotation, specs = _types(obj.annotation)
        lines = ['``%s``' % specs[0]] if len(specs) == 1 else ['- ``%s``' % spec for spec in specs]
        obj.docstring = '\n'.join(lines) + '\n\n' + (obj.docstring or '')
    return None


def setup(app):
    app.connect('autoapi-skip-member', _attribute_specs)
    app.connect('autoapi-skip-member', _skip_duplicate_bindings)
    app.add_post_transform(_ObjectModuleContext)
    app.connect('env-before-read-docs', _record_specs)
    app.connect('object-description-transform', _write_specs, priority=600)


def autoapi_prepare_jinja_env(jinja_env):
    def get_class_and_method(obj_id):
        parts = obj_id.split('.')
        if len(parts) >= 2:
            return f"{parts[-2]}.{parts[-1]}"
        return obj_id

    jinja_env.filters["class_method_format"] = get_class_and_method
    jinja_env.filters["verbatim_signature"] = verbatim_signature
    jinja_env.filters["overload_cases"] = overload_cases
    jinja_env.filters["python_types"] = _python_types
