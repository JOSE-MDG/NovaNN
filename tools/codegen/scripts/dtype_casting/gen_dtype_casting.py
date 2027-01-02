"""Generate the CPU dtype-casting leaf.

Reads the merged dtype-casting rules, renders the Jinja2 template, and
writes the self-contained CPU leaf (static maps, dispatch tables and the
single public entry point) to the source tree.
"""

from pathlib import Path

from jinja2 import Environment

from tools.codegen.engine import (
    DEFAULT_LOADER,
    PROJECT_ROOT,
    RULES_DIR,
    ClangFormatter,
    CodeGenEngine,
    EngineSpec,
    EnvSpec,
    Renders,
    register_engine,
)

# Paths
_RULES_PATH = RULES_DIR / "dtype_casting" / "dtype_casting_rules.json"

_TARGET_PATH0 = (
    PROJECT_ROOT / "ncore" / "native" / "cpu" / "dtype" / "DTypeCasting.c"
)

# Jinja2 environment
_TEMPLATE0 = (Path("dtype_casting") / "DTypeCasting.jinja").as_posix()

_jinja_env = Environment(loader=DEFAULT_LOADER, keep_trailing_newline=True)
_jinja_env.filters["split"] = lambda s, sep=None: s.split(sep)

# EngineSpec
_env_specs: list[EnvSpec] = [
    EnvSpec(id=0, env=_jinja_env, name="env_0"),
]

_renders: list[list[Renders]] = [
    [
        Renders(
            template_name=_TEMPLATE0,
            render_path=_TARGET_PATH0,
            formatter=ClangFormatter(target=_TARGET_PATH0),
            rules_path=_RULES_PATH,
        ),
    ]
]

_codegen_engine = CodeGenEngine(_env_specs)
_codegen_engine.add_rendering_templates(_env_specs, _renders)

register_engine(
    EngineSpec(
        engine=_codegen_engine,
        name="Dtype Casting Implementations",
        id=0,
    )
)
