"""Generate the CPU sum reduction implementation.

Reads a JSON rules file defining the accumulation families and ISA tiers,
renders the implementation through a Jinja2 template, and writes the
generated C output below ``ncore/native/cpu/reduction``. The ``sum.h``
header is hand-written.
"""

from __future__ import annotations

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

_RULES_PATH = RULES_DIR / "reduction" / "sum_funcs_rules.json"

_TARGET_PATH0 = (
    PROJECT_ROOT / "ncore" / "native" / "cpu" / "reduction" / "Sum.c"
)

_TEMPLATE0 = (Path("reduction") / "Sum.jinja").as_posix()

_jinja_env = Environment(loader=DEFAULT_LOADER, keep_trailing_newline=True)

_env_specs: list[EnvSpec] = [
    EnvSpec(id=4, env=_jinja_env, name="env_4"),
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
        name="Sum Implementations",
        id=4,
    )
)
