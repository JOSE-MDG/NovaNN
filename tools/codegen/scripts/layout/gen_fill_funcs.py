"""Generate the CPU fill dispatch implementation.

Reads a JSON rules file defining every fill map (contiguous ISA tiers,
scalar fallbacks and the strided maps), renders each rule through
a Jinja2 template, and writes the combined C output to the appropriate
location in the source tree. The fill.h header is hand-written.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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
_RULES_PATH = RULES_DIR / "creation" / "fill_funcs_rules.json"

_TARGET_PATH0 = (
    PROJECT_ROOT / "ncore" / "native" / "cpu" / "creation" / "Fill.c"
)

# Jinja2 environment
_TEMPLATE0 = (Path("creation") / "Fill.jinja").as_posix()

_jinja_env = Environment(loader=DEFAULT_LOADER, keep_trailing_newline=True)

# Rules
if not _RULES_PATH.exists():
    raise FileNotFoundError(f"rules file not found: {_RULES_PATH}")

with open(_RULES_PATH) as _f:
    _rules: dict[Any, Any] = json.load(_f)

# EngineSpec
_env_specs: list[EnvSpec] = [
    EnvSpec(id=3, env=_jinja_env, name="env_3"),
]

_renders: list[list[Renders]] = [
    [
        Renders(
            template_name=_TEMPLATE0,
            render_path=_TARGET_PATH0,
            formatter=ClangFormatter(target=_TARGET_PATH0),
            data=_rules,
        ),
    ]
]

_codegen_engine = CodeGenEngine(_env_specs)
_codegen_engine.add_rendering_templates(_env_specs, _renders)

register_engine(
    EngineSpec(
        engine=_codegen_engine,
        name="Fill Implementations",
        id=3,
    )
)
