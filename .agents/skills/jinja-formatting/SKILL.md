---
name: jinja-formatting
description: "Write, format, and review readable Jinja/Jinja2 templates (.jinja, .j2) with djLint. Use whenever creating or editing a Jinja template, untangling inline or glued Jinja tags, fixing djLint checks, whitespace control or indentation, aligning branches and macros, or formatting NovaNN codegen templates under tools/codegen/templates."
---

# Jinja Formatting

Jinja templates are source code. Control flow should scan like Python:
one block statement per line, nested blocks indented, expressions spaced
and whitespace control deliberate.

Formatting changes layout only. Keep control flow, variable values, macro
signatures and literal text unchanged unless the user asks for a semantic
change. For whitespace-sensitive output, keep rendered bytes identical.
For code-generation templates whose output is formatted downstream, byte
equality is required for the tracked formatted files; raw pre-format
whitespace may change only when the downstream formatter normalizes it.

## Repository tooling

NovaNN uses djLint for Jinja formatting and linting, just like ruff for
Python:

- djLint is a dev dependency in `pyproject.toml`.
- Its configuration lives in `djlint.toml` at the repository root, with
  options at top level next to `ruff.toml`.
- Do not add `[tool.djlint]` to `pyproject.toml`: that table takes
  precedence and leaves `djlint.toml` unread.
- Invoke it through `uv run --frozen djlint`.
- Do not build a parallel formatter or checker script when djLint covers
  the job.

Before changing djLint configuration or CLI flags, read the official docs
linked in `references/sources.md` and run `uv run --frozen djlint --help`.
Do not guess config filenames or option names.

Current `djlint.toml` choices:

```toml
profile = "jinja"
extension = "jinja"
indent = 2
max_line_length = 80
preserve_leading_space = true
preserve_blank_lines = true
ignore = "H025"
```

`preserve_leading_space` and `preserve_blank_lines` protect literal C
output in codegen templates. `H025` is ignored because C `#include` lines
inside literal text look like orphan HTML tags to the linter.

## Workflow

1. **Inspect the render environment.** Check the Jinja `Environment` for
   `trim_blocks`, `lstrip_blocks`, `keep_trailing_newline`, custom
   delimiters and whitespace control. NovaNN's codegen uses
   `Environment(loader=DEFAULT_LOADER, keep_trailing_newline=True)`, so
   `trim_blocks` and `lstrip_blocks` are off. Do not change environment
   options just to make a template prettier.
2. **Snapshot rendered output.** Render the template before editing, or
   save the generator's output. Compare exact strings for value-returning
   macros; compare formatted generated files when a formatter runs after
   rendering.
3. **Format the template.** Apply the rules below and run djLint
   `--reformat` when formatting template syntax. Keep literal output lines
   at the columns the generated output needs; Jinja tag indentation must
   not leak into output unless intended.
4. **Verify.** Run `uv run --frozen djlint ... --check --lint`, render again
   and diff against the snapshot. In a codegen pipeline, regenerate and
   require generated files to stay unchanged. Never edit generated files.

## Layout rules

### Delimiters

Use one space just inside every delimiter:
`{{ value }}`, `{% if condition %}`, `{# note #}`.

Keep trim markers attached to the delimiter:
`{%- if condition -%}`, `{{- value -}}`, `{#- note -#}`.
`{% - if ... - %}` and `{% if ... - %}` are invalid or misleading because
the marker must touch the delimiter.

Prefer double-quoted strings inside expressions, matching the rest of the
repository:

```jinja
{%- set parts = name[1:] | replace("_scalar", "") | split("_to_") -%}
```

### One block statement per line

Put every `{% ... %}` statement on its own line. Do not glue an `if`,
`for`, `macro`, `set` or `from` tag to literal output or to another block
tag. Align branches and closers with their opener and indent the body one
level.

Before:

```jinja
{%- macro is_integer(abbr) -%}
  {%- if abbr in ("s8", "u16") %}true{%- else %}false{%- endif -%}
{%- endmacro -%}
```

After:

```jinja
{%- macro is_integer(abbr) -%}
  {%- if abbr in ("s8", "u16") -%}
    true
  {%- else -%}
    false
  {%- endif -%}
{%- endmacro -%}
```

The `-%}` and `{%-` markers strip the newline and indentation added by
the template layout, so the macro returns exactly `true` or `false`, never
`\n  true`. Use the same pattern for every value-returning macro and
verify the rendered string if it is inserted into an expression.

If a literal line needs leading whitespace after a standalone opener, put
that whitespace inside an expression (for example
`{{ "  " }}*status = ...`) or a string-producing macro. `-%}` strips
literal indentation, so leading whitespace must be explicit and
render-checked.

Inline `{{ ... }}` interpolation inside a line of literal text stays
inline:

```jinja
 * @brief Convert every element from {{ src_c }} to {{ dst_c }}.
```

### Indentation

In NovaNN templates use 2 spaces per Jinja block level, matching
`.clang-format` and the C/C++ sources. In another project use that
project's indentation unit. Never mix tabs and spaces.

Tag indentation follows Jinja block nesting only, never the indentation of
literal output lines. For example, a loop tag inside a YAML template aligns
at its Jinja depth even if surrounding YAML keys and list items are
indented further.

```jinja
{%- macro emit_dispatch(entry) -%}
  {%- set table = entry.lookup_table -%}
  {%- if entry.scalar_only -%}
    {{ table.name }}[0].fn(src, dst, status);
  {%- else -%}
    const CastVariant *variant = SIMD_SELECT(
        {{ table.name }}, {{ table.funcs | length }}, SIMD);
    if (variant == nullptr) {
      *status = error(novaCastNotSupported, nullptr);
      return;
    }
    variant->fn(src, dst, status);
  {%- endif -%}
{%- endmacro -%}
```

Prefer one blank line between top-level imports, macros and sections. Do
not add blank lines that render into whitespace-sensitive output; trim
them where necessary and check rendered bytes.

When a template writes source code or a doc block verbatim, keep literal
output lines at the column the generated file expects. Indent the Jinja
tags around them for readability and use trim markers so template
indentation does not leak. When output is formatted downstream, indenting
the rendered body is safe if verified.

### Long tags and conditions

djLint does not automatically wrap long tags. When wrapping a tag by hand
inside `{% ... %}` or `{{ ... }}`, newlines inside the tag are not emitted.
Indent continuation lines four spaces past the line opening the tag and
break boolean expressions before `and` or `or` or inside parenthesized
lists. Multi-line data literals inside `set` tags keep their normal nested
indentation, with the closing brace aligned with the tag line. Run djLint
`--check` after wrapping; if its formatter rewrites the continuation
indentation, accept djLint's canonical form.

```jinja
{%- from "utils/layout/FillBodies.jinja" import emit_doxygen,
    emit_run_function, emit_variant_body, emit_scalar_body,
    emit_strided_helpers, emit_strided_raw -%}

{%- if abbr == "fp8e4m3"
    or abbr == "fp8e5m2"
    or abbr == "fp8e8m0"
    or abbr == "fp4e2m1" -%}
  S8
{%- endif -%}
```

For long macro signatures, put parameter groups on continuation lines.

### Expressions and comments

Space binary operators, commas and filter pipes:
`{{ items | join(", ") }}`, `{{ value | default("none") }}`,
`name | replace("_scalar", "") | split("_to_")`.
Do not put spaces inside function calls, indexing or literals.

Use `{# ... #}` for template comments. Multi-line comments open with
`{#-` and close with `-#}` when they should consume surrounding
whitespace. Keep comments with the logic they explain and do not reflow
unrelated prose or comments.

## Whitespace control

Jinja preserves template newlines and indentation by default. Check the
environment before adding minus signs:

- With `trim_blocks` and `lstrip_blocks` enabled, block-only lines remove
  their line break and leading indentation automatically.
- With both disabled (NovaNN's codegen), use `{%-` to strip whitespace
  before a tag and `-%}` to strip whitespace after it. `{{-` and `-#}`
  work the same way for expressions and comments. Place markers against
  the delimiter, never after a space.
- Use `+` only to opt out of enabled trimming for one tag; do not use it
  as a default.
- Do not add `-` everywhere blindly. Over-trimming joins tokens that need
  a space; under-trimming injects indentation. Add markers where branch
  lines need them and compare rendered output.

A safe multi-line value-returning macro:

```jinja
{%- macro fill_type(abbr) -%}
  {%- if abbr == "f64" -%}
    float64
  {%- elif abbr == "f32" -%}
    float32
  {%- else -%}
    {{ abbr }}
  {%- endif -%}
{%- endmacro -%}
```

For templates emitting formatted source code, keep control tags on their
own lines, trim loop and branch edges, and let the downstream formatter
handle generated layout. Still compare generated files: formatters do not
repair every whitespace change inside comments, string literals or macro
expansions.

## NovaNN codegen templates

Templates live under `tools/codegen/templates/`; generated files are
owned by the generators and carry a `DO NOT EDIT` banner. Generated
outputs are:

- `ncore/native/cpu/dtype/DTypeCasting.c`
- `ncore/include/ncore/native/cpu/dtype/casting.h`
- `ncore/src/core/tables/cast_tables.c`
- `ncore/include/ncore/tables/cast_tables.h`
- `ncore/include/ncore/headeronly/cast.h`
- `ncore/native/cpu/layout/Fill.c`
- `ncore/native/cpu/reduction/Sum.c`

Format, check and regenerate with:

```bash
uv run --frozen djlint tools/codegen/templates --reformat
uv run --frozen djlint tools/codegen/templates --check --lint
uv run --frozen tools/codegen/generate.py gen --all --keep-going --run-formatters
git diff --exit-code -- ncore/native/cpu/dtype/DTypeCasting.c \
  ncore/include/ncore/native/cpu/dtype/casting.h \
  ncore/src/core/tables/cast_tables.c \
  ncore/include/ncore/tables/cast_tables.h \
  ncore/include/ncore/headeronly/cast.h \
  ncore/native/cpu/layout/Fill.c \
  ncore/native/cpu/reduction/Sum.c
```

Generation is stable: re-running it must not change tracked generated
files. If formatting a template changes generated output, inspect the diff
and fix whitespace control in the template.

djLint checks tag formatting and lint rules but does not verify rendered
output or generated-file parity, so always run the render and codegen
checks above. Any Python file touched alongside this work must pass
`uv run --frozen ruff check` and `uv run --frozen ruff format --check`.

## References

`references/sources.md` lists the official Jinja and djLint documentation
and the style sources behind these rules.
