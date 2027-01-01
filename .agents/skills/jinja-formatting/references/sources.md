# Sources

The formatting rules in `../SKILL.md` are based on the official Jinja and
djLint documentation plus established Jinja style guidance, adapted to
NovaNN's code-generation templates.

## Official documentation

- Jinja Template Designer Documentation: syntax, expressions, comments,
  macros, imports and whitespace control.
  https://jinja.palletsprojects.com/en/stable/templates/
- Jinja API documentation: `trim_blocks`, `lstrip_blocks`,
  `keep_trailing_newline` and environment defaults.
  https://jinja.palletsprojects.com/en/stable/api/
- djLint documentation: Jinja profile, configuration discovery and
  formatter usage.
  https://djlint.com/docs/languages/jinja
  https://djlint.com/docs/configuration/
  https://djlint.com/docs/formatter/

## Style guidance

- dbt Developer Hub, "How we style our Jinja": spaces inside delimiters,
  newlines between logical blocks, indentation of Jinja blocks, and not
  over-focusing on whitespace control at the cost of readability.
  https://docs.getdbt.com/best-practices/how-we-style/4-how-we-style-our-jinja
- Hugging Face Transformers, "Writing a chat template": using the minus
  whitespace-control marker so readable template indentation does not leak
  into rendered output.
  https://huggingface.co/docs/transformers/en/chat_templating_writing
- TTL255, "Jinja2 Tutorial - Part 3 - Whitespace control": how
  `trim_blocks`, `lstrip_blocks` and manual `-` markers interact.
  https://ttl255.com/jinja2-tutorial-part-3-whitespace-control

## NovaNN choices

- Use 2-space indentation for template control lines, matching
  `.clang-format` and the C/C++ style. The dbt guide's 4-space example
  assumes a Python/SQL project; the local indentation unit wins.
- Keep literal output lines at the column the generated file needs. The
  repository's codegen templates emit C source that is formatted
  afterwards, and doc blocks are emitted verbatim.
- NovaNN codegen environments set `keep_trailing_newline=True` and leave
  `trim_blocks` and `lstrip_blocks` disabled, so whitespace control in
  templates must stay explicit and be verified by regenerating outputs.
- djLint discovers configuration in `pyproject.toml`, `djlint.toml` /
  `.djlint.toml`, or `.djlintrc`, with `[tool.djlint]` in `pyproject.toml`
  taking precedence when present. NovaNN keeps settings in a root
  `djlint.toml` with top-level keys and declares djLint as a dev dependency
  like ruff, keeping `pyproject.toml` free of formatter configuration.
  `H025` is ignored because C `#include` lines inside literal template text
  look like orphan HTML tags to the linter.
