"""Generate one HIP kernel source from its CUDA twin at build time.

Runs hipify-perl on a CUDA kernel, applies the NovaNN project renames
(backend headers, property queries, launcher names) and the few
deterministic patches hipify-perl cannot make, then writes the result
through the codegen engine writer so formatting, mtime handling and
error reporting match the rest of the toolchain. Only code
hipify-perl translates completely is admitted: a CUDA-only identifier
left after patching fails the generation instead of producing a
broken translation unit.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Annotated

import typer

from tools.codegen.engine import ClangFormatter, CodeGenEngine

app: typer.Typer = typer.Typer(help="NovaNN CUDA-to-HIP kernel generator.")

_BANNER = (
    "// GENERATED from {name} by tools/hipify/hipify_kernel.py. Do not edit.\n"
)

# Project renames hipify-perl does not know: NovaNN backend headers,
# detected-property queries, transfer entry point and launcher names.
_RENAMES: tuple[tuple[str, str], ...] = (
    (r"DetectCudaDeviceInfo\.hpp", "DetectHipDeviceInfo.hpp"),
    (r"memory/CudaIO\.hpp", "memory/HipIO.hpp"),
    (r"\bgetCudaDeviceProperties\b", "getHipDeviceProperties"),
    (r"\bcudaTransfer\b", "hipTransfer"),
    (r"\bcudaGetLastError\b", "hipGetLastError"),
    (r"\bcudaMemsetAsync\b", "hipMemsetAsync"),
    (r"\blaunchCudaContiguousKernel\b", "launchHipContiguousKernel"),
    (r"\blaunchCudaFillKernel\b", "launchHipFillKernel"),
    (r"\blaunchCudaRngFillU32Kernel\b", "launchHipRngFillU32Kernel"),
    (r"\blaunchCudaRngFillU64Kernel\b", "launchHipRngFillU64Kernel"),
    (r"\blaunchCudaUniformKernel\b", "launchHipUniformKernel"),
    (r"\blaunchCudaStridedCopyKernel\b", "launchHipStridedCopyKernel"),
    (r"\b__CUDA_ARCH__\b", "__HIP_DEVICE_COMPILE__"),
    (r"\bCUDA\b", "HIP"),
    (r"\bCuda\b", "Hip"),
)

# hipify-perl wraps the already-cast function pointer in a second
# reinterpret_cast<const void *>; collapse the pair back to one.
_DOUBLE_CAST = re.compile(
    r"reinterpret_cast<const void\*>\(\s*"
    r"reinterpret_cast<const void \*>\(([^()]*)\)\)"
)

# HIP ulonglong2 is a class with a constructor, not an aggregate, so
# the CUDA designated initializer does not compile under hipcc.
_ULONG_INIT = re.compile(
    r"(ulonglong2\s+\w+\s*=\s*)"
    r"\{\.x\s*=\s*([^,]+?)\s*,\s*\.y\s*=\s*([^}]+?)\s*\}"
)

# Anything CUDA-only surviving the patches means hipify-perl could not
# translate the input completely; refuse to emit it.
_LEFTOVER = re.compile(
    r"\b(?:cuda[A-Z]\w*|launchCuda\w+|getCuda\w+|DetectCuda\w*"
    r"|CudaIO\w*)\b|__CUDA_ARCH__|cuda_runtime\.h"
)


def _run_hipify(hipify_perl: str, source: Path) -> str:
    """Run hipify-perl on ``source`` and return the translated text.

    Args:
        hipify_perl: Path to the hipify-perl executable.
        source: CUDA kernel source to translate.

    Returns:
        The HIP source printed by hipify-perl on stdout.

    Raises:
        RuntimeError: If hipify-perl cannot be run or exits nonzero.
    """
    try:
        proc = subprocess.run(
            [hipify_perl, "-quiet-warnings", str(source)],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as error:
        raise RuntimeError(f"cannot run hipify-perl: {error}") from error
    if proc.returncode != 0:
        raise RuntimeError(
            f"hipify-perl failed on {source} "
            f"(exit {proc.returncode}):\n{proc.stderr.strip()}"
        )
    return proc.stdout


def _patch(source: str) -> str:
    """Apply the project renames and deterministic patches.

    Args:
        source: Raw hipify-perl output.

    Returns:
        The patched HIP source.

    Raises:
        RuntimeError: If a CUDA-only identifier survives patching.
    """
    for pattern, replacement in _RENAMES:
        source = re.sub(pattern, replacement, source)
    source = _DOUBLE_CAST.sub(r"reinterpret_cast<const void *>(\1)", source)
    source = _ULONG_INIT.sub(
        lambda m: (
            f"{m.group(1)}make_ulonglong2("
            f"{m.group(2).strip()}, {m.group(3).strip()})"
        ),
        source,
    )
    leftover = _LEFTOVER.search(source)
    if leftover is not None:
        raise RuntimeError(
            f"untranslated CUDA identifier remains: {leftover.group(0)!r}"
        )
    return source


@app.callback()
def callback() -> None:
    """CodeGen code generation toolchain."""


@app.command()
def hipify(
    hipify_perl: Annotated[
        str,
        typer.Option(
            ...,
            "--hipify-perl",
            help="Path to the hipify-perl executable from the ROCm install.",
        ),
    ],
    input_path: Annotated[
        str,
        typer.Option(
            ...,
            "--input",
            help="CUDA kernel source (.cu) to translate.",
        ),
    ],
    output_path: Annotated[
        str,
        typer.Option(
            ...,
            "--output",
            help="Destination .hip file (in the build tree).",
        ),
    ],
    run_formatters: bool | None = typer.Option(
        None,
        "--run-formatters/--no-run-formatters",
        help="Run clang-format on the generated file through the "
        "codegen engine writer.",
    ),
) -> None:
    """Translate one CUDA kernel to HIP and write it to the output path."""
    formatters = True if run_formatters is None else run_formatters
    try:
        text = _patch(_run_hipify(hipify_perl, Path(input_path)))
    except RuntimeError as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(code=1) from error

    banner = _BANNER.format(name=Path(input_path).name)
    formatter = ClangFormatter(target=Path(output_path)) if formatters else None
    writer = CodeGenEngine()
    try:
        writer._generate_rendered_file(
            Path(output_path), banner + text, formatter
        )
    except RuntimeError as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(code=1) from error


def main() -> None:
    """Entry point for the hipify kernel generator CLI."""
    app()


if __name__ == "__main__":
    main()
