---
name: cpu-simd-backend
description: "Reference for designing and implementing CPU operations in NovaNN: runtime ISA dispatch, SIMD invariants, and a repeatable protocol for evaluating any vendor library (oneDNN, OpenBLAS, MKL, ACL or other) against primary sources. Use when planning or writing CPU kernels, choosing a library backend, or deciding dispatch by ISA. Verify intrinsics and APIs against official documentation."
---

# CPU SIMD Backend

One reference for CPU operation work. It describes the dispatch that already exists, the ISA facts that are easy to get wrong, and a research protocol that works for any external library. It does not name a preferred vendor: oneDNN, OpenBLAS, MKL, ACL and others are candidates to evaluate, not defaults.

## How to use this skill

1. Classify the operation before designing anything: elementwise, GEMM, reduction, layout, scan, gather/scatter, stencil or fused. The pattern decides which optimizations are legal.
2. Read `references/isa-and-simd.md` before writing or reviewing any intrinsic or ISA variant.
3. If a vendor library is in scope, follow `references/vendor-libraries.md` with the exact version that would be built. If the owner selects oneDNN or OpenBLAS for implementation, continue with `cpu-library-integration`.
4. Use `references/benchmarking.md` for the baseline, the measurement protocol and the stop condition.
5. Pin every semantic with tests through `test-creator`. A changed behavior without a pin drifts back.

## Repository map (verified 2026-11-30)

- `ncore/src/core/dtype.c`: `cast()` validates once, then routes host tensors to `cast_cpu_impl()` and device tensors to `launchDtypeCastingKernel()`. The public entry does not choose SIMD variants.
- `ncore/include/ncore/native/cpu/dtype/cast.h`: hand-written CPU leaf contract (`CastVariant`, `CastCpuVariants`, `cast_cpu_impl`, `cast_cpu_variants`).
- `ncore/native/cpu/dtype/DTypeCasting.c`: generated static `CastVariant` tables embedding `SimdIsa` in `.base.isa` (ordered from highest capability to fallback), with `target(isa)` variants, scalar tail helpers and portable strided maps.
- `ncore/include/ncore/simd/simd.h`: `SimdIsa` bits, composite aliases and `SimdIsaAll`.
- `ncore/src/core/simd.c`: pure CPUID decode, including AVX10 version gated by the presence bit, plus the feature and XCR0 state checks that fail closed on unknown bits.
- `ncore/include/ncore/headeronly/heuristics/kernels/`: GPU launch heuristics (`ElementWiseParams`, `GemmParams`, and so on). They are not the CPU dispatch. Do not call `resolveLaunchConfig` for CPU kernels.
- `cmake/Modules/CPU.cmake`: optional OpenMP behind `NOVA_OPENMP`; `ncore/src/core/threading/decide.c`: the project's own worker-pool decisions. Both threading systems exist, so an operation must state which one it uses.
- Files with a `DO NOT EDIT - GENERATED CODE` banner come from `tools/codegen/`. Edit the template and rules, then regenerate with `uv run tools/codegen/generate.py gen --all --keep-going --run-formatters`.

## Hard rules

- Source and official docs over memory. For an API or intrinsic, cite the primary document and the version actually used. `AGENTS.md` is intent; source code is truth.
- Never infer an ISA feature from another. FMA3 and F16C have their own bits; AVX10 version is valid only when its presence bit is set; XCR0 state is checked at dispatch, not during CPUID decode.
- The SIMD byte invariant and tail rules in `references/isa-and-simd.md` are non-negotiable. Odd sizes and packed dtypes must be pinned by tests.
- Rust owns buffers. If a vendor library allocates internally, say so explicitly and decide whether a user-managed buffer or scratchpad is required.
- Adding a dependency changes presets, vcpkg features, CI, platform support and binary size. Propose it, await the owner's decision, never assume it.
- Kernel semantics are never changed unilaterally. Report the defect, propose the smallest hardening, and pin it with a test.

## References

| Need | File |
| --- | --- |
| ISA tiers, XCR0, intrinsics, SIMD invariants | `references/isa-and-simd.md` |
| Vendor library evaluation protocol and worked examples | `references/vendor-libraries.md` |
| Baseline, measurement protocol, verification | `references/benchmarking.md` |

Primary sources checked 2026-11-30: Intel Intrinsics Guide (https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html, dynamic page; use the offline guide or SDM when the page cannot be rendered), Intel SDM, GCC x86 attributes (https://gcc.gnu.org/onlinedocs/gcc/x86-Attributes.html), Clang Language Extensions (https://clang.llvm.org/docs/LanguageExtensions.html), oneDNN docs (https://uxlfoundation.github.io/oneDNN/, use the versioned path that matches the dependency), OpenBLAS README (https://raw.githubusercontent.com/OpenMathLib/OpenBLAS/develop/README.md).
