# ISA tiers and SIMD invariants

## Tier matrix

The project's source of truth is `ncore/include/ncore/simd/simd.h` for bits and `ncore/src/core/simd.c` for gating. Use these facts, not a generic table from memory.

| Tier | Bits | Extra OS state | Notes |
| --- | --- | --- | --- |
| SSE4.2 | `SimdIsaSSE4_2` | none | 128-bit baseline. |
| AVX | `SimdIsaAVX` | XCR0[2:1] = 11 | 256-bit float paths. |
| F16C, FMA3 | `SimdIsaF16C`, `SimdIsaFMA3` | same as AVX | Independent bits. AVX2 does not imply either. |
| AVX2, AVX2 VNNI, AVX2 INT8 | `SimdIsaAVX2`, `SimdIsaAVX2VNNI`, `SimdIsaAVX2Int8` | same as AVX | Integer 256-bit paths. |
| AVX-512 F, BW, DQ, VL, BF16, FP16, VNNI | corresponding `SimdIsaAVX512*` bits | XCR0[7:5] = 111 | Each extension has its own bit. |
| AVX10.1, AVX10.2 | `SimdIsaAVX10_1`, `SimdIsaAVX10_2` | same as AVX-512 | Version comes from CPUID leaf 24H EBX[7:0] only when leaf 7 subleaf 1 EDX[19] is set. 10.2 implies mandatory 512-bit width. |
| AMX | `SimdIsaAMX*` | XCR0[18:17] = 11 plus AVX state | Composite `amx_` is OR of BF16, FP16 and INT8. |

Dispatch rules:

- A variant mask is a conjunction. Name the specific bits it needs. Do not use the composite `SimdIsaVNNI` in a variant mask: `ncore/include/ncore/simd/simd.h` warns that AVX2VNNI and AVX512VNNI require different OS state.
- Unknown bits fail closed: `simd_isa_supported()` rejects any mask outside `SimdIsaAll` before checking features (`ncore/src/core/simd.c`).
- Typed tables embed `SimdVariant` as the first member and are scanned with `simd_select_stride()` (`ncore/src/core/simd.c`). The final entry should require `SimdIsaNone` so a portable fallback always exists.
- CPUID decoding is pure and unit-testable against synthetic snapshots (`ncore/src/core/simd.c`). Do not add hardware reads to that layer.

## Compiler and intrinsics

- GCC x86 function attributes accept `target(...)` with `avx`, `avx2`, `avx512*`, `avx10.1`, `avx10.2`, `avxvnni*`, `amx-*`, `amx-fp8` and others. The inliner only merges functions when the callee's target options are a subset of the caller's. See https://gcc.gnu.org/onlinedocs/gcc/x86-Attributes.html.
- Clang provides function multiversioning via `target_version` and feature tests `__has_attribute` / `__has_feature`. See https://clang.llvm.org/docs/LanguageExtensions.html.
- Before using any intrinsic, open the Intel Intrinsics Guide (https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html) or the Intel SDM and record: load width, store width, element count, saturation behavior, rounding, CPUID leaf and XCR0 state. The guide is a dynamic page; use the offline guide or SDM if fetching it does not render the entry.
- Note the classic width trap: `_mm_loadl_epi64` loads 8 bytes while `_mm_cvtepi8_epi32` consumes only 4 elements.

## Correctness invariants

1. `bytes loaded per iteration == source element size * loop step`. Check this for every vector loop, including tails.
2. Splitting one wide store into two narrow stores requires raising the loop step to the **source** lane count. Otherwise odd sizes over-read or write overlapping ranges.
3. The scalar tail must cover every element the vector loop did not consume. Tail index arithmetic is in logical elements; memory offsets are in storage units.
4. Packed types such as `Float4E2M1fn` have a packing factor of 2 (`ncore/src/core/dtype.c`). Two logical elements share one storage unit, so byte counts and tail bounds must use the storage unit size while loop bounds use logical elements.
5. Saturation clamps to the destination range before the cast. Signed and unsigned paths differ, and routing `uint64` through an `int64` intermediate overflows; use a dedicated path.
6. Conversion to low precision may be faithfully rounded but not correctly rounded. Double rounding through f16 or bf16 is possible. State the chosen semantics and pin them with tests.
7. Float paths must test NaN, Inf, signed zero and subnormals. Do not assume the allocator zeros buffers in release builds.

## Review checklist

- Does every variant declare the exact bits it needs, with a `SimdIsaNone` fallback?
- Are FMA3, F16C and AVX10 version checks independent rather than inferred?
- Do byte counts match the loop step for every load and store?
- Are odd sizes, empty tensors and size-1 dimensions covered?
- Are generated files left alone, with changes made in templates and rules?
- Are ISA paths pinned by tests rather than assumed from the host CPU?
