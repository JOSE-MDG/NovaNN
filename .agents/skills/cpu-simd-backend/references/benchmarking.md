# Measurement and verification

An optimization claim without a measurement is an opinion. Use this protocol for native SIMD and for vendor libraries, so both are compared under the same conditions.

## Baseline

1. Record the commit, preset, compiler, flags and CPU model. A number without these is not reproducible.
2. Establish a baseline with the current implementation before editing anything. If the operation does not exist, use the closest existing path plus a scalar reference.
3. For a vendor library, build a minimal probe that wraps the project tensors and calls the exact version being evaluated. Do not benchmark a different version.
4. Warm up, then take the median of many runs. Pin clocks when comparing; flush caches when reporting cold numbers. State which mode was used.
5. Compute the floor: compulsory bytes and FLOPs, arithmetic intensity and the measured bandwidth or peak of the machine. Compare against the measured floor, not a datasheet number.

## Change loop

Change one thing at a time. Log hypothesis, change and metric delta. Revert immediately when a change regresses. Stop when the kernel reaches roughly 90 to 95 percent of measured copy bandwidth for streaming work, or the roofline knee for compute work. Beyond that point, fusion or removing the operation pays more than tuning.

## Correctness per iteration

- Compare against an fp64 or scalar reference with a tolerance scaled to accumulation length and dtype.
- Exercise empty tensors, size-1 dimensions, odd sizes that hit SIMD tails, misaligned base pointers and maximum strides.
- Test NaN, Inf, signed zero, subnormal values, saturation bounds and packed-dtype boundaries.
- Check determinism when the operation promises it, especially with multi-threaded reductions.
- Use the existing oracles where they exist. Do not invent a second oracle that can drift.

## Project gates

- New tests go through `test-creator`; they must be approved before writing and cover every new dtype or ISA path.
- Build and run through the preset scripts: `scripts/build-presets.sh <preset>`, `scripts/compile-presets.sh <preset>`, `scripts/run-tests.sh <preset>`.
- Clean the tree before measuring warnings; incremental builds hide warnings in skipped translation units.
- Generated kernels are regenerated from templates and rules, never hand-edited.
- A failed Ninja compile deletes object files, so confirm the build succeeded before trusting a test result.
- Kernel semantics change only with the owner's decision and a pinning test. Report defects with `file:line`; do not silently fix them.
