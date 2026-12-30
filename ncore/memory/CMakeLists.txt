#[=======================================================================[.rst:
Rust Crate Build
----------------

Build the ``ncore_memory`` Rust crate via Cargo and expose it as an
imported static library. The crate owns the full memory lifecycle,
including the GPU device backend (CUDA/HIP through ``cudarc``/``rocmrc``
with dynamic loading).

Variables defined:

``RUST_LIB``
  Path to the built static library (``libncore_memory.a``/``libncore_memory.lib``).

``CARGO_TARGET_DIR``
  Cargo output directory inside the CMake build tree.

``NOVA_CUDA_BINDINGS``
  ``cudarc`` version feature pinned for CUDA builds (cache string,
  default ``cuda-13040``). The props layout in the backend targets the
  newest bindings layout, so this pin must name a current CUDA version.

``NOVA_HIP_BINDINGS``
  ``rocmrc`` version feature pinned for HIP builds (cache string,
  default ``rocm-07023``).

Targets created:

``memory_cargo``
  Custom target that runs ``cargo build`` with the backend feature that
  matches ``NOVA_HAS_CUDA``/``NOVA_HAS_HIP``.

``ncore_memory`` — alias ``ncore::memory``
  Imported static library wrapping the Cargo output. On Windows it links
  against ``ws2_32``, ``ntdll``, ``userenv``, ``bcrypt``, and
  ``synchronization``.

#]=======================================================================]

set(NOVA_CUDA_BINDINGS "cuda-13040" CACHE STRING "cudarc version feature for CUDA builds")
set(NOVA_HIP_BINDINGS "rocm-07023" CACHE STRING "rocmrc version feature for HIP builds")

if(CMAKE_BUILD_TYPE STREQUAL "Debug")
  set(RUSTFLAGS "-C debuginfo=2 -C opt-level=0")
  set(CARGO_PROFILE "")
  set(RUST_BUILD_SUBDIR "debug")
else()
  set(RUSTFLAGS "-C target-cpu=x86-64-v2 -C opt-level=3 -C codegen-units=1 -C panic=abort")
  set(CARGO_PROFILE "--release")
  set(RUST_BUILD_SUBDIR "release")
endif()

set(CARGO_TARGET_DIR "${CMAKE_BINARY_DIR}/cargo")

set(NOVA_CARGO_FEATURE_ARGS "")
if(NOVA_HAS_CUDA)
  list(APPEND NOVA_CARGO_FEATURE_ARGS --features "cuda,cudarc/${NOVA_CUDA_BINDINGS}")
elseif(NOVA_HAS_HIP)
  list(APPEND NOVA_CARGO_FEATURE_ARGS --features "hip,rocmrc/${NOVA_HIP_BINDINGS}")
endif()

if(WIN32)
  set(RUST_STATIC_PREFIX "")
  set(RUST_STATIC_EXT ".lib")
else()
  set(RUST_STATIC_PREFIX "lib")
  set(RUST_STATIC_EXT ".a")
endif()

set(RUST_LIB "${CARGO_TARGET_DIR}/${RUST_BUILD_SUBDIR}/${RUST_STATIC_PREFIX}ncore_memory${RUST_STATIC_EXT}")

add_custom_target(memory_cargo
  COMMAND ${CMAKE_COMMAND} -E env
  "RUSTFLAGS=${RUSTFLAGS}"
  "NCORE_MAX_GPUS=${NCORE_MAX_GPUS}"
  "CARGO_TARGET_DIR=${CARGO_TARGET_DIR}"
  cargo build ${CARGO_PROFILE}
  ${NOVA_CARGO_FEATURE_ARGS}
  --manifest-path "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml"
  BYPRODUCTS ${RUST_LIB}
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  COMMENT "Building Rust crate ncore_memory"
)

add_library(ncore_memory STATIC IMPORTED GLOBAL)
add_library(ncore::memory ALIAS ncore_memory)
set_target_properties(ncore_memory PROPERTIES
  IMPORTED_LOCATION ${RUST_LIB}
  POSITION_INDEPENDENT_CODE ON
)
add_dependencies(ncore_memory memory_cargo)

if(WIN32)
  target_link_libraries(ncore_memory INTERFACE ws2_32 ntdll userenv bcrypt synchronization)
endif()
