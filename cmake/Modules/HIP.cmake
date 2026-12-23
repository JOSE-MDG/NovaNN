#[=======================================================================[.rst:
NovaNNHIP
---------

AMD HIP/ROCm backend detection and target configuration for the NovaNN
project.  Detects the ROCm installation, enables the HIP language, and
provides functions to configure HIP-specific target properties.

If ``NOVA_HAS_HIP`` is already defined the module returns immediately
(idempotent guard).  On Windows the module disables the HIP backend
and provides empty stub functions.

This module defines the following cache variables:

``NOVA_HAS_HIP``
  ``1`` when a supported ROCm installation is found, ``0`` otherwise.

``NOVA_SUPPORTED_HIP_ARCHS``
  Default list of supported HIP GPU architectures:
  gfx908 gfx90a gfx942 gfx950
  gfx1030 gfx1031 gfx1032 gfx1033 gfx1034 gfx1035 gfx1036
  gfx1100 gfx1101 gfx1102 gfx1103
  gfx1150 gfx1151 gfx1152 gfx1153
  gfx1200 gfx1201.

``NOVA_HIPIFY_PERL_EXECUTABLE``
  Path to the ``hipify-perl`` translator shipped with ROCm.  The HIP
  kernels are generated from the CUDA sources at build time, so the
  tool is required: a HIP configure without it fails.

This module defines the following functions:

.. command:: nova_configure_hip_target

  Configure a target with HIP compile definitions:

  .. code-block:: cmake

    nova_configure_hip_target(<target>)

.. command:: nova_configure_hip_runtime_target

  Configure a target that links against the HIP runtime:

  .. code-block:: cmake

    nova_configure_hip_runtime_target(<target>)

.. command:: nova_configure_hip_includes_target

  Configure a target that include the ROCm headers:

  .. code-block:: cmake

    nova_configure_hip_includes_target(<target>)

.. command:: nova_configure_hip_kernels_target

  Configure a target that compiles HIP kernel code:

  .. code-block:: cmake

    nova_configure_hip_kernels_target(<target> [EXTRA_LIBS <lib> ...])

#]=======================================================================]

if(WIN32)
    set(NOVA_HAS_HIP 0 CACHE INTERNAL "HIP backend availability")
    message(STATUS "HIP: not supported on Windows — HIP backend disabled")

    function(nova_configure_hip_target TARGET)
    endfunction()

    function(nova_configure_hip_runtime_target TARGET)
    endfunction()

    function(nova_configure_hip_kernels_target TARGET)
    endfunction()
    return()
endif()

set(NOVA_SUPPORTED_HIP_ARCHS

    # CDNA1 (Arcturus)
    gfx908

    # CDNA2 (Aldebaran)
    gfx90a

    # CDNA3 (Aqua Vanjaram)
    gfx942

    # CDNA4 (CDNA Next)
    gfx950

    # RDNA2
    gfx1030 gfx1031 gfx1032 gfx1033 gfx1034 gfx1035 gfx1036

    # RDNA3
    gfx1100 gfx1101 gfx1102 gfx1103

    # RDNA3.5
    gfx1150 gfx1151 gfx1152 gfx1153

    # RDNA4
    gfx1200 gfx1201
)

set(_NOVA_HIP_REJECTED_PREFIXES
    gfx6 gfx7 gfx80 gfx81 gfx900 gfx902 gfx904 gfx906 gfx1010 gfx1011 gfx1012
)

#[=======================================================================[.rst:
.. command:: _nova_configure_hip_macros

  Internal helper that defines the ``NOVA_HAS_HIP`` preprocessor
  macro on the given target:

  .. code-block:: cmake

    _nova_configure_hip_macros(<target>)

#]=======================================================================]
function(_nova_configure_hip_macros TARGET)
    if(NOT NOVA_HAS_HIP)
        return()
    endif()

    target_compile_definitions(${TARGET} PRIVATE
        NOVA_HAS_HIP=1
    )
endfunction()

#[=======================================================================[.rst:
.. command:: nova_configure_hip_target

  Configure a target with HIP compile definitions:

  .. code-block:: cmake

    nova_configure_hip_target(<target>)

  Adds the ``NOVA_HAS_HIP=1`` compile definition when the HIP
  backend is available.  Does not link against the HIP runtime; use
  ``nova_configure_hip_runtime_target`` for that.

#]=======================================================================]
function(nova_configure_hip_target TARGET)
    if(NOT NOVA_HAS_HIP)
        return()
    endif()

    _nova_configure_hip_macros(${TARGET})
endfunction()

#[=======================================================================[.rst:
.. command:: _nova_configure_hip_common

  Internal helper that applies common HIP target properties:

  .. code-block:: cmake

    _nova_configure_hip_common(<target>)

  Sets ``HIP_STANDARD`` and ``HIP_ARCHITECTURES`` and rejects the
  legacy architectures in ``_NOVA_HIP_REJECTED_PREFIXES``
  (Polaris/Vega/RDNA1).

#]=======================================================================]
function(_nova_configure_hip_common TARGET)
    foreach(GFX IN LISTS CMAKE_HIP_ARCHITECTURES)
        foreach(REJECTED IN LISTS _NOVA_HIP_REJECTED_PREFIXES)
            if(GFX MATCHES "^${REJECTED}")
                message(FATAL_ERROR
                    "GPU target '${GFX}' is not supported by NovaNN. "
                    "Legacy architectures (Polaris/Vega/RDNA1) are unsupported."
                )
            endif()
        endforeach()
    endforeach()

    set_target_properties(${TARGET} PROPERTIES
        HIP_STANDARD 23
        HIP_ARCHITECTURES "${CMAKE_HIP_ARCHITECTURES}"
    )

    _nova_configure_hip_macros(${TARGET})
endfunction()

#[=======================================================================[.rst:
.. command:: nova_configure_hip_runtime_target

  Configure a target that links against the HIP runtime:

  .. code-block:: cmake

    nova_configure_hip_runtime_target(<target>)

#]=======================================================================]
function(nova_configure_hip_runtime_target TARGET)
    if(NOT NOVA_HAS_HIP)
        return()
    endif()

    _nova_configure_hip_common(${TARGET})

    target_link_libraries(${TARGET} PRIVATE
        hip::host
    )
endfunction()

#[=======================================================================[.rst:
.. command:: nova_configure_hip_includes_target

  Configure a target that include the ROCm headers:

  .. code-block:: cmake

    nova_configure_hip_includes_target(<target>)

#]=======================================================================]
function(nova_configure_hip_includes_target TARGET)
    if(NOT NOVA_HAS_HIP)
        return()
    endif()

    _nova_configure_hip_common(${TARGET})

    target_include_directories(${TARGET} SYSTEM PRIVATE ${HIP_INCLUDE_DIRS})
endfunction()

#[=======================================================================[.rst:
.. command:: nova_configure_hip_kernels_target

  Configure a target that compiles HIP kernel code:

  .. code-block:: cmake

    nova_configure_hip_kernels_target(<target> [EXTRA_LIBS <lib> ...])

  Additional ``EXTRA_LIBS`` are linked as private libraries.

  Host hardening uses ``-Xarch_host``; device FP contraction is ``fast``
  on optimized builds and ``off`` on Debug.

#]=======================================================================]
function(nova_configure_hip_kernels_target TARGET)
    if(NOT NOVA_HAS_HIP)
        return()
    endif()

    cmake_parse_arguments(_HIP_K "" "" "EXTRA_LIBS" ${ARGN})

    _nova_configure_hip_common(${TARGET})

    # Repeating -Xarch_host loses the prefix: CMake deduplicates it.  One
    # comma-separated list avoids that.
    set(_nova_hip_host_flags
        -Xarch_host -fstack-protector-strong,-fcf-protection=full,-fstack-clash-protection,-fno-plt,-fno-semantic-interposition
    )

    target_compile_options(${TARGET} PRIVATE
        $<$<COMPILE_LANGUAGE:HIP>:${_nova_hip_host_flags}>
        $<$<AND:$<COMPILE_LANGUAGE:HIP>,$<CONFIG:Debug>>:-Xarch_device>
        $<$<AND:$<COMPILE_LANGUAGE:HIP>,$<CONFIG:Debug>>:-ffp-contract=off>
        $<$<AND:$<COMPILE_LANGUAGE:HIP>,$<NOT:$<CONFIG:Debug>>>:-Xarch_device>
        $<$<AND:$<COMPILE_LANGUAGE:HIP>,$<NOT:$<CONFIG:Debug>>>:-ffp-contract=fast>
    )

    if(_HIP_K_EXTRA_LIBS)
        target_link_libraries(${TARGET} PRIVATE ${_HIP_K_EXTRA_LIBS})
    endif()
endfunction()

if(DEFINED ENV{ROCM_PATH})
    set(NOVA_ROCM_PATH "$ENV{ROCM_PATH}")
    list(APPEND CMAKE_PREFIX_PATH "${NOVA_ROCM_PATH}")
elseif(DEFINED HIP_ROOT_DIR)
    set(NOVA_ROCM_PATH "${HIP_ROOT_DIR}")
    list(APPEND CMAKE_PREFIX_PATH "${NOVA_ROCM_PATH}")
endif()

find_package(hip QUIET CONFIG)

# The HIP kernels are generated from the CUDA sources at build time,
# so hipify-perl is a hard requirement of every HIP configure.  This
# runs before the idempotent guard below so build directories created
# before the translator was required also resolve it.
if(hip_FOUND)
    set(_nova_hipify_hints "")
    if(NOVA_ROCM_PATH)
        list(APPEND _nova_hipify_hints "${NOVA_ROCM_PATH}/bin")
    endif()
    if(HIP_ROOT_DIR)
        list(APPEND _nova_hipify_hints "${HIP_ROOT_DIR}/bin")
    endif()
    if(DEFINED hip_DIR)
        get_filename_component(_nova_hip_pkg_root
            "${hip_DIR}/../../../" ABSOLUTE)
        list(APPEND _nova_hipify_hints "${_nova_hip_pkg_root}/bin")
        unset(_nova_hip_pkg_root)
    endif()
    find_program(NOVA_HIPIFY_PERL_EXECUTABLE
        NAMES hipify-perl
        HINTS ${_nova_hipify_hints}
    )
    unset(_nova_hipify_hints)

    if(NOT NOVA_HIPIFY_PERL_EXECUTABLE OR
       NOT EXISTS "${NOVA_HIPIFY_PERL_EXECUTABLE}")
        message(FATAL_ERROR
            "hipify-perl not found. NovaNN generates its HIP kernels "
            "from the CUDA sources at build time and requires the "
            "hipify-perl translator shipped with ROCm (usually "
            "<ROCm>/bin/hipify-perl). Install ROCm or disable HIP."
        )
    endif()
endif()

if(NOVA_HAS_HIP)
    return()
endif()

if(NOT hip_FOUND)
    set(NOVA_HAS_HIP 0 CACHE INTERNAL "HIP backend availability")
    message(STATUS "HIP: ROCm/HIP not found — HIP backend disabled")
    return()
endif()

set(NOVA_ROCM_MIN_VERSION "7.0")

if(hip_VERSION VERSION_LESS NOVA_ROCM_MIN_VERSION)
    message(FATAL_ERROR
        "ROCm ${hip_VERSION} is too old. "
        "NovaNN requires ROCm ${NOVA_ROCM_MIN_VERSION}+. "
        "Upgrade your ROCm installation or disable HIP."
    )
endif()

set(NOVA_HAS_HIP 1 CACHE INTERNAL "HIP backend availability")
message(STATUS "HIP: ROCm ${hip_VERSION} — ${NOVA_ROCM_PATH}")
