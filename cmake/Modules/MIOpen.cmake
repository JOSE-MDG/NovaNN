#[=======================================================================[.rst:
MIOpen
------

Locates the MIOpen headers and library under the ROCm installation
and defines ``NOVA_HAS_MIOPEN``. Provides
``nova_configure_miopen_target()``, which adds the
``NOVA_HAS_MIOPEN=1`` compile definition and link libraries to a target.
#]=======================================================================]

include_guard(GLOBAL)

set(_nova_miopen_hints "")
if(DEFINED NOVA_ROCM_PATH)
    list(APPEND _nova_miopen_hints "${NOVA_ROCM_PATH}")
endif()
if(DEFINED ENV{ROCM_PATH})
    list(APPEND _nova_miopen_hints "$ENV{ROCM_PATH}")
endif()
list(APPEND _nova_miopen_hints "/opt/rocm")

find_path(MIOPEN_INCLUDE_DIR miopen/miopen.h HINTS ${_nova_miopen_hints})
find_library(MIOPEN_LIBRARY NAMES miopen MIOpen HINTS ${_nova_miopen_hints})

if(MIOPEN_INCLUDE_DIR AND MIOPEN_LIBRARY)
    set(NOVA_HAS_MIOPEN 1 CACHE INTERNAL "MIOpen availability")
    message(STATUS "MIOpen: ${MIOPEN_LIBRARY}")
else()
    unset(NOVA_HAS_MIOPEN CACHE)
    set(NOVA_HAS_MIOPEN 0)
endif()
unset(_nova_miopen_hints)

#[=======================================================================[.rst:
.. command:: nova_configure_miopen_target

  Configure a target with MIOpen compile definitions:

  .. code-block:: cmake

    nova_configure_miopen_target(<target>)

  Adds the ``NOVA_HAS_MIOPEN=1`` compile definition when MIOpen was
  found, and does nothing otherwise.
#]=======================================================================]
function(nova_configure_miopen_target TARGET)
    if(NOT NOVA_HAS_MIOPEN)
        return()
    endif()

    target_compile_definitions(${TARGET} PRIVATE
        NOVA_HAS_MIOPEN=1
    )

    if(MIOPEN_INCLUDE_DIR)
        target_include_directories(${TARGET} PRIVATE ${MIOPEN_INCLUDE_DIR})
    endif()

    if(MIOPEN_LIBRARY)
        target_link_libraries(${TARGET} PRIVATE ${MIOPEN_LIBRARY})
    endif()
endfunction()
