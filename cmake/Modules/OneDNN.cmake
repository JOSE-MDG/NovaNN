#[=======================================================================[.rst:
OneDNN
------

Detects the oneDNN library (``find_package(dnnl)``) and defines
``NOVA_HAS_DNNL``. Provides ``nova_configure_dnnl_target()``, which
adds the ``NOVA_HAS_DNNL=1`` compile definition to a target.
#]=======================================================================]

include_guard(GLOBAL)

find_package(dnnl CONFIG QUIET)

if(dnnl_FOUND)
    set(NOVA_HAS_DNNL 1 CACHE INTERNAL "oneDNN availability")
    message(STATUS "DNNL: oneDNN ${dnnl_VERSION}")
else()
    unset(NOVA_HAS_DNNL CACHE)
    set(NOVA_HAS_DNNL 0)
endif()

#[=======================================================================[.rst:
.. command:: nova_configure_dnnl_target

  Configure a target with oneDNN compile definitions:

  .. code-block:: cmake

    nova_configure_dnnl_target(<target>)

  Adds the ``NOVA_HAS_DNNL=1`` compile definition when oneDNN was
  found, and does nothing otherwise.
#]=======================================================================]
function(nova_configure_dnnl_target TARGET)
    if(NOT NOVA_HAS_DNNL)
        return()
    endif()
    target_compile_definitions(${TARGET} PRIVATE
        NOVA_HAS_DNNL=1
    )
    set_target_properties(${TARGET} PROPERTIES
        C_STANDARD 23
        C_STANDARD_REQUIRED ON
        POSITION_INDEPENDENT_CODE ON
    )
    target_link_libraries(${TARGET} PRIVATE
        DNNL::dnnl
    )
endfunction()
