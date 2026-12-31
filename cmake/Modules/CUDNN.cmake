#[=======================================================================[.rst:
CUDNN
-----

Locates the cuDNN headers and library and defines ``NOVA_HAS_CUDNN``.
Provides ``nova_configure_cudnn_target()``, which adds the
``NOVA_HAS_CUDNN=1`` and link libraries to a target.
#]=======================================================================]

include_guard(GLOBAL)

find_package(CUDNN QUIET)
if(CUDNN_FOUND)
    if(NOT DEFINED CUDNN_INCLUDE_DIR AND DEFINED CUDNN_INCLUDE_DIRS)
        set(CUDNN_INCLUDE_DIR ${CUDNN_INCLUDE_DIRS})
    endif()
    if(NOT DEFINED CUDNN_LIBRARY AND DEFINED CUDNN_LIBRARIES)
        set(CUDNN_LIBRARY ${CUDNN_LIBRARIES})
    endif()
else()
    find_path(CUDNN_INCLUDE_DIR cudnn.h)
    find_library(CUDNN_LIBRARY NAMES cudnn)
endif()

if(CUDNN_INCLUDE_DIR AND CUDNN_LIBRARY)
    set(NOVA_HAS_CUDNN 1 CACHE INTERNAL "cuDNN availability")
    message(STATUS "cuDNN: ${CUDNN_LIBRARY}")
else()
    unset(NOVA_HAS_CUDNN CACHE)
    set(NOVA_HAS_CUDNN 0)
endif()

#[=======================================================================[.rst:
.. command:: nova_configure_cudnn_target

  Configure a target with cuDNN compile definitions:

  .. code-block:: cmake

    nova_configure_cudnn_target(<target>)

  Adds the ``NOVA_HAS_CUDNN=1`` compile definition when cuDNN was
  found, and does nothing otherwise.
#]=======================================================================]
function(nova_configure_cudnn_target TARGET)
    if (NOT NOVA_HAS_CUDNN)
        return()
    endif()

    target_compile_definitions(${TARGET} PRIVATE
        NOVA_HAS_CUDNN=1
    )

    set_target_properties(${TARGET} PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        POSITION_INDEPENDENT_CODE ON
    )

    if(CUDNN_INCLUDE_DIR)
        target_include_directories(${TARGET} PRIVATE ${CUDNN_INCLUDE_DIR})
    endif()

    if(CUDNN_LIBRARY)
        target_link_libraries(${TARGET} PRIVATE ${CUDNN_LIBRARY})
    endif()
endfunction()
