#[=======================================================================[.rst:
HIP Kernels
-----------

Object library for the HIP device code (``*.hip``).  Its objects are
collected by ``native/CMakeLists.txt`` via
``$<TARGET_OBJECTS:ncore::native::obj::hip::kernels>`` and archived
into ``libnative.a``.

Two kinds of sources feed the library:

``HIP_MANUAL_KERNELS``
  Hand-written ``.hip`` files with no 100% hipify equivalent.  They
  stay maintained by hand next to their CUDA twins.

``HIP_GENERATED_KERNELS``
  CUDA ``.cu`` files under ``ncore/native/cuda/kernels/`` that
  hipify-perl translates completely.  Each one is generated into the
  binary tree at build time by ``tools/hipify/hipify_kernel.py``
  (hipify-perl plus the NovaNN project renames), so no hand-written
  mirror is kept in the source tree.
#]=======================================================================]

# SumKernel.hip is hand-written alongside its CUDA twin; fold it into
# HIP_GENERATED_KERNELS once the hipify rename table covers the pair.
set(HIP_MANUAL_KERNELS
    "${CMAKE_CURRENT_SOURCE_DIR}/DtypeCastingKernel.hip"
    "${CMAKE_CURRENT_SOURCE_DIR}/reduction/SumKernel.hip"
)

set(HIP_GENERATED_KERNELS
    "layout/ContiguousLayoutKernel.cu"
    "layout/FillKernel.cu"
    "layout/StridedCopyKernel.cu"
    "random/RngFillKernel.cu"
    "random/UniformKernel.cu"
)

set(_nova_hip_generated_sources)
foreach(_nova_hip_cu IN LISTS HIP_GENERATED_KERNELS)
    string(REGEX REPLACE "\\.cu$" ".hip" _nova_hip_rel "${_nova_hip_cu}")
    set(_nova_hip_src
        "${CMAKE_SOURCE_DIR}/ncore/native/cuda/kernels/${_nova_hip_cu}")
    set(_nova_hip_out "${CMAKE_CURRENT_BINARY_DIR}/${_nova_hip_rel}")
    add_custom_command(
        OUTPUT "${_nova_hip_out}"
        COMMAND uv run --frozen tools/hipify/hipify_kernel.py hipify
                --hipify-perl "${NOVA_HIPIFY_PERL_EXECUTABLE}"
                --input "${_nova_hip_src}"
                --output "${_nova_hip_out}"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        DEPENDS "${_nova_hip_src}"
                "${CMAKE_SOURCE_DIR}/tools/hipify/hipify_kernel.py"
        COMMENT "hipify: ${_nova_hip_cu} -> ${_nova_hip_rel}"
        VERBATIM
    )
    list(APPEND _nova_hip_generated_sources "${_nova_hip_out}")
endforeach()
unset(_nova_hip_cu)
unset(_nova_hip_rel)
unset(_nova_hip_src)
unset(_nova_hip_out)

add_library(hip_kernels_obj OBJECT
    ${HIP_MANUAL_KERNELS}
    ${_nova_hip_generated_sources}
)
add_library(ncore::native::obj::hip::kernels ALIAS hip_kernels_obj)

set_target_properties(hip_kernels_obj PROPERTIES
    LINKER_LANGUAGE HIP
    POSITION_INDEPENDENT_CODE ON
    HIP_STANDARD 23
    HIP_STANDARD_REQUIRED ON
)

target_include_directories(hip_kernels_obj
    PUBLIC $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/ncore/include>
    PRIVATE ${CMAKE_BINARY_DIR}
    PRIVATE ${CMAKE_SOURCE_DIR}/ncore
    PRIVATE ${CMAKE_SOURCE_DIR}/ncore/native
    PRIVATE ${CMAKE_SOURCE_DIR}/ncore/native/hip
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/layout
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/random
)

nova_configure_hip_kernels_target(hip_kernels_obj)
