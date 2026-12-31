#[=======================================================================[.rst:
Native Backend
--------------

Aggregates all backend object libraries into a single static archive
``libnative.a``.

All of them must be listed explicitly here via
``$<TARGET_OBJECTS:...>`` so every ``.o`` file is physically written
into the archive: ``target_link_libraries`` between OBJECT libraries
only propagates compile flags and include paths, and
``target_sources($<TARGET_OBJECTS:...>)`` on an OBJECT library is not
reliably expanded by downstream consumers with the Makefile generator.
#]=======================================================================]

set(NATIVE_SOURCES "")

add_subdirectory(kernels)
add_subdirectory(cpu)

if(NOVA_HAS_DNNL)
    add_subdirectory(dnnl)
endif()

if(NOVA_HAS_CUDA)
    add_subdirectory(cuda)
endif()

if(NOVA_HAS_HIP)
    add_subdirectory(hip)
endif()

if(NOVA_HAS_CUDA AND NOVA_HAS_CUDNN)
    add_subdirectory(cudnn)
endif()

if(NOVA_HAS_HIP AND NOVA_HAS_MIOPEN)
    add_subdirectory(miopen)
endif()

list(APPEND NATIVE_SOURCES $<TARGET_OBJECTS:ncore::native::obj::cpu>)

if(TARGET ncore::native::obj::cuda::kernels)
    list(APPEND NATIVE_SOURCES $<TARGET_OBJECTS:ncore::native::obj::cuda::kernels>)
endif()

if(TARGET ncore::native::obj::hip::kernels)
    list(APPEND NATIVE_SOURCES $<TARGET_OBJECTS:ncore::native::obj::hip::kernels>)
endif()

if(TARGET ncore::native::obj::cuda)
    list(APPEND NATIVE_SOURCES $<TARGET_OBJECTS:ncore::native::obj::cuda>)
endif()

if(TARGET ncore::native::obj::hip)
    list(APPEND NATIVE_SOURCES $<TARGET_OBJECTS:ncore::native::obj::hip>)
endif()

if(TARGET ncore::native::obj::kernels)
    list(APPEND NATIVE_SOURCES $<TARGET_OBJECTS:ncore::native::obj::kernels>)
endif()

if(TARGET ncore::native::obj::dnnl)
    list(APPEND NATIVE_SOURCES $<TARGET_OBJECTS:ncore::native::obj::dnnl>)
endif()

if(TARGET ncore::native::obj::cudnn)
    list(APPEND NATIVE_SOURCES $<TARGET_OBJECTS:ncore::native::obj::cudnn>)
endif()

if(TARGET ncore::native::obj::miopen)
    list(APPEND NATIVE_SOURCES $<TARGET_OBJECTS:ncore::native::obj::miopen>)
endif()

add_library(native STATIC ${NATIVE_SOURCES})
add_library(ncore::native ALIAS native)

set_target_properties(native PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    OUTPUT_NAME native
)

if(NOVA_HAS_DNNL AND TARGET DNNL::dnnl)
    target_link_libraries(native PRIVATE DNNL::dnnl)
endif()

if(NOVA_HAS_CUDNN AND CUDNN_LIBRARY)
    target_link_libraries(native PRIVATE ${CUDNN_LIBRARY})
endif()

if(NOVA_HAS_MIOPEN AND MIOPEN_LIBRARY)
    target_link_libraries(native PRIVATE ${MIOPEN_LIBRARY})
endif()

if(NOVA_HAS_CUDA)
    set_target_properties(native PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
    )
endif()

if(NOVA_HAS_HIP)
    set_target_properties(native PROPERTIES
        HIP_STANDARD 23
        HIP_STANDARD_REQUIRED ON
    )
endif()

target_include_directories(native
    PUBLIC $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/ncore/include>
    PRIVATE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
)

if(TARGET nova::compiler_rt_builtins)
    target_link_libraries(native INTERFACE nova::compiler_rt_builtins)
endif()
