#[=======================================================================[.rst:
cuDNN Backend
-------------

Builds the ``cudnn_obj`` OBJECT library from the cuDNN sources.
#]=======================================================================]

file(GLOB_RECURSE CUDNN_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp"
)

add_library(cudnn_obj OBJECT ${CUDNN_SOURCES})
add_library(ncore::native::obj::cudnn ALIAS cudnn_obj)

target_include_directories(cudnn_obj
    PUBLIC $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/ncore/include>
)

nova_configure_build_flags(cudnn_obj)
nova_configure_cpu_target(cudnn_obj)
nova_configure_cudnn_target(cudnn_obj)
nova_configure_cuda_runtime_target(cudnn_obj)
