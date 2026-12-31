#[=======================================================================[.rst:
oneDNN Backend
--------------

Builds the ``dnnl_obj`` OBJECT library from the oneDNN CPU sources.
#]=======================================================================]

file(GLOB_RECURSE DNNL_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/*.c"
)

add_library(dnnl_obj OBJECT ${DNNL_SOURCES})
add_library(ncore::native::obj::dnnl ALIAS dnnl_obj)

target_include_directories(dnnl_obj
    PUBLIC $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/ncore/include>
)

nova_configure_build_flags(dnnl_obj)
nova_configure_cpu_target(dnnl_obj)
nova_configure_dnnl_target(dnnl_obj)
