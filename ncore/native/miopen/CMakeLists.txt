#[=======================================================================[.rst:
MIOpen Backend
--------------

Builds the ``miopen_obj`` OBJECT library from the MIOpen sources.
#]=======================================================================]

file(GLOB_RECURSE MIOPEN_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp"
)

add_library(miopen_obj OBJECT ${MIOPEN_SOURCES})
add_library(ncore::native::obj::miopen ALIAS miopen_obj)


target_include_directories(miopen_obj
    PUBLIC $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/ncore/include>
)

nova_configure_build_flags(miopen_obj)
nova_configure_cpu_target(miopen_obj)
nova_configure_miopen_target(miopen_obj)
nova_configure_hip_runtime_target(miopen_obj)
