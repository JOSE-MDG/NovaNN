#[=======================================================================[.rst:
DetectCcache
------------

Detect the ``ccache`` compiler cache and, when present, set it as the
compiler launcher for each enabled language whose launcher is not
already defined, through the ``CMAKE_<LANG>_COMPILER_LAUNCHER``
cache variables.

ccache is optional: when it is not found the module succeeds silently,
removes any launchers it previously installed, and leaves user-defined
launchers untouched, so configure and build work unchanged on machines
without it.

User Options
^^^^^^^^^^^^

``USE_CCACHE``
  Use ccache as the compiler launcher when available.  Default: ``ON``.
  Set to ``OFF`` to disable it even when ccache is installed.

Cache Variables
^^^^^^^^^^^^^^^

``NOVA_HAS_CCACHE``
  ``1`` when ccache was found and this module installed at least one
  launcher, ``0`` otherwise.

``NOVA_CCACHE_EXECUTABLE``
  Path to the ccache binary.  ``find_program`` fills it; pass it on
  the command line to select a specific binary or bypass discovery.
  Like any ``find_program`` result the path is cached: if ccache
  moves, clear this cache entry or pass the new path explicitly.

``NOVA_CCACHE_INSTALLED_LANGUAGES``
  Languages whose launcher this module installed.  Only these entries
  are ever updated or cleared, so a launcher defined by the user is
  never touched, even when it points at the same binary.

``NOVA_CCACHE_INSTALLED_PATH``
  The ccache path those launchers were installed with.

#]=======================================================================]

# Only launchers this module installed (tracked per language by value
# and language, never by string equality alone) are cleared: an
# explicit launcher coming from -D or the environment stays untouched,
# even when it points at the same binary.
function(_nova_ccache_clear_launchers)
    if(NOT DEFINED NOVA_CCACHE_INSTALLED_PATH OR
       NOVA_CCACHE_INSTALLED_PATH STREQUAL "" OR
       NOT DEFINED NOVA_CCACHE_INSTALLED_LANGUAGES)
        return()
    endif()
    foreach(_lang IN LISTS NOVA_CCACHE_INSTALLED_LANGUAGES)
        if(DEFINED CMAKE_${_lang}_COMPILER_LAUNCHER AND
           CMAKE_${_lang}_COMPILER_LAUNCHER STREQUAL
               NOVA_CCACHE_INSTALLED_PATH)
            unset(CMAKE_${_lang}_COMPILER_LAUNCHER CACHE)
            unset(CMAKE_${_lang}_COMPILER_LAUNCHER PARENT_SCOPE)
        endif()
    endforeach()
    unset(NOVA_CCACHE_INSTALLED_LANGUAGES CACHE)
    unset(NOVA_CCACHE_INSTALLED_PATH CACHE)
    unset(NOVA_CCACHE_INSTALLED_LANGUAGES PARENT_SCOPE)
    unset(NOVA_CCACHE_INSTALLED_PATH PARENT_SCOPE)
endfunction()

if(NOT USE_CCACHE)
    _nova_ccache_clear_launchers()
    set(NOVA_HAS_CCACHE 0 CACHE INTERNAL "ccache availability")
    return()
endif()

find_program(NOVA_CCACHE_EXECUTABLE NAMES ccache)

if(NOT NOVA_CCACHE_EXECUTABLE OR
   NOT EXISTS "${NOVA_CCACHE_EXECUTABLE}" OR
   IS_DIRECTORY "${NOVA_CCACHE_EXECUTABLE}")
    _nova_ccache_clear_launchers()
    set(NOVA_HAS_CCACHE 0 CACHE INTERNAL "ccache availability")
    return()
endif()

# Only the languages whose launcher property CMake initializes from
# CMAKE_<LANG>_COMPILER_LAUNCHER.  CUDA and HIP are appended only when
# the language was enabled by the top-level project.  A value already
# present, whether from -D or the environment, is kept and never
# claimed as installed by this module.
set(_nova_ccache_languages C CXX)
if(CMAKE_CUDA_COMPILER_LOADED)
    list(APPEND _nova_ccache_languages CUDA)
endif()
if(CMAKE_HIP_COMPILER_LOADED)
    list(APPEND _nova_ccache_languages HIP)
endif()

if(NOT DEFINED NOVA_CCACHE_INSTALLED_LANGUAGES)
    set(NOVA_CCACHE_INSTALLED_LANGUAGES "")
endif()
if(NOT DEFINED NOVA_CCACHE_INSTALLED_PATH)
    set(NOVA_CCACHE_INSTALLED_PATH "")
endif()

# Migration shim: build directories configured by the pre-ownership
# version of this module carry a tracked path but no language list.
# Recover the list from the launchers still holding that path so
# toggle-off keeps working there.
if(NOVA_CCACHE_INSTALLED_LANGUAGES STREQUAL "" AND
   NOT NOVA_CCACHE_INSTALLED_PATH STREQUAL "")
    foreach(_lang IN LISTS _nova_ccache_languages)
        if(DEFINED CMAKE_${_lang}_COMPILER_LAUNCHER AND
           CMAKE_${_lang}_COMPILER_LAUNCHER STREQUAL
               NOVA_CCACHE_INSTALLED_PATH)
            list(APPEND NOVA_CCACHE_INSTALLED_LANGUAGES ${_lang})
        endif()
    endforeach()
endif()

set(_nova_ccache_installed "")
foreach(_lang IN LISTS _nova_ccache_languages)
    if(NOT DEFINED CMAKE_${_lang}_COMPILER_LAUNCHER)
        set(CMAKE_${_lang}_COMPILER_LAUNCHER
            "${NOVA_CCACHE_EXECUTABLE}"
            CACHE STRING
            "Compiler launcher for ${_lang} (empty disables it)"
        )
        list(APPEND _nova_ccache_installed ${_lang})
    elseif(_lang IN_LIST NOVA_CCACHE_INSTALLED_LANGUAGES AND
           CMAKE_${_lang}_COMPILER_LAUNCHER STREQUAL
               NOVA_CCACHE_INSTALLED_PATH)
        # Installed by an earlier configure: follow a changed path.
        if(NOT CMAKE_${_lang}_COMPILER_LAUNCHER STREQUAL
               NOVA_CCACHE_EXECUTABLE)
            set(CMAKE_${_lang}_COMPILER_LAUNCHER
                "${NOVA_CCACHE_EXECUTABLE}"
                CACHE STRING
                "Compiler launcher for ${_lang} (empty disables it)"
                FORCE
            )
        endif()
        list(APPEND _nova_ccache_installed ${_lang})
    endif()
endforeach()

unset(_nova_ccache_languages)
unset(_lang)

if(_nova_ccache_installed)
    set(NOVA_CCACHE_INSTALLED_LANGUAGES "${_nova_ccache_installed}"
        CACHE INTERNAL "languages whose launcher NovaNN installed")
    set(NOVA_CCACHE_INSTALLED_PATH "${NOVA_CCACHE_EXECUTABLE}"
        CACHE INTERNAL "ccache launcher path installed by NovaNN")
    set(NOVA_HAS_CCACHE 1 CACHE INTERNAL "ccache availability")
else()
    unset(NOVA_CCACHE_INSTALLED_LANGUAGES CACHE)
    unset(NOVA_CCACHE_INSTALLED_PATH CACHE)
    set(NOVA_HAS_CCACHE 0 CACHE INTERNAL "ccache availability")
endif()
unset(_nova_ccache_installed)
