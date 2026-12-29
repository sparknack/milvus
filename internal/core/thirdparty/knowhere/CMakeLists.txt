#-------------------------------------------------------------------------------
# Copyright (C) 2019-2020 Zilliz. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
# with the License. You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License
# is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
# or implied. See the License for the specific language governing permissions and limitations under the License.
#-------------------------------------------------------------------------------

# Update KNOWHERE_VERSION for the first occurrence
milvus_add_pkg_config("knowhere")
set_property(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} PROPERTY INCLUDE_DIRECTORIES "")
set( KNOWHERE_VERSION v2.6.22 )
set( GIT_REPOSITORY  "https://github.com/zilliztech/knowhere.git")

message(STATUS "Knowhere repo: ${GIT_REPOSITORY}")
message(STATUS "Knowhere version: ${KNOWHERE_VERSION}")

message(STATUS "Building knowhere-${KNOWHERE_SOURCE_VER} from source")
message(STATUS ${CMAKE_BUILD_TYPE})

if ( BUILD_DISK_ANN STREQUAL "ON" )
    set(WITH_DISKANN ON CACHE BOOL "" FORCE )
else ()
    set(WITH_DISKANN OFF CACHE BOOL "" FORCE )
endif ()

if ( INDEX_ENGINE STREQUAL "cardinal" )
    set(WITH_CARDINAL ON CACHE BOOL "" FORCE )
else ()
    set(WITH_CARDINAL OFF CACHE BOOL "" FORCE )
endif()

if ( MILVUS_GPU_VERSION STREQUAL "ON" )
    set(WITH_CUVS ON CACHE BOOL "" FORCE )
endif ()

set( CMAKE_PREFIX_PATH ${CONAN_BOOST_ROOT} )
FetchContent_Declare(
        knowhere
        GIT_REPOSITORY  ${GIT_REPOSITORY}
        GIT_TAG         ${KNOWHERE_VERSION}
        SOURCE_DIR      ${CMAKE_CURRENT_BINARY_DIR}/knowhere-src
        BINARY_DIR      ${CMAKE_CURRENT_BINARY_DIR}/knowhere-build
        DOWNLOAD_DIR    ${THIRDPARTY_DOWNLOAD_PATH} )

FetchContent_GetProperties( knowhere )
if ( NOT knowhere_POPULATED )
    FetchContent_Populate( knowhere )

    # Pin only Cardinal v2 for the load experiment. Knowhere v2.6.22 hardcodes this tag.
    if (WITH_CARDINAL)
        set(graph_cardinal_sha "22c9309c38a8c3dfc570d4a5db87b992d36df94c")
        set(cardinal_cmake "${knowhere_SOURCE_DIR}/cmake/libs/cardinal/v2/CMakeLists.txt")
        file(READ "${cardinal_cmake}" cardinal_config)
        string(REPLACE "set(CARDINAL_VERSION v2.6.13)"
                       "set(CARDINAL_VERSION ${graph_cardinal_sha})\nset(CARDINAL_VERSION_FORCE_CHECKOUT ON)"
                       pinned_config "${cardinal_config}")
        if (NOT pinned_config STREQUAL cardinal_config)
            file(WRITE "${cardinal_cmake}" "${pinned_config}")
        endif()
    endif()

    # Adding the following target:
    # knowhere
    add_subdirectory( ${knowhere_SOURCE_DIR}
                      ${knowhere_BINARY_DIR} )
    if (WITH_CARDINAL)
        execute_process(COMMAND git -C "${knowhere_SOURCE_DIR}/thirdparty/cardinalv2" rev-parse HEAD
                        OUTPUT_VARIABLE graph_cardinal_actual OUTPUT_STRIP_TRAILING_WHITESPACE
                        COMMAND_ERROR_IS_FATAL ANY)
        if (NOT graph_cardinal_actual STREQUAL graph_cardinal_sha)
            message(FATAL_ERROR "Unexpected Cardinal revision ${graph_cardinal_actual}")
        endif()
        message(STATUS "Verified Cardinal v2 revision ${graph_cardinal_actual}")

        # Match the Cascade Lake baseline on GCP regardless of the build host.
        if (CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64")
            foreach(cardinal_target IN ITEMS cardinalv1 cardinalv2)
                get_target_property(cardinal_opts ${cardinal_target} COMPILE_OPTIONS)
                if (NOT "-march=native" IN_LIST cardinal_opts)
                    message(FATAL_ERROR "Unexpected CPU flags for ${cardinal_target}: ${cardinal_opts}")
                endif()
                list(TRANSFORM cardinal_opts REPLACE "^-march=native$" "-march=cascadelake")
                set_property(TARGET ${cardinal_target} PROPERTY COMPILE_OPTIONS "${cardinal_opts}")
                message(STATUS "${cardinal_target} compile options: ${cardinal_opts}")
            endforeach()
        endif()
    endif()
endif()

# get prometheus COMPILE_OPTIONS
get_property( var DIRECTORY "${knowhere_SOURCE_DIR}" PROPERTY COMPILE_OPTIONS )
message( STATUS "knowhere src compile options: ${var}" )

set( KNOWHERE_INCLUDE_DIR ${knowhere_SOURCE_DIR}/include CACHE INTERNAL "Path to knowhere include directory" )
